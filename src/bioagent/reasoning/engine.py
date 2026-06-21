"""Clinical reasoning engine: LLM-based differential diagnosis.

Builds a structured reasoning prompt from extracted entities and retrieved
evidence, dispatches it to a MedicalRouter, parses the JSON response into
Hypothesis objects, and ranks them with the Bayesian scorer.  All errors
and timeouts fall back to a safe minimal hypothesis list.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any

from bioagent.logging_config import get_logger
from bioagent.models import (
    ClinicalEntity,
    ClinicalQuery,
    EvidenceItem,
    Hypothesis,
    RetrievedDocument,
)
from bioagent.reasoning.bayesian import rank_hypotheses

if TYPE_CHECKING:
    from bioagent.llm.router import MedicalRouter

logger = get_logger(__name__)

_FENCE_PATTERN: re.Pattern[str] = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", re.DOTALL
)


class ReasoningEngine:
    """LLM-based clinical differential diagnosis reasoning engine.

    Constructs a structured prompt from the clinical query, extracted
    entities, and evidence snippets; routes it through a MedicalRouter;
    parses the JSON response into ranked Hypothesis objects.

    Args:
        timeout_seconds: Maximum seconds to await the LLM response before
            falling back to entity-derived hypotheses.
    """

    def __init__(self, timeout_seconds: int = 90) -> None:
        """Initialise the ReasoningEngine.

        Args:
            timeout_seconds: LLM call timeout in seconds.
        """
        self.timeout_seconds: int = timeout_seconds

    async def reason(
        self,
        query: ClinicalQuery,
        entities: list[ClinicalEntity],
        docs: list[RetrievedDocument],
        router: MedicalRouter,
    ) -> list[Hypothesis]:
        """Generate a ranked differential diagnosis by routing a prompt to an LLM.

        Args:
            query: Original clinical query with patient context.
            entities: Extracted biomedical named entities.
            docs: Retrieved evidence documents for grounding.
            router: MedicalRouter instance for LLM dispatch.

        Returns:
            Ranked list of Hypothesis objects, or fallback hypotheses on
            timeout or any other error.
        """
        prompt = self._build_prompt(query, entities, docs)
        try:
            response = await asyncio.wait_for(
                router.route_differential(prompt),
                timeout=self.timeout_seconds,
            )
            hypotheses = self._parse_llm_response(response, docs)
            return rank_hypotheses(hypotheses)
        except asyncio.TimeoutError:
            logger.warning(
                "reasoning_timeout",
                session_id=query.session_id,
                timeout=self.timeout_seconds,
            )
            return self._fallback_hypotheses(entities)
        except Exception as exc:
            logger.error(
                "reasoning_error",
                session_id=query.session_id,
                error=str(exc),
            )
            return self._fallback_hypotheses(entities)

    def _build_prompt(
        self,
        query: ClinicalQuery,
        entities: list[ClinicalEntity],
        docs: list[RetrievedDocument],
    ) -> str:
        """Construct the structured reasoning prompt for the LLM.

        Args:
            query: Clinical query with patient context.
            entities: Extracted clinical entities (at most 15 used).
            docs: Retrieved evidence documents (at most 5 used).

        Returns:
            Structured prompt string ready for LLM dispatch.
        """
        ctx = query.patient_context
        chief_complaint = ctx.chief_complaint or query.query

        entity_lines = "\n".join(
            f"  - {e.text} ({e.label})" for e in entities[:15]
        ) or "  (none extracted)"

        evidence_lines = ""
        for i, doc in enumerate(docs[:5], start=1):
            evidence_lines += (
                f"\n  [{i}] {doc.title}"
                f" (source: {doc.source}, id: {doc.doc_id})\n"
                f"      {doc.snippet[:300]}"
            )
        if not evidence_lines:
            evidence_lines = "\n  (no evidence retrieved)"

        prompt = (
            "You are a biomedical AI research assistant performing differential "
            "diagnosis reasoning. Analyse the clinical information below and return "
            "a JSON object with up to 5 hypotheses ordered by likelihood.\n\n"
            f"## Chief Complaint\n{chief_complaint}\n\n"
            f"## Extracted Entities\n{entity_lines}\n\n"
            f"## Evidence Snippets{evidence_lines}\n\n"
            "## Instructions\n"
            "Return ONLY a JSON object in this exact format — no markdown fences, "
            "no extra prose:\n"
            '{"hypotheses": [\n'
            "  {\n"
            '    "label": "Diagnosis Name",\n'
            '    "icd_code": "ICD-10 code or empty string",\n'
            '    "evidence_for": [{"statement": "...", "strength": 0.0}],\n'
            '    "evidence_against": [{"statement": "...", "strength": 0.0}],\n'
            '    "uncertainty_note": "..."\n'
            "  }\n"
            "]}"
        )

        return prompt

    def _parse_llm_response(
        self,
        response: str,
        docs: list[RetrievedDocument],
    ) -> list[Hypothesis]:
        """Parse an LLM JSON response string into Hypothesis objects.

        Strips markdown code fences if present, parses JSON, and builds
        EvidenceItem and Hypothesis objects.  Returns at most 5 hypotheses.

        Args:
            response: Raw LLM response text (expected to be JSON).
            docs: Retrieved documents used for source-ID linking in evidence
                items.

        Returns:
            List of up to 5 Hypothesis objects with evidence items populated.

        Raises:
            json.JSONDecodeError: If the response cannot be parsed as JSON.
            ValueError: If the ``hypotheses`` key is missing or not a list.
        """
        text = response.strip()
        fence_match = _FENCE_PATTERN.search(text)
        if fence_match:
            text = fence_match.group(1).strip()

        data: dict[str, Any] = json.loads(text)
        raw_hypotheses = data.get("hypotheses", [])
        if not isinstance(raw_hypotheses, list):
            raise ValueError("'hypotheses' key must be a list.")

        # Map 1-based evidence index to source doc_id for provenance.
        doc_id_map: dict[int, str] = {
            i + 1: doc.doc_id for i, doc in enumerate(docs[:5])
        }
        primary_source = doc_id_map.get(1, "llm_inference")

        hypotheses: list[Hypothesis] = []
        for idx, raw in enumerate(raw_hypotheses[:5], start=1):
            if not isinstance(raw, dict):
                continue

            evidence_for: list[EvidenceItem] = []
            for item in raw.get("evidence_for", []):
                if not isinstance(item, dict):
                    continue
                evidence_for.append(
                    EvidenceItem(
                        direction="FOR",
                        statement=str(item.get("statement", "")),
                        source_doc_id=primary_source,
                        source_label="LLM inference",
                        strength=float(
                            max(0.0, min(1.0, item.get("strength", 0.5)))
                        ),
                    )
                )

            evidence_against: list[EvidenceItem] = []
            for item in raw.get("evidence_against", []):
                if not isinstance(item, dict):
                    continue
                evidence_against.append(
                    EvidenceItem(
                        direction="AGAINST",
                        statement=str(item.get("statement", "")),
                        source_doc_id=primary_source,
                        source_label="LLM inference",
                        strength=float(
                            max(0.0, min(1.0, item.get("strength", 0.5)))
                        ),
                    )
                )

            hypotheses.append(
                Hypothesis(
                    label=str(raw.get("label", f"Hypothesis {idx}")),
                    icd_code=str(raw.get("icd_code", "")),
                    evidence_for=evidence_for,
                    evidence_against=evidence_against,
                    bayesian_score=0.5,
                    rank=idx,
                    uncertainty_note=str(raw.get("uncertainty_note", "")),
                )
            )

        return hypotheses

    def _fallback_hypotheses(
        self, entities: list[ClinicalEntity]
    ) -> list[Hypothesis]:
        """Generate a minimal fallback hypothesis from extracted entities.

        Returns a single Hypothesis derived from the first DISEASE entity
        when available, or an empty list when no disease entities are present.

        Args:
            entities: Extracted clinical entities.

        Returns:
            List containing one fallback Hypothesis, or an empty list.
        """
        disease_entities = [e for e in entities if e.label == "DISEASE"]
        if disease_entities:
            entity = disease_entities[0]
            return [
                Hypothesis(
                    label=entity.text.title(),
                    icd_code="",
                    evidence_for=[],
                    evidence_against=[],
                    bayesian_score=0.3,
                    rank=1,
                    uncertainty_note=(
                        "Fallback hypothesis generated from entity extraction only. "
                        "LLM reasoning was unavailable or failed."
                    ),
                )
            ]
        return []
