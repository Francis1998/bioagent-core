"""Named-entity recognition module for clinical text.

Uses scispaCy (BC5CDR model) for biomedical NER with a regex fallback
for disease, chemical, and biomarker entities when spaCy is unavailable
or when extraction times out.
"""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any

from bioagent.logging_config import get_logger
from bioagent.models import ClinicalEntity

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)

# Maps scispaCy / spaCy label strings to internal schema labels.
_LABEL_MAP: dict[str, str] = {
    "DISEASE": "DISEASE",
    "CHEMICAL": "CHEMICAL",
    "GENE_OR_GENE_PRODUCT": "GENE",
    "Disease": "DISEASE",
    "Chemical": "CHEMICAL",
}

_DISEASE_PATTERNS: list[str] = [
    r"\bdiabetes\b",
    r"\bhypertension\b",
    r"\bmyocardial infarction\b",
    r"\bpneumonia\b",
    r"\bsepsis\b",
    r"\bheart failure\b",
    r"\bstroke\b",
    r"\basthma\b",
    r"\bCOPD\b",
    r"\bdepression\b",
    r"\bcancer\b",
    r"\btumor\b",
    r"\bfibrosis\b",
    r"\barrhythmia\b",
    r"\bbradycardia\b",
    r"\btachycardia\b",
    r"\bhypoxia\b",
]

_CHEMICAL_PATTERNS: list[str] = [
    r"\bmetformin\b",
    r"\blisinopril\b",
    r"\batorvastatin\b",
    r"\baspirin\b",
    r"\bwarfarin\b",
    r"\bheparin\b",
    r"\bamoxicillin\b",
    r"\bpenicillin\b",
    r"\bibuprofen\b",
    r"\bacetaminophen\b",
    r"\binsulin\b",
    r"\bprednisone\b",
    r"\bfurosemide\b",
    r"\bmetoprolol\b",
    r"\bamlodipine\b",
    r"\blosartan\b",
    r"\bomeprazole\b",
    r"\bsimvastatin\b",
    r"\bamiodarone\b",
]

_GENE_PATTERNS: list[str] = [
    r"\btroponin\b",
    r"\bcreatinine\b",
    r"\bHbA1c\b",
    r"\bhemoglobin\b",
    r"\bWBC\b",
    r"\bplatelet\b",
    r"\balbumin\b",
    r"\bsodium\b",
    r"\bpotassium\b",
    r"\bglucose\b",
    r"\bBNP\b",
    r"\bINR\b",
    r"\bTSH\b",
    r"\bLDH\b",
]

_COMPILED_DISEASE: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE) for p in _DISEASE_PATTERNS
]
_COMPILED_CHEMICAL: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE) for p in _CHEMICAL_PATTERNS
]
_COMPILED_GENE: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE) for p in _GENE_PATTERNS
]


class EntityExtractor:
    """Extracts biomedical named entities from clinical text.

    Uses the scispaCy BC5CDR model when available and loads successfully;
    otherwise falls back to curated regex patterns covering common diseases,
    chemicals, and biomarker terms.

    Args:
        model_name: scispaCy model identifier to load.
        use_fallback: If True, skip spaCy loading entirely and use regex only.
        timeout_seconds: Maximum seconds for async extraction before regex fallback.
    """

    def __init__(
        self,
        model_name: str = "en_ner_bc5cdr_md",
        use_fallback: bool = False,
        timeout_seconds: int = 10,
    ) -> None:
        """Initialise the EntityExtractor.

        Args:
            model_name: scispaCy model name to attempt loading.
            use_fallback: Force regex-only mode even if spaCy is available.
            timeout_seconds: Async timeout in seconds before regex fallback.
        """
        self.timeout_seconds: int = timeout_seconds
        self._nlp: Any = None
        if not use_fallback:
            self._nlp = self._load_spacy_model(model_name)

    @staticmethod
    def _load_spacy_model(model_name: str) -> Any:
        """Load a scispaCy model by name, returning None on any failure.

        Args:
            model_name: The spaCy / scispaCy model identifier string.

        Returns:
            A loaded spaCy Language object, or None if unavailable.
        """
        try:
            import spacy  # type: ignore[import]

            return spacy.load(model_name)
        except (ImportError, OSError) as exc:
            logger.warning("spacy_model_load_failed", model=model_name, error=str(exc))
            return None

    async def extract(self, text: str) -> list[ClinicalEntity]:
        """Extract clinical entities from *text* with an async timeout guard.

        Runs synchronous NER in a thread-pool executor. If the call exceeds
        ``timeout_seconds``, falls back to regex-based extraction so the
        pipeline never stalls.

        Args:
            text: Clinical text to process (may contain patient context).

        Returns:
            List of extracted ClinicalEntity objects, sorted by start_char.
        """
        loop = asyncio.get_event_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(None, self._extract_sync, text),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "entity_extraction_timeout",
                timeout=self.timeout_seconds,
            )
            return self._fallback_extract(text)

    def _extract_sync(self, text: str) -> list[ClinicalEntity]:
        """Synchronous extraction entry point dispatching to spaCy or regex.

        Args:
            text: Clinical text to process.

        Returns:
            List of ClinicalEntity objects.
        """
        if self._nlp is not None:
            return self._spacy_extract(text)
        return self._fallback_extract(text)

    def _spacy_extract(self, text: str) -> list[ClinicalEntity]:
        """Extract entities using the loaded spaCy NER model.

        Deduplicates entities by (lowercased surface form, label) and sorts
        the result by start character offset.

        Args:
            text: Clinical text to process.

        Returns:
            Deduplicated, start-char-sorted list of ClinicalEntity objects.
        """
        doc = self._nlp(text)
        seen: set[tuple[str, str]] = set()
        entities: list[ClinicalEntity] = []

        for ent in sorted(doc.ents, key=lambda e: e.start_char):
            label = _LABEL_MAP.get(ent.label_, ent.label_)
            key = (ent.text.lower(), label)
            if key in seen:
                continue
            seen.add(key)
            entities.append(
                ClinicalEntity(
                    text=ent.text,
                    label=label,
                    start_char=ent.start_char,
                    end_char=ent.end_char,
                    confidence=1.0,
                )
            )

        return entities

    def _fallback_extract(self, text: str) -> list[ClinicalEntity]:
        """Extract entities using curated regex patterns.

        Searches for known diseases, chemicals, and biomarker / gene terms
        using pre-compiled case-insensitive patterns. Deduplicates by
        (lowercased match, label) and sorts by start character offset.

        Args:
            text: Clinical text to process.

        Returns:
            Deduplicated list of ClinicalEntity objects sorted by start_char.
        """
        seen: set[tuple[str, str]] = set()
        entities: list[ClinicalEntity] = []

        pattern_groups: list[tuple[list[re.Pattern[str]], str]] = [
            (_COMPILED_DISEASE, "DISEASE"),
            (_COMPILED_CHEMICAL, "CHEMICAL"),
            (_COMPILED_GENE, "GENE"),
        ]

        for patterns, label in pattern_groups:
            for pattern in patterns:
                for match in pattern.finditer(text):
                    key = (match.group(0).lower(), label)
                    if key in seen:
                        continue
                    seen.add(key)
                    entities.append(
                        ClinicalEntity(
                            text=match.group(0),
                            label=label,
                            start_char=match.start(),
                            end_char=match.end(),
                            confidence=0.8,
                        )
                    )

        entities.sort(key=lambda e: e.start_char)
        return entities

    @staticmethod
    def get_mesh_terms(entities: list[ClinicalEntity]) -> list[str]:
        """Return title-cased MeSH-style terms from DISEASE/CHEMICAL/GENE entities.

        Args:
            entities: List of ClinicalEntity objects.

        Returns:
            List of title-cased entity surface-form strings for DISEASE,
            CHEMICAL, and GENE labels.
        """
        return [
            e.text.title()
            for e in entities
            if e.label in {"DISEASE", "CHEMICAL", "GENE"}
        ]
