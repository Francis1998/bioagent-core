"""Clinical agent state machine: INTAKE → ENTITY_EXTRACTION → KNOWLEDGE_RETRIEVAL
→ REASONING → SAFETY_CHECK → OUTPUT | ESCALATE.

Implements a deterministic FSM with a validated transition map, per-phase
error containment, and a final safety check that escalates low-confidence
or contradictory-evidence cases.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from bioagent.logging_config import get_logger
from bioagent.models import (
    AgentState,
    ClinicalEntity,
    ClinicalQuery,
    ClinicalReasoning,
    DrugInteractionWarning,
    Hypothesis,
    RetrievedDocument,
)
from bioagent.safety.disclaimer import MANDATORY_DISCLAIMER

if TYPE_CHECKING:
    from bioagent.extraction.ner import EntityExtractor
    from bioagent.llm.router import MedicalRouter
    from bioagent.reasoning.engine import ReasoningEngine
    from bioagent.retrieval.orchestrator import RetrievalOrchestrator
    from bioagent.safety.scope_enforcer import ScopeEnforcer

logger = get_logger(__name__)


@dataclass
class RunContext:
    """Mutable execution context maintained throughout a single agent run.

    Args:
        query: Original ClinicalQuery being processed.
        current_state: Current FSM state; starts at INTAKE.
        state_history: Ordered list of states visited before the current one.
        intermediate: Key-value store for inter-phase pipeline outputs
            (``"entities"``, ``"docs"``, ``"interactions"``, ``"hypotheses"``).
        errors: Accumulated error messages from failed phases.
        start_time: Monotonic clock value at run start for wall-time tracking.
    """

    query: ClinicalQuery
    current_state: AgentState = AgentState.INTAKE
    state_history: list[AgentState] = field(default_factory=list)
    intermediate: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    start_time: float = field(default_factory=time.monotonic)


class StateMachineError(Exception):
    """Raised when an invalid FSM state transition is attempted.

    Args:
        message: Description of the attempted illegal transition.
    """


class ClinicalAgentStateMachine:
    """Full state-machine-driven clinical reasoning agent.

    Orchestrates INTAKE → ENTITY_EXTRACTION → KNOWLEDGE_RETRIEVAL →
    REASONING → SAFETY_CHECK → OUTPUT | ESCALATE.  Scope violations
    propagate as ``ValueError`` for the API layer to return HTTP 400;
    all other errors produce an ERROR-state ClinicalReasoning output.

    Args:
        extractor: EntityExtractor for NER on clinical text.
        retriever: RetrievalOrchestrator for PubMed and local-KB lookups.
        reasoner: ReasoningEngine for LLM-based differential diagnosis.
        router: MedicalRouter for LLM provider dispatch.
        enforcer: ScopeEnforcer for query validation.
        confidence_threshold: Minimum overall confidence before escalation.
    """

    VALID_TRANSITIONS: ClassVar[dict[AgentState, set[AgentState]]] = {
        AgentState.INTAKE: {
            AgentState.ENTITY_EXTRACTION,
            AgentState.ERROR,
            AgentState.ESCALATE,
        },
        AgentState.ENTITY_EXTRACTION: {
            AgentState.KNOWLEDGE_RETRIEVAL,
            AgentState.ERROR,
        },
        AgentState.KNOWLEDGE_RETRIEVAL: {
            AgentState.REASONING,
            AgentState.ERROR,
        },
        AgentState.REASONING: {
            AgentState.SAFETY_CHECK,
            AgentState.ERROR,
        },
        AgentState.SAFETY_CHECK: {
            AgentState.OUTPUT,
            AgentState.ESCALATE,
            AgentState.ERROR,
        },
        AgentState.OUTPUT: set(),
        AgentState.ESCALATE: set(),
        AgentState.ERROR: set(),
    }

    def __init__(
        self,
        extractor: EntityExtractor,
        retriever: RetrievalOrchestrator,
        reasoner: ReasoningEngine,
        router: MedicalRouter,
        enforcer: ScopeEnforcer,
        confidence_threshold: float = 0.6,
    ) -> None:
        """Initialise the ClinicalAgentStateMachine.

        Args:
            extractor: EntityExtractor for clinical NER.
            retriever: RetrievalOrchestrator for document and interaction retrieval.
            reasoner: ReasoningEngine for LLM differential diagnosis.
            router: MedicalRouter for LLM provider selection.
            enforcer: ScopeEnforcer for query scope validation.
            confidence_threshold: Minimum aggregate Bayesian confidence to
                avoid automatic escalation.
        """
        self.extractor = extractor
        self.retriever = retriever
        self.reasoner = reasoner
        self.router = router
        self.enforcer = enforcer
        self.confidence_threshold: float = confidence_threshold

    async def run(self, query: ClinicalQuery) -> ClinicalReasoning:
        """Execute the full clinical reasoning pipeline for one query.

        Args:
            query: Incoming ClinicalQuery with de-identified patient context.

        Returns:
            ClinicalReasoning output with hypotheses, interactions, evidence
            chain, confidence scores, and mandatory disclaimer.

        Raises:
            ValueError: If the query fails scope validation in INTAKE.
        """
        ctx = RunContext(query=query)
        try:
            await self._handle_intake(ctx)
            await self._handle_entity_extraction(ctx)
            await self._handle_knowledge_retrieval(ctx)
            await self._handle_reasoning(ctx)
            return await self._handle_safety_check(ctx)
        except StateMachineError as exc:
            ctx.errors.append(f"State machine error: {exc}")
            logger.error(
                "state_machine_error",
                session_id=query.session_id,
                error=str(exc),
            )
            return self._build_error_output(ctx)
        except Exception as exc:
            ctx.errors.append(str(exc))
            logger.error(
                "agent_run_error",
                session_id=query.session_id,
                error=str(exc),
                exc_info=True,
            )
            return self._build_error_output(ctx)

    def _transition(self, ctx: RunContext, next_state: AgentState) -> None:
        """Validate and execute a state transition, updating the run context.

        Args:
            ctx: Current run context to update.
            next_state: Target state to transition into.

        Raises:
            StateMachineError: If ``next_state`` is not in
                ``VALID_TRANSITIONS[ctx.current_state]``.
        """
        current = ctx.current_state
        valid_next = self.VALID_TRANSITIONS.get(current, set())
        if next_state not in valid_next:
            raise StateMachineError(
                f"Invalid state transition: {current.value} → {next_state.value}. "
                f"Valid targets: {sorted(s.value for s in valid_next)}"
            )
        ctx.state_history.append(current)
        ctx.current_state = next_state
        logger.info(
            "state_transition",
            from_state=current.value,
            to_state=next_state.value,
            session_id=ctx.query.session_id,
        )

    async def _handle_intake(self, ctx: RunContext) -> None:
        """Validate the incoming query and transition to ENTITY_EXTRACTION.

        Args:
            ctx: Current run context.

        Raises:
            ValueError: If the query is outside the allowed biomedical scope.
        """
        self.enforcer.check_query_in_scope(ctx.query)
        self._transition(ctx, AgentState.ENTITY_EXTRACTION)

    async def _handle_entity_extraction(self, ctx: RunContext) -> None:
        """Extract named entities from the clinical query and patient context.

        Combines the chief complaint, clinical query, and first five
        diagnostic history entries for richer entity coverage.

        Args:
            ctx: Current run context.
        """
        patient = ctx.query.patient_context
        text_parts: list[str] = []
        if patient.chief_complaint:
            text_parts.append(patient.chief_complaint)
        text_parts.append(ctx.query.query)
        if patient.diagnoses_history:
            text_parts.append(" ".join(patient.diagnoses_history[:5]))

        combined_text = " ".join(text_parts)

        try:
            entities = await self.extractor.extract(combined_text)
            ctx.intermediate["entities"] = entities
        except Exception as exc:
            logger.warning(
                "entity_extraction_error",
                session_id=ctx.query.session_id,
                error=str(exc),
            )
            ctx.intermediate["entities"] = []

        self._transition(ctx, AgentState.KNOWLEDGE_RETRIEVAL)

    async def _handle_knowledge_retrieval(self, ctx: RunContext) -> None:
        """Retrieve evidence documents and check drug interactions.

        Args:
            ctx: Current run context.
        """
        entities: list[ClinicalEntity] = ctx.intermediate.get("entities", [])
        medications = list(ctx.query.patient_context.medications)

        try:
            docs, interactions = await self.retriever.retrieve(
                entities, medications
            )
            ctx.intermediate["docs"] = docs
            ctx.intermediate["interactions"] = interactions
        except Exception as exc:
            logger.warning(
                "knowledge_retrieval_error",
                session_id=ctx.query.session_id,
                error=str(exc),
            )
            ctx.intermediate["docs"] = []
            ctx.intermediate["interactions"] = []

        self._transition(ctx, AgentState.REASONING)

    async def _handle_reasoning(self, ctx: RunContext) -> None:
        """Run LLM-based differential diagnosis reasoning.

        Args:
            ctx: Current run context.
        """
        entities: list[ClinicalEntity] = ctx.intermediate.get("entities", [])
        docs: list[RetrievedDocument] = ctx.intermediate.get("docs", [])

        try:
            hypotheses = await self.reasoner.reason(
                ctx.query, entities, docs, self.router
            )
            ctx.intermediate["hypotheses"] = hypotheses
        except Exception as exc:
            logger.warning(
                "reasoning_error",
                session_id=ctx.query.session_id,
                error=str(exc),
            )
            ctx.intermediate["hypotheses"] = []

        self._transition(ctx, AgentState.SAFETY_CHECK)

    async def _handle_safety_check(self, ctx: RunContext) -> ClinicalReasoning:
        """Compute confidence, detect contradictions, and emit final output.

        Escalates when overall confidence falls below the threshold or when
        contradictory evidence is detected in the top hypothesis.

        Args:
            ctx: Current run context.

        Returns:
            Final ClinicalReasoning with OUTPUT or ESCALATE state.
        """
        hypotheses: list[Hypothesis] = ctx.intermediate.get("hypotheses", [])
        interactions: list[DrugInteractionWarning] = ctx.intermediate.get(
            "interactions", []
        )
        docs: list[RetrievedDocument] = ctx.intermediate.get("docs", [])
        entities: list[ClinicalEntity] = ctx.intermediate.get("entities", [])

        top3 = sorted(
            hypotheses, key=lambda h: h.bayesian_score, reverse=True
        )[:3]
        overall_confidence = (
            sum(h.bayesian_score for h in top3) / len(top3) if top3 else 0.0
        )

        has_contradiction = self._has_contradictory_evidence(hypotheses)
        should_escalate = (
            overall_confidence < self.confidence_threshold or has_contradiction
        )

        uncertainty_flags: list[str] = []
        if overall_confidence < self.confidence_threshold:
            uncertainty_flags.append(
                f"Overall confidence {overall_confidence:.2f} below threshold "
                f"{self.confidence_threshold:.2f}."
            )
        if has_contradiction:
            uncertainty_flags.append(
                "Contradictory evidence detected in top hypothesis — "
                "independent clinical review strongly recommended."
            )
        if not hypotheses:
            uncertainty_flags.append(
                "No differential hypotheses could be generated from available data."
            )

        target_state = (
            AgentState.ESCALATE if should_escalate else AgentState.OUTPUT
        )
        self._transition(ctx, target_state)

        return ClinicalReasoning(
            session_id=ctx.query.session_id,
            query=ctx.query.query,
            state_reached=target_state,
            ranked_hypotheses=hypotheses,
            drug_interactions_flagged=interactions,
            overall_confidence=overall_confidence,
            uncertainty_flags=uncertainty_flags,
            escalated=should_escalate,
            evidence_chain=docs,
            entities_extracted=entities,
            disclaimer=MANDATORY_DISCLAIMER,
            inputs_hash=ctx.query.inputs_hash,
            wall_time_seconds=time.monotonic() - ctx.start_time,
        )

    def _has_contradictory_evidence(
        self, hypotheses: list[Hypothesis]
    ) -> bool:
        """Detect strong contradictory evidence in the top-ranked hypothesis.

        A contradiction is flagged when the hypothesis with the highest
        Bayesian score has both a strongly supporting item (strength > 0.7)
        AND a strongly refuting item (strength > 0.7).

        Args:
            hypotheses: Ranked list of Hypothesis objects.

        Returns:
            True if strong contradictory evidence is present in the top
            hypothesis, False otherwise.
        """
        if not hypotheses:
            return False

        top = max(hypotheses, key=lambda h: h.bayesian_score)
        has_strong_for = any(e.strength > 0.7 for e in top.evidence_for)
        has_strong_against = any(e.strength > 0.7 for e in top.evidence_against)
        return has_strong_for and has_strong_against

    def _build_error_output(self, ctx: RunContext) -> ClinicalReasoning:
        """Construct a safe ERROR-state ClinicalReasoning output.

        Used when an unrecoverable exception escapes the normal pipeline.
        Sets ``escalated=True`` and populates ``uncertainty_flags`` with the
        accumulated error messages.

        Args:
            ctx: Current run context (may be partially populated).

        Returns:
            ClinicalReasoning in ERROR state with the mandatory disclaimer.
        """
        return ClinicalReasoning(
            session_id=ctx.query.session_id,
            query=ctx.query.query,
            state_reached=AgentState.ERROR,
            ranked_hypotheses=[],
            drug_interactions_flagged=[],
            overall_confidence=0.0,
            uncertainty_flags=(
                ctx.errors
                or ["An unexpected error occurred during agent processing."]
            ),
            escalated=True,
            evidence_chain=[],
            entities_extracted=[],
            disclaimer=MANDATORY_DISCLAIMER,
            inputs_hash=ctx.query.inputs_hash,
            wall_time_seconds=time.monotonic() - ctx.start_time,
        )
