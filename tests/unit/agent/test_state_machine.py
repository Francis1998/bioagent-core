"""Tests for ClinicalAgentStateMachine."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from bioagent.agent.state_machine import ClinicalAgentStateMachine, RunContext, StateMachineError
from bioagent.models import (
    AgentState,
    ClinicalEntity,
    ClinicalQuery,
    EvidenceItem,
    FHIRPatientContext,
    Hypothesis,
    RetrievedDocument,
)

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


@pytest.fixture()
def patient_ctx() -> FHIRPatientContext:
    """Return a minimal FHIRPatientContext."""
    return FHIRPatientContext(patient_id_hash="a" * 64, chief_complaint="Chest pain")


@pytest.fixture()
def query(patient_ctx: FHIRPatientContext) -> ClinicalQuery:
    """Return a ClinicalQuery."""
    return ClinicalQuery(patient_context=patient_ctx, query="What is the differential diagnosis?")


@pytest.fixture()
def mock_extractor() -> MagicMock:
    """Return a mock EntityExtractor."""
    m = MagicMock()
    m.extract = AsyncMock(return_value=[ClinicalEntity(text="chest pain", label="DISEASE")])
    m.get_mesh_terms = MagicMock(return_value=["Chest Pain"])
    return m


@pytest.fixture()
def mock_retriever() -> MagicMock:
    """Return a mock RetrievalOrchestrator."""
    m = MagicMock()
    m.retrieve = AsyncMock(return_value=([RetrievedDocument(source="pubmed", doc_id="1", title="T", snippet="s", relevance_score=0.8)], []))
    return m


@pytest.fixture()
def mock_reasoner() -> MagicMock:
    """Return a mock ReasoningEngine with a high-confidence hypothesis."""
    m = MagicMock()
    m.reason = AsyncMock(return_value=[
        Hypothesis(label="STEMI", evidence_for=[EvidenceItem(direction="FOR", statement="elevated troponin", strength=0.9)], evidence_against=[], bayesian_score=0.85, rank=1)
    ])
    return m


@pytest.fixture()
def mock_router() -> MagicMock:
    """Return a mock MedicalRouter."""
    return MagicMock()


@pytest.fixture()
def mock_enforcer() -> MagicMock:
    """Return a mock ScopeEnforcer (no-op)."""
    m = MagicMock()
    m.check_query_in_scope = MagicMock()
    return m


@pytest.fixture()
def agent(mock_extractor: MagicMock, mock_retriever: MagicMock, mock_reasoner: MagicMock, mock_router: MagicMock, mock_enforcer: MagicMock) -> ClinicalAgentStateMachine:
    """Return a fully mocked ClinicalAgentStateMachine."""
    return ClinicalAgentStateMachine(extractor=mock_extractor, retriever=mock_retriever, reasoner=mock_reasoner, router=mock_router, enforcer=mock_enforcer, confidence_threshold=0.6)


class TestStateMachineTransitions:
    """Tests for FSM transition validation."""

    def test_valid_transition_succeeds(self, query: ClinicalQuery) -> None:
        """INTAKE -> ENTITY_EXTRACTION must succeed."""
        ctx = RunContext(query=query)
        sm = ClinicalAgentStateMachine.__new__(ClinicalAgentStateMachine)
        sm._confidence_threshold = 0.6
        sm._transition(ctx, AgentState.ENTITY_EXTRACTION)
        assert ctx.current_state == AgentState.ENTITY_EXTRACTION

    def test_invalid_transition_raises(self, query: ClinicalQuery) -> None:
        """INTAKE -> OUTPUT (skipping states) must raise StateMachineError."""
        ctx = RunContext(query=query)
        sm = ClinicalAgentStateMachine.__new__(ClinicalAgentStateMachine)
        with pytest.raises(StateMachineError):
            sm._transition(ctx, AgentState.OUTPUT)


class TestAgentRun:
    """Tests for the full agent run loop."""

    @pytest.mark.asyncio()
    async def test_successful_run_reaches_output(self, agent: ClinicalAgentStateMachine, query: ClinicalQuery) -> None:
        """A successful run must reach OUTPUT or ESCALATE."""
        result = await agent.run(query)
        assert result.state_reached in {AgentState.OUTPUT, AgentState.ESCALATE}

    @pytest.mark.asyncio()
    async def test_result_has_disclaimer(self, agent: ClinicalAgentStateMachine, query: ClinicalQuery) -> None:
        """Result must always include mandatory disclaimer."""
        result = await agent.run(query)
        assert "RESEARCH USE ONLY" in result.disclaimer

    @pytest.mark.asyncio()
    async def test_scope_violation_returns_error_state(self, mock_extractor: MagicMock, mock_retriever: MagicMock, mock_reasoner: MagicMock, mock_router: MagicMock, query: ClinicalQuery) -> None:
        """Scope violation must produce ERROR state, not propagate as exception."""
        from bioagent.safety.scope_enforcer import ScopeViolationError
        enforcer = MagicMock()
        enforcer.check_query_in_scope = MagicMock(side_effect=ScopeViolationError("out of scope"))
        agent = ClinicalAgentStateMachine(extractor=mock_extractor, retriever=mock_retriever, reasoner=mock_reasoner, router=mock_router, enforcer=enforcer)
        result = await agent.run(query)
        assert result.state_reached == AgentState.ERROR
        assert result.escalated is True

    @pytest.mark.asyncio()
    async def test_low_confidence_triggers_escalate(self, mock_extractor: MagicMock, mock_retriever: MagicMock, mock_router: MagicMock, mock_enforcer: MagicMock, query: ClinicalQuery) -> None:
        """Low-confidence hypotheses must trigger ESCALATE state."""
        low_reasoner = MagicMock()
        low_reasoner.reason = AsyncMock(return_value=[Hypothesis(label="Unknown", evidence_for=[], evidence_against=[], bayesian_score=0.1, rank=1)])
        agent = ClinicalAgentStateMachine(extractor=mock_extractor, retriever=mock_retriever, reasoner=low_reasoner, router=mock_router, enforcer=mock_enforcer, confidence_threshold=0.6)
        result = await agent.run(query)
        assert result.escalated is True
        assert result.state_reached == AgentState.ESCALATE
