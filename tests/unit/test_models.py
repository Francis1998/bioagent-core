"""Unit tests for core Pydantic domain models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bioagent.models import (
    AgentState,
    ClinicalEntity,
    ClinicalQuery,
    ClinicalReasoning,
    DrugInteractionWarning,
    EvidenceItem,
    FHIRPatientContext,
    Hypothesis,
    Severity,
)

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


class TestEvidenceItem:
    """Tests for EvidenceItem validation."""

    def test_valid_for(self) -> None:
        """FOR direction must be constructible."""
        item = EvidenceItem(direction="FOR", statement="Evidence present")
        assert item.direction == "FOR"

    def test_valid_against(self) -> None:
        """AGAINST direction must be constructible."""
        item = EvidenceItem(direction="AGAINST", statement="Evidence absent")
        assert item.direction == "AGAINST"

    def test_invalid_direction_raises(self) -> None:
        """Invalid direction must raise ValidationError."""
        with pytest.raises(Exception):
            EvidenceItem(direction="MAYBE", statement="x")

    def test_strength_out_of_range(self) -> None:
        """Strength outside [0,1] must raise."""
        with pytest.raises(Exception):
            EvidenceItem(direction="FOR", statement="x", strength=1.5)

    def test_frozen_immutable(self) -> None:
        """Frozen model must reject mutation."""
        item = EvidenceItem(direction="FOR", statement="x")
        with pytest.raises(Exception):
            item.direction = "AGAINST"  # type: ignore[misc]


class TestDrugInteractionWarning:
    """Tests for the dual-source safety invariant."""

    def test_requires_two_sources(self) -> None:
        """Warning with fewer than 2 sources must raise at construction."""
        with pytest.raises(Exception, match="2"):
            DrugInteractionWarning(
                drug_a="warfarin",
                drug_b="aspirin",
                severity=Severity.MODERATE,
                mechanism="m",
                clinical_consequence="c",
                sources=["rxnorm"],
            )

    def test_two_sources_valid(self) -> None:
        """Two sources must be accepted."""
        w = DrugInteractionWarning(
            drug_a="warfarin",
            drug_b="amiodarone",
            severity=Severity.CRITICAL,
            mechanism="CYP2C9 inhibition",
            clinical_consequence="INR elevation",
            sources=["rxnorm", "openfda"],
        )
        assert len(w.sources) == 2


class TestClinicalQuery:
    """Tests for ClinicalQuery input model."""

    def test_inputs_hash_deterministic(self) -> None:
        """Same context + query must always produce the same hash."""
        ctx = FHIRPatientContext(patient_id_hash="a" * 64, chief_complaint="chest pain")
        q1 = ClinicalQuery(patient_context=ctx, query="diff dx?")
        q2 = ClinicalQuery(patient_context=ctx, query="diff dx?")
        assert q1.inputs_hash == q2.inputs_hash

    def test_inputs_hash_changes_with_query(self) -> None:
        """Different queries must produce different hashes."""
        ctx = FHIRPatientContext(patient_id_hash="a" * 64, chief_complaint="x")
        q1 = ClinicalQuery(patient_context=ctx, query="A")
        q2 = ClinicalQuery(patient_context=ctx, query="B")
        assert q1.inputs_hash != q2.inputs_hash

    def test_session_id_generated(self) -> None:
        """session_id must be auto-generated as a non-empty string."""
        ctx = FHIRPatientContext(patient_id_hash="a" * 64, chief_complaint="x")
        q = ClinicalQuery(patient_context=ctx, query="test")
        assert len(q.session_id) > 0


class TestClinicalReasoning:
    """Tests for ClinicalReasoning output model."""

    def test_disclaimer_always_present(self) -> None:
        """Mandatory disclaimer must always be populated."""
        r = ClinicalReasoning(session_id="s1", query="q", state_reached=AgentState.OUTPUT, overall_confidence=0.8)
        assert "RESEARCH USE ONLY" in r.disclaimer

    def test_escalated_defaults_false(self) -> None:
        """escalated field must default to False."""
        r = ClinicalReasoning(session_id="s1", query="q", state_reached=AgentState.OUTPUT, overall_confidence=0.9)
        assert r.escalated is False

    def test_confidence_out_of_range(self) -> None:
        """overall_confidence outside [0,1] must raise."""
        with pytest.raises(Exception):
            ClinicalReasoning(session_id="s1", query="q", state_reached=AgentState.OUTPUT, overall_confidence=1.5)
