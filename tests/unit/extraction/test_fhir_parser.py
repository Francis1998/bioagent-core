"""Tests for FHIR bundle parser."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from bioagent.extraction.fhir_parser import FHIRParseError, parse_fhir_bundle, sanitise_clinical_text

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


@pytest.fixture()
def minimal_bundle() -> dict[str, Any]:
    """Return a minimal valid FHIR R4 Bundle."""
    return {
        "resourceType": "Bundle",
        "entry": [
            {"resource": {"resourceType": "Patient", "id": "p1", "identifier": [{"value": "MRN-001"}], "birthDate": "1980-01-01", "gender": "male"}},
            {"resource": {"resourceType": "Condition", "code": {"text": "Type 2 diabetes mellitus"}}},
            {"resource": {"resourceType": "MedicationRequest", "medicationCodeableConcept": {"text": "Metformin"}}},
            {"resource": {"resourceType": "Observation", "code": {"text": "HbA1c"}, "valueQuantity": {"value": 8.2, "unit": "%"}, "interpretation": [{"coding": [{"code": "H"}]}]}},
        ],
    }


class TestParseFhirBundle:
    """Tests for parse_fhir_bundle."""

    def test_parses_valid_bundle(self, minimal_bundle: dict[str, Any]) -> None:
        """A valid FHIR bundle must parse without raising."""
        ctx = parse_fhir_bundle(minimal_bundle, pii_salt="test")
        assert ctx.patient_id_hash is not None
        assert len(ctx.patient_id_hash) == 64

    def test_mrn_not_in_hash(self, minimal_bundle: dict[str, Any]) -> None:
        """Raw MRN must not appear in the patient_id_hash."""
        ctx = parse_fhir_bundle(minimal_bundle, pii_salt="test")
        assert "MRN-001" not in ctx.patient_id_hash

    def test_diagnoses_extracted(self, minimal_bundle: dict[str, Any]) -> None:
        """Condition text must appear in diagnoses_history."""
        ctx = parse_fhir_bundle(minimal_bundle, pii_salt="test")
        assert any("diabetes" in d.lower() for d in ctx.diagnoses_history)

    def test_medications_extracted(self, minimal_bundle: dict[str, Any]) -> None:
        """MedicationRequest must produce a Medication entry."""
        ctx = parse_fhir_bundle(minimal_bundle, pii_salt="test")
        assert any(m.name == "Metformin" for m in ctx.medications)

    def test_abnormal_lab_flagged(self, minimal_bundle: dict[str, Any]) -> None:
        """Observation with H interpretation must be flagged abnormal."""
        ctx = parse_fhir_bundle(minimal_bundle, pii_salt="test")
        hba1c = next((l for l in ctx.lab_results if l.test_name == "HbA1c"), None)
        assert hba1c is not None
        assert hba1c.abnormal is True

    def test_non_bundle_raises(self) -> None:
        """Wrong resourceType must raise FHIRParseError."""
        with pytest.raises(FHIRParseError):
            parse_fhir_bundle({"resourceType": "Patient", "entry": []}, pii_salt="test")

    def test_non_dict_raises(self) -> None:
        """Non-dict input must raise FHIRParseError."""
        with pytest.raises(FHIRParseError):
            parse_fhir_bundle("not a dict", pii_salt="test")  # type: ignore[arg-type]


class TestSanitiseClinicalText:
    """Tests for PII redaction in clinical text."""

    def test_redacts_date(self) -> None:
        """Date patterns must be redacted."""
        result = sanitise_clinical_text("DOB: 01/01/1980")
        assert "01/01/1980" not in result

    def test_redacts_email(self) -> None:
        """Email addresses must be redacted."""
        result = sanitise_clinical_text("Contact: pat@example.com")
        assert "pat@example.com" not in result

    def test_preserves_clinical_terms(self) -> None:
        """Clinical observations must not be redacted."""
        text = "Patient has elevated troponin and chest pain"
        result = sanitise_clinical_text(text)
        assert "troponin" in result
