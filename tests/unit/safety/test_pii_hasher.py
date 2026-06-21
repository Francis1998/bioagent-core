"""Tests for PII hashing utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bioagent.safety.pii_hasher import hash_pii, hash_pii_dict, redact_fhir_pii

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


class TestHashPii:
    """Tests for hash_pii function."""

    def test_returns_64_char_hex(self) -> None:
        """hash_pii must return 64-character lowercase hex."""
        result = hash_pii("MRN-123456", salt="test")
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)

    def test_deterministic(self) -> None:
        """Same value + salt must always produce the same hash."""
        assert hash_pii("patient-001", salt="s") == hash_pii("patient-001", salt="s")

    def test_different_values_different_hashes(self) -> None:
        """Different PII values must produce different hashes."""
        assert hash_pii("patient-001") != hash_pii("patient-002")

    def test_different_salts_different_hashes(self) -> None:
        """Same value with different salts must differ."""
        assert hash_pii("x", salt="a") != hash_pii("x", salt="b")

    def test_empty_string(self) -> None:
        """Empty string must still produce a valid 64-char hash."""
        assert len(hash_pii("")) == 64


class TestHashPiiDict:
    """Tests for hash_pii_dict function."""

    def test_hashes_only_pii_keys(self) -> None:
        """Only keys in pii_keys should be hashed; others pass through."""
        result = hash_pii_dict({"mrn": "123", "age": "45"}, pii_keys={"mrn"})
        assert result["age"] == "45"
        assert len(result["mrn"]) == 64


class TestRedactFhirPii:
    """Tests for FHIR PII redaction."""

    def test_removes_patient_name(self) -> None:
        """Patient.name must be removed from the bundle."""
        bundle: dict[str, object] = {"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Patient", "name": [{"text": "John Doe"}], "id": "p1"}}]}
        result = redact_fhir_pii(bundle)
        patient = result["entry"][0]["resource"]  # type: ignore[index]
        assert "name" not in patient

    def test_does_not_mutate_input(self) -> None:
        """Original bundle must not be mutated."""
        bundle: dict[str, object] = {"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Patient", "name": [{"text": "Jane"}]}}]}
        redact_fhir_pii(bundle)
        assert "name" in bundle["entry"][0]["resource"]  # type: ignore[index]
