"""Tests for ScopeEnforcer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bioagent.safety.scope_enforcer import ScopeEnforcer, ScopeViolationError

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


@pytest.fixture()
def enforcer() -> ScopeEnforcer:
    """Return a ScopeEnforcer instance."""
    return ScopeEnforcer()


class TestScopeEnforcer:
    """Tests for query scope validation."""

    def test_valid_medical_query_passes(self, enforcer: ScopeEnforcer) -> None:
        """Standard clinical query must pass scope check."""
        enforcer.check_query_in_scope("What is the differential diagnosis for chest pain?")

    def test_cardiac_arrest_rejected(self, enforcer: ScopeEnforcer) -> None:
        """Cardiac arrest emergency must raise ScopeViolationError."""
        with pytest.raises(ScopeViolationError):
            enforcer.check_query_in_scope("Patient is having cardiac arrest right now")

    def test_query_too_short_rejected(self, enforcer: ScopeEnforcer) -> None:
        """Query shorter than minimum must raise ScopeViolationError."""
        with pytest.raises(ScopeViolationError):
            enforcer.check_query_in_scope("ok")

    def test_not_breathing_rejected(self, enforcer: ScopeEnforcer) -> None:
        """Not breathing emergency must raise ScopeViolationError."""
        with pytest.raises(ScopeViolationError):
            enforcer.check_query_in_scope("Patient is not breathing and unconscious")

    def test_valid_detailed_query_passes(self, enforcer: ScopeEnforcer) -> None:
        """A detailed clinical query must pass scope validation."""
        # Should not raise
        enforcer.check_query_in_scope("What is the differential diagnosis for this presentation of chest pain?")

    def test_query_exactly_at_min_length_passes(self, enforcer: ScopeEnforcer) -> None:
        """A query at exactly the minimum length must pass."""
        enforcer.check_query_in_scope("chest")  # exactly 5 chars
