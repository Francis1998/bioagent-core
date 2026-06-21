"""Tests for Bayesian scoring functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bioagent.models import EvidenceItem, Hypothesis
from bioagent.reasoning.bayesian import bayesian_score, calibrate_confidence, rank_hypotheses

if TYPE_CHECKING:
    from _pytest.capture import CaptureFixture
    from _pytest.fixtures import FixtureRequest
    from _pytest.logging import LogCaptureFixture
    from _pytest.monkeypatch import MonkeyPatch
    from pytest_mock.plugin import MockerFixture


def _ev(direction: str, strength: float) -> EvidenceItem:
    """Convenience factory for test evidence items."""
    return EvidenceItem(direction=direction, statement="stmt", strength=strength)


def _ev_dict(strength: float) -> dict[str, float]:
    """Return a dict-form evidence item for bayesian_score."""
    return {"strength": strength}


class TestBayesianScore:
    """Tests for bayesian_score function."""

    def test_output_in_unit_interval(self) -> None:
        """bayesian_score must return a value in [0, 1]."""
        score = bayesian_score([], [])
        assert 0.0 <= score <= 1.0

    def test_strong_for_raises_score(self) -> None:
        """Strong FOR evidence must increase score above prior."""
        baseline = bayesian_score([], [], prior=0.3)
        score = bayesian_score([_ev_dict(0.9), _ev_dict(0.85)], [], prior=0.3)
        assert score > baseline

    def test_strong_against_lowers_score(self) -> None:
        """Strong AGAINST evidence must decrease score below baseline."""
        baseline = bayesian_score([], [], prior=0.7)
        score = bayesian_score([], [_ev_dict(0.9)], prior=0.7)
        assert score < baseline

    def test_extreme_prior_clamped_not_raises(self) -> None:
        """Extreme priors are clamped, not raised (implementation uses clamp)."""
        # Both 0.0 and 1.0 are clamped to (0.01, 0.99), so no exception
        score = bayesian_score([], [], prior=0.0)
        assert 0.0 <= score <= 1.0
        score2 = bayesian_score([], [], prior=1.0)
        assert 0.0 <= score2 <= 1.0


class TestRankHypotheses:
    """Tests for rank_hypotheses ordering."""

    def test_ranked_descending(self) -> None:
        """Hypotheses must be ordered from highest to lowest score."""
        hyps = [
            Hypothesis(label="H1", evidence_for=[_ev("FOR", 0.3)], evidence_against=[_ev("AGAINST", 0.9)]),
            Hypothesis(label="H2", evidence_for=[_ev("FOR", 0.9), _ev("FOR", 0.85)], evidence_against=[]),
        ]
        ranked = rank_hypotheses(hyps)
        assert ranked[0].label == "H2"
        assert ranked[0].rank == 1
        assert ranked[1].rank == 2

    def test_empty_returns_empty(self) -> None:
        """Empty input must produce empty output."""
        assert rank_hypotheses([]) == []


class TestCalibrateConfidence:
    """Tests for calibrate_confidence aggregation."""

    def test_high_scores_give_high_confidence(self) -> None:
        """High scores must produce confidence above low threshold."""
        c = calibrate_confidence([0.9, 0.88, 0.85])
        assert c > 0.5

    def test_empty_returns_zero(self) -> None:
        """Empty score list must return 0.0."""
        assert calibrate_confidence([]) == 0.0

    def test_always_in_unit_interval(self) -> None:
        """calibrate_confidence must always be in [0, 1]."""
        for scores in [[0.9, 0.8, 0.7], [0.1, 0.1], [0.5], []]:
            result = calibrate_confidence(scores)
            assert 0.0 <= result <= 1.0
