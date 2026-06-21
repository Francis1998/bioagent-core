"""Bayesian scoring and hypothesis ranking for clinical differential diagnosis.

Provides a log-odds update model for computing posterior probabilities, a
calibrated aggregate confidence metric, and a ranking function that
recomputes and sorts Hypothesis objects.
"""

from __future__ import annotations

import math

from bioagent.models import Hypothesis


def _sigmoid(x: float) -> float:
    """Apply the sigmoid function to map a log-odds value to a probability.

    Args:
        x: Log-odds value (any real number).

    Returns:
        Probability in the open interval (0, 1).
    """
    return 1.0 / (1.0 + math.exp(-x))


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp *value* to the inclusive [lo, hi] range.

    Args:
        value: Value to clamp.
        lo: Lower bound (inclusive).
        hi: Upper bound (inclusive).

    Returns:
        The clamped value.
    """
    return max(lo, min(hi, value))


def bayesian_score(
    evidence_for: list[dict[str, float]],
    evidence_against: list[dict[str, float]],
    prior: float = 0.3,
) -> float:
    """Compute a Bayesian posterior probability via sequential log-odds updating.

    Each piece of evidence updates the current log-odds by
    ``±log(strength / (1 - strength))``.  Evidence strengths are clamped to
    (0.05, 0.95) to prevent degenerate ±∞ updates.

    Args:
        evidence_for: List of dicts each containing a ``"strength"`` key
            (float in [0, 1]) for supporting evidence items.
        evidence_against: List of dicts each containing a ``"strength"`` key
            for refuting evidence items.
        prior: Prior probability for the hypothesis.  Defaults to 0.3.

    Returns:
        Posterior probability in (0, 1) after applying all evidence updates.
    """
    prior_clamped = _clamp(prior, 0.01, 0.99)
    log_odds = math.log(prior_clamped / (1.0 - prior_clamped))

    for item in evidence_for:
        strength = _clamp(float(item.get("strength", 0.5)), 0.05, 0.95)
        log_odds += math.log(strength / (1.0 - strength))

    for item in evidence_against:
        strength = _clamp(float(item.get("strength", 0.5)), 0.05, 0.95)
        log_odds -= math.log(strength / (1.0 - strength))

    return _sigmoid(log_odds)


def rank_hypotheses(hypotheses: list[Hypothesis]) -> list[Hypothesis]:
    """Recompute Bayesian scores, sort descending, and assign 1-indexed ranks.

    Returns new ``Hypothesis`` instances (via ``model_copy``) with updated
    ``bayesian_score`` and ``rank`` fields.  The original objects are not
    mutated.

    Args:
        hypotheses: List of Hypothesis objects to rank.

    Returns:
        New list sorted by posterior probability descending, with rank and
        bayesian_score fields updated.
    """
    scored: list[tuple[float, Hypothesis]] = []
    for hyp in hypotheses:
        score = bayesian_score(
            evidence_for=[{"strength": e.strength} for e in hyp.evidence_for],
            evidence_against=[
                {"strength": e.strength} for e in hyp.evidence_against
            ],
        )
        scored.append((score, hyp))

    scored.sort(key=lambda x: x[0], reverse=True)

    ranked: list[Hypothesis] = []
    for rank_idx, (score, hyp) in enumerate(scored, start=1):
        ranked.append(
            hyp.model_copy(update={"bayesian_score": score, "rank": rank_idx})
        )

    return ranked


def calibrate_confidence(raw_scores: list[float]) -> float:
    """Compute a calibrated aggregate confidence from a list of Bayesian scores.

    Uses the mean of the top-3 scores, penalised by the normalised Shannon
    entropy of those scores.  High entropy (scores evenly distributed) reduces
    confidence; low entropy (one score dominates) preserves it.

    Formula: ``confidence = mean_top3 * (1 - 0.3 * entropy_penalty)``
    where ``entropy_penalty = H(top3) / log(|top3|)``.

    Args:
        raw_scores: List of Bayesian posterior probability scores in [0, 1].

    Returns:
        Calibrated confidence value in [0, 1].
    """
    if not raw_scores:
        return 0.0

    top3 = sorted(raw_scores, reverse=True)[:3]
    mean_top3 = sum(top3) / len(top3)

    if len(top3) < 2:
        return mean_top3

    total = sum(top3)
    if total < 1e-9:
        return 0.0

    probs = [s / total for s in top3]
    entropy = -sum(p * math.log(p) for p in probs if p > 0)
    max_entropy = math.log(len(top3))
    entropy_penalty = entropy / max_entropy if max_entropy > 0 else 0.0

    return mean_top3 * (1.0 - 0.3 * entropy_penalty)
