"""Reasoning module: Bayesian scoring and LLM-based differential diagnosis engine.

Public API:
- bayesian_score: Log-odds Bayesian posterior probability computation.
- rank_hypotheses: Recomputes scores, sorts, and assigns ranks.
- calibrate_confidence: Entropy-penalised aggregate confidence from scores.
- ReasoningEngine: LLM-routing differential diagnosis engine.
"""

from __future__ import annotations

from bioagent.reasoning.bayesian import (
    bayesian_score,
    calibrate_confidence,
    rank_hypotheses,
)
from bioagent.reasoning.engine import ReasoningEngine

__all__ = [
    "ReasoningEngine",
    "bayesian_score",
    "calibrate_confidence",
    "rank_hypotheses",
]
