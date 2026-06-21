"""LLM module: multi-provider router for clinical reasoning prompts.

Public API:
- MedicalRouter: Routes differential diagnosis prompts to OpenAI, Anthropic,
  or Google, with a deterministic fallback when no keys are configured.
"""

from __future__ import annotations

from bioagent.llm.router import MedicalRouter

__all__ = ["MedicalRouter"]
