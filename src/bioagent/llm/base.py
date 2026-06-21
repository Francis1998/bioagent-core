"""Abstract base types for LLM adapters.

Define ``LLMResponse``, ``BaseLLMAdapter``, and ``LLMAdapterError`` here so
all concrete adapters share a common contract without importing any vendor
SDK at module level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    """Immutable container for a single LLM completion response.

    Args:
        content: The raw text content of the completion.
        model: Model identifier reported by the provider.
        prompt_tokens: Number of tokens consumed by the prompt.
        completion_tokens: Number of tokens in the generated completion.
        finish_reason: Stop reason reported by the provider (e.g. "stop",
            "length", "content_filter").
    """

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class LLMAdapterError(RuntimeError):
    """Raised when an LLM adapter encounters a non-retryable error.

    This includes missing API keys, authentication failures, provider-side
    errors, and responses that fail safety validation.  Callers should
    catch this exception and route to a fallback provider if available.
    """


class BaseLLMAdapter(ABC):
    """Abstract interface that all LLM provider adapters must implement.

    Each concrete subclass encapsulates authentication, request construction,
    and response parsing for one LLM provider.  Adapters must not perform
    any I/O at construction time — all SDK imports and credential checks are
    deferred to :meth:`complete`.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable name identifying this adapter's provider.

        Returns:
            A short string such as "openai", "anthropic", "google", or "kimi".
        """

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Send *prompt* to the provider and return the completion.

        Args:
            prompt: User-turn message content.
            system_prompt: Optional system-turn instruction.  Adapters that
                do not support a separate system turn should prepend this to
                the user message.
            max_tokens: Maximum completion length in tokens.
            temperature: Sampling temperature; lower values are more
                deterministic.

        Returns:
            :class:`LLMResponse` containing the completion and usage metadata.

        Raises:
            LLMAdapterError: On missing API key, authentication failure,
                provider error, or rate-limit exhaustion.
        """
