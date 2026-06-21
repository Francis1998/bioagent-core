"""Concrete LLM adapter implementations for OpenAI, Anthropic, Google, and Kimi.

All SDK imports are deferred to :meth:`complete` to keep module-level import
time fast and to avoid hard failures when a provider's SDK is not installed or
its API key is absent.  ``MEDICAL_SYSTEM_PROMPT`` is injected into every
request so the model always operates within the biomedical safety context.
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING

from bioagent.config import settings
from bioagent.llm.base import BaseLLMAdapter, LLMAdapterError, LLMResponse
from bioagent.safety.disclaimer import MEDICAL_SYSTEM_PROMPT

if TYPE_CHECKING:
    pass  # Only used for static-analysis imports; none needed here.


class OpenAIAdapter(BaseLLMAdapter):
    """LLM adapter for the OpenAI Chat Completions API.

    Uses the official ``openai`` Python SDK.  Authentication is performed
    via ``OPENAI_API_KEY`` in the environment / settings.

    Args:
        api_key: OpenAI API key.  Defaults to ``settings.openai_api_key``.
        model: Model identifier.  Defaults to ``settings.openai_model``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialise the adapter without performing any I/O.

        Args:
            api_key: OpenAI API key override.
            model: Model identifier override.
        """
        self._api_key: str = api_key or settings.openai_api_key
        self._model: str = model or settings.openai_model

    @property
    def provider_name(self) -> str:
        """Return the provider name.

        Returns:
            The string ``"openai"``.
        """
        return "openai"

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Call the OpenAI Chat Completions endpoint.

        The ``MEDICAL_SYSTEM_PROMPT`` is always prepended to *system_prompt*
        (with a newline separator when *system_prompt* is non-empty) to ensure
        the model operates within the biomedical safety context.

        Args:
            prompt: User-turn message content.
            system_prompt: Additional system-turn instructions.
            max_tokens: Maximum completion length in tokens.
            temperature: Sampling temperature.

        Returns:
            :class:`LLMResponse` with the completion and usage metadata.

        Raises:
            LLMAdapterError: If the API key is absent, authentication fails,
                or the API returns an error.
        """
        if not self._api_key:
            raise LLMAdapterError(
                "OpenAI API key is not configured. "
                "Set OPENAI_API_KEY in the environment or .env file."
            )

        try:
            import openai
        except ImportError as exc:
            raise LLMAdapterError(
                "The 'openai' package is not installed. "
                "Add it to your dependencies and re-install."
            ) from exc

        combined_system = MEDICAL_SYSTEM_PROMPT
        if system_prompt:
            combined_system = f"{MEDICAL_SYSTEM_PROMPT}\n\n{system_prompt}"

        try:
            client = openai.AsyncOpenAI(api_key=self._api_key)
            response = await client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": combined_system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except openai.AuthenticationError as exc:
            raise LLMAdapterError(f"OpenAI authentication failed: {exc}") from exc
        except openai.OpenAIError as exc:
            raise LLMAdapterError(f"OpenAI API error: {exc}") from exc

        choice = response.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            finish_reason=choice.finish_reason or "stop",
        )


class AnthropicAdapter(BaseLLMAdapter):
    """LLM adapter for the Anthropic Messages API.

    Uses the official ``anthropic`` Python SDK.  Authentication is performed
    via ``ANTHROPIC_API_KEY`` in the environment / settings.

    Args:
        api_key: Anthropic API key.  Defaults to ``settings.anthropic_api_key``.
        model: Model identifier.  Defaults to ``settings.anthropic_model``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialise the adapter without performing any I/O.

        Args:
            api_key: Anthropic API key override.
            model: Model identifier override.
        """
        self._api_key: str = api_key or settings.anthropic_api_key
        self._model: str = model or settings.anthropic_model

    @property
    def provider_name(self) -> str:
        """Return the provider name.

        Returns:
            The string ``"anthropic"``.
        """
        return "anthropic"

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Call the Anthropic Messages endpoint.

        Args:
            prompt: User-turn message content.
            system_prompt: Additional system-turn instructions.
            max_tokens: Maximum completion length in tokens.
            temperature: Sampling temperature.

        Returns:
            :class:`LLMResponse` with the completion and usage metadata.

        Raises:
            LLMAdapterError: If the API key is absent, authentication fails,
                or the API returns an error.
        """
        if not self._api_key:
            raise LLMAdapterError(
                "Anthropic API key is not configured. "
                "Set ANTHROPIC_API_KEY in the environment or .env file."
            )

        try:
            import anthropic
        except ImportError as exc:
            raise LLMAdapterError(
                "The 'anthropic' package is not installed. "
                "Add it to your dependencies and re-install."
            ) from exc

        combined_system = MEDICAL_SYSTEM_PROMPT
        if system_prompt:
            combined_system = f"{MEDICAL_SYSTEM_PROMPT}\n\n{system_prompt}"

        try:
            client = anthropic.AsyncAnthropic(api_key=self._api_key)
            message = await client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=combined_system,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.AuthenticationError as exc:
            raise LLMAdapterError(f"Anthropic authentication failed: {exc}") from exc
        except anthropic.APIError as exc:
            raise LLMAdapterError(f"Anthropic API error: {exc}") from exc

        content_blocks = message.content
        content_text = (
            content_blocks[0].text
            if content_blocks and hasattr(content_blocks[0], "text")
            else ""
        )
        return LLMResponse(
            content=content_text,
            model=message.model,
            prompt_tokens=message.usage.input_tokens,
            completion_tokens=message.usage.output_tokens,
            finish_reason=message.stop_reason or "stop",
        )


class GoogleAdapter(BaseLLMAdapter):
    """LLM adapter for the Google Generative AI (Gemini) API.

    Uses the ``google-generativeai`` SDK.  Because the SDK's generate_content
    method is synchronous, it is offloaded to the default thread-pool executor
    to avoid blocking the event loop.

    Args:
        api_key: Google API key.  Defaults to ``settings.google_api_key``.
        model: Model identifier.  Defaults to ``settings.google_model``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialise the adapter without performing any I/O.

        Args:
            api_key: Google API key override.
            model: Model identifier override.
        """
        self._api_key: str = api_key or settings.google_api_key
        self._model: str = model or settings.google_model

    @property
    def provider_name(self) -> str:
        """Return the provider name.

        Returns:
            The string ``"google"``.
        """
        return "google"

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Call the Google Generative AI generate_content endpoint.

        The synchronous SDK call is wrapped in
        ``asyncio.get_event_loop().run_in_executor`` so it does not block the
        event loop.

        Args:
            prompt: User-turn message content.
            system_prompt: Additional system-turn instructions.
            max_tokens: Maximum completion length in tokens.
            temperature: Sampling temperature.

        Returns:
            :class:`LLMResponse` with the completion and usage metadata.

        Raises:
            LLMAdapterError: If the API key is absent, authentication fails,
                or the API returns an error.
        """
        if not self._api_key:
            raise LLMAdapterError(
                "Google API key is not configured. "
                "Set GOOGLE_API_KEY in the environment or .env file."
            )

        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise LLMAdapterError(
                "The 'google-generativeai' package is not installed. "
                "Add it to your dependencies and re-install."
            ) from exc

        combined_system = MEDICAL_SYSTEM_PROMPT
        if system_prompt:
            combined_system = f"{MEDICAL_SYSTEM_PROMPT}\n\n{system_prompt}"

        full_prompt = f"{combined_system}\n\nUser: {prompt}"

        generation_config = genai.GenerationConfig(  # type: ignore[attr-defined]
            max_output_tokens=max_tokens,
            temperature=temperature,
        )

        def _sync_call() -> str:
            genai.configure(api_key=self._api_key)  # type: ignore[attr-defined]
            model_instance = genai.GenerativeModel(self._model)  # type: ignore[attr-defined]
            response = model_instance.generate_content(
                full_prompt,
                generation_config=generation_config,
            )
            return response.text  # type: ignore[return-value]

        try:
            loop = asyncio.get_event_loop()
            text: str = await loop.run_in_executor(None, partial(_sync_call))
        except Exception as exc:
            raise LLMAdapterError(f"Google Generative AI error: {exc}") from exc

        return LLMResponse(
            content=text,
            model=self._model,
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason="stop",
        )


class KimiAdapter(BaseLLMAdapter):
    """LLM adapter for the Moonshot / Kimi API.

    Kimi exposes an OpenAI-compatible endpoint, so this adapter reuses the
    ``openai`` SDK pointed at ``https://api.moonshot.cn/v1``.

    Args:
        api_key: Kimi API key.  Defaults to ``settings.kimi_api_key``.
        model: Model identifier.  Defaults to ``settings.kimi_model``.
    """

    _BASE_URL: str = "https://api.moonshot.cn/v1"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialise the adapter without performing any I/O.

        Args:
            api_key: Kimi API key override.
            model: Model identifier override.
        """
        self._api_key: str = api_key or settings.kimi_api_key
        self._model: str = model or settings.kimi_model

    @property
    def provider_name(self) -> str:
        """Return the provider name.

        Returns:
            The string ``"kimi"``.
        """
        return "kimi"

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Call the Moonshot API using the OpenAI-compatible client.

        Args:
            prompt: User-turn message content.
            system_prompt: Additional system-turn instructions.
            max_tokens: Maximum completion length in tokens.
            temperature: Sampling temperature.

        Returns:
            :class:`LLMResponse` with the completion and usage metadata.

        Raises:
            LLMAdapterError: If the API key is absent, authentication fails,
                or the API returns an error.
        """
        if not self._api_key:
            raise LLMAdapterError(
                "Kimi API key is not configured. "
                "Set KIMI_API_KEY in the environment or .env file."
            )

        try:
            import openai
        except ImportError as exc:
            raise LLMAdapterError(
                "The 'openai' package is not installed. "
                "Add it to your dependencies and re-install."
            ) from exc

        combined_system = MEDICAL_SYSTEM_PROMPT
        if system_prompt:
            combined_system = f"{MEDICAL_SYSTEM_PROMPT}\n\n{system_prompt}"

        try:
            client = openai.AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._BASE_URL,
            )
            response = await client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": combined_system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except openai.AuthenticationError as exc:
            raise LLMAdapterError(f"Kimi authentication failed: {exc}") from exc
        except openai.OpenAIError as exc:
            raise LLMAdapterError(f"Kimi API error: {exc}") from exc

        choice = response.choices[0]
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            finish_reason=choice.finish_reason or "stop",
        )
