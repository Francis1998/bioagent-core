"""Multi-provider LLM router for clinical differential diagnosis prompts.

Tries providers in priority order: OpenAI → Anthropic → Google.
When no provider API key is configured, returns a deterministic
low-confidence fallback JSON response so the pipeline always produces
parseable output.
"""

from __future__ import annotations

import json
from typing import ClassVar

from bioagent.config import Settings, settings
from bioagent.logging_config import get_logger

logger = get_logger(__name__)

_FALLBACK_RESPONSE: str = json.dumps(
    {
        "hypotheses": [
            {
                "label": "Clinical Assessment Required",
                "icd_code": "",
                "evidence_for": [],
                "evidence_against": [],
                "uncertainty_note": (
                    "No LLM provider is configured. Set openai_api_key, "
                    "anthropic_api_key, or google_api_key to enable AI-assisted "
                    "differential diagnosis."
                ),
            }
        ]
    }
)


class MedicalRouter:
    """Routes clinical reasoning prompts to the best available LLM provider.

    Providers are tried in order (OpenAI → Anthropic → Google).  If all
    providers fail or no keys are configured, a deterministic low-confidence
    fallback JSON string is returned so the pipeline never raises.

    Args:
        openai_api_key: OpenAI API key.
        openai_model: OpenAI model identifier.
        anthropic_api_key: Anthropic API key.
        anthropic_model: Anthropic model identifier.
        google_api_key: Google Generative AI API key.
        google_model: Google model identifier.
    """

    _PRIORITY: ClassVar[list[str]] = ["openai", "anthropic", "google"]

    def __init__(
        self,
        openai_api_key: str = "",
        openai_model: str = "gpt-4o",
        anthropic_api_key: str = "",
        anthropic_model: str = "claude-3-5-sonnet-20241022",
        google_api_key: str = "",
        google_model: str = "gemini-1.5-pro",
    ) -> None:
        """Initialise the MedicalRouter.

        Args:
            openai_api_key: OpenAI API key.
            openai_model: OpenAI model identifier.
            anthropic_api_key: Anthropic API key.
            anthropic_model: Anthropic model identifier.
            google_api_key: Google Generative AI API key.
            google_model: Google model identifier.
        """
        self.openai_api_key: str = openai_api_key
        self.openai_model: str = openai_model
        self.anthropic_api_key: str = anthropic_api_key
        self.anthropic_model: str = anthropic_model
        self.google_api_key: str = google_api_key
        self.google_model: str = google_model

    @classmethod
    def from_settings(cls, s: Settings | None = None) -> MedicalRouter:
        """Construct a MedicalRouter from application settings.

        Args:
            s: Settings instance to read keys from.  Uses the module-level
                singleton when None.

        Returns:
            Configured MedicalRouter instance.
        """
        s = s or settings
        return cls(
            openai_api_key=s.openai_api_key,
            openai_model=s.openai_model,
            anthropic_api_key=s.anthropic_api_key,
            anthropic_model=s.anthropic_model,
            google_api_key=s.google_api_key,
            google_model=s.google_model,
        )

    async def route_differential(self, prompt: str) -> str:
        """Route a differential diagnosis prompt to the best available LLM.

        Tries providers in order: OpenAI → Anthropic → Google.  Falls back
        to a deterministic placeholder JSON if all providers are unavailable.

        Args:
            prompt: Structured reasoning prompt string.

        Returns:
            LLM response text (JSON string expected by the reasoning engine).
        """
        from bioagent.safety.disclaimer import MEDICAL_SYSTEM_PROMPT

        if self.openai_api_key:
            try:
                return await self._call_openai(prompt, MEDICAL_SYSTEM_PROMPT)
            except Exception as exc:
                logger.warning("openai_call_failed", error=str(exc))

        if self.anthropic_api_key:
            try:
                return await self._call_anthropic(prompt, MEDICAL_SYSTEM_PROMPT)
            except Exception as exc:
                logger.warning("anthropic_call_failed", error=str(exc))

        if self.google_api_key:
            try:
                return await self._call_google(prompt, MEDICAL_SYSTEM_PROMPT)
            except Exception as exc:
                logger.warning("google_call_failed", error=str(exc))

        logger.warning("all_llm_providers_unavailable")
        return _FALLBACK_RESPONSE

    async def _call_openai(self, prompt: str, system_prompt: str) -> str:
        """Send a prompt to the OpenAI Chat Completions API.

        Args:
            prompt: User-turn prompt string.
            system_prompt: System instruction string.

        Returns:
            Assistant message content string.
        """
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.openai_api_key)
        response = await client.chat.completions.create(
            model=self.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=2048,
        )
        content = response.choices[0].message.content
        return content or _FALLBACK_RESPONSE

    async def _call_anthropic(self, prompt: str, system_prompt: str) -> str:
        """Send a prompt to the Anthropic Messages API.

        Args:
            prompt: User-turn prompt string.
            system_prompt: System instruction string.

        Returns:
            Assistant message text content.
        """
        import anthropic

        client = anthropic.AsyncAnthropic(api_key=self.anthropic_api_key)
        message = await client.messages.create(
            model=self.anthropic_model,
            max_tokens=2048,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        first_block = message.content[0] if message.content else None
        if first_block and hasattr(first_block, "text"):
            return first_block.text  # type: ignore[union-attr]
        return _FALLBACK_RESPONSE

    async def _call_google(self, prompt: str, system_prompt: str) -> str:
        """Send a prompt to the Google Generative AI API.

        Args:
            prompt: User-turn prompt string.
            system_prompt: System instruction string.

        Returns:
            Model response text.
        """
        import google.generativeai as genai  # type: ignore[import]

        genai.configure(api_key=self.google_api_key)
        model = genai.GenerativeModel(
            model_name=self.google_model,
            system_instruction=system_prompt,
        )
        response = await model.generate_content_async(
            prompt,
            generation_config={"temperature": 0.1, "max_output_tokens": 2048},
        )
        return response.text or _FALLBACK_RESPONSE
