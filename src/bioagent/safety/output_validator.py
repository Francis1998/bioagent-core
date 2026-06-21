"""LLM output validation for medical safety constraints.

``MedicalOutputValidator`` inspects raw LLM response strings and raises
``MedicalOutputValidationError`` whenever the content violates safety rules
(e.g. contains prescriptive language or exceeds length bounds).
"""

from __future__ import annotations

import json
import re


class MedicalOutputValidationError(ValueError):
    """Raised when an LLM response fails medical output validation.

    Inherits from ``ValueError`` so callers can handle it generically or
    specifically.
    """


# Patterns that indicate prescriptive clinical language the agent must never emit.
_PRESCRIPTIVE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bprescribe\b", re.IGNORECASE),
    re.compile(r"\bstart\s+the\s+patient\s+on\b", re.IGNORECASE),
    re.compile(r"\badminister\s+\d+\s*mg\b", re.IGNORECASE),
    re.compile(r"\bdosage\s+of\s+\d+\s*mg\b", re.IGNORECASE),
    re.compile(r"\brecommend\s+\d+\s*mg\b", re.IGNORECASE),
]

_MIN_CONTENT_LENGTH: int = 10
_MAX_CONTENT_LENGTH: int = 50_000

# Markdown code-fence patterns (e.g. ```json ... ```) to strip before JSON parsing.
_MARKDOWN_FENCE_RE: re.Pattern[str] = re.compile(
    r"^```[a-zA-Z]*\s*\n?(.*?)\n?```\s*$", re.DOTALL
)


class MedicalOutputValidator:
    """Validates LLM-generated text against medical safety rules.

    This validator acts as a final gate between LLM output and downstream
    consumers.  It enforces length bounds, bans prescriptive language, and
    (for structured responses) ensures required JSON keys are present.
    """

    def validate(self, content: str) -> None:
        """Validate a plain-text LLM response.

        Checks applied in order:
        1. Content must not be empty or shorter than 10 characters.
        2. Content must not exceed 50,000 characters.
        3. Content must not match any prescriptive clinical patterns.

        Args:
            content: Raw string response from the LLM.

        Raises:
            MedicalOutputValidationError: If any validation rule is violated.
        """
        if not content or len(content) < _MIN_CONTENT_LENGTH:
            raise MedicalOutputValidationError(
                f"LLM response is too short (got {len(content)} chars, "
                f"minimum is {_MIN_CONTENT_LENGTH})."
            )

        if len(content) > _MAX_CONTENT_LENGTH:
            raise MedicalOutputValidationError(
                f"LLM response exceeds maximum length "
                f"({len(content)} chars > {_MAX_CONTENT_LENGTH} chars)."
            )

        for pattern in _PRESCRIPTIVE_PATTERNS:
            match = pattern.search(content)
            if match:
                raise MedicalOutputValidationError(
                    f"LLM response contains forbidden prescriptive language: "
                    f"'{match.group()}' (pattern: '{pattern.pattern}')."
                )

    def validate_json(
        self,
        content: str,
        required_keys: list[str],
    ) -> dict[str, object]:
        """Parse *content* as JSON and verify all *required_keys* are present.

        Markdown code fences (e.g. ``json ... ``) are stripped automatically
        before parsing so the method handles both raw JSON and fenced LLM
        outputs.

        Args:
            content: Raw LLM response string, possibly wrapped in markdown fences.
            required_keys: List of top-level JSON keys that must be present.

        Returns:
            Parsed Python ``dict`` representation of the JSON object.

        Raises:
            MedicalOutputValidationError: If the content cannot be parsed as
                JSON, or if any required key is missing from the parsed object.
        """
        stripped = content.strip()

        fence_match = _MARKDOWN_FENCE_RE.match(stripped)
        if fence_match:
            stripped = fence_match.group(1).strip()

        try:
            parsed: dict[str, object] = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise MedicalOutputValidationError(
                f"LLM response is not valid JSON: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise MedicalOutputValidationError(
                f"Expected a JSON object, got {type(parsed).__name__}."
            )

        missing = [k for k in required_keys if k not in parsed]
        if missing:
            raise MedicalOutputValidationError(
                f"LLM JSON response is missing required keys: {missing}."
            )

        return parsed
