"""Scope enforcement for clinical query validation.

Ensures queries are within the biomedical domain and do not describe
emergency situations that require immediate human intervention rather
than AI-assisted reasoning.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from bioagent.logging_config import get_logger
from bioagent.safety.disclaimer import ESCALATION_MESSAGE

if TYPE_CHECKING:
    from bioagent.models import ClinicalQuery

logger = get_logger(__name__)

_EMERGENCY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bcode blue\b",
        r"\bcardiac arrest\b",
        r"\bstopped breathing\b",
        r"\bnot breathing\b",
        r"\bno pulse\b",
        r"\bsevere bleeding\b",
        r"\bstroke\s+right\s+now\b",
        r"\bsuffocating\b",
        r"\bseizing\b",
        r"\bunconscious\b",
    ]
]

_MIN_QUERY_LENGTH: int = 5
_MAX_QUERY_LENGTH: int = 2000


class ScopeViolationError(ValueError):
    """Raised when a query falls outside the agent's approved clinical scope."""


class ScopeEnforcer:
    """Validates clinical queries to ensure they are within the allowed scope.

    Rejects queries that are too short, too long, describe immediate emergency
    situations, or are otherwise unsuitable for autonomous AI processing.
    """

    def check_query_in_scope(self, query: ClinicalQuery | str) -> None:
        """Validate that a clinical query is within the allowed biomedical scope.

        Args:
            query: The ClinicalQuery or raw query string to validate.

        Raises:
            ScopeViolationError: If the query is outside scope.
        """
        from bioagent.models import ClinicalQuery as _ClinicalQuery
        if isinstance(query, _ClinicalQuery):
            text = query.query.strip()
            session_id = query.session_id
        else:
            text = str(query).strip()
            session_id = "unknown"

        if len(text) < _MIN_QUERY_LENGTH:
            raise ScopeViolationError(
                f"Query is too short (minimum {_MIN_QUERY_LENGTH} characters). "
                "Please provide a detailed clinical question."
            )

        if len(text) > _MAX_QUERY_LENGTH:
            raise ScopeViolationError(
                f"Query exceeds the maximum length of {_MAX_QUERY_LENGTH} characters."
            )

        for pattern in _EMERGENCY_PATTERNS:
            if pattern.search(text):
                logger.warning(
                    "emergency_query_detected",
                    session_id=session_id,
                    pattern=pattern.pattern,
                )
                raise ScopeViolationError(
                    f"Emergency situation detected in query. {ESCALATION_MESSAGE}"
                )

        logger.info("query_scope_check_passed", session_id=session_id)
