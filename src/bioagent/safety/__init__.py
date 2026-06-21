"""Safety module: PII hashing, disclaimer constants, and scope enforcement.

Public API:
- MANDATORY_DISCLAIMER, MEDICAL_SYSTEM_PROMPT, ESCALATION_MESSAGE: constants.
- hash_pii / hash_pii_dict / redact_fhir_pii: PII utilities.
- ScopeEnforcer: query validation for biomedical scope and emergency detection.
"""

from __future__ import annotations

from bioagent.safety.disclaimer import (
    ESCALATION_MESSAGE,
    MANDATORY_DISCLAIMER,
    MEDICAL_SYSTEM_PROMPT,
)
from bioagent.safety.pii_hasher import hash_pii, hash_pii_dict, redact_fhir_pii
from bioagent.safety.scope_enforcer import ScopeEnforcer

__all__ = [
    "ESCALATION_MESSAGE",
    "MANDATORY_DISCLAIMER",
    "MEDICAL_SYSTEM_PROMPT",
    "ScopeEnforcer",
    "hash_pii",
    "hash_pii_dict",
    "redact_fhir_pii",
]
