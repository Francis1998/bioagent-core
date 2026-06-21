"""PII hashing and FHIR bundle redaction utilities.

All patient-identifying fields must pass through these utilities before being
stored, logged, or passed to external services.  The HMAC-SHA256 approach
ensures one-way pseudonymisation while preserving cross-session linkability
within a single deployment (same salt → same digest for the same input).
"""

from __future__ import annotations

import copy
import hashlib
import hmac

from bioagent.config import settings


def hash_pii(value: str, salt: str | None = None) -> str:
    """Return an HMAC-SHA256 hex digest of *value* using *salt*.

    Args:
        value: The PII string to hash (e.g. a patient MRN or name).
        salt: HMAC key material.  Defaults to ``settings.pii_hash_salt`` when
            ``None``.

    Returns:
        64-character lowercase hexadecimal digest.
    """
    effective_salt: str = salt if salt is not None else settings.pii_hash_salt
    digest = hmac.new(
        key=effective_salt.encode(),
        msg=value.encode(),
        digestmod=hashlib.sha256,
    ).hexdigest()
    return digest


def hash_pii_dict(
    data: dict[str, str],
    pii_keys: set[str],
    salt: str | None = None,
) -> dict[str, str]:
    """Return a copy of *data* with each key in *pii_keys* replaced by its hash.

    Keys that are present in *pii_keys* but absent from *data* are silently
    skipped.  Keys that are in *data* but not in *pii_keys* are copied verbatim.

    Args:
        data: Source mapping of field names to string values.
        pii_keys: Set of key names whose values should be hashed.
        salt: HMAC key material passed to :func:`hash_pii`.

    Returns:
        New ``dict[str, str]`` with PII values replaced by their digests.
    """
    result: dict[str, str] = {}
    for key, value in data.items():
        if key in pii_keys:
            result[key] = hash_pii(value, salt=salt)
        else:
            result[key] = value
    return result


def redact_fhir_pii(fhir_bundle: dict[str, object]) -> dict[str, object]:
    """Return a deep-copy of *fhir_bundle* with Patient PII fields removed.

    The following fields are stripped from any ``Patient`` resource entry
    found in the bundle's ``entry`` list:

    - ``name``
    - ``birthDate``
    - ``identifier``
    - ``telecom``
    - ``address``

    Args:
        fhir_bundle: A FHIR R4 Bundle represented as a plain Python dict.
            The original dict is never mutated.

    Returns:
        Deep-copied FHIR bundle with Patient PII fields removed.
    """
    pii_fields: frozenset[str] = frozenset(
        {"name", "birthDate", "identifier", "telecom", "address"}
    )

    bundle: dict[str, object] = copy.deepcopy(fhir_bundle)
    entries = bundle.get("entry")
    if not isinstance(entries, list):
        return bundle

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource")
        if not isinstance(resource, dict):
            continue
        if resource.get("resourceType") == "Patient":
            for field in pii_fields:
                resource.pop(field, None)

    return bundle
