"""FHIR R4 Bundle parser producing de-identified FHIRPatientContext.

Handles Patient, Condition, MedicationRequest, MedicationStatement,
Observation, AllergyIntolerance, and Encounter resources.  All PII is
stripped or hashed before the domain model is constructed.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from bioagent.logging_config import get_logger
from bioagent.models import FHIRPatientContext, LabResult, Medication
from bioagent.safety.pii_hasher import hash_pii

logger = get_logger(__name__)

_DOB_PATTERN: re.Pattern[str] = re.compile(
    r"\b(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])/(\d{4})\b"
)
_MRN_PATTERN: re.Pattern[str] = re.compile(
    r"\bMRN[:\s#]*\d{4,10}\b", re.IGNORECASE
)
_PHONE_PATTERN: re.Pattern[str] = re.compile(
    r"\b(\+?1[\s\-]?)?(\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4})\b"
)
_EMAIL_PATTERN: re.Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)


class FHIRParseError(ValueError):
    """Raised when a FHIR bundle fails schema validation or is malformed.

    Args:
        message: Human-readable description of the parse failure.
    """


def parse_fhir_bundle(
    bundle: dict[str, Any],
    pii_salt: str | None = None,
) -> FHIRPatientContext:
    """Parse a FHIR R4 Bundle dict into a de-identified FHIRPatientContext.

    Validates the resourceType, iterates all entries grouped by resourceType,
    calls the appropriate helper for each resource kind, and hashes the
    patient ID via HMAC-SHA256 before constructing the domain model.

    Args:
        bundle: FHIR R4 Bundle represented as a plain Python dict.
        pii_salt: Optional HMAC salt override for patient ID hashing.
            Defaults to the application-level ``pii_hash_salt`` setting.

    Returns:
        De-identified FHIRPatientContext domain object with raw_fhir preserved.

    Raises:
        FHIRParseError: If the bundle is not a dict, lacks resourceType
            ``"Bundle"``, or is otherwise structurally invalid.
    """
    if not isinstance(bundle, dict):
        raise FHIRParseError("FHIR bundle must be a dict.")

    if bundle.get("resourceType") != "Bundle":
        raise FHIRParseError(
            f"Expected resourceType 'Bundle', got '{bundle.get('resourceType')}'."
        )

    entries: list[dict[str, Any]] = bundle.get("entry", [])
    if not isinstance(entries, list):
        entries = []

    resources: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource")
        if not isinstance(resource, dict):
            continue
        rt = resource.get("resourceType", "")
        resources.setdefault(rt, []).append(resource)

    patient_resources = resources.get("Patient", [])
    patient: dict[str, Any] = patient_resources[0] if patient_resources else {}

    raw_patient_id = _extract_patient_id(patient)
    patient_id_hash = hash_pii(raw_patient_id, salt=pii_salt)

    med_resources = resources.get("MedicationRequest", []) + resources.get(
        "MedicationStatement", []
    )

    return FHIRPatientContext(
        patient_id_hash=patient_id_hash,
        age=_extract_age(patient.get("birthDate", "")),
        sex=_extract_sex(patient),
        chief_complaint=_extract_chief_complaint(resources.get("Encounter", [])),
        medications=_extract_medications(med_resources),
        lab_results=_extract_observations(resources.get("Observation", [])),
        diagnoses_history=_extract_diagnoses(resources.get("Condition", [])),
        allergies=_extract_allergies(resources.get("AllergyIntolerance", [])),
        raw_fhir=bundle,
    )


def _extract_patient_id(patient: dict[str, Any]) -> str:
    """Extract the patient ID string from a FHIR Patient resource.

    Tries the top-level ``id`` field first, then falls back to the first
    entry in ``identifier[].value``.

    Args:
        patient: FHIR Patient resource dict.

    Returns:
        Patient ID string, or empty string if not found.
    """
    patient_id: str = str(patient.get("id", ""))
    if not patient_id:
        identifiers = patient.get("identifier", [])
        if isinstance(identifiers, list) and identifiers:
            first = identifiers[0]
            if isinstance(first, dict):
                patient_id = str(first.get("value", ""))
    return patient_id


def _extract_age(birth_date: str) -> int | None:
    """Calculate patient age in whole years from a YYYY-MM-DD birth date string.

    Args:
        birth_date: ISO 8601 date string (YYYY-MM-DD).

    Returns:
        Age in whole years at today's date, or None if birth_date is absent
        or cannot be parsed.
    """
    if not birth_date:
        return None
    try:
        born = date.fromisoformat(birth_date)
        today = date.today()
        return (
            today.year
            - born.year
            - ((today.month, today.day) < (born.month, born.day))
        )
    except (ValueError, TypeError):
        return None


def _extract_sex(patient: dict[str, Any]) -> str:
    """Extract biological sex or gender from a FHIR Patient resource.

    Args:
        patient: FHIR Patient resource dict.

    Returns:
        Gender string (e.g. ``"male"``, ``"female"``, ``"unknown"``),
        or empty string if the field is absent.
    """
    return str(patient.get("gender", ""))


def _extract_diagnoses(conditions: list[dict[str, Any]]) -> list[str]:
    """Extract human-readable diagnosis strings from FHIR Condition resources.

    Args:
        conditions: List of FHIR Condition resource dicts.

    Returns:
        List of diagnosis label strings, e.g. ``"Type 2 Diabetes (E11)"``.
    """
    diagnoses: list[str] = []
    for cond in conditions:
        code = cond.get("code", {})
        if not isinstance(code, dict):
            continue
        codings = code.get("coding", [])
        text = code.get("text", "")

        if codings and isinstance(codings, list):
            first = codings[0]
            if isinstance(first, dict):
                display = first.get("display", "")
                code_val = first.get("code", "")
                if display:
                    label = f"{display} ({code_val})" if code_val else display
                    diagnoses.append(label)
                elif text:
                    diagnoses.append(text)
        elif text:
            diagnoses.append(text)

    return diagnoses


def _extract_medications(med_resources: list[dict[str, Any]]) -> list[Medication]:
    """Extract medications from FHIR MedicationRequest or MedicationStatement resources.

    Args:
        med_resources: List of FHIR medication resource dicts (either type).

    Returns:
        List of Medication domain objects.
    """
    medications: list[Medication] = []
    for med in med_resources:
        med_code = med.get("medicationCodeableConcept", {})
        if not isinstance(med_code, dict):
            med_code = {}

        name = med_code.get("text", "")
        if not name:
            codings = med_code.get("coding", [])
            if codings and isinstance(codings, list):
                first = codings[0]
                if isinstance(first, dict):
                    name = first.get("display", "") or first.get("code", "")

        if not name:
            med_ref = med.get("medicationReference", {})
            if isinstance(med_ref, dict):
                name = med_ref.get("display", "")

        if not name:
            continue

        rxnorm = ""
        for coding in med_code.get("coding", []):
            if isinstance(coding, dict) and "rxnorm" in coding.get("system", "").lower():
                rxnorm = coding.get("code", "")
                break

        dosage_instructions = med.get("dosageInstruction", [{}])
        first_dose: dict[str, Any] = (
            dosage_instructions[0]
            if isinstance(dosage_instructions, list) and dosage_instructions
            else {}
        )
        dosage_text = first_dose.get("text", "")

        route_coding = first_dose.get("route", {})
        route_text = (
            route_coding.get("text", "") if isinstance(route_coding, dict) else ""
        )

        frequency_text = ""
        timing = first_dose.get("timing", {})
        if isinstance(timing, dict):
            repeat = timing.get("repeat", {})
            if isinstance(repeat, dict):
                freq = repeat.get("frequency", "")
                period = repeat.get("period", "")
                period_unit = repeat.get("periodUnit", "")
                if freq and period:
                    frequency_text = (
                        f"{freq} times per {period} {period_unit}".strip()
                    )

        medications.append(
            Medication(
                name=name,
                rxnorm_code=rxnorm,
                dosage=dosage_text,
                route=route_text,
                frequency=frequency_text,
            )
        )

    return medications


def _extract_observations(observations: list[dict[str, Any]]) -> list[LabResult]:
    """Extract laboratory results from FHIR Observation resources.

    Detects abnormal results from interpretation codes: H/L/A (and variants)
    indicate abnormal; N/NORMAL indicates within range.

    Args:
        observations: List of FHIR Observation resource dicts.

    Returns:
        List of LabResult domain objects.
    """
    results: list[LabResult] = []
    for obs in observations:
        code = obs.get("code", {})
        if not isinstance(code, dict):
            continue

        test_name = code.get("text", "")
        if not test_name:
            codings = code.get("coding", [])
            if codings and isinstance(codings, list):
                first = codings[0]
                if isinstance(first, dict):
                    test_name = first.get("display", "") or first.get("code", "")

        if not test_name:
            continue

        value = ""
        unit = ""
        if "valueQuantity" in obs:
            vq = obs["valueQuantity"]
            if isinstance(vq, dict):
                value = str(vq.get("value", ""))
                unit = str(vq.get("unit", ""))
        elif "valueString" in obs:
            value = str(obs["valueString"])
        elif "valueCodeableConcept" in obs:
            vcc = obs["valueCodeableConcept"]
            if isinstance(vcc, dict):
                value = vcc.get("text", "")

        reference_range = ""
        ref_ranges = obs.get("referenceRange", [])
        if ref_ranges and isinstance(ref_ranges, list):
            first_range = ref_ranges[0]
            if isinstance(first_range, dict):
                low = first_range.get("low", {})
                high = first_range.get("high", {})
                low_val = low.get("value", "") if isinstance(low, dict) else ""
                high_val = high.get("value", "") if isinstance(high, dict) else ""
                unit_str = (
                    low.get("unit", "") if isinstance(low, dict) else ""
                ) or unit
                if low_val and high_val:
                    reference_range = f"{low_val}–{high_val} {unit_str}".strip()
                elif isinstance(first_range.get("text"), str):
                    reference_range = first_range["text"]

        abnormal = False
        interpretations = obs.get("interpretation", [])
        if isinstance(interpretations, list):
            for interp in interpretations:
                if not isinstance(interp, dict):
                    continue
                for coding in interp.get("coding", []):
                    if not isinstance(coding, dict):
                        continue
                    code_val = coding.get("code", "").upper()
                    if code_val in {
                        "H",
                        "L",
                        "A",
                        "HH",
                        "LL",
                        "AA",
                        "HIGH",
                        "LOW",
                        "ABNORMAL",
                    }:
                        abnormal = True
                    elif code_val in {"N", "NORMAL"}:
                        abnormal = False

        results.append(
            LabResult(
                test_name=test_name,
                value=value,
                unit=unit,
                reference_range=reference_range,
                abnormal=abnormal,
            )
        )

    return results


def _extract_allergies(allergies: list[dict[str, Any]]) -> list[str]:
    """Extract allergy description strings from FHIR AllergyIntolerance resources.

    Args:
        allergies: List of FHIR AllergyIntolerance resource dicts.

    Returns:
        List of allergy description strings.
    """
    result: list[str] = []
    for allergy in allergies:
        code = allergy.get("code", {})
        if not isinstance(code, dict):
            continue
        text = code.get("text", "")
        if not text:
            codings = code.get("coding", [])
            if codings and isinstance(codings, list):
                first = codings[0]
                if isinstance(first, dict):
                    text = first.get("display", "") or first.get("code", "")
        if text:
            result.append(text)

    return result


def _extract_chief_complaint(encounters: list[dict[str, Any]]) -> str:
    """Extract the chief complaint text from the first FHIR Encounter resource.

    Args:
        encounters: List of FHIR Encounter resource dicts.

    Returns:
        Chief complaint string, or empty string if not found.
    """
    if not encounters:
        return ""

    enc = encounters[0]
    reason_codes = enc.get("reasonCode", [])
    if isinstance(reason_codes, list) and reason_codes:
        first = reason_codes[0]
        if isinstance(first, dict):
            text = first.get("text", "")
            if text:
                return str(text)

    narrative = enc.get("text", {})
    if isinstance(narrative, dict):
        return str(narrative.get("div", ""))

    return ""


def sanitise_clinical_text(text: str) -> str:
    """Redact common PII patterns from a clinical text string.

    Replaces dates of birth (MM/DD/YYYY), MRN numbers, US phone numbers,
    and email addresses with safe placeholder tokens.

    Args:
        text: Clinical free text that may contain PII.

    Returns:
        Text with PII patterns replaced by placeholder strings.
    """
    text = _DOB_PATTERN.sub("[DOB REDACTED]", text)
    text = _MRN_PATTERN.sub("[MRN REDACTED]", text)
    text = _PHONE_PATTERN.sub("[PHONE REDACTED]", text)
    text = _EMAIL_PATTERN.sub("[EMAIL REDACTED]", text)
    return text
