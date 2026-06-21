"""Extraction module: clinical NER and FHIR bundle parsing.

Public API:
- EntityExtractor: scispaCy / regex NER for clinical text.
- FHIRParseError: raised on malformed FHIR bundles.
- parse_fhir_bundle: FHIR R4 Bundle → FHIRPatientContext.
- sanitise_clinical_text: redacts DOB / MRN / phone / email patterns.
"""

from __future__ import annotations

from bioagent.extraction.fhir_parser import (
    FHIRParseError,
    parse_fhir_bundle,
    sanitise_clinical_text,
)
from bioagent.extraction.ner import EntityExtractor

__all__ = [
    "EntityExtractor",
    "FHIRParseError",
    "parse_fhir_bundle",
    "sanitise_clinical_text",
]
