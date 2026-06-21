"""Domain models for the bioagent-core reasoning pipeline.

All models are frozen Pydantic v2 instances — treat them as immutable
value objects throughout the codebase.  Import the enums and models
directly from this module.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

# ── Enumerations ──────────────────────────────────────────────────────────────


class AgentState(str, Enum):
    """Lifecycle states of the reasoning state machine.

    Each state maps to a distinct phase of the agentic pipeline.  The
    machine advances forward; ``ERROR`` and ``ESCALATE`` are terminal
    exception paths.
    """

    INTAKE = "INTAKE"
    ENTITY_EXTRACTION = "ENTITY_EXTRACTION"
    KNOWLEDGE_RETRIEVAL = "KNOWLEDGE_RETRIEVAL"
    REASONING = "REASONING"
    SAFETY_CHECK = "SAFETY_CHECK"
    OUTPUT = "OUTPUT"
    ESCALATE = "ESCALATE"
    ERROR = "ERROR"


class Severity(str, Enum):
    """Clinical severity classification for drug interactions and alerts.

    Follows a standard pharmacovigilance grading ladder from ``CRITICAL``
    (potentially life-threatening) down to ``UNKNOWN`` (insufficient data).
    """

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    UNKNOWN = "UNKNOWN"


class LLMProvider(str, Enum):
    """Enumeration of supported large-language-model back-ends.

    Used by the router to tag which provider produced a given response.
    """

    OPENAI = "OPENAI"
    ANTHROPIC = "ANTHROPIC"
    GOOGLE = "GOOGLE"
    KIMI = "KIMI"


# ── Clinical data primitives ──────────────────────────────────────────────────


class LabResult(BaseModel, frozen=True):
    """A single laboratory test result attached to a patient context.

    Args:
        test_name: Human-readable name of the assay (e.g. "Serum Creatinine").
        value: Numeric or textual result value.
        unit: Measurement unit string (e.g. "mg/dL").
        reference_range: Normal range as a string (e.g. "0.6–1.2 mg/dL").
        abnormal: Whether the result falls outside the reference range.
    """

    test_name: str = Field(description="Human-readable assay name.")
    value: str = Field(description="Raw result value (numeric or text).")
    unit: str = Field(default="", description="SI or conventional unit.")
    reference_range: str = Field(default="", description="Normal range string.")
    abnormal: bool = Field(default=False, description="True if result is outside normal range.")


class Medication(BaseModel, frozen=True):
    """A medication entry in a patient's active medication list.

    Args:
        name: Generic or brand name of the drug.
        rxnorm_code: RxNorm concept identifier (optional).
        dosage: Dosage string (e.g. "500 mg").
        route: Administration route (e.g. "oral", "IV").
        frequency: Dosing frequency (e.g. "twice daily").
    """

    name: str = Field(description="Generic or brand name of the medication.")
    rxnorm_code: str = Field(default="", description="RxNorm concept unique identifier.")
    dosage: str = Field(default="", description="Dosage string (e.g. '500 mg').")
    route: str = Field(default="", description="Administration route (e.g. 'oral', 'IV').")
    frequency: str = Field(default="", description="Dosing frequency string.")


class FHIRPatientContext(BaseModel, frozen=True):
    """De-identified patient context derived from a FHIR bundle.

    The ``patient_id_hash`` field must contain an HMAC-SHA256 digest of
    the original patient identifier — never the raw identifier.  All PII
    must be stripped before constructing this model.

    Args:
        patient_id_hash: HMAC-SHA256 hex digest of the original patient ID.
        age: Patient age in years (integer).
        sex: Biological sex or gender identity string (e.g. "female").
        chief_complaint: Free-text chief complaint from the encounter.
        clinical_notes: De-identified clinical note snippets.
        diagnoses_history: Past and current ICD-coded diagnosis strings.
        medications: Active medication list.
        lab_results: Recent laboratory results.
        allergies: Allergy and intolerance strings.
        raw_fhir: Sanitised raw FHIR bundle (must be PII-free).
    """

    patient_id_hash: str = Field(
        description="HMAC-SHA256 hex digest of the original patient identifier."
    )
    age: int | None = Field(default=None, description="Patient age in years.")
    sex: str = Field(default="", description="Biological sex or gender identity.")
    chief_complaint: str = Field(default="", description="Chief complaint text.")
    clinical_notes: list[str] = Field(
        default_factory=list, description="De-identified clinical note snippets."
    )
    diagnoses_history: list[str] = Field(
        default_factory=list, description="ICD-coded diagnosis strings."
    )
    medications: list[Medication] = Field(
        default_factory=list, description="Active medication list."
    )
    lab_results: list[LabResult] = Field(
        default_factory=list, description="Recent laboratory results."
    )
    allergies: list[str] = Field(
        default_factory=list, description="Allergy and intolerance descriptions."
    )
    raw_fhir: dict[str, Any] = Field(
        default_factory=dict, description="Sanitised raw FHIR bundle (PII-free)."
    )


class ClinicalQuery(BaseModel, frozen=True):
    """An incoming clinical question paired with its patient context.

    Args:
        session_id: UUID v4 assigned at creation time; used as trace ID.
        patient_context: De-identified FHIR patient context.
        query: The clinical question posed to the agent.
        requested_at: UTC timestamp of query creation.
    """

    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="UUID v4 trace identifier for the session.",
    )
    patient_context: FHIRPatientContext = Field(
        description="De-identified patient context."
    )
    query: str = Field(description="Clinical question text.")
    requested_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
        description="UTC timestamp when the query was received.",
    )

    @property
    def inputs_hash(self) -> str:
        """Return a SHA-256 digest over ``patient_id_hash`` and ``query``.

        Used for deterministic caching and audit-trail linking.

        Returns:
            64-character lowercase hex digest.
        """
        raw = f"{self.patient_context.patient_id_hash}|{self.query}"
        return hashlib.sha256(raw.encode()).hexdigest()


# ── NLP extraction ────────────────────────────────────────────────────────────


class ClinicalEntity(BaseModel, frozen=True):
    """A named entity extracted from clinical text.

    Args:
        text: Surface form of the entity as it appears in the source.
        label: Entity type label (e.g. "DISEASE", "DRUG", "SYMPTOM").
        start_char: Start character offset in the source string.
        end_char: End character offset in the source string.
        cui: UMLS concept unique identifier (optional).
        confidence: Model confidence in [0, 1].
    """

    text: str = Field(description="Surface form of the extracted entity.")
    label: str = Field(description="Entity type label (e.g. DISEASE, DRUG).")
    start_char: int | None = Field(default=None, description="Start character offset.")
    end_char: int | None = Field(default=None, description="End character offset.")
    cui: str = Field(default="", description="UMLS concept unique identifier.")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Extraction confidence score."
    )


# ── Retrieval ─────────────────────────────────────────────────────────────────


class RetrievedDocument(BaseModel, frozen=True):
    """A document retrieved from the knowledge base or external literature.

    Args:
        source: Source label (e.g. "PubMed", "local_kb").
        doc_id: Source-specific document identifier (e.g. PubMed PMID).
        title: Document title.
        snippet: Relevant text excerpt from the document.
        url: Canonical URL for the document (may be empty).
        relevance_score: BM25 or vector similarity score.
        mesh_terms: MeSH descriptor terms associated with the document.
        published_date: ISO 8601 publication date string (may be empty).
    """

    source: str = Field(description="Source label (e.g. 'PubMed', 'local_kb').")
    doc_id: str = Field(description="Source-specific document identifier.")
    title: str = Field(default="", description="Document title.")
    snippet: str = Field(default="", description="Relevant excerpt from the document.")
    url: str = Field(default="", description="Canonical URL.")
    relevance_score: float = Field(
        default=0.0, ge=0.0, description="BM25 or embedding similarity score."
    )
    mesh_terms: list[str] = Field(
        default_factory=list, description="MeSH descriptor terms."
    )
    published_date: str = Field(default="", description="ISO 8601 publication date.")


# ── Evidence & reasoning ──────────────────────────────────────────────────────


class EvidenceItem(BaseModel, frozen=True):
    """A single piece of evidence supporting or opposing a clinical hypothesis.

    Args:
        direction: "FOR" if the evidence supports the hypothesis, "AGAINST"
            if it refutes it.
        statement: Natural-language evidence statement.
        source_doc_id: Identifier of the source document.
        source_label: Human-readable source label.
        strength: Evidence strength in [0, 1].
    """

    direction: str = Field(
        description="Direction of evidence: must be 'FOR' or 'AGAINST'."
    )
    statement: str = Field(description="Natural-language evidence statement.")
    source_doc_id: str = Field(default="", description="Identifier of the source document.")
    source_label: str = Field(default="", description="Human-readable source label.")
    strength: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Evidence strength score."
    )

    @field_validator("direction")
    @classmethod
    def _validate_direction(cls, value: str) -> str:
        """Ensure direction is exactly 'FOR' or 'AGAINST'.

        Args:
            value: Raw direction string.

        Returns:
            Normalised uppercase direction string.

        Raises:
            ValueError: If value is not 'FOR' or 'AGAINST'.
        """
        normalised = value.strip().upper()
        if normalised not in {"FOR", "AGAINST"}:
            raise ValueError(f"direction must be 'FOR' or 'AGAINST', got '{value}'.")
        return normalised


class Hypothesis(BaseModel, frozen=True):
    """A ranked differential-diagnosis hypothesis.

    Args:
        label: Diagnosis label (e.g. "Type 2 Diabetes Mellitus").
        icd_code: ICD-10 or ICD-11 code (optional).
        evidence_for: List of supporting evidence items.
        evidence_against: List of refuting evidence items.
        bayesian_score: Posterior probability estimate in [0, 1].
        rank: Ordinal rank within the differential (1-indexed).
        uncertainty_note: Free-text description of remaining uncertainty.
    """

    label: str = Field(description="Diagnosis label.")
    icd_code: str = Field(default="", description="ICD-10/11 code.")
    evidence_for: list[EvidenceItem] = Field(
        default_factory=list, description="Supporting evidence items."
    )
    evidence_against: list[EvidenceItem] = Field(
        default_factory=list, description="Refuting evidence items."
    )
    bayesian_score: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Bayesian posterior probability estimate."
    )
    rank: int = Field(default=1, ge=1, description="1-indexed rank in the differential list.")
    uncertainty_note: str = Field(
        default="", description="Description of residual uncertainty."
    )


class DrugInteractionWarning(BaseModel, frozen=True):
    """A validated drug–drug interaction warning.

    The ``sources`` field must contain at least two independent citations to
    prevent unsupported warnings from reaching clinicians.

    Args:
        drug_a: Name of the first drug in the interaction pair.
        drug_b: Name of the second drug in the interaction pair.
        severity: Clinical severity classification.
        mechanism: Pharmacokinetic or pharmacodynamic mechanism string.
        clinical_consequence: Expected adverse clinical outcome.
        sources: List of at least two citation references.
        validated: Whether the interaction has been confirmed by a pharmacist
            or authoritative database.
    """

    drug_a: str = Field(description="Name of the first drug.")
    drug_b: str = Field(description="Name of the second drug.")
    severity: Severity = Field(
        default=Severity.UNKNOWN, description="Clinical severity of the interaction."
    )
    mechanism: str = Field(default="", description="Interaction mechanism description.")
    clinical_consequence: str = Field(
        default="", description="Expected adverse clinical outcome."
    )
    sources: list[str] = Field(
        description="Citation references — minimum two required."
    )
    validated: bool = Field(
        default=False,
        description="True if confirmed by pharmacist or authoritative database.",
    )

    @field_validator("sources")
    @classmethod
    def _validate_sources(cls, value: list[str]) -> list[str]:
        """Enforce minimum two independent citation sources.

        Args:
            value: List of source citation strings.

        Returns:
            The validated list unchanged.

        Raises:
            ValueError: If fewer than two sources are provided.
        """
        if len(value) < 2:
            raise ValueError(
                f"DrugInteractionWarning requires at least 2 sources, got {len(value)}."
            )
        return value


# ── Aggregate reasoning result ────────────────────────────────────────────────

_RESEARCH_DISCLAIMER = (
    "RESEARCH USE ONLY — NOT FOR CLINICAL DEPLOYMENT. "
    "This output was generated by an experimental AI system. "
    "It has not been reviewed or approved by a licensed clinician. "
    "It does not constitute medical advice, diagnosis, or treatment. "
    "No clinical action should be taken based solely on this output. "
    "Always consult a qualified healthcare professional. "
    "The system may make errors; all outputs must be independently verified. "
    "Not FDA-cleared. Not CE-marked. Not intended for use in any clinical setting."
)


class ClinicalReasoning(BaseModel, frozen=True):
    """Complete output of one agent reasoning cycle.

    Carries the full evidence chain, ranked hypotheses, drug-interaction
    flags, and provenance metadata needed for audit and downstream use.

    Args:
        session_id: UUID v4 trace identifier matching the originating query.
        query: Original clinical question text.
        state_reached: The highest ``AgentState`` reached before completion.
        ranked_hypotheses: Differential diagnoses ordered by Bayesian score.
        drug_interactions_flagged: Drug–drug interaction warnings emitted.
        overall_confidence: Aggregate confidence estimate in [0, 1].
        uncertainty_flags: List of free-text uncertainty descriptions.
        escalated: True if the case was routed to the ESCALATE state.
        evidence_chain: All retrieved documents used during reasoning.
        entities_extracted: Entities identified during extraction.
        recommended_next_steps: Suggested clinical follow-up actions.
        disclaimer: Mandatory research-use disclaimer text.
        model_used: Identifier of the LLM that performed reasoning.
        wall_time_seconds: Total elapsed time for the agent run.
        completed_at: UTC timestamp of completion.
        inputs_hash: SHA-256 digest of the originating query inputs.
    """

    session_id: str = Field(description="UUID v4 trace identifier.")
    query: str = Field(description="Original clinical question.")
    state_reached: AgentState = Field(description="Highest state reached by the agent.")
    ranked_hypotheses: list[Hypothesis] = Field(
        default_factory=list, description="Ranked differential diagnoses."
    )
    drug_interactions_flagged: list[DrugInteractionWarning] = Field(
        default_factory=list, description="Drug–drug interaction warnings."
    )
    overall_confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Aggregate confidence estimate."
    )
    uncertainty_flags: list[str] = Field(
        default_factory=list, description="Free-text uncertainty descriptions."
    )
    escalated: bool = Field(
        default=False, description="True if the case was escalated."
    )
    evidence_chain: list[RetrievedDocument] = Field(
        default_factory=list, description="Documents used during reasoning."
    )
    entities_extracted: list[ClinicalEntity] = Field(
        default_factory=list, description="Entities identified during extraction."
    )
    recommended_next_steps: list[str] = Field(
        default_factory=list, description="Suggested clinical follow-up actions."
    )
    disclaimer: str = Field(
        default=_RESEARCH_DISCLAIMER,
        description="Mandatory research-use disclaimer.",
    )
    model_used: str = Field(default="", description="LLM identifier used for reasoning.")
    wall_time_seconds: float = Field(
        default=0.0, ge=0.0, description="Total wall-clock time for the agent run."
    )
    completed_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
        description="UTC completion timestamp.",
    )
    inputs_hash: str = Field(
        default="", description="SHA-256 digest of originating query inputs."
    )
