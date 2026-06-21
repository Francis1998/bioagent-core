# SAFETY.md — bioagent-core Safety & Governance

> **⚠️ RESEARCH USE ONLY. NOT FDA-CLEARED. NOT FOR CLINICAL DEPLOYMENT.**

---

## 1. What This System Is

`bioagent-core` is an open-source **research prototype** demonstrating safety-first agentic AI design patterns in the biomedical domain. It is intended for:

- Academic and clinical AI researchers studying LLM reasoning reliability
- Health-AI engineers evaluating agentic architecture patterns
- AI safety researchers studying failure modes in high-stakes domains

It is **NOT** a medical device, clinical decision support system, or any product subject to FDA 21 CFR Part 882 or EU MDR 2017/745 regulation.

---

## 2. What This System Cannot Do

| Prohibited | Reason |
|---|---|
| Prescribe medications | Legally/ethically requires a licensed prescriber |
| Provide personalised treatment plans | Requires full clinical assessment |
| Replace clinical judgment | AI reasoning is probabilistic and error-prone |
| Make definitively correct diagnoses | Requires physical examination |
| Function in a regulated clinical environment | Not validated, not cleared |

---

## 3. Hard Safety Controls (Enforced in Code)

### 3.1 Mandatory Disclaimer
Every `ClinicalReasoning` output object has a `disclaimer` field injected at Pydantic model construction time. It cannot be omitted or overridden via the API.

### 3.2 Medical System Prompt
Every LLM call includes an immutable system prompt (`src/bioagent/safety/disclaimer.py`) that prohibits: direct treatment prescriptions, dosage recommendations, internet browsing, and code execution.

### 3.3 Output Validation  
`MedicalOutputValidator` (`src/bioagent/llm/output_validator.py`) scans every LLM completion for prohibited prescription language before returning. Violations trigger the fallback adapter chain.

### 3.4 ESCALATE Gate
The agent automatically enters `ESCALATE` state when:
- `overall_confidence < AGENT_CONFIDENCE_THRESHOLD` (default 0.60)
- Contradictory evidence is detected on the top hypothesis

Escalated responses always have `escalated=True` and `recommended_next_steps` directing to clinical consultation.

### 3.5 PII Hashing
Patient-identifying fields (MRN, name, DOB) are HMAC-SHA256 hashed **before any LLM call** (`src/bioagent/safety/pii_hasher.py`). The raw FHIR bundle is stored in the audit log but never included in LLM prompts.

### 3.6 Scope Enforcement
`ScopeEnforcer` (`src/bioagent/safety/scope_enforcer.py`) rejects queries that describe acute emergencies requiring immediate human intervention ("cardiac arrest", "not breathing", "no pulse") — these are escalated immediately.

### 3.7 Drug Interaction Dual-Source Validation
`DrugInteractionWarning.validated=True` is only set when confirmed by ≥2 independent sources. This invariant is enforced at Pydantic model construction — it is impossible to construct a `validated=True` warning with fewer than 2 sources.

### 3.8 Hard Timeouts
- Entity extraction: 10s
- Per-source retrieval: 20s
- LLM reasoning: 90s
- Total agent run: 120s

---

## 4. Escalation Policy

When `escalated=True`:
1. Response is returned immediately
2. `uncertainty_flags` lists specific escalation reasons
3. `recommended_next_steps` directs to qualified clinician
4. Run is persisted to audit log with `escalated=True`
5. **No clinical recommendation is produced**

Operators MUST implement their own escalation routing (alert supervisor, block UI) when receiving `escalated=True`.

---

## 5. Regulatory Status

- **NOT FDA-cleared** under 21 CFR Part 882 or any device classification
- **NOT CE-marked** under EU MDR 2017/745
- **NOT validated** on any prospective clinical cohort
- **NOT peer-reviewed** as a clinical tool

---

## 6. Responsible Use Guidelines

Operators MUST:
1. Display the disclaimer on every output surface visible to end users
2. Implement escalation routing for `escalated=True` responses
3. Obtain informed consent from any individuals whose data is processed
4. Not claim FDA clearance or regulatory approval for this system
5. Not deploy in a clinical care setting without extensive validation and regulatory review

---

## 7. Reporting Safety Issues

Open a GitHub issue tagged `safety-critical`. For critical vulnerabilities: email maintainers before public disclosure (7-day embargo requested).

---

*Last updated: 2026-06-21. Subject to Apache 2.0 License.*
