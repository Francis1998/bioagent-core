# ARCHITECTURE.md — bioagent-core System Architecture

## Overview

bioagent-core implements an explicit **Observe → Decide → Act** agentic loop as a finite state machine. Unlike black-box LLM wrappers, every state transition is validated, every reasoning step is logged, and every output carries a durable audit trail.

## Module Map

```
src/bioagent/
├── config.py           # Pydantic-settings: all env vars in one typed place
├── models.py           # Frozen Pydantic domain models (ClinicalQuery, ClinicalReasoning, ...)
├── logging_config.py   # structlog JSON logging
│
├── agent/
│   ├── state_machine.py # ClinicalAgentStateMachine: FSM transitions + run context
│   └── audit.py         # SQLAlchemy async audit log (persist_run, fetch_run, get_recent_runs)
│
├── extraction/
│   ├── ner.py           # EntityExtractor: scispaCy NER + regex fallback
│   └── fhir_parser.py   # FHIR R4 Bundle → FHIRPatientContext; PII hashed at boundary
│
├── retrieval/
│   ├── pubmed.py        # PubMedClient: ESearch/EFetch async (tenacity retries)
│   ├── drug_interaction.py # DrugInteractionClient: RxNorm + OpenFDA dual-source
│   ├── local_kb.py      # LocalKnowledgeBase: BM25 + dense hybrid retrieval
│   └── orchestrator.py  # RetrievalOrchestrator: parallel fan-out + dedup
│
├── reasoning/
│   ├── bayesian.py      # bayesian_score, rank_hypotheses, calibrate_confidence
│   └── engine.py        # ReasoningEngine: LLM prompt → Hypothesis list
│
├── llm/
│   ├── base.py          # BaseLLMAdapter ABC + LLMResponse dataclass
│   ├── adapters.py      # OpenAI, Anthropic, Google, Kimi concrete adapters
│   ├── router.py        # MedicalRouter: task routing + fallback chain
│   └── output_validator.py # MedicalOutputValidator: prohibition scanning
│
├── safety/
│   ├── disclaimer.py    # MANDATORY_DISCLAIMER, MEDICAL_SYSTEM_PROMPT, ESCALATION_MESSAGE
│   ├── pii_hasher.py    # HMAC-SHA256 PII hashing + FHIR bundle redaction
│   └── scope_enforcer.py # ScopeEnforcer + ScopeViolationError
│
└── api/
    ├── main.py          # FastAPI app: /analyze /drug-interactions /health
    └── schemas.py       # API request/response schemas (separate from domain models)
```

## State Machine — Detailed Flow

```
INTAKE
  └─► check scope (ScopeEnforcer)
  └─► ENTITY_EXTRACTION
        └─► scispaCy NER on CC + clinical_notes (thread pool, 10s timeout)
        └─► KNOWLEDGE_RETRIEVAL
              ├─► PubMed ESearch/EFetch by MeSH terms (20s)
              ├─► RxNorm + OpenFDA pairwise drug check (20s)
              └─► LocalKB hybrid BM25+dense search (20s)
              └─► REASONING
                    └─► LLM prompt construction
                    └─► MedicalRouter.route_differential() → Claude preferred
                    └─► JSON parse → Hypothesis objects
                    └─► rank_hypotheses() → Bayesian scoring
                    └─► SAFETY_CHECK
                          ├─► calibrate_confidence(top-3 scores)
                          ├─► detect contradictory evidence
                          ├─► conf≥0.60 AND no contradictions → OUTPUT
                          └─► conf<0.60 OR contradictions → ESCALATE
```

## Multi-LLM Routing

| Task | Preferred Provider | Fallback Order | Rationale |
|---|---|---|---|
| Differential diagnosis | Claude 3.5 Sonnet | GPT-4o → Gemini → Kimi | Best chain-of-thought reasoning |
| Drug interaction lookup | GPT-4o | Claude → Gemini → Kimi | Best structured JSON adherence |
| Entity resolution | Gemini 1.5 Pro | GPT-4o → Claude → Kimi | Fastest for short classification tasks |

All responses pass through `MedicalOutputValidator` before returning. Prohibition pattern match → try next adapter in chain.

## Bayesian Confidence Calibration

```
for each evidence item (FOR):
    log_odds += log(strength / (1 - strength))

for each evidence item (AGAINST):
    log_odds -= log(strength / (1 - strength))

posterior = sigmoid(log_odds)

calibrated_confidence = mean(top_3_scores) × (1 - 0.3 × entropy_penalty)
```

Where `entropy_penalty = H(top_3) / log(|top_3|)` — high entropy (equiprobable hypotheses) reduces confidence, triggering ESCALATE.

## Hybrid Retrieval

```
Query (entity texts + free text)
       │
  ┌────▼────┐     ┌──────────────┐
  │  BM25   │     │  Dense (npy) │
  │ (sparse)│     │  BioWordVec  │
  └────┬────┘     └──────┬───────┘
       │    alpha=0.5    │
       └────── combine ──┘
                  │
           minmax normalize
                  │
            Top-k results
```

Dense component requires `data/kb_index/embeddings.npy`. Falls back to BM25-only when absent.

## Audit Log Schema

```sql
CREATE TABLE audit_log (
    id                      INTEGER PRIMARY KEY,
    session_id              TEXT NOT NULL,     -- UUID
    inputs_hash             TEXT,              -- SHA-256 for deduplication
    query_text              TEXT NOT NULL,
    state_reached           TEXT NOT NULL,     -- AgentState enum value
    escalated               BOOLEAN NOT NULL,
    overall_confidence      FLOAT NOT NULL,
    model_used              TEXT,
    wall_time_seconds       FLOAT,
    hypotheses_json         TEXT,              -- JSON array
    interactions_json       TEXT,              -- JSON array
    uncertainty_flags_json  TEXT,              -- JSON array
    entities_json           TEXT,              -- JSON array
    created_at              DATETIME NOT NULL
);
```

## PII Data Flow Boundary

```
Raw FHIR Bundle (contains PII: name, MRN, DOB)
        │
fhir_parser.parse_fhir_bundle()
        │  hash_pii(MRN) → patient_id_hash
        │  raw_fhir preserved for audit only
        │
FHIRPatientContext (no raw PII in typed fields)
        │
ClinicalQuery  ──►  Agent  ──►  LLM APIs
                              (PII never reaches LLM)
```
