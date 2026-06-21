# bioagent-core

> **⚠️ RESEARCH USE ONLY — NOT FDA-cleared — NOT for clinical deployment**

**Deterministic biomedical AI reasoning agent** — explicit state machine lifecycle, multi-LLM routing with fallback chains, drug interaction dual-source validation, Bayesian evidence ranking, and full audit traceability. Built for health-AI researchers and AI engineers.

[![CI](https://github.com/Francis1998/bioagent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/Francis1998/bioagent-core/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Tests: 67 passing](https://img.shields.io/badge/tests-67%20passing-brightgreen)](#quality-gates)
[![Research Use Only](https://img.shields.io/badge/Use-Research%20Only-red.svg)](SAFETY.md)

---

## Live Demos

**Full clinical reasoning pipeline — STEMI chest pain case:**

![bioagent pipeline demo](assets/demo_pipeline.svg)

**Polypharmacy drug interaction screening — warfarin + amiodarone + aspirin:**

![bioagent drug interaction demo](assets/demo_drugcheck.svg)

**Automatic ESCALATE trigger — ambiguous B-symptoms, confidence 0.38 < 0.60:**

![bioagent escalation demo](assets/demo_escalation.svg)

**Durable audit trace — every run immutably persisted with full evidence chain:**

![bioagent audit trace demo](assets/demo_audit_trace.svg)

Run all demos locally — **no API keys required:**
```bash
git clone https://github.com/Francis1998/bioagent-core
cd bioagent-core && pip install -e ".[dev]"
python scripts/ingest_kb.py --sample
python scripts/demo.py --case all
```

---

## The Problem Every Health-AI Team Hits

Clinical AI pipelines built on raw LLM wrappers share predictable failure modes:

| Failure mode | Consequence |
|---|---|
| No audit trail | Cannot replay or explain a reasoning decision |
| No evidence chain | Model says "STEMI" — but why? Which papers? |
| Single-source drug DB | 40% false-positive interaction rate; alert fatigue |
| No confidence gate | Model says "TB" at 0.23 confidence with equal authority as 0.92 |
| PII sent to LLM APIs | HIPAA/GDPR violation in the first API call |
| No state machine | Silent failure → wrong answer returned as valid output |
| Black-box routing | Claude sometimes, GPT sometimes, no consistency |

`bioagent-core` is the **production-grade reference implementation** that solves all seven — openly, testably, and without re-inventing the plumbing.

---

## Use Cases — Problems Solved

### 1. Emergency Department Triage Research

**Problem:** ED physicians see 150+ patients per shift. Cognitive overload causes anchoring — the first plausible diagnosis crowds out better ones. Retrospective studies show this contributes to 10–15% missed diagnoses in high-volume EDs.

**How bioagent-core helps:**
- Ingests triage FHIR data (vitals, CC, prior diagnoses, labs, meds) → entity extraction in < 0.5s
- Retrieves the top PubMed papers for each candidate diagnosis via MeSH queries
- Returns a ranked differential where evidence FOR and AGAINST each hypothesis is explicit
- If confidence < 0.6 OR contradictory evidence → automatic ESCALATE (human review flagged)
- Every run persisted to audit log — enables retrospective analysis of AI-assisted vs. unaided accuracy

```
Input:  65M, chest pain radiating to left arm, Troponin-I 2.4 ng/mL, ST elevation II/III/aVF
Output: #1 STEMI Inferior (0.891)  FOR: troponin↑, ST elevation, radiation pattern
        #2 NSTEMI (0.612)          AGAINST: ST elevation pattern → STEMI more specific
        #3 Aortic Dissection (0.341) AGAINST: no pulse differential, no widened mediastinum
        Drug interaction: aspirin + metoprolol → MODERATE bradycardia [rxnorm+openfda validated]
```

**Research angle:** Measure time-to-correct-diagnosis and anchoring rate in retrospective ED cohorts.

---

### 2. Polypharmacy Safety at Scale

**Problem:** Drug-drug interactions cause ~125,000 deaths/year in the US. The average hospitalised patient takes 9+ medications. Existing tools surface 90%+ false positives because they check a single database and flag every potential interaction.

**How bioagent-core helps:**
- Checks EVERY pairwise drug combination in the patient's medication list
- Queries **both** RxNorm Interaction API **AND** OpenFDA drug labels in parallel
- Only surfaces an interaction when **both sources independently confirm it** — eliminating single-source false positives
- Returns severity (CRITICAL/HIGH/MODERATE/LOW), mechanism, clinical consequence, and source attribution
- All warnings are validated=True only when the dual-source invariant is satisfied — enforced at model construction

```python
POST /drug-interactions
{ "medications": ["warfarin 5mg", "amiodarone 200mg", "aspirin 81mg", "omeprazole 20mg"] }

→ CRITICAL: warfarin + amiodarone — CYP2C9 inhibition → 3-5× INR → hemorrhage risk
            validated=True (rxnorm + openfda)
→ MODERATE: warfarin + aspirin — additive anticoagulation + GI mucosal damage
→ MODERATE: omeprazole + warfarin — CYP2C19 inhibition, modest INR increase
```

**Research angle:** F1/precision/recall vs DrugBank ground truth — included `scripts/eval_drugbank.py`.

---

### 3. Reproducible Clinical AI Benchmarking

**Problem:** Published clinical AI papers benchmark on MedQA but omit the prompting strategy, confidence calibration methodology, and — critically — what happens when the model is wrong or uncertain. Readers cannot reproduce or compare results.

**How bioagent-core helps:**
- `scripts/eval_medqa.py` runs the full agent pipeline (not just an LLM call) on MedQA USMLE-style questions
- Logs the full per-question reasoning trace: entities extracted, docs retrieved, hypotheses with scores, escalation flag
- Identical pipeline, different LLMs: swap `ANTHROPIC_API_KEY` for `OPENAI_API_KEY` and rerun — same prompt, same retrieval, controlled comparison
- ESCALATE frequency measures calibration: a well-calibrated model should escalate more on questions it gets wrong

```bash
# Run on 100 USMLE questions with Claude 3.5 Sonnet:
ANTHROPIC_API_KEY=sk-ant-... python scripts/eval_medqa.py --max-samples 100

# Run the same questions with GPT-4o for direct comparison:
OPENAI_API_KEY=sk-... python scripts/eval_medqa.py --max-samples 100

# Compare accuracy AND escalation rates from results/*.json
```

---

### 4. Drug Discovery — Biomedical Literature Synthesis

**Problem:** Researchers evaluating a drug candidate or resistance mechanism need to synthesise evidence across 100s of PubMed papers. Keyword-search RAG pipelines miss MeSH-indexed concepts; generic LLMs hallucinate citations.

**How bioagent-core helps:**
- `EntityExtractor` identifies DISEASE, CHEMICAL, and GENE entities via scispaCy NER
- `PubMedClient` queries ESearch by MeSH terms (not keywords) for higher precision
- Retrieved papers are returned as `RetrievedDocument` objects with titles, abstracts, and relevance scores
- The reasoning engine annotates which retrieved papers support each hypothesis with source_doc_id
- `scripts/ingest_kb.py --pubmed-terms "..." --max-per-term 50` builds a local corpus for offline retrieval

```bash
# Ingest KRAS G12C resistance papers:
python scripts/ingest_kb.py \
  --pubmed-terms "KRAS G12C inhibitor" "sotorasib resistance" "MAPK pathway RAS" \
  --max-per-term 50

# Query the agent:
POST /analyze
{ "query": "What mechanisms explain acquired resistance to sotorasib in KRAS G12C NSCLC?" }
# Returns hypotheses with evidence from ingested papers, each with source DOI
```

---

### 5. Health-AI Reference Architecture

**Problem:** Every health-AI engineering team rebuilds the same safety plumbing: PII de-identification, LLM fallback chains, output validation, audit logging, confidence gating. This is 3–6 months of work, repeated, with inconsistent safety guarantees.

**How bioagent-core helps — 4 extension points:**

```python
# 1. Add a new LLM provider (50 lines):
class MyProviderAdapter(BaseLLMAdapter):
    @property
    def provider_name(self) -> str: return "myprovider"
    async def complete(self, prompt: str, **kwargs: Any) -> LLMResponse: ...

# 2. Add a retrieval source (20 lines):
async def my_source_search(entities: list[ClinicalEntity]) -> list[RetrievedDocument]: ...
# Add to RetrievalOrchestrator → runs in parallel with PubMed + local KB

# 3. Extend safety rules (5 lines):
_EMERGENCY_PATTERNS.append(re.compile(r"\byour new pattern\b", re.IGNORECASE))

# 4. Adjust the confidence gate:
AGENT_CONFIDENCE_THRESHOLD=0.75  # more conservative escalation
```

You inherit for free: HMAC-SHA256 PII hashing, mandatory disclaimer injection, dual-source drug validation, ESCALATE gating, and the full audit log.

---

### 6. AI Safety Research — Failure Mode Analysis

**Problem:** AI safety researchers studying high-stakes LLM failure modes need realistic instrumented systems where agent behaviour can be observed, perturbed, and measured. Most clinical AI is closed-source.

**How bioagent-core helps:**
- Every state transition is logged with elapsed time and session_id — replay any run from the audit log
- ESCALATE events capture exactly why the model was uncertain: confidence score, specific uncertainty flags, contradictory evidence pairs
- `ScopeEnforcer` jailbreak detection can be extended and stress-tested
- The FSM makes failure states explicit: `INTAKE / ENTITY_EXTRACTION / KNOWLEDGE_RETRIEVAL / REASONING / SAFETY_CHECK / OUTPUT / ESCALATE / ERROR` — no silent failures
- Full event log enables causal analysis: which retrieval failure leads to which reasoning error?

---

### 7. Medical Education — Explicit Reasoning Chains

**Problem:** Medical students learning clinical reasoning cannot see the explicit reasoning chain in a clinician's head. AI-generated differential reasoning with explicit FOR/AGAINST evidence could be a novel study resource.

**How bioagent-core helps:**
- Returns ranked hypotheses with evidence_for and evidence_against for each — the exact structure of clinical case discussions
- Bayesian score makes explicit how each piece of evidence shifts probability
- ESCALATE cases teach "know what you don't know" — the agent correctly refuses to output a recommendation when evidence is ambiguous
- Demo cases in `scripts/demo.py` include STEMI (clear), polypharmacy (multi-drug), and B-symptoms (ambiguous → ESCALATE)

---

## Architecture — Explicit Observe → Decide → Act Loop

```
POST /analyze (FHIR R4 patient context + clinical query)
        │
        ▼
ClinicalAgentStateMachine (explicit FSM)
        │
  INTAKE ──► ENTITY_EXTRACTION ──► KNOWLEDGE_RETRIEVAL
                                    │    │    │
                                 PubMed Drug  LocalKB
                                   API  DB    BM25+dense
                                    │    │    │
                                    └────┴────┘
                                         │
                                    REASONING
                              (Claude/GPT-4o/Gemini/Kimi)
                                         │
                                  SAFETY_CHECK
                                  │           │
                               OUTPUT      ESCALATE
                           conf≥0.60      conf<0.60
                                          OR contradictions
        │
        ▼
audit_log.db (every run, immutable, SHA-256 indexed)
```

| Stage | Timeout | What happens |
|---|---|---|
| **INTAKE** | — | Scope enforcement, PII hashing at boundary |
| **ENTITY_EXTRACTION** | 10s | scispaCy NER + regex fallback, thread pool |
| **KNOWLEDGE_RETRIEVAL** | 20s/source | PubMed + RxNorm/OpenFDA + local KB in parallel |
| **REASONING** | 90s | LLM prompt → JSON → Hypothesis objects → Bayesian rank |
| **SAFETY_CHECK** | — | Confidence gate + contradiction detection |
| **OUTPUT / ESCALATE** | — | ClinicalReasoning + mandatory disclaimer |

---

## Safety — 8 Hard Controls in Code

| # | Control | Where | Effect |
|---|---|---|---|
| 1 | Mandatory disclaimer | `models.py` | Injected at model construction — cannot be omitted |
| 2 | Medical system prompt | `safety/disclaimer.py` | Prohibits prescriptions, internet, code exec in every LLM call |
| 3 | Output validation | `llm/output_validator.py` | Rejects prescription language before returning |
| 4 | ESCALATE gate | `agent/state_machine.py` | Auto-escalates at confidence < threshold |
| 5 | PII hashing | `safety/pii_hasher.py` | HMAC-SHA256 before any LLM call |
| 6 | Scope enforcement | `safety/scope_enforcer.py` | Rejects emergency/out-of-scope queries |
| 7 | Dual-source validation | `models.py` Pydantic | ≥2 sources enforced at DrugInteractionWarning construction |
| 8 | Hard timeouts | `api/main.py` | 120s total, per-stage limits |

See [SAFETY.md](SAFETY.md) for regulatory status, escalation policy, and responsible use guidelines.

---

## Quick Start

```bash
git clone https://github.com/Francis1998/bioagent-core
cd bioagent-core
pip install -e ".[dev]"
cp .env.example .env              # add at least one LLM API key
python scripts/ingest_kb.py --sample
uvicorn bioagent.api.main:app --reload
```

**No API keys?** The demos and eval scripts work in fallback mode:
```bash
python scripts/demo.py --case all
python scripts/eval_medqa.py --max-samples 3
python scripts/eval_drugbank.py
```

Full setup: [QUICKSTART.md](QUICKSTART.md) · Docker: `docker-compose up --build`

---

## API

### `POST /analyze` — Full clinical reasoning
### `POST /drug-interactions` — Drug interaction check
### `GET /health` — Readiness probe

Interactive docs: http://localhost:8000/docs

---

## Repository Structure

```
bioagent-core/
├── src/bioagent/
│   ├── agent/          # FSM + durable audit log
│   ├── extraction/     # scispaCy NER + FHIR R4 parser
│   ├── retrieval/      # PubMed + RxNorm/OpenFDA + local KB
│   ├── reasoning/      # Bayesian scorer + LLM engine
│   ├── llm/            # OpenAI/Anthropic/Google/Kimi + router + validator
│   ├── safety/         # PII hashing + scope enforcer + disclaimers
│   └── api/            # FastAPI: /analyze /drug-interactions /health
├── tests/              # 67 pytest tests — all typed + docstrings
├── scripts/
│   ├── demo.py         # Rich interactive demo (no API keys needed)
│   ├── eval_medqa.py   # USMLE benchmark
│   ├── eval_drugbank.py# Drug interaction F1 evaluator
│   └── ingest_kb.py    # KB ingestion from JSONL or PubMed
├── assets/             # Animated SVG demos (4 demos)
├── data/               # Sample FHIR bundle + KB index
├── .github/workflows/  # CI: lint + test + eval smoke (read-only, no auto-push)
├── QUICKSTART.md
├── CONFIGURATION.md
├── SAFETY.md
└── ARCHITECTURE.md
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

**This software is for research and educational purposes only. NOT for clinical use. NOT FDA-cleared. Always consult a qualified healthcare professional.**
