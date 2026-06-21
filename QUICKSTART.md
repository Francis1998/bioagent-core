# QUICKSTART — bioagent-core

> **⚠️ RESEARCH USE ONLY. NOT for clinical deployment.**

Get the agent running locally in under 5 minutes.

## Prerequisites

- Python 3.10+
- At least one LLM API key (OpenAI, Anthropic, or Google)

## 1. Install

```bash
git clone https://github.com/Francis1998/bioagent-core
cd bioagent-core
pip install -e ".[dev]"
```

## 2. Configure

```bash
cp .env.example .env
# Edit .env: add at least one LLM API key and change PII_HASH_SALT
```

## 3. Build the sample knowledge base

```bash
python scripts/ingest_kb.py --sample
```

## 4. Start the API server

```bash
uvicorn bioagent.api.main:app --host 0.0.0.0 --port 8000 --reload
```

API is live at http://localhost:8000. Open http://localhost:8000/docs for Swagger UI.

## 5. Run the interactive demo (no API keys needed)

```bash
python scripts/demo.py --case stemi        # chest pain differential
python scripts/demo.py --case drug         # polypharmacy interaction
python scripts/demo.py --case b_symptoms   # ambiguous → ESCALATE
python scripts/demo.py --case all          # all three cases
```

## 6. Send a clinical query via curl

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "patient_context": {
      "patient_id_hash": "'"$(python3 -c "import hashlib,hmac; print(hmac.new(b'\''changeme'\'', b'\''MRN-001'\'', hashlib.sha256).hexdigest())")"'",
      "chief_complaint": "Chest pain radiating to left arm",
      "clinical_notes": "65M with 2h crushing substernal pain, ST elevation II/III/aVF, Troponin 2.4",
      "medications": [{"name": "aspirin"}, {"name": "metoprolol"}],
      "lab_results": [{"test_name": "Troponin I", "value": "2.4", "unit": "ng/mL", "abnormal": true}]
    },
    "query": "What is the differential diagnosis?"
  }'
```

## 7. Run benchmarks

```bash
python scripts/eval_medqa.py --max-samples 3     # demo mode (no data file needed)
python scripts/eval_drugbank.py                   # drug interaction F1
```

## Key Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Readiness probe |
| `/analyze` | POST | Full clinical reasoning run |
| `/drug-interactions` | POST | Drug interaction check |
| `/docs` | GET | Swagger UI |
