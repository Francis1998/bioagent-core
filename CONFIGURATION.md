# CONFIGURATION.md — bioagent-core Configuration Reference

All configuration is loaded from environment variables (`.env` file). See `.env.example` for the full template.

## LLM API Keys

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | `""` | OpenAI API key (GPT-4o) |
| `ANTHROPIC_API_KEY` | `""` | Anthropic API key (Claude 3.5) |
| `GOOGLE_API_KEY` | `""` | Google AI key (Gemini 1.5 Pro) |
| `KIMI_API_KEY` | `""` | Kimi/Moonshot API key |

The router falls back gracefully — Claude missing → try GPT-4o → Gemini → Kimi.

## LLM Model Overrides

| Variable | Default |
|---|---|
| `OPENAI_MODEL` | `gpt-4o` |
| `ANTHROPIC_MODEL` | `claude-3-5-sonnet-20241022` |
| `GOOGLE_MODEL` | `gemini-1.5-pro` |
| `KIMI_MODEL` | `moonshot-v1-32k` |

## External APIs

| Variable | Description |
|---|---|
| `PUBMED_API_KEY` | NCBI API key (10 req/s vs 3 req/s without) |
| `PUBMED_EMAIL` | Required by NCBI ToS |
| `OPENFDA_API_KEY` | OpenFDA API key (optional, extends rate limits) |

## Database

| Variable | Default |
|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/audit.db` |

For production Postgres: `DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/bioagent`

## Agent Behaviour

| Variable | Default | Description |
|---|---|---|
| `AGENT_CONFIDENCE_THRESHOLD` | `0.6` | Minimum confidence before ESCALATE |
| `AGENT_TOTAL_TIMEOUT_SECONDS` | `120` | Hard wall-clock cap per run |
| `AGENT_ENTITY_EXTRACTION_TIMEOUT` | `10` | Extraction stage timeout |
| `AGENT_RETRIEVAL_TIMEOUT` | `20` | Per-source retrieval timeout |
| `AGENT_REASONING_TIMEOUT` | `90` | LLM reasoning call timeout |

## Security

| Variable | Default | Description |
|---|---|---|
| `PII_HASH_SALT` | `change-me-...` | HMAC-SHA256 salt for PII hashing — **MUST be changed** |

Generate a secure salt: `python3 -c "import secrets; print(secrets.token_hex(32))"`

## Knowledge Base

| Variable | Default |
|---|---|
| `KB_INDEX_PATH` | `./data/kb_index/` |

## API Server

| Variable | Default |
|---|---|
| `API_HOST` | `0.0.0.0` |
| `API_PORT` | `8000` |
| `LOG_LEVEL` | `INFO` |
