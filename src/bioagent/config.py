"""Application-wide settings loaded from environment variables and .env file.

All configuration is centralised here; import `settings` as the singleton.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Pydantic-settings model for all bioagent-core configuration.

    Values are read from environment variables (case-insensitive) and from
    a `.env` file in the working directory.  No value is required at import
    time — callers that need a specific key should raise at runtime if the
    key is absent.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM API keys ──────────────────────────────────────────────────────────
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key (required for OpenAI adapter).",
    )
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key (required for Anthropic adapter).",
    )
    google_api_key: str = Field(
        default="",
        description="Google Generative AI API key (required for Google adapter).",
    )
    kimi_api_key: str = Field(
        default="",
        description="Moonshot / Kimi API key (required for Kimi adapter).",
    )

    # ── LLM model overrides ───────────────────────────────────────────────────
    openai_model: str = Field(
        default="gpt-4o",
        description="OpenAI model identifier.",
    )
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-20241022",
        description="Anthropic model identifier.",
    )
    google_model: str = Field(
        default="gemini-1.5-pro",
        description="Google model identifier.",
    )
    kimi_model: str = Field(
        default="moonshot-v1-32k",
        description="Kimi / Moonshot model identifier.",
    )

    # ── External APIs ─────────────────────────────────────────────────────────
    pubmed_api_key: str = Field(
        default="",
        description="NCBI Entrez API key for higher PubMed rate limits.",
    )
    pubmed_email: str = Field(
        default="bioagent@example.com",
        description="Contact e-mail required by NCBI for API access.",
    )
    openfda_api_key: str = Field(
        default="",
        description="openFDA API key for elevated rate limits.",
    )

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/audit.db",
        description="SQLAlchemy async database URL for audit logging.",
    )

    # ── Agent behaviour ───────────────────────────────────────────────────────
    agent_confidence_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Minimum confidence score required before emitting a hypothesis.",
    )
    agent_total_timeout_seconds: int = Field(
        default=120,
        ge=1,
        description="Hard wall-clock timeout for a complete agent run (seconds).",
    )
    agent_entity_extraction_timeout: int = Field(
        default=10,
        ge=1,
        description="Timeout for the entity-extraction phase (seconds).",
    )
    agent_retrieval_timeout: int = Field(
        default=20,
        ge=1,
        description="Timeout for the knowledge-retrieval phase (seconds).",
    )
    agent_reasoning_timeout: int = Field(
        default=90,
        ge=1,
        description="Timeout for the LLM reasoning phase (seconds).",
    )

    # ── Knowledge base ────────────────────────────────────────────────────────
    kb_index_path: str = Field(
        default="./data/kb_index/",
        description="Filesystem path to the BM25 / vector knowledge-base index.",
    )

    # ── API server ────────────────────────────────────────────────────────────
    api_host: str = Field(
        default="0.0.0.0",
        description="Host address for the FastAPI server.",
    )
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="Port for the FastAPI server.",
    )
    log_level: str = Field(
        default="INFO",
        description="Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL.",
    )

    # ── Security ──────────────────────────────────────────────────────────────
    pii_hash_salt: str = Field(
        default="change-me-to-random-hex-32chars",
        description="HMAC salt used when hashing patient PII fields.",
    )

    # ── Evaluation ────────────────────────────────────────────────────────────
    medqa_data_path: str = Field(
        default="./data/medqa_usmle_test.jsonl",
        description="Path to MedQA USMLE test split for offline evaluation.",
    )
    drugbank_test_path: str = Field(
        default="./data/drugbank_test.json",
        description="Path to DrugBank test fixture for drug-interaction evaluation.",
    )
    eval_max_samples: int = Field(
        default=100,
        ge=1,
        description="Maximum number of samples to evaluate in a single eval run.",
    )


settings: Settings = Settings()
