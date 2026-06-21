"""FastAPI application — POST /analyze, POST /drug-interactions, GET /health.

The lifespan hook wires all dependencies (extractor, retriever, reasoner,
router, enforcer) into a singleton ClinicalAgentStateMachine so every
request shares one fully-initialised agent without re-loading models.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from bioagent.agent.audit import persist_run
from bioagent.agent.state_machine import ClinicalAgentStateMachine
from bioagent.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DrugInteractionRequest,
    DrugInteractionResponse,
    HealthResponse,
)
from bioagent.config import settings
from bioagent.extraction.ner import EntityExtractor
from bioagent.llm.router import MedicalRouter
from bioagent.logging_config import configure_logging, get_logger
from bioagent.models import ClinicalQuery
from bioagent.reasoning.engine import ReasoningEngine
from bioagent.retrieval.drug_interaction import DrugInteractionClient
from bioagent.retrieval.local_kb import LocalKnowledgeBase, build_sample_index
from bioagent.retrieval.orchestrator import RetrievalOrchestrator
from bioagent.retrieval.pubmed import PubMedClient
from bioagent.safety.scope_enforcer import ScopeEnforcer

logger = get_logger(__name__)

_agent: ClinicalAgentStateMachine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise shared resources on startup; clean up on shutdown."""
    global _agent
    configure_logging(settings.log_level)
    logger.info("bioagent_startup", version="0.1.0")

    build_sample_index()

    extractor = EntityExtractor(use_fallback=True)
    retriever = RetrievalOrchestrator(
        pubmed=PubMedClient(),
        drug_client=DrugInteractionClient(),
        local_kb=LocalKnowledgeBase(),
    )
    reasoner = ReasoningEngine(timeout_seconds=settings.agent_reasoning_timeout)
    router = MedicalRouter.from_settings()
    enforcer = ScopeEnforcer()

    _agent = ClinicalAgentStateMachine(
        extractor=extractor,
        retriever=retriever,
        reasoner=reasoner,
        router=router,
        enforcer=enforcer,
        confidence_threshold=settings.agent_confidence_threshold,
    )

    logger.info("bioagent_ready")
    yield
    logger.info("bioagent_shutdown")


app = FastAPI(
    title="bioagent-core",
    description=(
        "Deterministic biomedical AI reasoning agent — multi-hop clinical reasoning, "
        "drug interaction detection, and safety-first agentic architecture. "
        "RESEARCH USE ONLY — NOT FDA-cleared."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _global_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a safe JSON error for all unhandled exceptions."""
    logger.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "internal_server_error"},
    )


@app.get("/health", response_model=HealthResponse, tags=["Ops"])
async def health() -> HealthResponse:
    """Readiness probe — returns status=ok and agent_ready flag.

    Returns:
        HealthResponse with status and timestamp.
    """
    return HealthResponse(status="ok", agent_ready=_agent is not None)


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Clinical Reasoning"])
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """Run a full clinical reasoning agent pass.

    Executes the INTAKE → ENTITY_EXTRACTION → KNOWLEDGE_RETRIEVAL →
    REASONING → SAFETY_CHECK → OUTPUT | ESCALATE state machine.

    Args:
        request: FHIR-compatible patient context with clinical query.

    Returns:
        Structured ClinicalReasoning with hypotheses, drug interactions,
        confidence scores, evidence chain, and mandatory disclaimer.

    Raises:
        HTTPException 503: Agent not ready.
        HTTPException 408: Total timeout exceeded.
        HTTPException 400: Scope violation.
    """
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not ready. Retry in a moment.",
        )

    start = time.monotonic()
    query = ClinicalQuery(
        patient_context=request.patient_context,
        query=request.query,
    )

    try:
        result = await asyncio.wait_for(
            _agent.run(query),
            timeout=settings.agent_total_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            detail=f"Exceeded {settings.agent_total_timeout_seconds}s hard timeout.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    task = asyncio.ensure_future(persist_run(result))
    task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

    return AnalyzeResponse(
        session_id=result.session_id,
        result=result,
        elapsed_seconds=round(time.monotonic() - start, 3),
    )


@app.post(
    "/drug-interactions",
    response_model=DrugInteractionResponse,
    tags=["Drug Safety"],
)
async def drug_interactions(request: DrugInteractionRequest) -> DrugInteractionResponse:
    """Check pairwise drug-drug interactions for a medication list.

    Only interactions confirmed by at least 2 independent data sources
    (RxNorm + OpenFDA) are returned as validated=True.

    Args:
        request: Medication list (minimum 2 entries).

    Returns:
        Validated interaction warnings with severity and mechanism.
    """
    client = DrugInteractionClient()
    try:
        warnings = await client.check_interactions(request.medications)
    except Exception as exc:
        logger.error("drug_interaction_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Drug interaction service temporarily unavailable.",
        ) from exc

    return DrugInteractionResponse(
        medications_checked=[m.name for m in request.medications],
        interactions_found=len(warnings),
        warnings=warnings,
        disclaimer=(
            "Drug interaction data is sourced from public APIs and has NOT been reviewed "
            "by a clinical pharmacist. Always verify before any clinical decision."
        ),
    )
