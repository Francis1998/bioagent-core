"""Async audit log persistence using SQLAlchemy Core (no ORM).

Each completed agent run is written to the ``audit_log`` table for
compliance, debugging, and evaluation.  The engine and connection factory
are created lazily on first use to avoid startup failures when the database
directory does not yet exist.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
    select,
)
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from bioagent.config import settings
from bioagent.logging_config import get_logger
from bioagent.models import ClinicalReasoning

logger = get_logger(__name__)

metadata: MetaData = MetaData()

audit_log: Table = Table(
    "audit_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", String(64), nullable=False, index=True),
    Column("inputs_hash", String(64), nullable=False),
    Column("query_text", Text, nullable=False),
    Column("state_reached", String(32), nullable=False),
    Column("escalated", Boolean, nullable=False, default=False),
    Column("overall_confidence", Float, nullable=True),
    Column("model_used", String(128), nullable=False, default=""),
    Column("wall_time_seconds", Float, nullable=True),
    Column("hypotheses_json", Text, nullable=True),
    Column("interactions_json", Text, nullable=True),
    Column("uncertainty_flags_json", Text, nullable=True),
    Column("entities_json", Text, nullable=True),
    Column(
        "created_at",
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    ),
)

_engine: AsyncEngine | None = None
_session_factory: Any = None


async def get_engine() -> AsyncEngine:
    """Lazily create the async database engine and ensure all tables exist.

    Creates the ``AsyncEngine``, runs ``CREATE TABLE IF NOT EXISTS`` for all
    tables registered in ``metadata``, and stores both the engine and a
    ``_session_factory`` (bound ``engine.connect``) in module globals.

    Returns:
        Configured ``AsyncEngine`` instance.
    """
    global _engine, _session_factory
    if _engine is None:
        _engine = create_async_engine(
            settings.database_url,
            echo=False,
            future=True,
        )
        async with _engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        _session_factory = _engine.connect
        logger.info("audit_db_initialised", url=settings.database_url)
    return _engine


async def persist_run(reasoning: ClinicalReasoning) -> None:
    """Persist a completed reasoning run to the audit log table.

    Silently logs errors rather than raising so that audit failures never
    interrupt the response path.

    Args:
        reasoning: Completed ClinicalReasoning output to store.
    """
    try:
        engine = await get_engine()
        row: dict[str, Any] = {
            "session_id": reasoning.session_id,
            "inputs_hash": reasoning.inputs_hash,
            "query_text": reasoning.query,
            "state_reached": reasoning.state_reached.value,
            "escalated": reasoning.escalated,
            "overall_confidence": reasoning.overall_confidence,
            "model_used": reasoning.model_used,
            "wall_time_seconds": reasoning.wall_time_seconds,
            "hypotheses_json": _serialize(
                [h.model_dump() for h in reasoning.ranked_hypotheses]
            ),
            "interactions_json": _serialize(
                [w.model_dump() for w in reasoning.drug_interactions_flagged]
            ),
            "uncertainty_flags_json": _serialize(reasoning.uncertainty_flags),
            "entities_json": _serialize(
                [e.model_dump() for e in reasoning.entities_extracted]
            ),
            "created_at": datetime.now(tz=timezone.utc),
        }
        async with engine.begin() as conn:
            await conn.execute(audit_log.insert().values(**row))
        logger.info("audit_run_persisted", session_id=reasoning.session_id)
    except Exception as exc:
        logger.error(
            "audit_persist_failed",
            session_id=reasoning.session_id,
            error=str(exc),
        )


async def fetch_run(session_id: str) -> dict[str, Any] | None:
    """Retrieve the most recent audit log entry for a session ID.

    Args:
        session_id: UUID trace identifier for the session.

    Returns:
        Audit log row as a plain dict, or None if not found or on error.
    """
    try:
        engine = await get_engine()
        stmt = (
            select(audit_log)
            .where(audit_log.c.session_id == session_id)
            .order_by(audit_log.c.id.desc())
            .limit(1)
        )
        async with engine.connect() as conn:
            result = await conn.execute(stmt)
            row = result.fetchone()
        if row is None:
            return None
        return dict(row._mapping)
    except Exception as exc:
        logger.error(
            "audit_fetch_failed",
            session_id=session_id,
            error=str(exc),
        )
        return None


async def get_recent_runs(limit: int = 20) -> list[dict[str, Any]]:
    """Retrieve the most recent audit log entries.

    Args:
        limit: Maximum number of rows to return (most recent first).

    Returns:
        List of audit log rows as plain dicts; empty list on error.
    """
    try:
        engine = await get_engine()
        stmt = (
            select(audit_log)
            .order_by(audit_log.c.id.desc())
            .limit(limit)
        )
        async with engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]
    except Exception as exc:
        logger.error("audit_get_recent_failed", error=str(exc))
        return []


async def count_escalations() -> int:
    """Count the total number of escalated runs in the audit log.

    Returns:
        Integer count of rows where ``escalated`` is ``True``, or 0 on error.
    """
    try:
        engine = await get_engine()
        from sqlalchemy import func as sa_func

        stmt = (
            select(sa_func.count())
            .select_from(audit_log)
            .where(audit_log.c.escalated.is_(True))
        )
        async with engine.connect() as conn:
            result = await conn.execute(stmt)
            count = result.scalar()
        return int(count or 0)
    except Exception as exc:
        logger.error("audit_count_escalations_failed", error=str(exc))
        return 0


def _serialize(obj: Any) -> str:
    """Serialise an object to a JSON string with a ``str`` fallback.

    Args:
        obj: Any serialisable (or partially serialisable) Python object.

    Returns:
        JSON string representation of the object.
    """
    try:
        return json.dumps(obj, default=str)
    except Exception:
        return json.dumps(str(obj))
