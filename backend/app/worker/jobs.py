"""Postgres-backed job queue: the `research` table *is* the queue.

Claiming uses SELECT ... FOR UPDATE SKIP LOCKED, so any number of worker processes can run.
A running job whose heartbeat goes stale (worker crashed) is reclaimed and resumed from its
LangGraph checkpoint; quota-paused jobs are retried after `paused_until`.
"""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, text, update

from app.db.models import Research, ResearchStatus
from app.db.session import session_scope
from app.events.bus import EventType, PgEventSink

_CLAIM_SQL = text(
    """
UPDATE research SET status = 'running',
                    started_at = COALESCE(started_at, now()),
                    heartbeat_at = now(),
                    paused_until = NULL,
                    error = NULL
WHERE id = (
    SELECT id FROM research
    WHERE status = 'queued'
       OR (status = 'running' AND heartbeat_at < now() - make_interval(secs => :stale))
       OR (status = 'paused_quota' AND paused_until IS NOT NULL AND paused_until <= now())
    ORDER BY created_at
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING id
"""
)


async def create_research(title: str, description: str, questions: list[str], depth: str) -> str:
    rid = uuid.uuid4()
    async with session_scope() as s:
        s.add(
            Research(
                id=rid,
                title=title,
                description=description,
                depth=depth,
                plan={"questions": questions},
                status=ResearchStatus.QUEUED,
            )
        )
    await PgEventSink().emit(str(rid), EventType.STATUS, {"status": ResearchStatus.QUEUED})
    return str(rid)


async def claim_next(stale_after_s: int) -> str | None:
    async with session_scope() as s:
        row = (await s.execute(_CLAIM_SQL, {"stale": stale_after_s})).first()
        return str(row.id) if row else None


async def heartbeat(rid: str) -> None:
    async with session_scope() as s:
        await s.execute(
            update(Research)
            .where(Research.id == uuid.UUID(rid))
            .values(heartbeat_at=datetime.now(UTC))
        )


async def set_status(
    rid: str, status: str, error: str | None = None, paused_for_minutes: int | None = None
) -> None:
    values: dict = {"status": status, "error": error}
    if status == ResearchStatus.RUNNING:
        values["started_at"] = func.coalesce(Research.started_at, func.now())
    if paused_for_minutes is not None:
        values["paused_until"] = datetime.now(UTC) + timedelta(minutes=paused_for_minutes)
    async with session_scope() as s:
        await s.execute(update(Research).where(Research.id == uuid.UUID(rid)).values(**values))
    payload = {"status": status}
    if error:
        payload["message"] = error
    await PgEventSink().emit(rid, EventType.STATUS, payload)


async def requeue(rid: str) -> bool:
    """Manual resume of a failed or quota-paused run."""
    async with session_scope() as s:
        res = await s.execute(
            update(Research)
            .where(
                Research.id == uuid.UUID(rid),
                Research.status.in_([ResearchStatus.FAILED, ResearchStatus.PAUSED_QUOTA]),
            )
            .values(status=ResearchStatus.QUEUED, paused_until=None)
        )
        ok = res.rowcount == 1
    if ok:
        await PgEventSink().emit(rid, EventType.STATUS, {"status": ResearchStatus.QUEUED})
    return ok
