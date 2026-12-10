"""Research event stream.

Events are rows in `research_events` (so a refreshed browser can replay them) and each insert
also fires `pg_notify`, which the SSE endpoint LISTENs on. Works across api/worker processes.
"""

import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any, Protocol

import psycopg
from sqlalchemy import select, text

from app.config import get_settings
from app.db.models import ResearchEvent
from app.db.session import session_scope

log = logging.getLogger(__name__)
CHANNEL = "research_events"


class EventType:
    STATUS = "status"  # {"status": ..., "message": ...}
    TIMELINE = "timeline"  # {"items": [{id, text, kind, status}]}
    SEARCH = "search"  # {"query", "question_id"}
    SOURCES = "sources"  # {"sources": [{id, url, title, favicon, snippet}]}
    AGENT_LOG = "agent_log"  # {"agent", "message"}
    REPORT_READY = "report_ready"
    ERROR = "error"


class EventSink(Protocol):
    async def emit(self, research_id: str, type_: str, payload: dict[str, Any]) -> None: ...


class PgEventSink:
    async def emit(self, research_id: str, type_: str, payload: dict[str, Any]) -> None:
        async with session_scope() as s:
            row = ResearchEvent(research_id=uuid.UUID(research_id), type=type_, payload=payload)
            s.add(row)
            await s.flush()
            await s.execute(
                text("SELECT pg_notify(:ch, :msg)"),
                {"ch": CHANNEL, "msg": f"{research_id}:{row.id}"},
            )


class MemoryEventSink:
    def __init__(self):
        self.events: list[tuple[str, str, dict]] = []

    async def emit(self, research_id: str, type_: str, payload: dict[str, Any]) -> None:
        self.events.append((research_id, type_, payload))


def event_dict(ev: ResearchEvent) -> dict:
    return {
        "id": ev.id,
        "type": ev.type,
        "payload": ev.payload,
        "created_at": ev.created_at.isoformat(),
    }


async def fetch_events(research_id: str, after_id: int = 0, limit: int = 500) -> list[dict]:
    async with session_scope() as s:
        rows = (
            await s.execute(
                select(ResearchEvent)
                .where(
                    ResearchEvent.research_id == uuid.UUID(research_id), ResearchEvent.id > after_id
                )
                .order_by(ResearchEvent.id)
                .limit(limit)
            )
        ).scalars()
        return [event_dict(r) for r in rows]


async def stream_events(
    research_id: str, after_id: int = 0, idle_timeout: float = 15.0
) -> AsyncIterator[dict | None]:
    """Replay stored events after `after_id`, then follow live ones via LISTEN/NOTIFY.

    Yields None every `idle_timeout` seconds without events (caller sends a keep-alive / checks
    for client disconnect).
    """
    last = after_id
    conn = await psycopg.AsyncConnection.connect(get_settings().psycopg_url, autocommit=True)
    try:
        await conn.execute(f"LISTEN {CHANNEL}")
        # replay after LISTEN so nothing emitted in between is lost
        for ev in await fetch_events(research_id, last):
            last = ev["id"]
            yield ev
        while True:
            got_any = False
            # the generator ends after `timeout` seconds without a notification
            async for note in conn.notifies(timeout=idle_timeout):
                rid, _, _ = note.payload.partition(":")
                if rid != research_id:
                    continue
                got_any = True
                for ev in await fetch_events(research_id, last):
                    last = ev["id"]
                    yield ev
            if not got_any:
                yield None
    finally:
        await conn.close()
