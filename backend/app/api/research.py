"""Research runs: listing, details, report, live event stream (SSE), resume, delete."""

import json
import uuid

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import delete, func, select
from sse_starlette.sse import EventSourceResponse

from app.config import get_settings
from app.db.models import LlmUsage, Report, Research, Source
from app.db.session import session_scope
from app.events.bus import stream_events
from app.llm.usage import today
from app.worker import jobs

router = APIRouter(prefix="/api", tags=["research"])


def _uuid(rid: str) -> uuid.UUID:
    try:
        return uuid.UUID(rid)
    except ValueError as e:
        raise HTTPException(404, "research not found") from e


def _iso(dt):
    return dt.isoformat() if dt else None


def _summary(r: Research) -> dict:
    return {
        "id": str(r.id),
        "title": r.title,
        "description": r.description,
        "depth": r.depth,
        "status": r.status,
        "error": r.error,
        "search_count": r.search_count,
        "created_at": _iso(r.created_at),
        "started_at": _iso(r.started_at),
        "completed_at": _iso(r.completed_at),
        "paused_until": _iso(r.paused_until),
    }


@router.get("/research")
async def list_research(limit: int = 50, offset: int = 0):
    async with session_scope() as s:
        rows = (
            await s.execute(
                select(Research).order_by(Research.created_at.desc()).limit(limit).offset(offset)
            )
        ).scalars()
        return [_summary(r) for r in rows]


@router.get("/research/{rid}")
async def get_research(rid: str):
    async with session_scope() as s:
        r = await s.get(Research, _uuid(rid))
        if r is None:
            raise HTTPException(404, "research not found")
        count = await s.scalar(
            select(func.count()).select_from(Source).where(Source.research_id == r.id)
        )
        return {**_summary(r), "plan": r.plan, "source_count": count}


@router.get("/research/{rid}/report")
async def get_report(rid: str):
    async with session_scope() as s:
        rep = await s.get(Report, _uuid(rid))
        if rep is None:
            raise HTTPException(404, "report not ready")
        return {
            "markdown": rep.markdown,
            "sources": rep.sources,
            "created_at": _iso(rep.created_at),
        }


@router.get("/research/{rid}/events")
async def research_events(rid: str, request: Request, after: int = 0):
    """Server-sent events: replays stored events after `after` / Last-Event-ID, then live ones."""
    _uuid(rid)
    last_id = request.headers.get("last-event-id")
    start = int(last_id) if last_id and last_id.isdigit() else after

    async def gen():
        async for ev in stream_events(rid, start):
            if await request.is_disconnected():
                break
            if ev is None:
                continue  # idle tick; sse-starlette sends its own keep-alive pings
            yield {"id": str(ev["id"]), "event": ev["type"], "data": json.dumps(ev)}

    return EventSourceResponse(gen(), ping=15)


@router.post("/research/{rid}/resume")
async def resume(rid: str):
    if not await jobs.requeue(str(_uuid(rid))):
        raise HTTPException(409, "only failed or paused research can be resumed")
    return {"status": "queued"}


@router.delete("/research/{rid}")
async def delete_research(rid: str, request: Request):
    uid = _uuid(rid)
    async with session_scope() as s:
        res = await s.execute(delete(Research).where(Research.id == uid))
        if res.rowcount == 0:
            raise HTTPException(404, "research not found")
    await request.app.state.checkpointer.adelete_thread(str(uid))
    return {"deleted": True}


@router.get("/usage")
async def usage():
    """Today's LLM usage against the configured per-model limits."""
    settings = get_settings()
    async with session_scope() as s:
        result = await s.execute(select(LlmUsage).where(LlmUsage.day == today()))
        rows = {u.model: u for u in result.scalars()}
    out = []
    for m in dict.fromkeys(settings.llm_fast_models + settings.llm_smart_models):
        u = rows.get(m)
        out.append(
            {
                "model": m,
                "requests": u.requests if u else 0,
                "exhausted": u.exhausted if u else False,
                "rpd": settings.limit_for(m).rpd,
                "rpm": settings.limit_for(m).rpm,
                "fast": m in settings.llm_fast_models,
                "smart": m in settings.llm_smart_models,
            }
        )
    return out
