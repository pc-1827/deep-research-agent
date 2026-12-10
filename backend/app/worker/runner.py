"""Run (or resume) one research job through the research graph, with status bookkeeping."""

import asyncio
import contextlib
import logging
import uuid

from app.agents.research.graph import initial_state
from app.agents.services import Services
from app.config import get_settings
from app.db.models import Research, ResearchStatus
from app.db.session import session_scope
from app.events.bus import EventType
from app.llm.router import MissingApiKey, QuotaExhausted
from app.search.exa import SearchCreditsExhausted, SearchUnavailable
from app.worker import jobs

log = logging.getLogger(__name__)


async def run_research(graph, services: Services, rid: str) -> str:
    """Returns the final status. Safe to call repeatedly: it resumes from the last checkpoint."""
    settings = get_settings()
    config = {
        "configurable": {"thread_id": rid, "services": services},
        "max_concurrency": settings.graph_max_concurrency,
        "recursion_limit": 100,
    }
    async with session_scope() as s:
        research = await s.get(Research, uuid.UUID(rid))
        if research is None:
            raise ValueError(f"research {rid} not found")
        init = initial_state(
            rid, research.title, research.description, research.depth, research.plan["questions"]
        )

    snapshot = await graph.aget_state(config)
    if snapshot.values and not snapshot.next:
        log.info("[%s] graph already finished", rid)
        return ResearchStatus.COMPLETED
    graph_input = None if snapshot.next else init  # None = resume from checkpoint
    if graph_input is None:
        await services.events.emit(
            rid,
            EventType.AGENT_LOG,
            {"agent": "System", "message": "Resuming from the last checkpoint..."},
        )

    beat = asyncio.create_task(_heartbeat_loop(rid))
    try:
        await graph.ainvoke(graph_input, config)
        return ResearchStatus.COMPLETED  # finalize node stored the report + status
    except (QuotaExhausted, SearchCreditsExhausted) as e:
        minutes = settings.quota_retry_minutes
        msg = f"{e}. Retrying automatically in {minutes} min."
        log.warning("[%s] %s", rid, msg)
        await jobs.set_status(rid, ResearchStatus.PAUSED_QUOTA, msg, paused_for_minutes=minutes)
        return ResearchStatus.PAUSED_QUOTA
    except (MissingApiKey, SearchUnavailable) as e:
        await jobs.set_status(rid, ResearchStatus.FAILED, str(e))
        return ResearchStatus.FAILED
    except Exception as e:
        log.exception("[%s] research failed", rid)
        await jobs.set_status(rid, ResearchStatus.FAILED, f"{type(e).__name__}: {e}")
        await services.events.emit(rid, EventType.ERROR, {"message": str(e)})
        return ResearchStatus.FAILED
    finally:
        beat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await beat


async def _heartbeat_loop(rid: str) -> None:
    interval = max(get_settings().worker_stale_after_s // 4, 5)
    while True:
        await jobs.heartbeat(rid)
        await asyncio.sleep(interval)
