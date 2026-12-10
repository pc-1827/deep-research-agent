"""Worker process: claims queued research jobs and runs the research graph.

uv run python -m app.worker.main
"""

import asyncio
import logging
import signal

from app.agents.research.graph import build_research_graph
from app.agents.services import build_services
from app.checkpoint import postgres_checkpointer
from app.config import get_settings
from app.worker import jobs
from app.worker.runner import run_research

log = logging.getLogger("worker")


async def main() -> None:
    settings = get_settings()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    log.info("loading local embedding/rerank models...")
    services = build_services()
    sem = asyncio.Semaphore(settings.worker_concurrency)
    running: set[asyncio.Task] = set()

    async with postgres_checkpointer() as saver:
        graph = build_research_graph(saver)
        log.info("worker ready (concurrency=%d)", settings.worker_concurrency)
        while not stop.is_set():
            await sem.acquire()
            try:
                rid = await jobs.claim_next(settings.worker_stale_after_s)
            except Exception:
                log.exception("claim failed")
                rid = None
            if rid is None:
                sem.release()
                try:
                    await asyncio.wait_for(stop.wait(), settings.worker_poll_s)
                except TimeoutError:
                    pass
                continue

            log.info("claimed research %s", rid)

            async def _run(rid=rid):
                try:
                    status = await run_research(graph, services, rid)
                    log.info("research %s -> %s", rid, status)
                finally:
                    sem.release()

            task = asyncio.create_task(_run())
            running.add(task)
            task.add_done_callback(running.discard)

        if running:
            # Safe to abandon: the job keeps status=running, its heartbeat goes stale and the next
            # worker reclaims it and resumes from the last LangGraph checkpoint.
            log.info("stopping: cancelling %d running job(s); they will resume later", len(running))
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main())
