"""Command line entry points.

uv run python -m app.cli check                       # verify DB, keys, local models
uv run python -m app.cli models                      # Gemini models your key can use
uv run python -m app.cli research "topic" --depth quick [-q "question" ...]
uv run python -m app.cli resume <research_id>
uv run python -m app.cli usage
"""

import argparse
import asyncio
import logging
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import DEPTH_PRESETS, REPO_ROOT, get_settings

REPORTS_DIR = REPO_ROOT / "reports"


class ConsoleEventSink:
    """Persist events (so the UI can follow along too) and echo them to the terminal."""

    def __init__(self, inner):
        self.inner = inner

    async def emit(self, research_id, type_, payload):
        await self.inner.emit(research_id, type_, payload)
        if type_ == "agent_log":
            print(f"  [{payload['agent']}] {payload['message']}")
        elif type_ == "search":
            print(f"    search: {payload['query']}")
        elif type_ == "sources":
            print(f"    +{len(payload['sources'])} new sources")
        elif type_ == "status":
            print(f"  status: {payload['status']} {payload.get('message', '')}")


async def _run(rid: str) -> int:
    from app.agents.research.graph import build_research_graph
    from app.agents.services import build_services
    from app.checkpoint import postgres_checkpointer
    from app.db.models import Report
    from app.db.session import session_scope
    from app.worker import jobs
    from app.worker.runner import run_research

    services = build_services()
    services.events = ConsoleEventSink(services.events)
    await jobs.set_status(rid, "running")
    async with postgres_checkpointer() as saver:
        status = await run_research(build_research_graph(saver), services, rid)
    print(f"\nFinal status: {status}")
    print(f"LLM calls this run: {services.llm.calls_by_model}")
    if status != "completed":
        print(f"Resume later with: uv run python -m app.cli resume {rid}")
        return 1
    async with session_scope() as s:
        import uuid

        report = await s.get(Report, uuid.UUID(rid))
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{rid}.md"
    path.write_text(report.markdown)
    print(f"Report written to {path}")
    return 0


async def cmd_research(args) -> int:
    from app.agents.planner.graph import PLAN_SYSTEM, PlanDraft
    from app.llm.router import SMART, LLMRouter
    from app.llm.usage import PgUsageStore
    from app.worker import jobs

    if args.questions:
        title, description, questions = args.topic, args.topic, args.questions
    else:
        print("Planning research questions...")
        plan = await LLMRouter(PgUsageStore()).structured(
            SMART,
            [SystemMessage(PLAN_SYSTEM), HumanMessage(f"Research request: {args.topic}")],
            PlanDraft,
        )
        title, description, questions = plan.title, plan.description, plan.questions
    questions = questions[: DEPTH_PRESETS[args.depth].max_questions]
    print(f"\n{title}\n{description}")
    for i, q in enumerate(questions, 1):
        print(f"  {i}. {q}")
    rid = await jobs.create_research(title, description, questions, args.depth)
    print(f"\nResearch id: {rid} (depth={args.depth})\n")
    return await _run(rid)


async def cmd_resume(args) -> int:
    from app.worker import jobs

    await jobs.requeue(args.research_id)
    return await _run(args.research_id)


async def cmd_usage(_args) -> int:
    from app.api.research import usage

    for row in await usage():
        flag = " EXHAUSTED" if row["exhausted"] else ""
        print(
            f"{row['model']:<32} {row['requests']:>5}/{row['rpd']} requests today  (rpm {row['rpm']}){flag}"
        )
    return 0


async def cmd_models(_args) -> int:
    s = get_settings()
    if not s.gemini_api_key:
        print("GEMINI_API_KEY is not set")
        return 1
    from google import genai

    client = genai.Client(api_key=s.gemini_api_key)
    configured = set(s.llm_fast_models + s.llm_smart_models)
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" not in actions:
            continue
        name = m.name.removeprefix("models/")
        mark = "  <- configured" if name in configured else ""
        print(f"{name}{mark}")
    return 0


async def cmd_check(_args) -> int:
    from sqlalchemy import text

    from app.db.session import get_engine

    s = get_settings()
    ok = True
    try:
        async with get_engine().connect() as c:
            v = await c.scalar(text("select extversion from pg_extension where extname='vector'"))
        print(f"[ok] Postgres reachable, pgvector {v}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[!!] Postgres: {e}")
    for name, val in (("GEMINI_API_KEY", s.gemini_api_key), ("EXA_API_KEY", s.exa_api_key)):
        print(f"[{'ok' if val else '!!'}] {name} {'set' if val else 'missing'}")
        ok &= bool(val)
    from app.rag.embeddings import get_embedder

    vec = await get_embedder().embed_query("hello")
    print(f"[ok] embedding model {s.embed_model} -> {len(vec)} dims")
    print(f"     fast models:  {', '.join(s.llm_fast_models)}")
    print(f"     smart models: {', '.join(s.llm_smart_models)}")
    return 0 if ok else 1


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("research", help="plan + run a research headless")
    r.add_argument("topic")
    r.add_argument("--depth", choices=list(DEPTH_PRESETS), default="quick")
    r.add_argument("-q", "--questions", action="append", help="skip planning; give questions")
    rs = sub.add_parser("resume", help="resume a failed/paused research")
    rs.add_argument("research_id")
    sub.add_parser("usage", help="today's LLM usage vs limits")
    sub.add_parser("models", help="list Gemini models available to your key")
    sub.add_parser("check", help="verify DB, keys and local models")
    args = p.parse_args()
    handler = {
        "research": cmd_research,
        "resume": cmd_resume,
        "usage": cmd_usage,
        "models": cmd_models,
        "check": cmd_check,
    }[args.cmd]
    sys.exit(asyncio.run(handler(args)))


if __name__ == "__main__":
    main()
