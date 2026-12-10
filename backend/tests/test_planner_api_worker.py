"""Planner HITL flow through the HTTP API, and worker runs on real Postgres/pgvector/checkpointer.

Only Gemini and Exa are faked.
"""

import uuid

import httpx
import pytest
from sqlalchemy import delete, text

from app.agents.planner.graph import ClarifyResult, PlanDraft, PlannerDeps
from app.agents.research.graph import build_research_graph
from app.agents.services import Services
from app.checkpoint import postgres_checkpointer
from app.db.models import Report, Research
from app.db.session import get_engine, session_scope
from app.events.bus import PgEventSink, fetch_events
from app.llm.router import QuotaExhausted
from app.rag.retriever import Retriever
from app.rag.store import PgStore
from app.worker import jobs
from app.worker.runner import run_research
from tests.fakes import FakeEmbedder, FakeLLM, FakeSearch

pytestmark = pytest.mark.db


@pytest.fixture(scope="module", autouse=True)
async def _require_db():
    try:
        async with get_engine().connect() as c:
            await c.execute(text("select 1"))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")


class PlannerLLM:
    def __init__(self):
        self.calls = []

    async def structured(self, tier, messages, schema):
        self.calls.append(schema.__name__)
        text_ = messages[-1].content
        if schema is ClarifyResult:
            if "hello" in text_.lower():
                return ClarifyResult(is_research_topic=False, message="What topic?", questions=[])
            return ClarifyResult(
                is_research_topic=True, message="A few questions:", questions=["Goal?", "Scope?"]
            )
        if schema is PlanDraft:
            extra = " (revised)" if "feedback" in text_ else ""
            return PlanDraft(
                title="Solid-state batteries" + extra,
                description="desc",
                questions=["Q1?", "Q2?", "Q3?", "Q4?"],
            )
        raise AssertionError(schema)


@pytest.fixture
async def client():
    from app.main import app

    created: list[str] = []

    async def create_research(title, description, questions, depth):
        rid = await jobs.create_research(title, description, questions, depth)
        created.append(rid)
        return rid

    async with app.router.lifespan_context(app):
        llm = PlannerLLM()
        app.state.planner_deps = PlannerDeps(llm=llm, create_research=create_research)  # type: ignore[arg-type]
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            c.llm = llm  # type: ignore[attr-defined]
            yield c
    async with session_scope() as s:
        for rid in created:
            await s.execute(delete(Research).where(Research.id == uuid.UUID(rid)))


async def test_planner_flow_over_http(client):
    r = (await client.post("/api/planner/sessions", json={"query": "hello there"})).json()
    assert r["stage"] == "redirect"
    sid = r["session_id"]

    r = (
        await client.post(
            f"/api/planner/sessions/{sid}/answer", json={"answers": "solid-state batteries"}
        )
    ).json()
    assert r["stage"] == "clarify" and r["questions"] == ["Goal?", "Scope?"]

    # session state survives "reconnects": it lives in the checkpointer
    assert (await client.get(f"/api/planner/sessions/{sid}")).json()["stage"] == "clarify"

    r = (
        await client.post(f"/api/planner/sessions/{sid}/answer", json={"answers": "EVs, 2024+"})
    ).json()
    assert r["stage"] == "review" and r["plan"]["title"] == "Solid-state batteries"

    r = (
        await client.post(f"/api/planner/sessions/{sid}/revise", json={"feedback": "more on cost"})
    ).json()
    assert r["plan"]["title"].endswith("(revised)")

    # wrong-stage calls are rejected
    assert (
        await client.post(f"/api/planner/sessions/{sid}/answer", json={"answers": "x"})
    ).status_code == 409

    r = (
        await client.post(
            f"/api/planner/sessions/{sid}/approve",
            json={"depth": "quick", "plan": {"questions": ["A?", "B?", "C?", "D?", "E?"]}},
        )
    ).json()
    assert r["stage"] == "started"
    rid = r["research_id"]

    detail = (await client.get(f"/api/research/{rid}")).json()
    assert detail["status"] == "queued" and detail["depth"] == "quick"
    assert detail["plan"]["questions"] == ["A?", "B?", "C?"]  # trimmed to quick preset (3)
    assert client.llm.calls == ["ClarifyResult", "ClarifyResult", "PlanDraft", "PlanDraft"]
    assert any(x["id"] == rid for x in (await client.get("/api/research")).json())
    assert (await client.get(f"/api/research/{rid}/report")).status_code == 404


class Embed384(FakeEmbedder):
    dim = 384


def _services(llm) -> Services:
    store, emb = PgStore(), Embed384()
    return Services(
        llm=llm,
        search=FakeSearch(),
        store=store,
        embedder=emb,
        retriever=Retriever(store, emb, None),
        events=PgEventSink(),
    )  # type: ignore[arg-type]


class QuotaLLM(FakeLLM):
    """Runs out of quota at the editor step the first time."""

    def __init__(self):
        super().__init__()
        self.tripped = False

    async def structured(self, tier, messages, schema):
        if schema.__name__ == "EditorOutput" and not self.tripped:
            self.tripped = True
            raise QuotaExhausted("all smart models exhausted")
        return await super().structured(tier, messages, schema)


async def test_worker_pauses_on_quota_and_resumes_to_completion():
    rid = await jobs.create_research("Topic", "A test topic", ["What is A?", "Why B?"], "quick")
    try:
        async with session_scope() as s:  # simulate the worker having claimed it
            await s.execute(text("UPDATE research SET status='running' WHERE id=:id"), {"id": rid})

        llm = QuotaLLM()
        async with postgres_checkpointer() as saver:
            graph = build_research_graph(saver)
            status = await run_research(graph, _services(llm), rid)
            assert status == "paused_quota"
            async with session_scope() as s:
                r = await s.get(Research, uuid.UUID(rid))
                assert r.status == "paused_quota" and r.paused_until is not None

            assert await jobs.requeue(rid)
            searches_before = len(llm.calls)
            status = await run_research(graph, _services(llm), rid)
            assert status == "completed"
            assert llm.calls[searches_before:] == ["EditorOutput"]  # only the paused step re-ran

        async with session_scope() as s:
            r = await s.get(Research, uuid.UUID(rid))
            rep = await s.get(Report, uuid.UUID(rid))
            assert r.status == "completed" and r.completed_at is not None
            assert rep.markdown.startswith("# Fake Report") and rep.sources
            assert "## Sources" in rep.markdown

        types = [e["type"] for e in await fetch_events(rid)]
        assert "report_ready" in types and "sources" in types
        statuses = [
            e["payload"]["status"] for e in await fetch_events(rid) if e["type"] == "status"
        ]
        assert (
            statuses[0] == "queued" and "paused_quota" in statuses and statuses[-1] == "completed"
        )
    finally:
        async with postgres_checkpointer() as saver:
            await saver.adelete_thread(rid)
        async with session_scope() as s:
            await s.execute(delete(Research).where(Research.id == uuid.UUID(rid)))
