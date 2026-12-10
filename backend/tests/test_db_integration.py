"""Integration tests against the docker Postgres+pgvector (`docker compose up -d db`)."""

import asyncio
import uuid

import pytest
from sqlalchemy import delete, text

from app.db.models import LlmUsage, Research
from app.db.session import get_engine, session_scope
from app.events.bus import PgEventSink, stream_events
from app.llm.usage import PgUsageStore
from app.rag.store import PgStore
from app.rag.types import SearchResult
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.db


@pytest.fixture(scope="module", autouse=True)
async def _require_db():
    try:
        async with get_engine().connect() as c:
            await c.execute(text("select 1"))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")


@pytest.fixture
async def research_id():
    rid = uuid.uuid4()
    async with session_scope() as s:
        s.add(
            Research(
                id=rid,
                title="t",
                description="d",
                depth="quick",
                plan={"questions": []},
                status="running",
            )
        )
    yield str(rid)
    async with session_scope() as s:
        await s.execute(delete(Research).where(Research.id == rid))


class Embed384(FakeEmbedder):
    dim = 384


async def test_sources_dedupe_and_hybrid_search(research_id):
    store, emb = PgStore(), Embed384()
    results = [
        SearchResult(url="https://pg.example/vec", title="pgvector", text="x"),
        SearchResult(url="https://fruit.example/banana", title="bananas", text="y"),
    ]
    new = await store.add_sources(research_id, results, "q")
    assert len(new) == 2
    again = await store.add_sources(
        research_id, results + [SearchResult(url="https://n.example")], "q2"
    )
    assert [s.url for s in again] == ["https://n.example"]  # existing urls skipped

    docs = {
        new[0].id: [
            "pgvector adds vector similarity search and HNSW indexes to Postgres databases"
        ],
        new[1].id: ["bananas are a fruit rich in potassium and grown in tropical regions"],
    }
    for sid, chunks in docs.items():
        await store.add_chunks(research_id, sid, chunks, await emb.embed_documents(chunks))

    q = "vector similarity search in postgres"
    hits = await store.hybrid_search(research_id, q, await emb.embed_query(q), k=5)
    assert hits[0].source_id == new[0].id
    assert hits[0].score > hits[-1].score
    # other research ids never leak in
    other = await store.hybrid_search(str(uuid.uuid4()), q, await emb.embed_query(q), k=5)
    assert other == []


async def test_search_budget_is_atomic(research_id):
    store = PgStore()
    results = await asyncio.gather(
        *(store.try_consume_searches(research_id, 1, 3) for _ in range(6))
    )
    assert sum(results) == 3


async def test_search_cache_roundtrip():
    store = PgStore()
    key = uuid.uuid4().hex
    assert await store.cache_get(key) is None
    await store.cache_put(key, {"results": [1]})
    assert await store.cache_get(key) == {"results": [1]}


async def test_usage_counter_and_exhaustion():
    usage, model = PgUsageStore(), f"test-{uuid.uuid4().hex[:8]}"
    await usage.record(model, 10, 5)
    await usage.record(model, 1, 1)
    assert await usage.get(model) == (2, False)
    await usage.mark_exhausted(model)
    assert await usage.get(model) == (2, True)
    async with session_scope() as s:
        await s.execute(delete(LlmUsage).where(LlmUsage.model == model))


async def test_save_report_marks_completed(research_id):
    await PgStore().save_report(research_id, "# R", [{"n": 1}])
    async with session_scope() as s:
        r = await s.get(Research, uuid.UUID(research_id))
        assert r.status == "completed" and r.completed_at is not None


async def test_event_stream_replays_then_follows_live(research_id):
    sink = PgEventSink()
    await sink.emit(research_id, "status", {"n": 1})
    got: list[dict] = []

    async def consume():
        async for ev in stream_events(research_id, idle_timeout=0.5):
            if ev is not None:
                got.append(ev)
            if len(got) == 3:
                return

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.5)
    await sink.emit(research_id, "agent_log", {"n": 2})
    await sink.emit(research_id, "agent_log", {"n": 3})
    await asyncio.wait_for(task, 10)
    assert [e["payload"]["n"] for e in got] == [1, 2, 3]
    assert got[0]["id"] < got[1]["id"] < got[2]["id"]
