"""Test doubles: let the full agent graph run with no API keys and no database."""

import hashlib
import math
import re
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage

from app.agents.research.schemas import (
    Critique,
    EditorOutput,
    Outline,
    QuestionCoverage,
    SearchQueries,
    SectionSpec,
)
from app.agents.services import Services
from app.events.bus import MemoryEventSink
from app.rag.retriever import Retriever
from app.rag.types import RetrievedChunk, SearchResult, StoredSource

_TAG = re.compile(r"\[S(\d+)\]")
_WORD = re.compile(r"[a-z0-9]+")


def _all_text(messages) -> str:
    # skip system prompts: their citation examples ([S12]) are not evidence
    return "\n".join(str(m.content) for m in messages if m.type != "system")


class FakeLLM:
    """Implements the LLMRouter surface used by the agents, with canned but plausible outputs."""

    def __init__(self, follow_ups: list[str] | None = None, fail_on: set[str] | None = None):
        self.calls: list[str] = []
        self.follow_ups = follow_ups or []
        self.fail_on = fail_on or set()

    def _check(self, kind: str):
        self.calls.append(kind)
        if kind in self.fail_on:
            raise RuntimeError(f"injected failure in {kind}")

    async def structured(self, tier, messages, schema):
        self._check(schema.__name__)
        text = _all_text(messages)
        if schema is SearchQueries:
            q = re.search(r"Research question: (.+)", text).group(1)
            return SearchQueries(queries=[f"{q} overview", f"{q} statistics", f"{q} analysis"])
        if schema is Critique:
            ids = re.findall(r"### \[(q[\w]+)\]", text)
            return Critique(
                coverage=[QuestionCoverage(question_id=i, score=4, note="ok") for i in ids],
                gaps=["missing x"] if self.follow_ups else [],
                follow_up_questions=self.follow_ups,
                ready_for_report=not self.follow_ups,
            )
        if schema is Outline:
            ids = re.findall(r"^(q\w+): ", text, re.M)
            return Outline(
                sections=[
                    SectionSpec(
                        title="Background",
                        goal="explain background",
                        retrieval_queries=["background"],
                        question_ids=ids[:1],
                    ),
                    SectionSpec(
                        title="Analysis",
                        goal="analyse evidence",
                        retrieval_queries=["analysis"],
                        question_ids=ids[1:],
                    ),
                ]
            )
        if schema is EditorOutput:
            tags = _TAG.findall(text)
            cite = f"[S{tags[0]}]" if tags else ""
            return EditorOutput(
                title="Fake Report",
                executive_summary=f"Summary {cite}.",
                introduction="Intro.",
                key_findings=[f"Finding one {cite}", "Finding two [S99999]"],  # 99999 is invalid
                conclusion="Done.",
            )
        raise AssertionError(f"unexpected schema {schema}")

    async def text(self, tier, messages):
        self._check("text")
        tags = list(dict.fromkeys(_TAG.findall(_all_text(messages))))[:2]
        cites = "".join(f"[S{t}]" for t in tags)
        return f"- A grounded fact {cites}.\n- An invented one [S424242]."

    async def with_tools(self, tier, messages, tools):
        self._check("with_tools")
        if not any(getattr(m, "tool_calls", None) for m in messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_knowledge_base", "args": {"query": "gaps"}, "id": "c1"}
                ],
            )
        return AIMessage(content="Coverage is decent.")


class FakeSearch:
    def __init__(self):
        self.queries: list[str] = []

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        self.queries.append(query)
        base = query.split()[0].lower()
        return [
            SearchResult(
                url=f"https://example.com/{base}/{i}",  # repeats across queries -> exercises dedup
                title=f"{base} page {i}",
                text=(
                    f"{query}. " * 20
                    + f"Detailed analysis and background about {base} number {i}. "
                )
                * 5,
                highlights=[f"highlight {i}"],
            )
            for i in range(num_results)
        ]


class FakeEmbedder:
    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in _WORD.findall(text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    async def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    async def embed_query(self, text):
        return self._vec(text)


@dataclass
class MemoryStore:
    sources: dict[int, tuple[str, StoredSource]] = field(default_factory=dict)
    chunks: list[tuple[str, int, str, list[float]]] = field(default_factory=list)
    searches: dict[str, int] = field(default_factory=dict)
    cache: dict[str, dict] = field(default_factory=dict)
    reports: dict[str, tuple[str, list]] = field(default_factory=dict)
    _next: int = 1

    async def add_sources(self, research_id, results, query):
        seen = {s.url for rid, s in self.sources.values() if rid == research_id}
        new = []
        for r in results:
            if r.url in seen:
                continue
            seen.add(r.url)
            s = StoredSource(id=self._next, url=r.url, title=r.title, snippet=r.text[:50])
            self.sources[self._next] = (research_id, s)
            self._next += 1
            new.append(s)
        return new

    async def add_chunks(self, research_id, source_id, chunks, vectors):
        self.chunks += [
            (research_id, source_id, c, v) for c, v in zip(chunks, vectors, strict=True)
        ]
        return len(chunks)

    async def hybrid_search(self, research_id, query, query_vec, k):
        scored = []
        for i, (rid, sid, content, vec) in enumerate(self.chunks):
            if rid == research_id:
                score = sum(a * b for a, b in zip(vec, query_vec, strict=True))
                src = self.sources[sid][1]
                scored.append(RetrievedChunk(i, sid, content, src.url, src.title, score))
        return sorted(scored, key=lambda c: -c.score)[:k]

    async def get_sources(self, research_id):
        return [s for rid, s in self.sources.values() if rid == research_id]

    async def try_consume_searches(self, research_id, n, budget):
        used = self.searches.get(research_id, 0)
        if used + n > budget:
            return False
        self.searches[research_id] = used + n
        return True

    async def cache_get(self, key):
        return self.cache.get(key)

    async def cache_put(self, key, value):
        self.cache[key] = value

    async def save_report(self, research_id, markdown, sources):
        self.reports[research_id] = (markdown, sources)


def fake_services(llm: FakeLLM | None = None) -> Services:
    store = MemoryStore()
    embedder = FakeEmbedder()
    return Services(
        llm=llm or FakeLLM(),  # type: ignore[arg-type]
        search=FakeSearch(),
        store=store,  # type: ignore[arg-type]
        embedder=embedder,
        retriever=Retriever(store, embedder, None),  # type: ignore[arg-type]
        events=MemoryEventSink(),
    )
