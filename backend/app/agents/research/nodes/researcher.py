"""Researcher agent: one instance per research question, run in parallel via Send.

generate queries (LLM) -> web search (Exa) -> ingest (chunk + embed + pgvector, awaited)
-> hybrid retrieve + rerank -> extract cited findings (LLM)
"""

import logging
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agents.research import prompts
from app.agents.research.citations import cited_ids, strip_invalid
from app.agents.research.nodes.common import agent_log, question_item, timeline
from app.agents.research.schemas import SearchQueries
from app.agents.research.state import Finding, ResearcherInput
from app.agents.services import Services, services_from
from app.config import DEPTH_PRESETS
from app.events.bus import EventType
from app.llm.router import FAST
from app.rag.chunking import chunk_text
from app.rag.retriever import format_context
from app.rag.types import SearchResult, StoredSource

log = logging.getLogger(__name__)
AGENT = "Researcher"


async def researcher(inp: ResearcherInput, config: RunnableConfig) -> dict:
    svc = services_from(config)
    rid, q = inp["research_id"], inp["question"]
    preset = DEPTH_PRESETS[inp["depth"]]

    await timeline(svc, rid, question_item(q, "in_progress"))
    await agent_log(svc, rid, AGENT, f"Investigating: {q['text']}")

    queries = await _generate_queries(svc, inp, preset.queries_per_question)
    new_sources = 0
    for query in queries:
        if not await svc.store.try_consume_searches(rid, 1, preset.max_searches):
            await agent_log(
                svc, rid, AGENT, "Search budget for this run reached; using what we have."
            )
            break
        new_sources += await _search_and_ingest(svc, rid, q["id"], query, preset.results_per_query)

    hits = await svc.retriever.search(rid, q["text"], top_n=8)
    if hits:
        messages = [
            SystemMessage(prompts.EXTRACTOR_SYSTEM.format(citation_rules=prompts.CITATION_RULES)),
            HumanMessage(
                prompts.EXTRACTOR_USER.format(
                    title=inp["title"], question=q["text"], context=format_context(hits)
                )
            ),
        ]
        summary = await svc.llm.text(FAST, messages)
        summary = strip_invalid(summary, {h.source_id for h in hits})
    else:
        summary = "_No relevant evidence was found for this question._"

    finding: Finding = {
        "question_id": q["id"],
        "question": q["text"],
        "summary": summary,
        "source_ids": cited_ids(summary),
    }
    await timeline(svc, rid, question_item(q, "done"))
    await agent_log(
        svc,
        rid,
        AGENT,
        f"Done: {q['text']} ({new_sources} new sources, {len(finding['source_ids'])} cited)",
    )
    return {"findings": [finding], "questions": [{**q, "status": "done"}]}


async def _generate_queries(svc: Services, inp: ResearcherInput, n: int) -> list[str]:
    messages = [
        SystemMessage(prompts.QUERY_GEN_SYSTEM.format(today=date.today().isoformat())),
        HumanMessage(
            prompts.QUERY_GEN_USER.format(
                title=inp["title"],
                description=inp["description"],
                question=inp["question"]["text"],
                n=n,
            )
        ),
    ]
    out = await svc.llm.structured(FAST, messages, SearchQueries)
    queries = list(dict.fromkeys(q.strip() for q in out.queries if q.strip()))[:n]
    return queries or [inp["question"]["text"]]


async def _search_and_ingest(svc: Services, rid: str, qid: str, query: str, num: int) -> int:
    await svc.events.emit(rid, EventType.SEARCH, {"query": query, "question_id": qid})
    results = await svc.search.search(query, num)
    by_url: dict[str, SearchResult] = {r.url: r for r in results if r.text.strip()}
    new: list[StoredSource] = await svc.store.add_sources(rid, list(by_url.values()), query)
    if new:
        await svc.events.emit(
            rid,
            EventType.SOURCES,
            {
                "question_id": qid,
                "sources": [
                    {
                        "id": s.id,
                        "url": s.url,
                        "title": s.title,
                        "favicon": s.favicon,
                        "snippet": s.snippet,
                    }
                    for s in new
                ],
            },
        )
    for src in new:
        chunks = chunk_text(by_url[src.url].text)
        vectors = await svc.embedder.embed_documents(chunks)
        await svc.store.add_chunks(rid, src.id, chunks, vectors)
    log.info("[%s] %r -> %d results, %d new", rid, query, len(results), len(new))
    return len(new)
