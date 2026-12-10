"""End-to-end research graph runs with fake LLM/search/store (no keys, no DB)."""

import re

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.research.graph import build_research_graph, initial_state
from tests.fakes import FakeLLM, fake_services

RID = "00000000-0000-0000-0000-000000000001"


def _config(svc, thread="t1"):
    return {"configurable": {"thread_id": thread, "services": svc}, "max_concurrency": 3}


def _state(depth="standard", questions=("What is A?", "Why does B matter?")):
    return initial_state(RID, "Topic", "A test topic", depth, list(questions))


async def test_full_run_produces_cited_report():
    llm = FakeLLM(follow_ups=["What about C?"])
    svc = fake_services(llm)
    graph = build_research_graph(InMemorySaver())

    final = await graph.ainvoke(_state(), _config(svc))

    # gap loop: 2 plan questions + 1 analyst follow-up, all researched
    assert [q["status"] for q in final["questions"]] == ["done"] * 3
    assert {q["origin"] for q in final["questions"]} == {"plan", "gap"}
    assert len(final["findings"]) == 3
    assert final["iteration"] == 2  # analyst ran (gap) then skipped (max_iterations=1)

    md, sources = svc.store.reports[RID]
    assert md.startswith("# Fake Report")
    for heading in (
        "## Executive Summary",
        "## Background",
        "## Analysis",
        "## Key Findings",
        "## Sources",
    ):
        assert heading in md
    # hallucinated ids were removed and real ones turned into numbered links
    assert "[S" not in md and "424242" not in md and "99999" not in md
    numbers = [int(n) for n in re.findall(r"\[\[(\d+)\]\]\(", md)]
    assert numbers and set(numbers) == {s["n"] for s in sources}
    assert [s["n"] for s in sources] == list(range(1, len(sources) + 1))

    types = [t for _, t, _ in svc.events.events]
    for t in ("status", "timeline", "search", "sources", "agent_log", "report_ready"):
        assert t in types


async def test_quick_depth_skips_analyst_llm_and_respects_search_budget():
    llm = FakeLLM(follow_ups=["ignored"])
    svc = fake_services(llm)
    graph = build_research_graph(InMemorySaver())
    final = await graph.ainvoke(
        _state("quick", ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?", "Q6?"]), _config(svc)
    )

    assert "Critique" not in llm.calls and "with_tools" not in llm.calls
    assert len(final["questions"]) == 6  # no gap questions
    assert len(svc.search.queries) <= 10  # quick preset max_searches
    assert RID in svc.store.reports


async def test_sources_are_deduplicated_across_queries():
    svc = fake_services()
    graph = build_research_graph(InMemorySaver())
    await graph.ainvoke(_state("quick", ["Same thing?"]), _config(svc))
    urls = [s.url for _, s in svc.store.sources.values()]
    assert len(urls) == len(set(urls))


async def test_resume_after_failure_does_not_redo_research():
    llm = FakeLLM(fail_on={"EditorOutput"})
    svc = fake_services(llm)
    graph = build_research_graph(InMemorySaver())
    cfg = _config(svc, "resume-thread")

    with pytest.raises(RuntimeError, match="injected failure"):
        await graph.ainvoke(_state("quick"), cfg)
    searches_before = len(svc.search.queries)
    calls_before = len(llm.calls)

    llm.fail_on = set()
    final = await graph.ainvoke(None, cfg)  # resume from the checkpoint

    assert len(svc.search.queries) == searches_before  # researchers did not run again
    assert llm.calls[calls_before:] == ["EditorOutput"]  # only the failed node re-ran
    assert final["report_markdown"].startswith("# Fake Report")
