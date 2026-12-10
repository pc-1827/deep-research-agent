"""Outliner, Section Writer (parallel) and Editor agents, plus the finalize step."""

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.agents.research import prompts
from app.agents.research.citations import render_citations, sources_markdown, strip_invalid
from app.agents.research.nodes.common import (
    EDITING,
    OUTLINE,
    WRITING,
    agent_log,
    format_findings,
    phase_item,
    timeline,
)
from app.agents.research.schemas import EditorOutput, Outline
from app.agents.research.state import ResearchState, SectionPlan, WriterInput
from app.agents.services import services_from
from app.config import DEPTH_PRESETS
from app.events.bus import EventType
from app.llm.router import SMART
from app.rag.retriever import format_context

_LEADING_HEADING = re.compile(r"^\s*#{1,3}\s+.*\n+")


async def outliner(state: ResearchState, config: RunnableConfig) -> dict:
    svc = services_from(config)
    rid = state["research_id"]
    preset = DEPTH_PRESETS[state["depth"]]
    await timeline(svc, rid, phase_item(OUTLINE, "in_progress"))
    await agent_log(svc, rid, "Outliner", "Designing the report structure...")

    questions = state.get("questions", [])
    outline = await svc.llm.structured(
        SMART,
        [
            SystemMessage(prompts.OUTLINER_SYSTEM.format(max_sections=preset.max_sections)),
            HumanMessage(
                prompts.OUTLINER_USER.format(
                    title=state["title"],
                    description=state["description"],
                    questions="\n".join(f"{q['id']}: {q['text']}" for q in questions),
                    findings=format_findings(state.get("findings", []), max_chars=1200),
                )
            ),
        ],
        Outline,
    )
    sections: list[SectionPlan] = [
        {
            "index": i,
            "title": s.title.strip(),
            "goal": s.goal,
            "retrieval_queries": s.retrieval_queries[:3] or [s.title],
            "question_ids": s.question_ids,
        }
        for i, s in enumerate(outline.sections[: preset.max_sections])
    ]
    if not sections:  # fallback: one section per research question
        sections = [
            {
                "index": i,
                "title": q["text"],
                "goal": q["text"],
                "retrieval_queries": [q["text"]],
                "question_ids": [q["id"]],
            }
            for i, q in enumerate(questions)
        ]
    await timeline(svc, rid, phase_item(OUTLINE, "done"), phase_item(WRITING, "in_progress"))
    await agent_log(svc, rid, "Outliner", "Sections: " + " | ".join(s["title"] for s in sections))
    return {"outline": sections}


async def writer(inp: WriterInput, config: RunnableConfig) -> dict:
    svc = services_from(config)
    rid, section = inp["research_id"], inp["section"]
    await agent_log(svc, rid, "Writer", f"Writing: {section['title']}")

    hits = await svc.retriever.search_many(
        rid,
        section["retrieval_queries"] + [section["goal"]],
        rerank_query=f"{section['title']}: {section['goal']}",
        top_n=10,
    )
    related = [f for f in inp["findings"] if f["question_id"] in section["question_ids"]] or inp[
        "findings"
    ]
    body = await svc.llm.text(
        SMART,
        [
            SystemMessage(prompts.WRITER_SYSTEM.format(citation_rules=prompts.CITATION_RULES)),
            HumanMessage(
                prompts.WRITER_USER.format(
                    title=inp["title"],
                    description=inp["description"],
                    section_title=section["title"],
                    goal=section["goal"],
                    findings=format_findings(related, max_chars=1500),
                    context=format_context(hits) if hits else "(no excerpts found)",
                )
            ),
        ],
    )
    valid = {s.id for s in await svc.store.get_sources(rid)}
    body = strip_invalid(_LEADING_HEADING.sub("", body.strip(), count=1), valid)
    await agent_log(svc, rid, "Writer", f"Finished: {section['title']}")
    return {"sections": [{"index": section["index"], "title": section["title"], "markdown": body}]}


async def editor(state: ResearchState, config: RunnableConfig) -> dict:
    svc = services_from(config)
    rid = state["research_id"]
    await timeline(svc, rid, phase_item(WRITING, "done"), phase_item(EDITING, "in_progress"))
    await agent_log(svc, rid, "Editor", "Writing the summary, introduction and conclusion...")

    sections = sorted(state.get("sections", []), key=lambda s: s["index"])
    out = await svc.llm.structured(
        SMART,
        [
            SystemMessage(prompts.EDITOR_SYSTEM.format(citation_rules=prompts.CITATION_RULES)),
            HumanMessage(
                prompts.EDITOR_USER.format(
                    title=state["title"],
                    description=state["description"],
                    sections="\n\n".join(
                        f"## {s['title']}\n{s['markdown'][:6000]}" for s in sections
                    ),
                )
            ),
        ],
        EditorOutput,
    )
    sources = {s.id: s for s in await svc.store.get_sources(rid)}
    raw = assemble_report(out, sections)
    raw = strip_invalid(raw, set(sources))
    markdown, numbered = render_citations(raw, sources)
    if numbered:
        markdown += "\n\n## Sources\n\n" + sources_markdown(numbered) + "\n"
    return {"report_markdown": markdown, "report_sources": numbered}


def assemble_report(out: EditorOutput, sections: list[dict]) -> str:
    parts = [
        f"# {out.title.strip()}",
        "## Executive Summary",
        out.executive_summary.strip(),
        "## Introduction",
        out.introduction.strip(),
    ]
    for s in sections:
        parts += [f"## {s['title']}", s["markdown"]]
    parts += ["## Key Findings", "\n".join(f"- {k.strip()}" for k in out.key_findings)]
    parts += ["## Conclusion", out.conclusion.strip()]
    return "\n\n".join(parts)


async def finalize(state: ResearchState, config: RunnableConfig) -> dict:
    svc = services_from(config)
    rid = state["research_id"]
    await svc.store.save_report(rid, state["report_markdown"], state.get("report_sources", []))
    await timeline(svc, rid, phase_item(EDITING, "done"))
    await svc.events.emit(
        rid, EventType.REPORT_READY, {"sources": len(state.get("report_sources", []))}
    )
    await svc.events.emit(rid, EventType.STATUS, {"status": "completed"})
    return {}
