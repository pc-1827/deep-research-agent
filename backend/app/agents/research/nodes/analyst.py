"""Analyst agent: self-reflective / agentic RAG over the knowledge base.

A bounded tool-calling loop lets the model probe the vector store (`search_knowledge_base`),
then a structured Critique decides whether to loop back to the researchers with gap questions.
"""

import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.agents.research import prompts
from app.agents.research.nodes.common import (
    ANALYSIS,
    agent_log,
    format_findings,
    phase_item,
    question_item,
    timeline,
)
from app.agents.research.schemas import Critique
from app.agents.research.state import Question, ResearchState
from app.agents.services import services_from
from app.config import DEPTH_PRESETS
from app.llm.router import SMART, message_text
from app.rag.retriever import format_context

AGENT = "Analyst"
MAX_TOOL_CALLS = 3
MAX_NEW_QUESTIONS = 2


async def analyst(state: ResearchState, config: RunnableConfig) -> dict:
    svc = services_from(config)
    rid = state["research_id"]
    preset = DEPTH_PRESETS[state["depth"]]
    iteration = state.get("iteration", 0)

    if iteration >= preset.max_iterations:
        # no more gap loops allowed for this depth: skip the LLM calls entirely (saves quota)
        return {"iteration": iteration + 1}

    await timeline(svc, rid, phase_item(ANALYSIS, "in_progress"))
    await agent_log(svc, rid, AGENT, "Reviewing the evidence for gaps...")

    findings_txt = format_findings(state.get("findings", []), max_chars=1800)
    probes: list[str] = []

    @tool
    async def search_knowledge_base(query: str) -> str:
        """Search everything collected so far for this research. Returns the most relevant excerpts."""
        hits = await svc.retriever.search(rid, query, top_n=4)
        return format_context(hits, max_chars=700) if hits else "No relevant excerpts found."

    messages = [
        SystemMessage(prompts.ANALYST_SYSTEM.format(max_tool_calls=MAX_TOOL_CALLS)),
        HumanMessage(
            prompts.ANALYST_USER.format(
                title=state["title"], description=state["description"], findings=findings_txt
            )
        ),
    ]
    assessment = ""
    calls_made = 0
    while calls_made < MAX_TOOL_CALLS:
        reply: AIMessage = await svc.llm.with_tools(SMART, messages, [search_knowledge_base])
        messages.append(reply)
        if not reply.tool_calls:
            assessment = message_text(reply)
            break
        for call in reply.tool_calls:
            q = str(call["args"].get("query", ""))
            if calls_made >= MAX_TOOL_CALLS:
                result = "Tool budget exhausted."
            else:
                calls_made += 1
                await agent_log(svc, rid, AGENT, f"Probing knowledge base: {q}")
                result = await search_knowledge_base.ainvoke({"query": q})
                probes.append(f"Query: {q}\n{result}")
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    # Final verdict as structured output, from a flat transcript (no tool-call history needed).
    critique = await svc.llm.structured(
        SMART,
        [
            HumanMessage(
                prompts.ANALYST_FINAL.format(
                    max_new=MAX_NEW_QUESTIONS,
                    title=state["title"],
                    description=state["description"],
                    findings=findings_txt,
                    probes="\n\n".join(probes) or "(none)",
                    assessment=assessment or "(none)",
                )
            )
        ],
        Critique,
    )

    existing = {q["text"].strip().lower() for q in state.get("questions", [])}
    new_questions: list[Question] = []
    if not critique.ready_for_report:
        for text in critique.follow_up_questions[:MAX_NEW_QUESTIONS]:
            if text.strip() and text.strip().lower() not in existing:
                new_questions.append(
                    {
                        "id": f"q{uuid.uuid4().hex[:6]}",
                        "text": text.strip(),
                        "origin": "gap",
                        "status": "pending",
                    }
                )

    await timeline(
        svc, rid, phase_item(ANALYSIS, "done"), *(question_item(q) for q in new_questions)
    )
    if new_questions:
        await agent_log(
            svc,
            rid,
            AGENT,
            "Found gaps worth filling: " + "; ".join(q["text"] for q in new_questions),
        )
    else:
        await agent_log(svc, rid, AGENT, "Evidence looks sufficient. Moving on to the report.")
    return {
        "questions": new_questions,
        "iteration": iteration + 1,
        "critique": critique.model_dump(),
    }
