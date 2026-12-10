"""Planner graph: human-in-the-loop research planning (LangGraph `interrupt`).

  clarify (LLM) -> ask_user [interrupt: user answers]  --(not a research topic)--> clarify
                -> draft_plan (LLM) -> review [interrupt: approve / revise] --revise--> draft_plan
                -> create_research (queues the job for the worker) -> END

LLM calls live in their own nodes, never in the interrupting ones: a node that interrupts is
re-executed from the top when resumed, which would otherwise repeat (and pay for) the call.
State is checkpointed per planner session, so a refresh/reconnect never loses the conversation.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.config import DEPTH_PRESETS
from app.llm.router import FAST, SMART, LLMRouter


class ClarifyResult(BaseModel):
    is_research_topic: bool = Field(
        description="False for greetings, chit-chat or harmful requests"
    )
    message: str = Field(description="Short friendly message shown above the questions")
    questions: list[str] = Field(
        description="2-4 clarifying questions (empty if not a research topic)"
    )


class PlanDraft(BaseModel):
    title: str = Field(description="Concise, descriptive research title")
    description: str = Field(description="1-3 sentences: objective, scope and intended use")
    questions: list[str] = Field(description="3-6 focused, answerable research questions")


CLARIFY_SYSTEM = """You are the Planner agent of a deep-research assistant.
Before research starts you ask 2-4 short clarifying questions that will most improve the research plan:
goal/use of the research, angles or sub-topics to focus on, scope (region, time period, depth), audience.
Adapt them to the request. If the message is not a research request (greeting, chit-chat), set
is_research_topic=false and invite the user to name a topic. Refuse harmful or illegal research the same way."""

PLAN_SYSTEM = """You are the Planner agent of a deep-research assistant. Turn the user's request and their
answers into a research plan: a concise title, a 1-3 sentence description, and 3-6 research questions that
together fully cover the topic, ordered from foundational to advanced. Questions must be specific and
answerable by searching the web; avoid overlap between them."""


class PlannerState(TypedDict, total=False):
    query: str
    clarify: dict
    answers: str
    plan: dict
    feedback: str
    depth: str
    research_id: str


@dataclass
class PlannerDeps:
    llm: LLMRouter
    create_research: Callable[[str, str, list[str], str], Awaitable[str]]


def _deps(config: RunnableConfig) -> PlannerDeps:
    return config["configurable"]["planner_deps"]


async def clarify(state: PlannerState, config: RunnableConfig) -> dict:
    out = await _deps(config).llm.structured(
        FAST, [SystemMessage(CLARIFY_SYSTEM), HumanMessage(state["query"])], ClarifyResult
    )
    return {"clarify": out.model_dump()}


def ask_user(state: PlannerState) -> Command:
    c = state["clarify"]
    reply = interrupt({"stage": "clarify" if c["is_research_topic"] else "redirect", **c})
    if not c["is_research_topic"]:
        return Command(goto="clarify", update={"query": str(reply)})
    return Command(goto="draft_plan", update={"answers": str(reply)})


async def draft_plan(state: PlannerState, config: RunnableConfig) -> dict:
    parts = [f"Research request: {state['query']}"]
    if state.get("clarify", {}).get("questions"):
        parts.append(
            "Clarifying questions asked:\n"
            + "\n".join(f"- {q}" for q in state["clarify"]["questions"])
        )
    if state.get("answers"):
        parts.append(f"User's answers:\n{state['answers']}")
    if state.get("plan") and state.get("feedback"):
        parts.append(
            f"Previous plan:\n{state['plan']}\n\nUser feedback to apply:\n{state['feedback']}"
        )
    out = await _deps(config).llm.structured(
        SMART, [SystemMessage(PLAN_SYSTEM), HumanMessage("\n\n".join(parts))], PlanDraft
    )
    return {"plan": out.model_dump(), "feedback": ""}


def review(state: PlannerState) -> Command:
    decision = interrupt({"stage": "review", "plan": state["plan"]})
    if not isinstance(decision, dict):
        decision = {"action": "approve"}
    if decision.get("action") == "revise":
        return Command(goto="draft_plan", update={"feedback": decision.get("feedback", "")})
    plan = {**state["plan"], **(decision.get("plan") or {})}
    depth = decision.get("depth") or state.get("depth") or "standard"
    if depth not in DEPTH_PRESETS:
        depth = "standard"
    return Command(goto="create_research", update={"plan": plan, "depth": depth})


async def create_research(state: PlannerState, config: RunnableConfig) -> dict:
    plan, depth = state["plan"], state.get("depth", "standard")
    questions = [q.strip() for q in plan["questions"] if q.strip()][
        : DEPTH_PRESETS[depth].max_questions
    ]
    rid = await _deps(config).create_research(plan["title"], plan["description"], questions, depth)
    return {"research_id": rid}


def build_planner_graph(checkpointer=None):
    g = StateGraph(PlannerState)
    g.add_node("clarify", clarify)
    g.add_node("ask_user", ask_user, destinations=("clarify", "draft_plan"))
    g.add_node("draft_plan", draft_plan)
    g.add_node("review", review, destinations=("draft_plan", "create_research"))
    g.add_node("create_research", create_research)
    g.add_edge(START, "clarify")
    g.add_edge("clarify", "ask_user")
    g.add_edge("draft_plan", "review")
    g.add_edge("create_research", END)
    return g.compile(checkpointer=checkpointer, name="planner")
