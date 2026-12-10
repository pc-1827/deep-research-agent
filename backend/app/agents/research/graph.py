"""The research graph (LangGraph). Routing is deterministic code; each node is an agent.

START -> prepare --(Send x pending questions)--> researcher* --> analyst
            |                                       ^              |
            |                                       +--(gap Qs)----+
            +------------------(no pending)--------------> outliner --(Send x sections)--> writer*
                                                                                             |
                                                   END <-- finalize <-- editor <-------------+
"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.research.nodes.analyst import analyst
from app.agents.research.nodes.common import question_item, timeline
from app.agents.research.nodes.researcher import researcher
from app.agents.research.nodes.writing import editor, finalize, outliner, writer
from app.agents.research.state import ResearchState
from app.agents.services import services_from
from app.events.bus import EventType


async def prepare(state: ResearchState, config) -> dict:
    svc = services_from(config)
    rid = state["research_id"]
    await svc.events.emit(rid, EventType.STATUS, {"status": "running"})
    await timeline(svc, rid, *(question_item(q) for q in state.get("questions", [])))
    return {}


def route_research(state: ResearchState) -> list[Send] | str:
    pending = [q for q in state.get("questions", []) if q["status"] == "pending"]
    if not pending:
        return "outliner"
    base = {k: state[k] for k in ("research_id", "title", "description", "depth")}
    return [Send("researcher", {**base, "question": q}) for q in pending]


def route_writers(state: ResearchState) -> list[Send]:
    base = {k: state[k] for k in ("research_id", "title", "description")}
    findings = state.get("findings", [])
    return [Send("writer", {**base, "section": s, "findings": findings}) for s in state["outline"]]


def build_research_graph(checkpointer=None):
    g = StateGraph(ResearchState)
    g.add_node("prepare", prepare)
    g.add_node("researcher", researcher)
    g.add_node("analyst", analyst)
    g.add_node("outliner", outliner)
    g.add_node("writer", writer)
    g.add_node("editor", editor)
    g.add_node("finalize", finalize)

    g.add_edge(START, "prepare")
    g.add_conditional_edges("prepare", route_research, ["researcher", "outliner"])
    g.add_edge("researcher", "analyst")  # barrier: runs once all parallel researchers finish
    g.add_conditional_edges("analyst", route_research, ["researcher", "outliner"])
    g.add_conditional_edges("outliner", route_writers, ["writer"])
    g.add_edge("writer", "editor")
    g.add_edge("editor", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer, name="research")


def initial_state(
    research_id: str, title: str, description: str, depth: str, questions: list[str]
) -> dict:
    return {
        "research_id": research_id,
        "title": title,
        "description": description,
        "depth": depth,
        "iteration": 0,
        "questions": [
            {"id": f"q{i + 1}", "text": q, "origin": "plan", "status": "pending"}
            for i, q in enumerate(questions)
        ],
    }
