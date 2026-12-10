"""Shared helpers for agent nodes: event emission (timeline / agent log) and formatting."""

from app.agents.research.state import Finding, Question
from app.agents.services import Services
from app.events.bus import EventType

# timeline phase ids, after the questions
ANALYSIS = "phase:analysis"
OUTLINE = "phase:outline"
WRITING = "phase:writing"
EDITING = "phase:editing"

PHASE_TEXT = {
    ANALYSIS: "Reviewing evidence for gaps",
    OUTLINE: "Outlining the report",
    WRITING: "Writing sections",
    EDITING: "Final edit",
}


def question_item(q: Question, status: str | None = None) -> dict:
    return {"id": q["id"], "text": q["text"], "kind": q["origin"], "status": status or q["status"]}


def phase_item(phase: str, status: str) -> dict:
    return {"id": phase, "text": PHASE_TEXT[phase], "kind": "phase", "status": status}


async def timeline(svc: Services, rid: str, *items: dict) -> None:
    """Timeline events are patches: the UI merges items by id."""
    await svc.events.emit(rid, EventType.TIMELINE, {"items": list(items)})


async def agent_log(svc: Services, rid: str, agent: str, message: str) -> None:
    await svc.events.emit(rid, EventType.AGENT_LOG, {"agent": agent, "message": message})


def format_findings(findings: list[Finding], max_chars: int = 2500) -> str:
    if not findings:
        return "(no notes yet)"
    return "\n\n".join(
        f"### [{f['question_id']}] {f['question']}\n{f['summary'][:max_chars]}" for f in findings
    )
