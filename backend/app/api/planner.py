"""Planner chat endpoints (human-in-the-loop via LangGraph interrupts)."""

import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from langgraph.types import Command
from pydantic import BaseModel

router = APIRouter(prefix="/api/planner", tags=["planner"])


class StartRequest(BaseModel):
    query: str


class AnswerRequest(BaseModel):
    answers: str


class PlanEdit(BaseModel):
    title: str | None = None
    description: str | None = None
    questions: list[str] | None = None


class ApproveRequest(BaseModel):
    plan: PlanEdit | None = None
    depth: Literal["quick", "standard", "deep"] = "standard"


class ReviseRequest(BaseModel):
    feedback: str


def _cfg(request: Request, session_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": f"planner:{session_id}",
            "planner_deps": request.app.state.planner_deps,
        }
    }


async def _view(request: Request, session_id: str) -> dict[str, Any]:
    graph = request.app.state.planner_graph
    snap = await graph.aget_state(_cfg(request, session_id))
    if not snap.values:
        raise HTTPException(404, "planner session not found")
    interrupts = [i for t in snap.tasks for i in t.interrupts]
    if interrupts:
        return {"session_id": session_id, **interrupts[0].value}
    if snap.values.get("research_id"):
        return {
            "session_id": session_id,
            "stage": "started",
            "research_id": snap.values["research_id"],
        }
    return {"session_id": session_id, "stage": "working"}


async def _invoke(request: Request, session_id: str, payload) -> dict[str, Any]:
    await request.app.state.planner_graph.ainvoke(payload, _cfg(request, session_id))
    return await _view(request, session_id)


async def _expect(request: Request, session_id: str, stages: set[str]) -> None:
    view = await _view(request, session_id)
    if view.get("stage") not in stages:
        raise HTTPException(409, f"session is at stage '{view.get('stage')}'")


@router.post("/sessions")
async def start(body: StartRequest, request: Request):
    if not body.query.strip():
        raise HTTPException(422, "query is empty")
    session_id = uuid.uuid4().hex
    return await _invoke(request, session_id, {"query": body.query.strip()})


@router.get("/sessions/{session_id}")
async def get_session(session_id: str, request: Request):
    return await _view(request, session_id)


@router.post("/sessions/{session_id}/answer")
async def answer(session_id: str, body: AnswerRequest, request: Request):
    await _expect(request, session_id, {"clarify", "redirect"})
    return await _invoke(request, session_id, Command(resume=body.answers))


@router.post("/sessions/{session_id}/revise")
async def revise(session_id: str, body: ReviseRequest, request: Request):
    await _expect(request, session_id, {"review"})
    return await _invoke(
        request, session_id, Command(resume={"action": "revise", "feedback": body.feedback})
    )


@router.post("/sessions/{session_id}/approve")
async def approve(session_id: str, body: ApproveRequest, request: Request):
    await _expect(request, session_id, {"review"})
    edits = body.plan.model_dump(exclude_none=True) if body.plan else {}
    return await _invoke(
        request,
        session_id,
        Command(resume={"action": "approve", "plan": edits, "depth": body.depth}),
    )
