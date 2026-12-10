from operator import add
from typing import Annotated, TypedDict


class Question(TypedDict):
    id: str
    text: str
    origin: str  # "plan" | "gap"
    status: str  # "pending" | "done"


def merge_questions(left: list[Question] | None, right: list[Question] | None) -> list[Question]:
    """Reducer: upsert questions by id, keeping first-seen order (parallel researchers mark done)."""
    merged: dict[str, Question] = {q["id"]: q for q in (left or [])}
    for q in right or []:
        merged[q["id"]] = {**merged.get(q["id"], {}), **q}  # type: ignore[typeddict-item]
    return list(merged.values())


class Finding(TypedDict):
    question_id: str
    question: str
    summary: str  # markdown with [S<id>] citations
    source_ids: list[int]


class SectionPlan(TypedDict):
    index: int
    title: str
    goal: str
    retrieval_queries: list[str]
    question_ids: list[str]


class SectionDraft(TypedDict):
    index: int
    title: str
    markdown: str


class ResearchState(TypedDict, total=False):
    research_id: str
    title: str
    description: str
    depth: str
    questions: Annotated[list[Question], merge_questions]
    iteration: int
    critique: dict
    findings: Annotated[list[Finding], add]
    outline: list[SectionPlan]
    sections: Annotated[list[SectionDraft], add]
    report_markdown: str
    report_sources: list[dict]


class ResearcherInput(TypedDict):
    research_id: str
    title: str
    description: str
    depth: str
    question: Question


class WriterInput(TypedDict):
    research_id: str
    title: str
    description: str
    section: SectionPlan
    findings: list[Finding]
