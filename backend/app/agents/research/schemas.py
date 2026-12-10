"""Structured outputs the agents must return (Gemini JSON-schema mode -> parsed Pydantic)."""

from pydantic import BaseModel, Field


class SearchQueries(BaseModel):
    queries: list[str] = Field(description="Distinct web search queries, most useful first")


class QuestionCoverage(BaseModel):
    question_id: str
    score: int = Field(ge=1, le=5, description="1 = barely answered, 5 = thoroughly answered")
    note: str = Field(description="One sentence on what is covered or missing")


class Critique(BaseModel):
    coverage: list[QuestionCoverage]
    gaps: list[str] = Field(default_factory=list, description="Important missing knowledge")
    follow_up_questions: list[str] = Field(
        default_factory=list, description="At most 2 new, specific research questions for the gaps"
    )
    ready_for_report: bool = Field(description="True if the evidence is sufficient for the report")


class SectionSpec(BaseModel):
    title: str
    goal: str = Field(description="What this section must explain, in one or two sentences")
    retrieval_queries: list[str] = Field(
        description="1-3 search queries to retrieve evidence for this section from the knowledge base"
    )
    question_ids: list[str] = Field(
        default_factory=list, description="Related research question ids"
    )


class Outline(BaseModel):
    sections: list[SectionSpec]


class EditorOutput(BaseModel):
    title: str
    executive_summary: str = Field(
        description="3-5 sentence summary of the most important conclusions"
    )
    introduction: str = Field(
        description="Context, scope and how the report is organised (1-2 paragraphs)"
    )
    key_findings: list[str] = Field(
        description="5-8 concise bullet findings, with [S<id>] citations"
    )
    conclusion: str = Field(
        description="Implications, open questions and closing thoughts (1-2 paragraphs)"
    )
