from app.agents.research.citations import (
    cited_ids,
    render_citations,
    sources_markdown,
    strip_invalid,
)
from app.agents.research.state import merge_questions
from app.rag.chunking import chunk_text
from app.rag.types import StoredSource


def test_cited_ids_handles_group_formats():
    md = "a [S3] b [S1, S7] c [S7; S2] d [S9,10]"
    assert cited_ids(md) == [3, 1, 7, 2, 9, 10]


def test_strip_invalid_drops_unknown_ids_and_normalises():
    assert strip_invalid("x [S1, S99] y [S98]", {1}) == "x [S1] y "


def test_render_numbers_by_first_appearance():
    sources = {
        5: StoredSource(id=5, url="https://a", title="A"),
        2: StoredSource(id=2, url="https://b", title="B", author="Ann", published="2025-01-01"),
    }
    md, numbered = render_citations("one [S5] two [S2][S5]", sources)
    assert md == "one [[1]](https://a) two [[2]](https://b)[[1]](https://a)"
    assert [(s["n"], s["source_id"]) for s in numbered] == [(1, 5), (2, 2)]
    assert sources_markdown(numbered).splitlines()[1] == "2. [B](https://b) - Ann · 2025-01-01"


def test_merge_questions_upserts_by_id():
    left = [{"id": "q1", "text": "a", "origin": "plan", "status": "pending"}]
    right = [
        {"id": "q1", "text": "a", "origin": "plan", "status": "done"},
        {"id": "q2", "text": "b", "origin": "gap", "status": "pending"},
    ]
    merged = merge_questions(left, right)
    assert [(q["id"], q["status"]) for q in merged] == [("q1", "done"), ("q2", "pending")]


def test_chunking_overlaps_and_drops_noise():
    text = ("Sentence about vector databases and retrieval. " * 120) + "\n\nok"
    chunks = chunk_text(text, chunk_size=400, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 400 for c in chunks)
    assert "ok" not in chunks  # tiny fragment dropped
