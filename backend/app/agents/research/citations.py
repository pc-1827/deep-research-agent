"""Citation handling.

Agents cite evidence as [S<source_id>] (database ids). Before the report is stored:
1. citations to ids that don't exist are removed (no hallucinated sources),
2. citations are renumbered 1..N in order of first appearance and turned into links,
3. the Sources list is generated from the database, not by the LLM.
"""

import re

from app.rag.types import StoredSource

# matches [S12], [S12, S40], [S12; S40], [S12,40]
_GROUP_RE = re.compile(r"\[\s*S\d+(?:\s*[,;]\s*S?\d+)*\s*\]")
_ID_RE = re.compile(r"\d+")


def cited_ids(markdown: str) -> list[int]:
    """All cited source ids, in order of first appearance."""
    seen: dict[int, None] = {}
    for group in _GROUP_RE.findall(markdown):
        for n in _ID_RE.findall(group):
            seen.setdefault(int(n), None)
    return list(seen)


def strip_invalid(markdown: str, valid_ids: set[int]) -> str:
    """Remove citations that point at unknown sources; normalise groups to [S1][S2]."""

    def repl(m: re.Match) -> str:
        ids = [int(n) for n in _ID_RE.findall(m.group(0))]
        return "".join(f"[S{i}]" for i in ids if i in valid_ids)

    return _GROUP_RE.sub(repl, markdown)


def render_citations(markdown: str, sources: dict[int, StoredSource]) -> tuple[str, list[dict]]:
    """Replace [S<id>] with numbered links; return (markdown, numbered source list)."""
    order = [i for i in cited_ids(markdown) if i in sources]
    number = {sid: n for n, sid in enumerate(order, start=1)}

    def repl(m: re.Match) -> str:
        ids = [int(n) for n in _ID_RE.findall(m.group(0))]
        return "".join(f"[[{number[i]}]]({sources[i].url})" for i in ids if i in number)

    rendered = _GROUP_RE.sub(repl, markdown)
    numbered = [
        {
            "n": number[sid],
            "source_id": sid,
            "url": sources[sid].url,
            "title": sources[sid].title or sources[sid].url,
            "author": sources[sid].author,
            "published": sources[sid].published,
            "favicon": sources[sid].favicon,
        }
        for sid in order
    ]
    return rendered, numbered


def sources_markdown(numbered: list[dict]) -> str:
    lines = []
    for s in numbered:
        meta = " · ".join(x for x in (s.get("author"), s.get("published")) if x)
        lines.append(f"{s['n']}. [{s['title']}]({s['url']})" + (f" - {meta}" if meta else ""))
    return "\n".join(lines)
