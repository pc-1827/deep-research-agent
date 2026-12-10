from dataclasses import dataclass, field


@dataclass
class SearchResult:
    """A web page returned by the search provider (with its extracted text)."""

    url: str
    title: str | None = None
    author: str | None = None
    published: str | None = None
    text: str = ""
    highlights: list[str] = field(default_factory=list)
    favicon: str | None = None


@dataclass
class StoredSource:
    id: int
    url: str
    title: str | None = None
    author: str | None = None
    published: str | None = None
    favicon: str | None = None
    snippet: str | None = None


@dataclass
class RetrievedChunk:
    chunk_id: int
    source_id: int
    content: str
    url: str
    title: str | None
    score: float
