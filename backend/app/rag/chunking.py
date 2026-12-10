"""Split fetched page text into overlapping chunks for embedding."""

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings

_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = _WS.sub(" ", text.replace("\r", ""))
    return _BLANKS.sub("\n\n", text).strip()


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or s.chunk_size,
        chunk_overlap=overlap if overlap is not None else s.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    cleaned = clean_text(text)
    if not cleaned:
        return []
    # drop tiny fragments (nav crumbs, cookie banners) that add noise to retrieval
    return [c for c in splitter.split_text(cleaned) if len(c) >= 80]
