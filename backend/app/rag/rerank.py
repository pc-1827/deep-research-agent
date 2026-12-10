"""Local cross-encoder reranking (fastembed) - sharpens hybrid-search results."""

import asyncio
import threading
from typing import Protocol, TypeVar

from app.config import get_settings

T = TypeVar("T")


class Reranker(Protocol):
    async def rerank(self, query: str, docs: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)
        self._lock = threading.Lock()

    def _score(self, query: str, docs: list[str]) -> list[float]:
        with self._lock:
            return [float(s) for s in self._model.rerank(query, docs, batch_size=16)]

    async def rerank(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        return await asyncio.to_thread(self._score, query, docs)


async def rerank_items[T](
    reranker: Reranker | None, query: str, items: list[T], text_of, top_n: int
) -> list[T]:
    """Order items by cross-encoder score; falls back to the incoming order without a reranker."""
    if reranker is None or len(items) <= 1:
        return items[:top_n]
    scores = await reranker.rerank(query, [text_of(i) for i in items])
    ranked = sorted(zip(scores, range(len(items)), items, strict=True), key=lambda t: (-t[0], t[1]))
    return [item for _, _, item in ranked[:top_n]]


_reranker: Reranker | None = None
_loaded = False


def get_reranker() -> Reranker | None:
    global _reranker, _loaded
    if not _loaded:
        s = get_settings()
        _reranker = (
            CrossEncoderReranker(s.rerank_model, s.fastembed_cache_dir)
            if s.rerank_enabled
            else None
        )
        _loaded = True
    return _reranker
