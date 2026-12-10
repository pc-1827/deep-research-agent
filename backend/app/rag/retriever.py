"""Retrieval pipeline: embed query -> hybrid search (vector + FTS, RRF) -> cross-encoder rerank."""

from app.rag.embeddings import Embedder
from app.rag.rerank import Reranker, rerank_items
from app.rag.store import Store
from app.rag.types import RetrievedChunk


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, reranker: Reranker | None):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    async def search(
        self, research_id: str, query: str, top_n: int = 8, candidates: int = 30
    ) -> list[RetrievedChunk]:
        qvec = await self.embedder.embed_query(query)
        hits = await self.store.hybrid_search(research_id, query, qvec, candidates)
        return await rerank_items(self.reranker, query, hits, lambda c: c.content, top_n)

    async def search_many(
        self, research_id: str, queries: list[str], rerank_query: str, top_n: int = 10
    ) -> list[RetrievedChunk]:
        """Union of several queries' candidates, reranked once against rerank_query."""
        pooled: dict[int, RetrievedChunk] = {}
        for q in queries:
            qvec = await self.embedder.embed_query(q)
            for hit in await self.store.hybrid_search(research_id, q, qvec, 20):
                pooled.setdefault(hit.chunk_id, hit)
        ranked = sorted(pooled.values(), key=lambda c: -c.score)
        return await rerank_items(self.reranker, rerank_query, ranked, lambda c: c.content, top_n)


def format_context(chunks: list[RetrievedChunk], max_chars: int = 1500) -> str:
    """Render chunks for a prompt; each is labelled with its citable source id."""
    parts = []
    for c in chunks:
        title = c.title or c.url
        parts.append(f"[S{c.source_id}] {title} ({c.url})\n{c.content[:max_chars]}")
    return "\n\n---\n\n".join(parts)
