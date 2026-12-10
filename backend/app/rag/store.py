"""Postgres/pgvector repository used by the agents.

Hybrid retrieval = pgvector cosine top-k  +  Postgres full-text top-k, fused with
Reciprocal Rank Fusion (RRF) inside one SQL statement. The reranker runs afterwards (retriever.py).
"""

import uuid
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from app.db.models import Chunk, Report, Research, SearchCache, Source
from app.db.session import session_scope
from app.rag.types import RetrievedChunk, SearchResult, StoredSource

RRF_K = 60


class Store(Protocol):
    async def add_sources(
        self, research_id: str, results: list[SearchResult], query: str
    ) -> list[StoredSource]: ...

    async def add_chunks(
        self, research_id: str, source_id: int, chunks: list[str], vectors: list[list[float]]
    ) -> int: ...

    async def hybrid_search(
        self, research_id: str, query: str, query_vec: list[float], k: int
    ) -> list[RetrievedChunk]: ...

    async def get_sources(self, research_id: str) -> list[StoredSource]: ...

    async def try_consume_searches(self, research_id: str, n: int, budget: int) -> bool: ...

    async def cache_get(self, key: str) -> dict | None: ...

    async def cache_put(self, key: str, value: dict) -> None: ...

    async def save_report(self, research_id: str, markdown: str, sources: list[dict]) -> None: ...


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


_HYBRID_SQL = text(
    """
WITH vec AS (
    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> CAST(:qvec AS vector)) AS rnk
    FROM chunks c
    WHERE c.research_id = :rid
    ORDER BY c.embedding <=> CAST(:qvec AS vector)
    LIMIT :k
),
q AS (
    -- OR the query terms together: plainto_tsquery ANDs them, which is too strict for questions
    SELECT NULLIF(replace(plainto_tsquery('english', :qtext)::text, '&', '|'), '')::tsquery AS tsq
),
fts AS (
    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC) AS rnk
    FROM chunks c, q
    WHERE c.research_id = :rid AND q.tsq IS NOT NULL AND c.tsv @@ q.tsq
    ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC
    LIMIT :k
)
SELECT c.id, c.source_id, c.content, s.url, s.title,
       COALESCE(1.0 / (:rrf_k + vec.rnk), 0) + COALESCE(1.0 / (:rrf_k + fts.rnk), 0) AS score
FROM (SELECT id FROM vec UNION SELECT id FROM fts) ids
JOIN chunks c ON c.id = ids.id
JOIN sources s ON s.id = c.source_id
LEFT JOIN vec ON vec.id = c.id
LEFT JOIN fts ON fts.id = c.id
ORDER BY score DESC
LIMIT :k
"""
)


class PgStore:
    async def add_sources(
        self, research_id: str, results: list[SearchResult], query: str
    ) -> list[StoredSource]:
        """Insert sources, skipping URLs already seen in this research. Returns only new ones."""
        if not results:
            return []
        rows = [
            {
                "research_id": uuid.UUID(research_id),
                "url": r.url,
                "title": r.title,
                "author": r.author,
                "published": r.published,
                "favicon": r.favicon,
                "snippet": (r.highlights[0] if r.highlights else r.text[:300]) or None,
                "query": query,
            }
            for r in {r.url: r for r in results}.values()  # dedupe within the batch too
        ]
        stmt = (
            insert(Source)
            .values(rows)
            .on_conflict_do_nothing(constraint="uq_sources_research_url")
            .returning(Source)
        )
        async with session_scope() as s:
            inserted = (await s.execute(stmt)).scalars().all()
            return [_to_stored(src) for src in inserted]

    async def add_chunks(
        self, research_id: str, source_id: int, chunks: list[str], vectors: list[list[float]]
    ) -> int:
        if not chunks:
            return 0
        rows = [
            {
                "research_id": uuid.UUID(research_id),
                "source_id": source_id,
                "idx": i,
                "content": c,
                "embedding": v,
            }
            for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
        ]
        async with session_scope() as s:
            await s.execute(insert(Chunk), rows)
        return len(rows)

    async def hybrid_search(
        self, research_id: str, query: str, query_vec: list[float], k: int
    ) -> list[RetrievedChunk]:
        async with session_scope() as s:
            # pgvector >= 0.8: keep scanning the HNSW graph until the research_id filter is satisfied
            await s.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            await s.execute(text("SET LOCAL hnsw.ef_search = 100"))
            rows = (
                await s.execute(
                    _HYBRID_SQL,
                    {
                        "rid": uuid.UUID(research_id),
                        "qvec": _vec_literal(query_vec),
                        "qtext": query,
                        "k": k,
                        "rrf_k": RRF_K,
                    },
                )
            ).all()
        return [
            RetrievedChunk(
                chunk_id=r.id,
                source_id=r.source_id,
                content=r.content,
                url=r.url,
                title=r.title,
                score=float(r.score),
            )
            for r in rows
        ]

    async def get_sources(self, research_id: str) -> list[StoredSource]:
        async with session_scope() as s:
            rows = (
                await s.execute(
                    select(Source)
                    .where(Source.research_id == uuid.UUID(research_id))
                    .order_by(Source.id)
                )
            ).scalars()
            return [_to_stored(r) for r in rows]

    async def try_consume_searches(self, research_id: str, n: int, budget: int) -> bool:
        """Atomically reserve n searches from the per-run budget."""
        async with session_scope() as s:
            res = await s.execute(
                update(Research)
                .where(Research.id == uuid.UUID(research_id), Research.search_count + n <= budget)
                .values(search_count=Research.search_count + n)
            )
            return res.rowcount == 1

    async def cache_get(self, key: str) -> dict | None:
        async with session_scope() as s:
            row = await s.get(SearchCache, key)
            return row.response if row else None

    async def cache_put(self, key: str, value: dict) -> None:
        async with session_scope() as s:
            await s.execute(
                insert(SearchCache)
                .values(key=key, response=value)
                .on_conflict_do_update(
                    index_elements=["key"], set_={"response": value, "created_at": func.now()}
                )
            )

    async def save_report(self, research_id: str, markdown: str, sources: list[dict]) -> None:
        rid = uuid.UUID(research_id)
        async with session_scope() as s:
            await s.execute(
                insert(Report)
                .values(research_id=rid, markdown=markdown, sources=sources)
                .on_conflict_do_update(
                    index_elements=["research_id"],
                    set_={"markdown": markdown, "sources": sources, "created_at": func.now()},
                )
            )
            await s.execute(
                update(Research)
                .where(Research.id == rid)
                .values(status="completed", completed_at=datetime.now(UTC), error=None)
            )


def _to_stored(src: Source) -> StoredSource:
    return StoredSource(
        id=src.id,
        url=src.url,
        title=src.title,
        author=src.author,
        published=src.published,
        favicon=src.favicon,
        snippet=src.snippet,
    )
