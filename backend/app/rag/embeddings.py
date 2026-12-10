"""Embedding providers.

Default: local fastembed (ONNX on CPU), so embeddings never count against the LLM quota.
"""

import asyncio
import threading
from typing import Protocol

from app.config import get_settings

# bge models are trained with this instruction prefix for the *query* side of retrieval
_QUERY_PREFIX = {"BAAI/": "Represent this sentence for searching relevant passages: "}


class Embedder(Protocol):
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dim: int, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.dim = dim
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._lock = threading.Lock()  # one ONNX session, serialize CPU work
        self._prefix = next((p for k, p in _QUERY_PREFIX.items() if model_name.startswith(k)), "")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            vectors = [v.tolist() for v in self._model.embed(texts, batch_size=32)]
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(
                f"{self.model_name} returns {len(vectors[0])}-d vectors but EMBED_DIM={self.dim}"
            )
        return vectors

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed, texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._embed, [self._prefix + text]))[0]


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        s = get_settings()
        _embedder = FastEmbedEmbedder(s.embed_model, s.embed_dim, s.fastembed_cache_dir)
    return _embedder
