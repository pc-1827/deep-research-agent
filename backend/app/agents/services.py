"""Dependencies the agent graphs need, passed via RunnableConfig["configurable"]["services"].

Keeping them out of graph state means checkpoints stay small/serialisable and tests can inject
fakes (fake LLM, in-memory store, canned search) without touching the graph code.
"""

from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig

from app.events.bus import EventSink
from app.llm.router import LLMRouter
from app.rag.embeddings import Embedder
from app.rag.retriever import Retriever
from app.rag.store import Store
from app.search.exa import SearchClient


@dataclass
class Services:
    llm: LLMRouter
    search: SearchClient
    store: Store
    embedder: Embedder
    retriever: Retriever
    events: EventSink


def services_from(config: RunnableConfig) -> Services:
    return config["configurable"]["services"]


def build_services() -> Services:
    """Production wiring: Gemini + Exa + Postgres/pgvector + local fastembed models."""
    from app.events.bus import PgEventSink
    from app.llm.usage import PgUsageStore
    from app.rag.embeddings import get_embedder
    from app.rag.rerank import get_reranker
    from app.rag.store import PgStore
    from app.search.exa import ExaSearch

    store = PgStore()
    embedder = get_embedder()
    return Services(
        llm=LLMRouter(PgUsageStore()),
        search=ExaSearch(store),
        store=store,
        embedder=embedder,
        retriever=Retriever(store, embedder, get_reranker()),
        events=PgEventSink(),
    )
