"""LangGraph Postgres checkpointer (durable graph state for planner sessions and research runs)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings


@asynccontextmanager
async def postgres_checkpointer(max_size: int = 10) -> AsyncIterator[AsyncPostgresSaver]:
    async with AsyncConnectionPool(
        get_settings().psycopg_url,
        max_size=max_size,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    ) as pool:
        saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        await saver.setup()  # idempotent: creates/migrates the checkpoint tables
        yield saver
