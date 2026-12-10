"""Persisted per-day, per-model request accounting (the daily request limit is the binding constraint)."""

from datetime import UTC, date, datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.db.models import LlmUsage
from app.db.session import session_scope


def today() -> date:
    # Gemini daily quotas reset at midnight Pacific; UTC is close enough for a local counter.
    return datetime.now(UTC).date()


class UsageStore(Protocol):
    async def get(self, model: str) -> tuple[int, bool]:
        """(requests made today, marked exhausted today)"""
        ...

    async def record(self, model: str, input_tokens: int, output_tokens: int) -> None: ...

    async def mark_exhausted(self, model: str) -> None: ...


class PgUsageStore:
    async def get(self, model: str) -> tuple[int, bool]:
        async with session_scope() as s:
            row = (
                await s.execute(
                    select(LlmUsage).where(LlmUsage.day == today(), LlmUsage.model == model)
                )
            ).scalar_one_or_none()
            return (row.requests, row.exhausted) if row else (0, False)

    async def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        stmt = insert(LlmUsage).values(
            day=today(),
            model=model,
            requests=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            exhausted=False,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["day", "model"],
            set_={
                "requests": LlmUsage.requests + 1,
                "input_tokens": LlmUsage.input_tokens + input_tokens,
                "output_tokens": LlmUsage.output_tokens + output_tokens,
            },
        )
        async with session_scope() as s:
            await s.execute(stmt)

    async def mark_exhausted(self, model: str) -> None:
        stmt = insert(LlmUsage).values(day=today(), model=model, requests=0, exhausted=True)
        stmt = stmt.on_conflict_do_update(index_elements=["day", "model"], set_={"exhausted": True})
        async with session_scope() as s:
            await s.execute(stmt)


class MemoryUsageStore:
    def __init__(self):
        self.requests: dict[str, int] = {}
        self.exhausted: set[str] = set()

    async def get(self, model: str) -> tuple[int, bool]:
        return self.requests.get(model, 0), model in self.exhausted

    async def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self.requests[model] = self.requests.get(model, 0) + 1

    async def mark_exhausted(self, model: str) -> None:
        self.exhausted.add(model)
