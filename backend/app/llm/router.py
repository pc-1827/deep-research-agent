"""Quota-aware LLM access for every agent.

* Two tiers ("fast", "smart"), each an ordered fallback chain of Gemini model ids from config.
* Per-model RPM limiter (in process) + persisted per-day request counter (RPD).
* Per-minute 429 -> wait (honouring the server's retry delay) and retry the same model.
* Per-day 429 / local RPD reached -> mark the model exhausted today, fall back to the next one.
* Every model exhausted -> QuotaExhausted, which pauses the research run (resumable later).
"""

import asyncio
import logging
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm.usage import UsageStore

log = logging.getLogger(__name__)

FAST = "fast"
SMART = "smart"

M = TypeVar("M", bound=BaseModel)


class QuotaExhausted(Exception):
    """All models in a tier are out of quota for today."""


class MissingApiKey(Exception):
    pass


class LLMOutputError(Exception):
    """The model answered but the output could not be parsed."""


class RpmLimiter:
    """Sliding-window limiter: at most `rpm` calls per 60s per model."""

    def __init__(self):
        self._calls: dict[str, deque[float]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def acquire(self, model: str, rpm: int) -> None:
        lock = self._locks.setdefault(model, asyncio.Lock())
        async with lock:
            window = self._calls.setdefault(model, deque())
            while True:
                now = time.monotonic()
                while window and now - window[0] >= 60:
                    window.popleft()
                if len(window) < max(rpm, 1):
                    window.append(now)
                    return
                await asyncio.sleep(60 - (now - window[0]) + 0.05)


_RETRY_RE = re.compile(r"retry(?:_?delay)?\W{0,6}(?:in\s+)?([\d.]+)\s*s", re.IGNORECASE)


def _is_rate_limit(err: Exception) -> bool:
    msg = str(err)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()


def _is_daily_quota(err: Exception) -> bool:
    msg = str(err)
    return "PerDay" in msg or "per day" in msg.lower() or "daily" in msg.lower()


def _is_timeout(err: BaseException) -> bool:
    # httpx.ReadTimeout & friends have an empty str(), so classify by type as well as text
    import httpx

    return (
        isinstance(err, TimeoutError | httpx.TimeoutException)
        or "timeout" in type(err).__name__.lower()
        or "deadline" in str(err).lower()
    )


def _is_transient(err: Exception) -> bool:
    msg = str(err).lower()
    markers = ("500", "502", "503", "504", "unavailable", "overloaded", "timed out")
    return _is_timeout(err) or any(t in msg for t in markers)


def _is_model_gone(err: Exception) -> bool:
    """Retired / unknown model id (404): skip it instead of failing the run."""
    msg = str(err)
    return (
        "NOT_FOUND" in msg or "no longer available" in msg or "ModelNotFound" in type(err).__name__
    )


def _retry_delay(err: Exception, default: float) -> float:
    m = _RETRY_RE.search(str(err))
    return min(float(m.group(1)) + 1, 120) if m else default


def gemini_factory(settings: Settings) -> Callable[[str], BaseChatModel]:
    def make(model: str) -> BaseChatModel:
        if not settings.gemini_api_key:
            raise MissingApiKey("GEMINI_API_KEY is not set (add it to .env)")
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {}
        if settings.llm_temperature is not None:
            kwargs["temperature"] = settings.llm_temperature
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=settings.gemini_api_key,
            max_retries=1,  # this router owns retries/fallback
            timeout=settings.llm_timeout_s,
            **kwargs,
        )

    return make


class LLMRouter:
    def __init__(
        self,
        usage: UsageStore,
        settings: Settings | None = None,
        model_factory: Callable[[str], BaseChatModel] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.settings = settings or get_settings()
        self.usage = usage
        self._factory = model_factory or gemini_factory(self.settings)
        self._models: dict[str, BaseChatModel] = {}
        self._limiter = RpmLimiter()
        self._sleep = sleep
        self.calls_by_model: dict[str, int] = {}

    def chain(self, tier: str) -> list[str]:
        return self.settings.llm_fast_models if tier == FAST else self.settings.llm_smart_models

    def _model(self, name: str) -> BaseChatModel:
        if name not in self._models:
            self._models[name] = self._factory(name)
        return self._models[name]

    async def _run(self, tier: str, call: Callable[[BaseChatModel], Awaitable[Any]]) -> Any:
        last_err: Exception | None = None
        for model_name in self.chain(tier):
            limit = self.settings.limit_for(model_name)
            used, exhausted = await self.usage.get(model_name)
            if exhausted or used >= limit.rpd:
                log.info("skip %s: daily quota used (%s/%s)", model_name, used, limit.rpd)
                continue
            model = self._model(model_name)
            for attempt in range(self.settings.llm_rate_retries + 1):
                await self._limiter.acquire(model_name, limit.rpm)
                try:
                    result, usage_meta = await call(model)
                except Exception as err:  # noqa: BLE001 - classify provider errors
                    last_err = err
                    if _is_rate_limit(err):
                        if _is_daily_quota(err):
                            log.warning("%s daily quota exhausted: %s", model_name, err)
                            await self.usage.mark_exhausted(model_name)
                            break
                        delay = _retry_delay(err, 15 * (attempt + 1))
                        log.warning("%s rate limited, retry in %.0fs", model_name, delay)
                        await self._sleep(delay)
                        continue
                    if _is_model_gone(err):
                        log.warning("%s unavailable (%s); skipping it today", model_name, err)
                        await self.usage.mark_exhausted(model_name)
                        break
                    if _is_transient(err):
                        # the request probably counted against the daily quota anyway
                        await self.usage.record(model_name, 0, 0)
                        if attempt == 0:  # one retry, then fall back (slow models can stall ~3 min)
                            log.warning(
                                "%s transient error (%s), retrying once",
                                model_name,
                                type(err).__name__,
                            )
                            await self._sleep(5)
                            continue
                        log.warning(
                            "%s failed twice (%s); trying next model",
                            model_name,
                            type(err).__name__,
                        )
                        break
                    raise
                await self.usage.record(
                    model_name,
                    int((usage_meta or {}).get("input_tokens", 0)),
                    int((usage_meta or {}).get("output_tokens", 0)),
                )
                self.calls_by_model[model_name] = self.calls_by_model.get(model_name, 0) + 1
                return result
        raise QuotaExhausted(
            f"No model left in the '{tier}' tier ({', '.join(self.chain(tier))}). Last error: {last_err}"
        )

    async def structured(self, tier: str, messages: Sequence[BaseMessage], schema: type[M]) -> M:
        async def call(model: BaseChatModel):
            out = await model.with_structured_output(schema, include_raw=True).ainvoke(
                list(messages)
            )
            raw: AIMessage | None = out.get("raw")
            parsed = out.get("parsed")
            if parsed is None:
                raise LLMOutputError(
                    f"could not parse {schema.__name__}: {out.get('parsing_error')}"
                )
            if isinstance(parsed, dict):
                parsed = schema.model_validate(parsed)
            return parsed, getattr(raw, "usage_metadata", None)

        try:
            return await self._run(tier, call)
        except LLMOutputError:
            # one more try: models occasionally emit truncated/invalid JSON
            return await self._run(tier, call)

    async def text(self, tier: str, messages: Sequence[BaseMessage]) -> str:
        async def call(model: BaseChatModel):
            msg = await model.ainvoke(list(messages))
            return message_text(msg), getattr(msg, "usage_metadata", None)

        return await self._run(tier, call)

    async def with_tools(
        self, tier: str, messages: Sequence[BaseMessage], tools: Sequence[Any]
    ) -> AIMessage:
        async def call(model: BaseChatModel):
            msg = await model.bind_tools(list(tools)).ainvoke(list(messages))
            return msg, getattr(msg, "usage_metadata", None)

        return await self._run(tier, call)


def message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    # newer providers return content blocks
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
