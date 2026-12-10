"""Quota/fallback behaviour of the LLM router, using scripted fake chat models."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from app.config import ModelLimit, Settings
from app.llm.router import FAST, LLMRouter, QuotaExhausted, RpmLimiter
from app.llm.usage import MemoryUsageStore


class Answer(BaseModel):
    value: int


class ScriptedModel:
    """Pops one behaviour per call: an Exception to raise, or a value to return."""

    def __init__(self, name, script):
        self.name = name
        self.script = list(script)
        self.calls = 0

    def _next(self):
        self.calls += 1
        item = self.script.pop(0) if self.script else "ok"
        if isinstance(item, Exception):
            raise item
        return item

    async def ainvoke(self, messages):
        return AIMessage(
            content=f"{self.name}:{self._next()}",
            usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        )

    def with_structured_output(self, schema, include_raw=False):
        model = self

        class Runner:
            async def ainvoke(self, messages):
                model._next()
                return {
                    "raw": AIMessage(content=""),
                    "parsed": schema(value=1),
                    "parsing_error": None,
                }

        return Runner()

    def bind_tools(self, tools):
        return self


DAILY = Exception(
    "429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"
)
MINUTE = Exception(
    "429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerMinutePerProjectPerModel. Please retry in 7.5s"
)


def _router(scripts, limits=None, chain=("m1", "m2")):
    settings = Settings(
        llm_fast_models=list(chain),
        llm_smart_models=list(chain),
        llm_limits=limits or {},
        llm_default_rpm=1000,
        llm_default_rpd=1000,
        gemini_api_key="x",
    )
    models = {name: ScriptedModel(name, script) for name, script in scripts.items()}
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    router = LLMRouter(
        MemoryUsageStore(), settings, model_factory=models.__getitem__, sleep=fake_sleep
    )
    return router, models, sleeps


MSG = [HumanMessage("hi")]


async def test_minute_limit_waits_and_retries_same_model():
    router, models, sleeps = _router({"m1": [MINUTE, "ok"], "m2": []})
    assert await router.text(FAST, MSG) == "m1:ok"
    assert sleeps == [8.5]  # honours "retry in 7.5s" (+1s)
    assert models["m2"].calls == 0


async def test_daily_limit_falls_back_and_is_remembered():
    router, models, _ = _router({"m1": [DAILY], "m2": []})
    assert await router.text(FAST, MSG) == "m2:ok"
    assert await router.text(FAST, MSG) == "m2:ok"
    assert models["m1"].calls == 1  # exhausted model is skipped afterwards
    assert (await router.usage.get("m1"))[1] is True
    assert (await router.usage.get("m2"))[0] == 2


async def test_local_rpd_budget_triggers_fallback_without_calling():
    router, models, _ = _router({"m1": [], "m2": []}, limits={"m1": ModelLimit(rpm=100, rpd=1)})
    await router.text(FAST, MSG)
    assert await router.text(FAST, MSG) == "m2:ok"
    assert models["m1"].calls == 1


async def test_all_exhausted_raises_quota_exhausted():
    router, _, _ = _router({"m1": [DAILY], "m2": [DAILY]})
    with pytest.raises(QuotaExhausted):
        await router.structured(FAST, MSG, Answer)


async def test_non_retryable_errors_propagate():
    router, models, _ = _router({"m1": [ValueError("400 invalid argument")], "m2": []})
    with pytest.raises(ValueError):
        await router.text(FAST, MSG)
    assert models["m2"].calls == 0


async def test_transient_errors_retry_then_fall_back():
    err = Exception("503 UNAVAILABLE model overloaded")
    router, models, _ = _router({"m1": [err] * 10, "m2": []})
    assert await router.text(FAST, MSG) == "m2:ok"


async def test_structured_returns_model_instance():
    router, _, _ = _router({"m1": [], "m2": []})
    out = await router.structured(FAST, MSG, Answer)
    assert isinstance(out, Answer) and out.value == 1


async def test_rpm_limiter_allows_burst_up_to_limit(monkeypatch):
    limiter = RpmLimiter()
    for _ in range(3):
        await limiter.acquire("m", 3)
    assert len(limiter._calls["m"]) == 3


async def test_timeouts_with_empty_message_fall_back_after_one_retry():
    import httpx

    router, models, _ = _router({"m1": [httpx.ReadTimeout(""), httpx.ReadTimeout("")], "m2": []})
    assert await router.text(FAST, MSG) == "m2:ok"
    assert models["m1"].calls == 2
    assert (await router.usage.get("m1"))[0] == 2  # failed attempts still count toward RPD


async def test_retired_model_is_skipped():
    gone = Exception("404 NOT_FOUND. models/old-model is no longer available")
    router, models, _ = _router({"m1": [gone], "m2": []})
    assert await router.text(FAST, MSG) == "m2:ok"
    assert await router.text(FAST, MSG) == "m2:ok"
    assert models["m1"].calls == 1
