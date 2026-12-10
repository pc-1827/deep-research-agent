"""FastAPI app: planner (human-in-the-loop) + research API + SSE event stream.

uv run uvicorn app.main:app --reload --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agents.planner.graph import PlannerDeps, build_planner_graph
from app.api import planner, research
from app.checkpoint import postgres_checkpointer
from app.config import get_settings
from app.llm.router import LLMRouter, MissingApiKey, QuotaExhausted
from app.llm.usage import PgUsageStore
from app.worker import jobs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with postgres_checkpointer() as saver:
        app.state.checkpointer = saver
        app.state.planner_graph = build_planner_graph(saver)
        app.state.planner_deps = PlannerDeps(
            llm=LLMRouter(PgUsageStore()), create_research=jobs.create_research
        )
        yield


app = FastAPI(title="Deep Research Agent", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(planner.router)
app.include_router(research.router)


@app.exception_handler(QuotaExhausted)
async def _quota(_: Request, exc: QuotaExhausted):
    return JSONResponse(status_code=429, content={"detail": f"LLM quota exhausted: {exc}"})


@app.exception_handler(MissingApiKey)
async def _missing_key(_: Request, exc: MissingApiKey):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/health")
async def health():
    s = get_settings()
    return {"ok": True, "gemini_key": bool(s.gemini_api_key), "exa_key": bool(s.exa_api_key)}
