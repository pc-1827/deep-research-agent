"""Application settings, loaded from environment variables / .env.

Every model id and quota number lives here so provider quota changes never need a code change.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class ModelLimit(BaseModel):
    rpm: int = 5
    rpd: int = 20


@dataclass(frozen=True)
class DepthPreset:
    max_questions: int
    queries_per_question: int
    results_per_query: int
    max_iterations: int  # gap-analysis loops back to the researchers
    max_sections: int
    max_searches: int  # hard Exa budget per research run


DEPTH_PRESETS: dict[str, DepthPreset] = {
    "quick": DepthPreset(3, 2, 4, 0, 4, 10),
    "standard": DepthPreset(5, 3, 5, 1, 6, 25),
    "deep": DepthPreset(6, 3, 6, 2, 8, 50),
}


def _csv(value: str | list[str]) -> list[str]:
    if isinstance(value, list):
        return value
    return [v.strip() for v in value.split(",") if v.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # --- infra ---
    database_url: str = "postgresql+psycopg://dra:dra@localhost:5433/dra"
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )

    # --- keys ---
    gemini_api_key: str | None = None
    exa_api_key: str | None = None

    # --- LLM routing: ordered fallback chains (comma separated in env) ---
    # "fast" tier: clarify, query generation, finding extraction
    # "smart" tier: plan drafting, analysis, outline, section writing, editing
    llm_fast_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    )
    llm_smart_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    )
    # per-model limits, JSON: {"gemini-3.6-flash": {"rpm": 5, "rpd": 20}}
    llm_limits: dict[str, ModelLimit] = Field(default_factory=dict)
    llm_default_rpm: int = 5
    llm_default_rpd: int = 20
    llm_temperature: float | None = None  # None = model default (Gemini 3.x ignores it anyway)
    llm_timeout_s: float = 180.0
    llm_rate_retries: int = 4  # retries on per-minute 429s before falling back

    # --- search (Exa) ---
    exa_base_url: str = "https://api.exa.ai"
    exa_max_characters: int = 10_000
    exa_exclude_domains: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # --- RAG ---
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384  # must match the migration; change both together
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_enabled: bool = True
    chunk_size: int = 1200
    chunk_overlap: int = 150
    fastembed_cache_dir: str = str(REPO_ROOT / ".fastembed_cache")

    # --- worker ---
    worker_concurrency: int = 1  # research runs in parallel per worker process
    graph_max_concurrency: int = 3  # parallel researcher/writer branches
    worker_poll_s: float = 2.0
    worker_stale_after_s: int = 120
    quota_retry_minutes: int = 60  # auto-resume of runs paused on quota

    def limit_for(self, model: str) -> ModelLimit:
        return self.llm_limits.get(
            model, ModelLimit(rpm=self.llm_default_rpm, rpd=self.llm_default_rpd)
        )

    @property
    def psycopg_url(self) -> str:
        """Plain libpq URL (for psycopg / the LangGraph checkpointer)."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")

    @field_validator(
        "cors_origins", "llm_fast_models", "llm_smart_models", "exa_exclude_domains", mode="before"
    )
    @classmethod
    def _split_csv(cls, v):
        return _csv(v)


@lru_cache
def get_settings() -> Settings:
    return Settings()
