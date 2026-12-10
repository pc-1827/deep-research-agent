"""Exa web search. Returns full page text so no separate crawler is needed.

Responses are cached in Postgres by (query, options) so re-runs and resumes make no new search requests.
"""

import hashlib
import json
import logging
from typing import Protocol

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings, get_settings
from app.rag.store import Store
from app.rag.types import SearchResult

log = logging.getLogger(__name__)


class SearchCreditsExhausted(Exception):
    """Exa returned 402: the account has no credits left."""


class SearchUnavailable(Exception):
    pass


class SearchClient(Protocol):
    async def search(self, query: str, num_results: int) -> list[SearchResult]: ...


def _retryable(err: BaseException) -> bool:
    if isinstance(err, httpx.HTTPStatusError):
        return err.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(err, httpx.TransportError)


class ExaSearch:
    def __init__(self, store: Store | None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = store
        self._client = httpx.AsyncClient(base_url=self.settings.exa_base_url, timeout=60)

    def _payload(self, query: str, num_results: int) -> dict:
        payload = {
            "query": query,
            "type": "auto",
            "numResults": num_results,
            "contents": {
                "text": {"maxCharacters": self.settings.exa_max_characters},
                "highlights": {"numSentences": 2, "highlightsPerUrl": 1},
            },
        }
        if self.settings.exa_exclude_domains:
            payload["excludeDomains"] = self.settings.exa_exclude_domains
        return payload

    @retry(
        retry=retry_if_exception(_retryable),
        wait=wait_exponential(multiplier=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _post(self, payload: dict) -> dict:
        if not self.settings.exa_api_key:
            raise SearchUnavailable("EXA_API_KEY is not set (add it to .env)")
        resp = await self._client.post(
            "/search", json=payload, headers={"x-api-key": self.settings.exa_api_key}
        )
        if resp.status_code == 402:
            raise SearchCreditsExhausted("Exa credits exhausted (HTTP 402)")
        resp.raise_for_status()
        return resp.json()

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        payload = self._payload(query, num_results)
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        data = await self.store.cache_get(key) if self.store else None
        if data is None:
            data = await self._post(payload)
            if self.store:
                await self.store.cache_put(key, data)
        else:
            log.info("exa cache hit: %s", query)
        return [parse_result(r) for r in data.get("results", []) if r.get("url")]

    async def aclose(self) -> None:
        await self._client.aclose()


def parse_result(r: dict) -> SearchResult:
    return SearchResult(
        url=r["url"],
        title=r.get("title"),
        author=r.get("author"),
        published=(r.get("publishedDate") or "")[:10] or None,
        text=r.get("text") or "",
        highlights=r.get("highlights") or [],
        favicon=r.get("favicon"),
    )
