# Deep Research Agent

A zero-cost, multi-agent deep-research system. You describe a topic. A planner agent asks
clarifying questions and drafts a plan you can edit. Then a team of agents searches the web, builds a
vector knowledge base, finds its own gaps, and writes a cited report while you watch live.

Inspired by [Apollo](https://github.com/manasseh-zw/apollo) (see [docs/apollo-reference-analysis.md](docs/apollo-reference-analysis.md)),
rebuilt in Python. The full design is in [docs/PLAN.md](docs/PLAN.md).

## Demo

![Demo: planner chat, live multi-agent research, cited report](docs/demo.gif)

A real quick-depth run on the Gemini free tier, sped up. Full-resolution video: [docs/demo.mp4](docs/demo.mp4).

## Architecture

![Architecture](docs/architecture.svg)

| | |
|---|---|
| Agents / orchestration | **LangGraph**: planner graph with human-in-the-loop `interrupt()`, research graph with parallel `Send` fan-out, a self-reflective analyst loop, and a Postgres checkpointer (runs survive restarts) |
| LLM | **Gemini free tier** through `langchain-google-genai`. A quota-aware router handles fallback chains, an RPM limiter, a persisted daily counter, and pause/resume when quota is exhausted |
| Search | **Exa** (free credits): full page text, cached in Postgres, with a search budget per run |
| Embeddings / rerank | **fastembed**, local and on CPU: `BAAI/bge-small-en-v1.5` (384-d) and the `ms-marco-MiniLM` cross-encoder. Free, unlimited, and uses no Gemini quota |
| RAG | **Postgres + pgvector**: HNSW cosine plus full-text search, fused with Reciprocal Rank Fusion, then cross-encoder reranking |
| API / realtime | FastAPI, with SSE backed by stored events and `LISTEN/NOTIFY` (refreshing the page replays the feed) |
| UI | React + Vite + TanStack Router/Query + Tailwind |

## Agents

```
Planner  (clarify -> [you answer] -> draft plan -> [you edit/approve])
   |
   v  job queued in Postgres, claimed by the worker
prepare -> Researcher x N (parallel) -> Analyst --gap questions--> Researcher x M
                                           |
                                           v
                       Outliner -> Section Writer x K (parallel) -> Editor -> finalize
```
- **Researcher**: writes search queries, runs Exa search, then chunks and embeds pages into pgvector. It retrieves the most relevant chunks with hybrid search and reranking, and writes cited notes.
- **Analyst**: a tool-calling agent that probes the knowledge base (`search_knowledge_base`), scores how well each question is covered, and can add up to 2 follow-up questions per loop.
- **Outliner / Writers / Editor**: plan the report sections, write each section from evidence it retrieves itself, and frame the report. Citations `[S<id>]` are checked against the database and renumbered. The Sources list is generated from the database, not by the LLM.

A standard run makes about 30 Gemini calls and about 20 Exa searches. Choose `quick` / `standard` / `deep` when you approve the plan.

## Run it

```bash
cp .env.example .env        # add GEMINI_API_KEY and EXA_API_KEY; set the model limits from AI Studio
docker compose up --build   # db, migrations, api :8000, worker, ui :5173
open http://localhost:5173
```

The first start downloads the local embedding and reranker models (about 150 MB) into `.fastembed_cache/`.

### Local development (without Docker for the app)

```bash
docker compose up -d db
cd backend
uv sync
uv run alembic upgrade head
uv run python -m app.cli check          # DB, keys, local models
uv run python -m app.cli models         # Gemini models available to your key
uv run uvicorn app.main:app --reload --port 8000
uv run python -m app.worker.main        # in another terminal
cd ../frontend && npm install && npm run dev
```

Headless (no UI): `uv run python -m app.cli research "your topic" --depth quick` writes `reports/<id>.md`.

### Tests

```bash
cd backend && uv run pytest     # unit + graph tests with fakes, plus integration tests against the docker Postgres
```

## How the model is chosen for each call

The sidebar lists every model configured in `.env`. Which one answers a given call is decided in [backend/app/llm/router.py](backend/app/llm/router.py):

1. **Each agent step asks for a tier, not a model.** Cheap, high-volume steps use the **fast** tier: clarifying questions, search-query generation and research notes. Steps where quality matters use the **smart** tier: the research plan, gap analysis, outline, section writing and final edit.
2. **Each tier is an ordered fallback chain** from `.env`:
   - `LLM_FAST_MODELS=gemini-3.5-flash-lite,gemini-3.1-flash-lite`
   - `LLM_SMART_MODELS=gemini-3.6-flash,gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite`
3. **The first model in the chain that still has quota gets the call.** A model is skipped when its request count for the day (stored in Postgres, shown as `19/20` in the sidebar) has reached its `rpd` in `LLM_LIMITS`. It is also skipped when Google returned a daily-quota error or "model not found" for it today.
4. **Per-minute limits are handled without switching:** a local limiter keeps each model under its `rpm`, and a per-minute 429 waits for the delay Google suggests, then retries the same model.
5. **Errors move down the chain:** a timeout or 5xx gets one retry, then the next model is tried. When every model in a tier is out of quota, the run **pauses** (status *Paused (quota)*) and resumes from its checkpoint later.

So on a fresh day, smart steps run on `gemini-3.6-flash`. After its 20 daily requests (about 1.5 standard runs), they move to `gemini-3.8-flash`, then to the flash-lite models, which keeps runs going at lower quality. The model each call actually used is counted in `llm_usage`, and `uv run python -m app.cli usage` prints it.

## Free-tier notes
- Gemini free-tier limits differ by model and account and change often. Put your real numbers in `LLM_LIMITS`. The router keeps under them and falls back to the next model in the chain. When everything is exhausted, the run pauses as **Paused (quota)** and resumes automatically after `QUOTA_RETRY_MINUTES`, or when you click *Resume now*. It continues from the last checkpoint.
- Exa results are cached, so resumes and reruns of the same query cost no credits.
- `GET /api/usage` (shown in the sidebar) reports today's request count for each model.
