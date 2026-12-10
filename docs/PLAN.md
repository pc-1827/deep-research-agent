# Deep Research Agent: Implementation Plan

## Context
We are building a multi-agent deep-research app: a planner agent, parallel researcher agents, an analyst that finds gaps in the evidence, and report writers, on LangGraph with Gemini, Exa, local embeddings and Postgres + pgvector RAG.

**Constraints and choices from the user:**
- **Limited API quota.** Gemini for the LLM agents, Exa for search, and a local embedding model, which we pick.
- **Python only for the backend.** Any framework is allowed.
- **Must showcase** a multi-agent system, LangGraph, embeddings, pgvector and RAG.
- **Product:** a React SPA, single user with no auth, run locally with docker-compose.
- **Reliability:** runs must survive restarts, resume after quota pauses and never get stuck.

**The main design driver is API quota.** Providers enforce per-minute and per-day request limits that differ by account and change often (Flash-class models were reported at about 5–15 RPM and from tens to about 1,500 requests per day). Exa bills per search request.

So the design has to:
- (a) make few LLM calls per run,
- (b) keep embeddings off the Gemini quota,
- (c) rate-limit, cache and pause or resume cleanly when quota runs out, and
- (d) keep every model ID in config.

Agent turn-taking is therefore decided in code, not by LLM-to-LLM group chat, which would spend quota on coordination.

---

## Step 0: put docs in the repo (first action after approval)
- `docs/PLAN.md`: this plan.

## 1. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Language / deps | Python 3.12, **uv** | fast, lockfile |
| API | **FastAPI** + uvicorn, Pydantic v2, pydantic-settings | async, typed |
| Agent orchestration | **LangGraph** (StateGraph, subgraphs, `Send` fan-out, `interrupt()` for human-in-the-loop) + **langgraph-checkpoint-postgres** (`AsyncPostgresSaver`) | real multi-agent graph, durable and resumable |
| LLM | **Gemini** through `langchain-google-genai` (`ChatGoogleGenerativeAI`, `.with_structured_output(Pydantic)`, tool calling) | structured output removes parsing bugs |
| Search | **Exa** through `exa-py` (`search_and_contents`, text + highlights) | full page text, so no separate crawler |
| **Embeddings** | **`fastembed`** (ONNX, CPU, no torch) with **`BAAI/bge-small-en-v1.5`** (384-d) by default; `bge-base-en-v1.5` (768-d) as a config option; a provider interface so Gemini `gemini-embedding-001` can be swapped in | local, so it uses **no LLM quota**. It embeds about 800 chunks per run in seconds on CPU |
| Reranker | fastembed `TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`) | local cross-encoder; better RAG precision |
| Vector DB | **Postgres 17 + pgvector** (`pgvector/pgvector:pg17` image), HNSW cosine index; Postgres FTS (`tsvector`) for hybrid search | one DB for everything |
| DB access | SQLAlchemy 2 (async) + asyncpg + `pgvector` python + **Alembic** | migrations |
| Chunking | `langchain-text-splitters` RecursiveCharacterTextSplitter (about 1,200 chars, 150 overlap) | standard |
| Retries | `tenacity` | backoff on 429 and 5xx |
| Job queue | **A Postgres-backed job table** (`SELECT … FOR UPDATE SKIP LOCKED`) plus a separate worker process | no Redis or Celery; durable |
| Real-time | **SSE** (`sse-starlette`), with events persisted in Postgres and fanned out through `LISTEN/NOTIFY` | simpler than websockets; replays after refresh or restart |
| Frontend | Vite + React + TS, TanStack Router and Query, Tailwind + shadcn/ui, `EventSource`, react-markdown + remark-gfm | live research feed and report view |
| Observability (optional) | LangSmith through env vars, or plain structured logs | graph traces |
| Tests | pytest + pytest-asyncio, fake LLM and recorded Exa fixtures; ruff | |

## 2. Architecture

```
React SPA ──REST + SSE──► FastAPI (api)            worker process(es)
                              │  enqueue job          │ claims job (SKIP LOCKED)
                              ▼                       ▼
                        Postgres 17 + pgvector  ◄── LangGraph research graph
                        - app tables                  (checkpointed per research_id)
                        - langgraph checkpoints        ├─ Gemini (rate-limited registry)
                        - chunks(vector, tsv)          ├─ Exa (cached, budgeted)
                        - research_events ──NOTIFY──►  └─ fastembed embed + rerank (local)
```
The planner graph runs inside the API process (short and interactive). The research graph runs in the worker (long). Both checkpoint to Postgres.

## 3. Agent design (LangGraph)

### 3a. Planner graph (human-in-the-loop, thread_id = planner session id)
`clarify` → **interrupt** (the user answers the clarifying questions) → `draft_plan` → **interrupt** (the user approves or edits the plan) → `create_research` (inserts the research row and enqueues the job).
- `clarify`: Flash-Lite, structured output `ClarifyingQuestions(questions: list[str] 2–4, is_research_topic: bool)`. If the input isn't a research topic, it redirects the user.
- `draft_plan`: Flash, `ResearchPlan(title, description, questions: 3–6, depth)`.
- Planner state survives reconnects because it lives in the checkpointer, not under a socket ID.

### 3b. Research graph (thread_id = research_id). Routing is deterministic in code; each agent is a node or subgraph.
State (TypedDict with reducers): `questions[{id, text, origin: plan|gap, status}]`, `iteration`, `findings` (append reducer), `outline`, `sections` (append reducer), `report`, `budget` (llm_calls, searches).

1. **Researcher agent** (subgraph, one per pending question, run in parallel through `Send`, concurrency capped by config):
   - `generate_queries` (Flash-Lite, structured, injects today's date) → 2–3 queries.
   - `web_search` (Exa; cache lookup; skips URLs already in `sources` for this research).
   - `ingest` (chunk → fastembed → upsert into pgvector; **awaited**, so retrieval never runs before ingestion has finished).
   - `extract_findings` (hybrid-retrieve the top 8 reranked chunks for the question → Flash-Lite writes cited findings that reference `[S<source_id>]`).
2. **Analyst agent** (self-reflective / agentic RAG): a bounded tool-calling agent (`create_react_agent`, max about 4 steps) with the tool `search_knowledge_base(query)`, which does hybrid retrieval over this research's chunks. Output is structured `Critique(coverage per question 1–5, gaps, follow_up_questions ≤2)`.
   - Conditional edge: if there are gaps and `iteration < max_iterations` (depth preset, default 1), add the gap questions and go back to the Researchers. Otherwise go to the Outliner.
3. **Outliner**: Flash, structured `Outline(sections[{title, goal, retrieval_queries[], question_ids[]}] ≤ 8)`.
4. **Section Writer agents** (parallel through `Send`): per section, hybrid search plus rerank over `retrieval_queries` with the related findings → Flash writes markdown with `[S<n>]` citations. A post-check drops or flags citation IDs that don't exist.
5. **Editor**: Flash writes only the title, executive summary, introduction, key findings and conclusion from the section drafts. Code assembles the final report and builds the **Sources list from the DB** (url, title, author, date). This keeps citations reliable and avoids hitting the output-token cap.
6. **Finalize**: saves the report, sets status `completed` and `completed_at`, and emits an event. Chunks are kept, which enables the stretch goal "chat with report".

**Call budget per run** (standard depth: 5 questions, 1 gap iteration with 2 follow-ups, 6 sections) is about 2 planner + 14 researcher + about 5 analyst + 1 outline + 6 sections + 1 editor ≈ **30 LLM calls**, spread across Flash-Lite and Flash (separate quotas). Exa usage is about 20 searches, roughly $0.15, so $10 covers about 60 runs.

**Depth presets** (`quick` / `standard` / `deep`) set the number of questions, queries per question, results per query, `max_iterations` and the number of sections.

## 4. Quota / reliability layer (`app/llm/`)
- **Model registry** maps roles (`planner`, `query_gen`, `extractor`, `analyst`, `writer`, `editor`) to an ordered fallback list of model IDs, all from `.env`.
- **Per-model async token-bucket RPM limiter.** The **daily usage counter is persisted** in the `llm_usage` table. When a model is exhausted, the next one in the chain is used.
- **429 handling:** tenacity backoff that honours the retry delay. If every model is exhausted, the job is set to `paused_quota` and the graph stops at its last checkpoint. `POST /api/research/{id}/resume`, or the worker on its next start, continues the run.
- **Exa:** a `search_cache` table keyed by a hash of query and options, a per-run search budget, and `text.max_characters` (about 10k) per page.

## 5. Data model (Alembic)
- `research` (id uuid, title, description, depth, plan jsonb, status `queued|running|paused_quota|failed|completed`, error, created/started/completed_at, worker_heartbeat)
- `sources` (id, research_id, url, title, author, published_at, favicon, content_hash; unique on research_id + url)
- `chunks` (id, source_id, research_id, idx, content, `embedding vector(384)`, `tsv tsvector GENERATED`, HNSW + GIN indexes)
- `reports` (research_id PK, markdown, created_at)
- `research_events` (bigserial id, research_id, type, payload jsonb, created_at): timeline, feed and agent log
- `llm_usage` (day, model, requests, input/output tokens), `search_cache` (key, response jsonb, created_at)
- LangGraph checkpoint tables, created by `AsyncPostgresSaver.setup()`

Hybrid retrieval combines a pgvector cosine top-k and a `ts_rank` top-k, both filtered by research_id, merges them with **Reciprocal Rank Fusion**, and then applies the cross-encoder rerank.

## 6. API (FastAPI, no auth)
- `POST /api/planner/sessions` {query} → clarifying questions; `POST /api/planner/sessions/{id}/answer` {answers} → draft plan; `POST /api/planner/sessions/{id}/approve` {plan edits?} → research_id
- `GET /api/research`, `GET /api/research/{id}`, `GET /api/research/{id}/report`, `POST /api/research/{id}/resume`, `DELETE /api/research/{id}`
- `GET /api/research/{id}/events` (SSE): replays from `Last-Event-ID`, then streams live through LISTEN/NOTIFY
- Event types: `status`, `timeline` (questions, analysis, writing), `search` (query), `sources` (cards), `agent_log` (short node-level messages written in code, not with LLM calls), `report_ready`, `error`

## 7. Frontend (React SPA)
Routes: `/` (planner chat: query → clarifying questions → editable plan → start), `/research/:id` (live timeline, feed cards, agent activity log, elapsed time, source favicons), report view (markdown, citation hover, copy and print to PDF), `/history`. It uses `EventSource` with automatic reconnect and replay, and a clean, minimal look.

## 8. Repo layout
```
docker-compose.yml        # postgres(pgvector), api, worker, frontend
.env.example              # GEMINI_API_KEY, EXA_API_KEY, model IDs per role, RPM/RPD, EMBED_MODEL, DB URL
docs/                     # PLAN.md, architecture, demo
backend/
  pyproject.toml, alembic/
  app/
    main.py, config.py, cli.py           # cli: run a research headless
    api/        planner.py, research.py, events.py
    db/         models.py, session.py
    llm/        registry.py, ratelimit.py, usage.py
    search/     exa.py
    rag/        chunking.py, embeddings.py, store.py (upsert, hybrid search), rerank.py
    agents/
      planner/  graph.py, prompts.py, schemas.py
      research/ graph.py, state.py, prompts.py, schemas.py,
                nodes/ researcher.py, analyst.py, outliner.py, writer.py, editor.py, finalize.py
    events/     bus.py (insert + NOTIFY, listener)
    worker/     main.py (claim, heartbeat, resume stale jobs)
  tests/
frontend/
```

## 9. Reliability by design
| Risk | Approach |
|---|---|
| State, vectors and queues lost on restart | Postgres for everything and the LangGraph checkpointer |
| Only one research at a time | worker semaphore and multiple workers (`SKIP LOCKED`) |
| Ingestion race (fire-and-forget) | ingestion awaited inside the graph node |
| Duplicate crawled URLs | unique (research_id, url) |
| No failure state or completion time | `failed` and `paused_quota` statuses, error stored, resume endpoint, timestamps |
| LLM-driven control flow and chatty agent chat | deterministic conditional edges; agent log written in code |
| Planner tied to a socket connection | checkpointed planner thread |
| Fragile citations | `[S<id>]` citations validated, Sources list built from the DB |
| Required but unused config, test endpoints, debug file writes | only the settings that are used; no leftovers |

Auth, email notifications and share links are out of scope (single user).

## 10. Build phases
1. **Scaffold:** docs, uv project, docker-compose (pgvector), settings, Alembic models and migration, ruff and pytest.
2. **Foundations:** LLM registry, limiter and usage; Exa client and cache; chunking, fastembed embeddings, pgvector store, hybrid search and rerank. Unit tests with fakes.
3. **Research graph, headless:** `uv run python -m app.cli research "topic" --depth quick` writes a report to stdout or a file. This proves the core before any UI.
4. **Planner graph, API, worker and SSE event bus,** plus pause and resume.
5. **React frontend.**
6. **Hardening and stretch:** resume tests, quota simulation, LangSmith traces, and "chat with this research" (a RAG Q&A over the stored chunks).

## 11. Verification
- `docker compose up -d db`, run `alembic upgrade head`, and check that `\dx` shows `vector`.
- `uv run pytest`: unit tests for chunking, RRF and hybrid SQL, citation validation, rate limiter and fallback, and graph routing with a fake LLM and recorded Exa responses.
- Run the headless CLI at quick depth end to end with real keys. Check the report has the expected sections, every `[S<n>]` resolves to a source, and `llm_usage` shows about 20–30 calls.
- Durability: kill the worker mid-run and restart it. The run resumes from the last checkpoint and creates no duplicate sources.
- Quota: set the RPD to 1 in config, confirm the run goes to `paused_quota`, then resume it.
- UI: full flow from planner chat to live feed to report. Refresh mid-run and confirm the feed replays over SSE.

---

## Build status (2026-12-05)
Phases 1–5 are built and tested without API keys. Every piece except the live Gemini and Exa calls ran against real Postgres, pgvector, the LangGraph checkpointer and the local fastembed models:
- 25 backend tests: graph runs with fakes (gap loop, depth budget, dedup, resume after failure), router quota/fallback behaviour, citations, Postgres integration (hybrid search, atomic search budget, usage, LISTEN/NOTIFY stream), the planner HITL flow over HTTP, and a worker that pauses on quota and resumes to completion.
- The UI was checked in headless Chrome: planner flow, live view (timeline, feed, paused banner) and report view.
- `docker compose up` was verified: migrate, api, worker, frontend.

Changes from the plan above:
- The UI uses small hand-written Tailwind components instead of the shadcn/ui CLI.
- The Researcher is one LangGraph node that runs its steps in sequence, not a nested subgraph. This keeps `Send` fan-out and checkpoint resume simple.
- The Analyst's tool loop is a hand-written, bounded `bind_tools` loop rather than `create_react_agent`, which is deprecated in LangGraph 1.x.

Still to do once keys are added: real end-to-end runs, prompt and quality tuning, Gemini structured-output edge cases, and the phase 6 stretch goals (chat with a report, LangSmith traces).

## Live verification with real keys (2026-12-05)
- **Models** (`app.cli models` plus probes): `gemini-2.5-flash` has been retired (404). Working chains: fast = `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` (15 RPM / 500 RPD each); smart = `gemini-3.6-flash` → `gemini-3.8-flash` (5 RPM / 20 RPD each; 3.8 is slow, ~90 s) → the flash-lite models as a last resort. `gemini-4-hydrogen` timed out, so it is not used.
- **Quick run** (CLI, solid-state batteries): completed in 5.4 min. 11 LLM calls (6 fast / 5 smart), 6 searches, about 2.8k words, 16 sources. Spot-checked citations matched the source text.
- **Standard run** (full Docker stack: planner over HTTP → worker → UI): completed in 11.4 min. About 4.2k words, 28 sources, 233 citation links, 15 searches. The Analyst made a real tool call. One transient Gemini error was retried and recovered.
- **Fixes from these runs:** the router now skips retired models (404) instead of failing, and classifies `ReadTimeout` (empty message) as transient with one retry then fallback, so a slow model can't stall the run for minutes. Failed attempts count toward RPD. Temperature is no longer sent (Gemini 3.x ignores it). The writer prompt forbids code-block/ASCII tables (citations inside them rendered as raw text).
- **Capacity:** a standard run uses about 13 smart calls, so the 20-RPD smart models allow roughly 3 standard runs a day at full quality. After that, the chain falls back to the flash-lite models (500 RPD) automatically.
