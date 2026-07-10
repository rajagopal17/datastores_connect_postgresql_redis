# RAG query pipeline: Postgres (pgvector) + Redis

Ask a natural-language question. It gets embedded, matched against a
pgvector table in PostgreSQL, reranked, and answered by an LLM grounded in
the retrieved passages. The last 10 question/answer pairs are cached in
Redis; asking the same question again returns the cached answer without
touching Postgres or the LLM.

**This project is read-only against Postgres.** It never inserts, updates,
or creates tables. Ingestion (getting documents and their embeddings into
the table in the first place) is out of scope here — bring your own table.

## Architecture

```
question
   │
   ▼
[1] Redis cache lookup (exact, normalised question text)  ──▶ hit ──▶ answer
   │ miss
   ▼
[2] embed question             (llm.LLM.embed, OpenAI text-embedding-3-small)
   ▼
[3] pgvector nearest-neighbour search, top RAG_RETRIEVAL_K (datastores.postgres.search)
   ▼
[4] rerank down to top RAG_RERANK_K            (rag.reranker, flashrank cross-encoder)
   ▼
[5] generate answer grounded in those passages (llm.LLM.chat, OpenAI gpt-4o-mini)
   ▼
[6] cache (question, answer), capped at RAG_CACHE_MAX_SIZE (rag.cache.QACache)
   ▼
answer
```

See `config_explainer.txt` for what each moving part owns and why.

## Project layout

```
datastores/     vendored package: PostgreSQL (read-only, pgvector search) + Redis,
                 plus an in-memory adapter used only by tests. See datastores/DESIGN.md
                 conventions inline in each module's docstring.
llm/             vendored package: one interface over OpenAI chat + embeddings,
                 with retry/backoff/circuit-breaker/budget baked in.
rag/             this project's own code -- the query pipeline that composes
                 datastores + llm:
  config.py        which table/columns to search, retrieval/rerank/cache sizes
  cache.py         the Redis-backed Q&A cache (last N pairs)
  reranker.py      cross-encoder reranking (flashrank), or a no-op passthrough
  pipeline.py      RAGPipeline.ask() -- the flow described above
  cli.py           `python -m rag.cli "question"` / interactive loop
tests/
  test_datastores.py   datastores' own tests (in-memory adapters, no DB needed)
  test_llm.py          llm's own tests (fake provider, no network needed)
  test_rag_pipeline.py this project's tests (in-memory + fake, no DB/network/key)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in real values; .env is already gitignored
```

Required in `.env`:

- `OPENAI_API_KEY` — used for both chat and embeddings.
- `DB_HOST` / `DB_PORT` / `DB_NAME` / `DB_USER` / `DB_PASSWORD` — Postgres connection.
- `REDIS_URL` / `REDIS_KEY_PREFIX` — Redis connection, and a namespace so this
  app's cache doesn't collide with anything else on the same Redis instance.
- `TABLE_NAME` — the pgvector table to search. Must have (at minimum) an id
  column, a text content column, and a `vector` column named per
  `RAG_VECTOR_COLUMN` (default `embedding`).

## Running

```bash
python -m rag.cli "What is the depreciation policy?"

# or interactively:
python -m rag.cli
> What is the depreciation policy?
[live] Straight-line over 5 years, per [1].
> What is the depreciation policy?
[cache] Straight-line over 5 years, per [1].
```

## Testing

```bash
python -m pytest tests/
```

All three test files run with no database, no Redis, and no API key — each
package's in-memory/fake adapter stands in for the real one. `test_datastores.py`
has one opt-in integration test against a real Postgres, gated on `DB_DSN`
being set; everything else is a pure unit test.
