"""Tests for the Datastores interface.

Run with:   pytest tests/test_datastores.py

Everything here crosses the *interface*, never reaches past it, and needs no
database. That is the payoff of the in-memory adapter: the contract these
tests pin down is the same contract PostgresStore honours, so a caller that
passes against the fake behaves against the real store.

The integration test at the bottom is opt-in, skipped unless DB_DSN is set.
It exists to check the one thing the fake cannot: that psycopg, pgvector, and
your actual index agree with each other.
"""

from __future__ import annotations

import os

import pytest

from datastores import ConfigError, Distance, SchemaMismatch
from datastores.config import DatastoreConfig, PostgresConfig
from datastores.errors import QueryFailed
from datastores.memory import AsyncInMemoryRedis, InMemoryPostgres, InMemoryRedis


# ─── Distance: the contract that prevents the L2-vs-cosine bug ───────────────

def test_each_metric_maps_to_its_pgvector_operator():
    assert Distance.COSINE.operator == "<=>"
    assert Distance.L2.operator == "<->"
    assert Distance.INNER.operator == "<#>"


def test_higher_score_always_means_more_similar():
    """The three operators disagree about direction. The score must not."""
    # Cosine distance 0 == identical.
    assert Distance.COSINE.score_from_distance(0.0) > Distance.COSINE.score_from_distance(1.0)
    # L2 distance 0 == identical.
    assert Distance.L2.score_from_distance(0.0) > Distance.L2.score_from_distance(5.0)
    # pgvector negates the inner product, so "more negative" == more similar.
    assert Distance.INNER.score_from_distance(-9.0) > Distance.INNER.score_from_distance(-1.0)


def test_metric_cannot_be_a_raw_operator_string():
    """A caller cannot smuggle `<->` in where a metric belongs."""
    with pytest.raises(ValueError):
        Distance("<->")


# ─── Vector search, through the interface ────────────────────────────────────

@pytest.fixture
def seeded() -> InMemoryPostgres:
    store = InMemoryPostgres()
    store.seed(
        "documents",
        [
            {"id": 1, "content": "invoice processing", "embedding": [1.0, 0.0], "metadata": {"cat": "fin"}},
            {"id": 2, "content": "shipping manifest", "embedding": [0.0, 1.0], "metadata": {"cat": "ops"}},
            {"id": 3, "content": "invoice reconciliation", "embedding": [0.9, 0.1], "metadata": {"cat": "fin"}},
        ],
    )
    return store


def test_search_returns_most_similar_first(seeded):
    hits = seeded.search("documents", [1.0, 0.0], k=3)
    assert [h.id for h in hits] == [1, 3, 2]


def test_search_respects_k(seeded):
    assert len(seeded.search("documents", [1.0, 0.0], k=2)) == 2


def test_search_carries_metadata_across_the_seam(seeded):
    assert seeded.search("documents", [1.0, 0.0], k=1)[0].metadata == {"cat": "fin"}


def test_score_is_descending_even_though_distance_ascends(seeded):
    hits = seeded.search("documents", [1.0, 0.0], k=3)
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_every_metric_ranks_the_obvious_neighbour_first(seeded):
    """Not a tautology: each metric computes a different number. All must agree here."""
    for metric in Distance:
        hits = seeded.search("documents", [1.0, 0.0], k=1, metric=metric)
        assert hits[0].id == 1, f"{metric} ranked {hits[0].id} first"


def test_dimension_mismatch_raises_schema_mismatch(seeded):
    with pytest.raises(SchemaMismatch, match="dimension"):
        seeded.search("documents", [1.0, 0.0, 0.0])


def test_unknown_table_raises_schema_mismatch(seeded):
    with pytest.raises(SchemaMismatch):
        seeded.search("nope", [1.0, 0.0])


def test_unknown_column_raises_schema_mismatch(seeded):
    with pytest.raises(SchemaMismatch, match="vec"):
        seeded.search("documents", [1.0, 0.0], vector_column="vec")


def test_fake_refuses_arbitrary_sql_rather_than_pretending(seeded):
    """The fake is not a query engine, and says so instead of returning []."""
    with pytest.raises(NotImplementedError):
        seeded.query("SELECT * FROM documents WHERE id = 1")


# ─── Redis, through the interface ────────────────────────────────────────────

def test_values_round_trip_as_json():
    store = InMemoryRedis()
    store.set("session", {"user": "raj", "turns": 3})
    assert store.get("session") == {"user": "raj", "turns": 3}


def test_absent_key_returns_none_rather_than_raising():
    assert InMemoryRedis().get("never-written") is None


def test_unserialisable_value_fails_at_write_not_at_read():
    """The real adapter raises here too. If the fake didn't, tests would miss it."""
    store = InMemoryRedis()
    with pytest.raises(QueryFailed, match="JSON-serialisable"):
        store.set("bad", {"when": object()})


def test_ttl_expires_the_key():
    store = InMemoryRedis()
    store.set("short", "value", ttl_seconds=60)
    assert store.get("short") == "value"
    store.now += 61
    assert store.get("short") is None


def test_list_is_capped_and_reads_oldest_first():
    store = InMemoryRedis()
    for i in range(5):
        store.append_to_list("history", i, max_length=3)
    assert store.read_list("history") == [2, 3, 4]


def test_keys_are_namespaced_by_prefix():
    a, b = InMemoryRedis("app-a"), InMemoryRedis("app-b")
    a.set("shared", 1)
    assert a._key("shared") != b._key("shared")


# ─── Config: fails once, with everything wrong listed ────────────────────────

def test_config_reports_every_problem_at_once(monkeypatch):
    monkeypatch.setenv("DB_PORT", "not-a-number")
    monkeypatch.setenv("DB_NAME", "mydb")
    monkeypatch.setenv("DB_USER", "postgres")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    monkeypatch.delenv("REDIS_KEY_PREFIX", raising=False)

    with pytest.raises(ConfigError) as caught:
        DatastoreConfig.from_env()

    problems = "\n".join(caught.value.problems)
    assert "DB_PORT" in problems
    assert "REDIS_KEY_PREFIX" in problems


def test_absent_store_is_not_a_config_error(monkeypatch):
    """A Redis-only project must not be forced to configure Postgres."""
    for var in ("DB_DSN", "DB_NAME", "DB_USER", "SUPABASE_URL", "SUPABASE_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    monkeypatch.setenv("REDIS_KEY_PREFIX", "myapp")

    config = DatastoreConfig.from_env()
    assert config.postgres is None
    assert config.redis is not None


def test_dsn_wins_over_discrete_parts(monkeypatch):
    monkeypatch.setenv("DB_DSN", "postgresql://a:b@example:5555/chosen")
    monkeypatch.setenv("DB_HOST", "ignored")
    monkeypatch.setenv("DB_NAME", "ignored")
    monkeypatch.setenv("DB_USER", "ignored")

    assert "chosen" in PostgresConfig.from_env([]).dsn


def test_service_key_is_recognised():
    from datastores.config import SupabaseConfig

    assert SupabaseConfig("https://x.supabase.co", "sb_secret_abc").is_service_key
    assert not SupabaseConfig("https://x.supabase.co", "sb_publishable_abc").is_service_key


# ─── Async adapters honour the same contract ─────────────────────────────────

@pytest.mark.asyncio
async def test_async_redis_matches_the_sync_contract():
    store = AsyncInMemoryRedis()
    await store.set("k", [1, 2, 3])
    assert await store.get("k") == [1, 2, 3]
    assert await store.get("absent") is None


@pytest.mark.asyncio
async def test_async_ttl_expires_the_key():
    store = AsyncInMemoryRedis()
    await store.set("short", "v", ttl_seconds=30)
    store.now += 31
    assert await store.get("short") is None


# ─── Integration: the one thing the fake cannot check ────────────────────────

@pytest.mark.skipif(not os.environ.get("DB_DSN"), reason="set DB_DSN to run")
def test_real_postgres_agrees_with_the_fake():
    """Checks that psycopg, pgvector, and the real index agree with the contract.

    Creates a temporary table, so it needs write access. Point DB_DSN at a
    scratch database, never at production.
    """
    from datastores import Datastores

    with Datastores.from_env() as stores:
        pg = stores.postgres
        pg.execute("CREATE EXTENSION IF NOT EXISTS vector")
        pg.execute('DROP TABLE IF EXISTS "datastores-probe"')
        pg.execute(
            'CREATE TABLE "datastores-probe" '
            "(id serial primary key, content text, metadata jsonb, embedding vector(2))"
        )
        pg.execute(
            'INSERT INTO "datastores-probe" (content, metadata, embedding) '
            "VALUES (%s, %s, %s), (%s, %s, %s)",
            ("invoice", "{}", "[1,0]", "shipping", "{}", "[0,1]"),
        )

        # The hyphenated table name is the point: it is a syntax error unquoted.
        hits = pg.search("datastores-probe", [1.0, 0.0], k=1, metric=Distance.COSINE)
        assert hits[0].content == "invoice"
        assert hits[0].score == pytest.approx(1.0, abs=1e-6)

        pg.execute('DROP TABLE "datastores-probe"')
