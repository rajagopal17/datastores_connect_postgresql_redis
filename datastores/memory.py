"""In-memory adapters, for tests. Sync and async.

REQUIRES:   nothing (stdlib only)
PROVIDES:   InMemoryPostgres, InMemoryRedis, AsyncInMemoryPostgres, AsyncInMemoryRedis
DELETE IF:  you have no tests. Keep it.

WHY THIS FILE IS THE POINT OF THE PACKAGE
    A seam with one adapter is indirection. A seam with two is a seam. These
    are the second adapter. Without them, `Datastores` would be a wrapper
    around psycopg with extra steps; with them, every caller and every test
    cross the same interface, and the test suite needs no Docker.

WHAT THESE FAKE, AND WHAT THEY DON'T
    They implement the *interface*, not PostgreSQL. There is no SQL parser
    here. `query()` and `execute()` raise NotImplementedError unless you have
    registered a canned response -- because faking arbitrary SQL is a project,
    and a test that depends on SQL semantics should run against real Postgres.

    `search()` is fully implemented, in Python, over vectors you insert with
    `seed()`. That is the operation worth faking: it is the one with a
    subtle contract (metric choice, score direction, ordering), and a fake
    that gets it right catches real bugs in the callers.

    If a test needs SQL, mark it as an integration test and point it at a real
    database. Do not grow this file into a query engine.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

from .errors import QueryFailed, SchemaMismatch
from .types import Distance, Health, Match, Row


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _inner_distance(a: Sequence[float], b: Sequence[float]) -> float:
    # pgvector's `<#>` returns the negated inner product. Match that exactly,
    # so `Distance.score_from_distance` behaves identically here and in Postgres.
    return -sum(x * y for x, y in zip(a, b))


_DISTANCE_FN = {
    Distance.COSINE: _cosine_distance,
    Distance.L2: _l2_distance,
    Distance.INNER: _inner_distance,
}


class InMemoryPostgres:
    """A PostgresStore substitute backed by dicts.

    Seed it, then search it:

        store = InMemoryPostgres()
        store.seed("docs", [
            {"id": 1, "content": "invoices", "embedding": [1.0, 0.0]},
            {"id": 2, "content": "shipping", "embedding": [0.0, 1.0]},
        ])
        hits = store.search("docs", [1.0, 0.0], k=1)
        assert hits[0].content == "invoices"
    """

    def __init__(self) -> None:
        self._tables: dict[str, list[Row]] = {}
        self._canned: dict[str, list[Row]] = {}

    def seed(self, table: str, rows: list[Row]) -> None:
        """Populate a table. Rows are stored by reference; don't mutate them after."""
        self._tables.setdefault(table, []).extend(rows)

    def canned(self, sql_text: str, rows: list[Row]) -> None:
        """Register a response for an exact `query()` string.

        Exact match, whitespace and all. Blunt on purpose: a fuzzy matcher
        would let a test pass against SQL it never meant to run.
        """
        self._canned[sql_text] = rows

    def query(self, sql_text: str, params: Any = None) -> list[Row]:
        if sql_text == "SELECT 1":
            return [{"?column?": 1}]
        if sql_text in self._canned:
            return self._canned[sql_text]
        raise NotImplementedError(
            f"InMemoryPostgres has no canned response for:\n  {sql_text}\n"
            "Register one with .canned(sql, rows), or run this test against "
            "a real database."
        )

    def execute(self, sql_text: str, params: Any = None) -> int:
        raise NotImplementedError(
            "InMemoryPostgres does not execute SQL. Use .seed() to arrange state, "
            "or mark this test as an integration test."
        )

    def search(
        self,
        table: str,
        embedding: Sequence[float],
        *,
        k: int = 5,
        metric: Distance = Distance.COSINE,
        vector_column: str = "embedding",
        id_column: str = "id",
        content_column: str = "content",
        metadata_column: str | None = "metadata",
        where: str | None = None,
        ef_search: int = 100,
    ) -> list[Match]:
        """Exact nearest-neighbour search. Same contract as PostgresStore.search.

        `where` and `ef_search` are accepted and ignored -- the first because
        there is no SQL to filter with, the second because there is no index to
        tune. A test asserting on either is testing Postgres, not your code.

        Raises SchemaMismatch on an unknown table, a missing column, or a
        dimension mismatch, exactly as the real adapter does. Those three are
        the errors callers actually handle, so the fake must reproduce them.
        """
        if table not in self._tables:
            raise SchemaMismatch(f"relation {table!r} does not exist")

        rows = self._tables[table]
        distance_fn = _DISTANCE_FN[metric]
        scored: list[Match] = []

        for row in rows:
            if vector_column not in row:
                raise SchemaMismatch(f"column {vector_column!r} does not exist")
            if content_column not in row:
                raise SchemaMismatch(f"column {content_column!r} does not exist")
            stored = row[vector_column]
            if len(stored) != len(embedding):
                raise SchemaMismatch(
                    f"embedding dimension does not match the stored vectors: "
                    f"expected {len(stored)}, got {len(embedding)}"
                )
            distance = distance_fn(embedding, stored)
            scored.append(
                Match(
                    id=row.get(id_column),
                    content=row[content_column],
                    metadata=(row.get(metadata_column) or {}) if metadata_column else {},
                    distance=distance,
                    score=metric.score_from_distance(distance),
                )
            )

        # Ascending distance is most-similar-first for all three metrics --
        # that is precisely why pgvector negates the inner product.
        scored.sort(key=lambda m: m.distance)
        return scored[:k]

    def health(self) -> Health:
        return Health("postgres(memory)", True, 0.0)

    def close(self) -> None:
        self._tables.clear()


class InMemoryRedis:
    """A RedisStore substitute. Namespacing, JSON round-trip, and TTL are honoured.

    TTL is evaluated lazily on read against a monotonic clock, so a test can
    fake expiry by advancing `store.now`.
    """

    def __init__(self, key_prefix: str = "test") -> None:
        self._prefix = key_prefix
        self._values: dict[str, tuple[Any, float | None]] = {}
        self._lists: dict[str, list[Any]] = {}
        self.now: float = time.monotonic()

    def _key(self, name: str) -> str:
        return f"{self._prefix}:{name}"

    def _expired(self, expiry: float | None) -> bool:
        return expiry is not None and self.now >= expiry

    def get(self, key: str) -> Any | None:
        entry = self._values.get(self._key(key))
        if entry is None:
            return None
        value, expiry = entry
        if self._expired(expiry):
            del self._values[self._key(key)]
            return None
        return value

    def set(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        import json

        try:
            json.dumps(value)
        except TypeError as exc:
            # Reproduce the real adapter's error mode, or tests will not catch
            # a value that only fails in production.
            raise QueryFailed(f"value for {key!r} is not JSON-serialisable: {exc}") from exc
        expiry = None if ttl_seconds is None else self.now + ttl_seconds
        self._values[self._key(key)] = (value, expiry)

    def delete(self, key: str) -> bool:
        return self._values.pop(self._key(key), None) is not None

    def append_to_list(self, key: str, value: Any, *, max_length: int = 100) -> None:
        entries = self._lists.setdefault(self._key(key), [])
        entries.append(value)
        if len(entries) > max_length:
            del entries[: len(entries) - max_length]

    def read_list(self, key: str) -> list[Any]:
        return list(self._lists.get(self._key(key), []))

    def health(self) -> Health:
        return Health("redis(memory)", True, 0.0)

    def close(self) -> None:
        self._values.clear()
        self._lists.clear()


class AsyncInMemoryPostgres:
    """Async facade over InMemoryPostgres. Same state, awaited access."""

    def __init__(self) -> None:
        self._sync = InMemoryPostgres()

    def seed(self, table: str, rows: list[Row]) -> None:
        self._sync.seed(table, rows)

    def canned(self, sql_text: str, rows: list[Row]) -> None:
        self._sync.canned(sql_text, rows)

    async def open(self) -> None:
        """No-op. Present so tests can substitute for AsyncPostgresStore."""

    async def query(self, sql_text: str, params: Any = None) -> list[Row]:
        return self._sync.query(sql_text, params)

    async def execute(self, sql_text: str, params: Any = None) -> int:
        return self._sync.execute(sql_text, params)

    async def search(self, table: str, embedding: Sequence[float], **kwargs: Any) -> list[Match]:
        return self._sync.search(table, embedding, **kwargs)

    async def health(self) -> Health:
        return self._sync.health()

    async def close(self) -> None:
        self._sync.close()


class AsyncInMemoryRedis:
    """Async facade over InMemoryRedis. Same state, awaited access."""

    def __init__(self, key_prefix: str = "test") -> None:
        self._sync = InMemoryRedis(key_prefix)

    @property
    def now(self) -> float:
        return self._sync.now

    @now.setter
    def now(self, value: float) -> None:
        self._sync.now = value

    async def get(self, key: str) -> Any | None:
        return self._sync.get(key)

    async def set(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        self._sync.set(key, value, ttl_seconds=ttl_seconds)

    async def delete(self, key: str) -> bool:
        return self._sync.delete(key)

    async def append_to_list(self, key: str, value: Any, *, max_length: int = 100) -> None:
        self._sync.append_to_list(key, value, max_length=max_length)

    async def read_list(self, key: str) -> list[Any]:
        return self._sync.read_list(key)

    async def health(self) -> Health:
        return self._sync.health()

    async def close(self) -> None:
        self._sync.close()
