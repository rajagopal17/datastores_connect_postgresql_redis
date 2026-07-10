"""PostgreSQL adapter, with pgvector similarity search. Sync and async.

REQUIRES:   psycopg[binary,pool] >= 3.1    and, for search(), pgvector >= 0.2
PROVIDES:   PostgresStore (sync), AsyncPostgresStore (async)
DELETE IF:  the project never touches Postgres. Nothing else imports this file
            except `Datastores.postgres`, which imports it lazily.

WHY psycopg 3 AND NOT psycopg2
    psycopg 3 provides both a sync and an async driver from one package, and
    `pgvector.psycopg` registers the vector type against both. Using psycopg2
    for the sync path and psycopg 3 for the async path would mean two drivers,
    two type registrations, and two sets of connection semantics behind one
    interface. Migration from psycopg2 is mostly mechanical: `%s` placeholders
    are unchanged; `cursor.execute` is unchanged; `register_vector` moves from
    `pgvector.psycopg2` to `pgvector.psycopg`.

WHAT THIS MODULE OWNS, SO CALLERS DON'T
    - connection pooling and checkout
    - statement timeout, applied per session
    - identifier quoting (hyphenated and keyword-colliding table names work)
    - the pgvector distance operator, chosen by metric name
    - the distance-to-score conversion, which differs per metric
    - HNSW `ef_search`, scoped to the searching transaction

    None of those appear in the interface. A caller learns four methods.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Iterator, AsyncIterator, Sequence

from .config import PostgresConfig
from .errors import ConnectionFailed, QueryFailed, SchemaMismatch
from .types import Distance, Health, Match, Row

try:
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool, ConnectionPool
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PostgresStore requires psycopg 3. Install with:\n"
        "    pip install 'psycopg[binary,pool]>=3.1'\n"
        "Or delete datastores/postgres.py if this project does not use Postgres."
    ) from exc


def _register_vector_sync(conn: Any) -> None:
    """Teach this connection the `vector` type. No-op if pgvector isn't installed.

    Deliberately tolerant: a project using Postgres for ordinary SQL should not
    be forced to install pgvector. `search()` will fail loudly if it's missing.
    """
    try:
        from pgvector.psycopg import register_vector

        register_vector(conn)
    except ImportError:
        pass


async def _register_vector_async(conn: Any) -> None:
    try:
        from pgvector.psycopg import register_vector_async

        await register_vector_async(conn)
    except ImportError:
        pass


def _search_sql(
    table: str,
    vector_column: str,
    id_column: str,
    content_column: str,
    metadata_column: str | None,
    operator: str,
    where: str | None,
) -> Any:
    """Compose the search statement with every identifier quoted.

    Identifiers go through `sql.Identifier`, never through f-strings. This is
    not only about injection -- these are your own column names, not user input
    -- it is about `sap-joule-knowledge-base`, a real table name in this
    codebase that is a syntax error unquoted, and about a column named `order`.

    The operator is interpolated as raw SQL because it *cannot* be a parameter:
    Postgres parses operators at plan time. It is safe here because it never
    comes from a caller -- it comes from `Distance.operator`, a closed enum.
    """
    metadata_select = (
        sql.SQL(", {}").format(sql.Identifier(metadata_column))
        if metadata_column
        else sql.SQL("")
    )
    where_clause = sql.SQL(" WHERE " + where) if where else sql.SQL("")

    return sql.SQL(
        """
        SELECT {id_col} AS _id,
               {content_col} AS _content{metadata_select},
               {vec_col} {op} %(query_vec)s::vector AS _distance
        FROM {table}{where}
        ORDER BY {vec_col} {op} %(query_vec)s::vector
        LIMIT %(k)s
        """
    ).format(
        id_col=sql.Identifier(id_column),
        content_col=sql.Identifier(content_column),
        metadata_select=metadata_select,
        vec_col=sql.Identifier(vector_column),
        op=sql.SQL(operator),
        table=sql.Identifier(table),
        where=where_clause,
    )


def _rows_to_matches(
    rows: Sequence[Row], metric: Distance, metadata_column: str | None
) -> list[Match]:
    matches = []
    for row in rows:
        distance = float(row["_distance"])
        metadata = (row.get(metadata_column) or {}) if metadata_column else {}
        matches.append(
            Match(
                id=row["_id"],
                content=row["_content"],
                metadata=metadata,
                distance=distance,
                score=metric.score_from_distance(distance),
            )
        )
    return matches


def _classify(exc: Exception) -> Exception:
    """Map a driver exception onto this package's error hierarchy.

    Callers `except QueryFailed`, not `except psycopg.errors.UndefinedColumn`.
    That is what lets the in-memory adapter be a real substitute.
    """
    if isinstance(exc, psycopg.OperationalError):
        return ConnectionFailed(str(exc))
    if isinstance(exc, (psycopg.errors.UndefinedColumn, psycopg.errors.UndefinedTable)):
        return SchemaMismatch(str(exc))
    if isinstance(exc, psycopg.errors.DataError) and "dimension" in str(exc).lower():
        return SchemaMismatch(
            f"embedding dimension does not match the stored vectors: {exc}"
        )
    if isinstance(exc, psycopg.Error):
        return QueryFailed(str(exc))
    return exc


class PostgresStore:
    """Synchronous PostgreSQL access.

    Construct via `Datastores.postgres`, not directly -- the facade owns the
    pool's lifetime and will close it for you.

    ORDERING CONSTRAINT: `close()` must be called before process exit, or the
    pool's background worker keeps the interpreter alive. `Datastores` used as
    a context manager does this. If you construct this directly, you own it.

    THREAD SAFETY: safe. The pool hands each thread its own connection. Do not
    share a single `transaction()` block across threads.
    """

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        try:
            self._pool = ConnectionPool(
                conninfo=config.dsn,
                min_size=config.pool_min,
                max_size=config.pool_max,
                timeout=config.connect_timeout_s,
                kwargs={"row_factory": dict_row},
                configure=self._configure,
                open=True,
            )
        except Exception as exc:
            raise ConnectionFailed(f"could not open Postgres pool: {exc}") from exc

    def _configure(self, conn: Any) -> None:
        """Run once per physical connection, on checkout into the pool.

        Must leave the connection idle (not mid-transaction): psycopg_pool
        inspects transaction status right after this callback returns and
        discards -- silently, then retries forever -- any connection still
        in a transaction. `conn.execute` opens one implicitly (autocommit is
        off by default), so it must be closed here, not left for the next
        checkout to clean up.
        """
        conn.execute(f"SET statement_timeout = {self._config.statement_timeout_ms}")
        _register_vector_sync(conn)
        conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        """Yield a cursor inside a transaction. Commits on exit, rolls back on error.

        Use this when two statements must land together. For a single statement,
        `query()` and `execute()` already run in their own transaction.
        """
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    yield cur
        except Exception as exc:
            raise _classify(exc) from exc

    def query(self, sql_text: str, params: Sequence[Any] | dict[str, Any] | None = None) -> list[Row]:
        """Run a SELECT and return every row as a dict.

        Loads the full result into memory. For results too large for that, use
        `transaction()` and iterate the cursor yourself -- an interface that
        streams would have to leak the cursor, and almost no caller needs it.

        Raises QueryFailed on a bad statement, ConnectionFailed if unreachable.
        """
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql_text, params)
                    return list(cur.fetchall())
        except Exception as exc:
            raise _classify(exc) from exc

    def execute(self, sql_text: str, params: Sequence[Any] | dict[str, Any] | None = None) -> int:
        """Run an INSERT/UPDATE/DELETE. Returns the affected row count.

        Committed on return. Not retried: this module cannot know whether your
        statement is idempotent, so a ConnectionFailed here means "it may or
        may not have landed" and only you can decide what to do about that.
        """
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql_text, params)
                    return cur.rowcount
        except Exception as exc:
            raise _classify(exc) from exc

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
        """Nearest-neighbour search over a pgvector column. Returns most-similar first.

        The metric must match the operator class the index was built with, or
        the query silently stops using the index and falls back to a sequential
        scan -- still correct, quietly slow. See `Distance`.

        `ef_search` tunes HNSW recall against latency. It is SET LOCAL, so it
        applies to this statement's transaction and no other. Raising it finds
        more true neighbours and costs time; the default of 100 is a reasonable
        middle. It is ignored by IVFFlat and flat indexes.

        `where` is interpolated as raw SQL and MUST NOT contain user input.
        It exists for static filters ("category = 'finance'"). For dynamic
        filters, pass a parameterised fragment and bind through `query()`.

        Raises SchemaMismatch if a named column is absent or the embedding's
        dimension disagrees with the stored vectors.
        """
        statement = _search_sql(
            table, vector_column, id_column, content_column,
            metadata_column, metric.operator, where,
        )
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    # SET LOCAL does not accept bound parameters -- Postgres
                    # parses SET statements before the parameter binding
                    # stage, so `%s` here is a syntax error, not a no-op.
                    # Safe to inline: ef_search is typed int, not user text.
                    cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
                    cur.execute(
                        statement, {"query_vec": list(embedding), "k": k}
                    )
                    rows = list(cur.fetchall())
        except Exception as exc:
            raise _classify(exc) from exc
        return _rows_to_matches(rows, metric, metadata_column)

    def health(self) -> Health:
        """Probe liveness. Never raises."""
        start = time.perf_counter()
        try:
            self.query("SELECT 1")
        except Exception as exc:
            return Health("postgres", False, (time.perf_counter() - start) * 1000, str(exc))
        return Health("postgres", True, (time.perf_counter() - start) * 1000)

    def close(self) -> None:
        self._pool.close()


class AsyncPostgresStore:
    """Asynchronous PostgreSQL access. Same interface, awaited.

    ORDERING CONSTRAINT: `await open()` before first use, `await close()` at
    shutdown. `AsyncDatastores` as an async context manager does both. The pool
    is not opened in `__init__` because opening it requires a running event
    loop, and `__init__` cannot await.
    """

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        self._pool = AsyncConnectionPool(
            conninfo=config.dsn,
            min_size=config.pool_min,
            max_size=config.pool_max,
            timeout=config.connect_timeout_s,
            kwargs={"row_factory": dict_row},
            configure=self._configure,
            open=False,
        )

    async def _configure(self, conn: Any) -> None:
        """See PostgresStore._configure -- same commit-before-return requirement."""
        await conn.execute(f"SET statement_timeout = {self._config.statement_timeout_ms}")
        await _register_vector_async(conn)
        await conn.commit()

    async def open(self) -> None:
        try:
            await self._pool.open(wait=True, timeout=self._config.connect_timeout_s)
        except Exception as exc:
            raise ConnectionFailed(f"could not open Postgres pool: {exc}") from exc

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    yield cur
        except Exception as exc:
            raise _classify(exc) from exc

    async def query(
        self, sql_text: str, params: Sequence[Any] | dict[str, Any] | None = None
    ) -> list[Row]:
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql_text, params)
                    return list(await cur.fetchall())
        except Exception as exc:
            raise _classify(exc) from exc

    async def execute(
        self, sql_text: str, params: Sequence[Any] | dict[str, Any] | None = None
    ) -> int:
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql_text, params)
                    return cur.rowcount
        except Exception as exc:
            raise _classify(exc) from exc

    async def search(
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
        """See PostgresStore.search. Identical semantics, identical constraints."""
        statement = _search_sql(
            table, vector_column, id_column, content_column,
            metadata_column, metric.operator, where,
        )
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    # See PostgresStore.search: SET LOCAL cannot take a bound
                    # parameter. ef_search is typed int, safe to inline.
                    await cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
                    await cur.execute(statement, {"query_vec": list(embedding), "k": k})
                    rows = list(await cur.fetchall())
        except Exception as exc:
            raise _classify(exc) from exc
        return _rows_to_matches(rows, metric, metadata_column)

    async def health(self) -> Health:
        start = time.perf_counter()
        try:
            await self.query("SELECT 1")
        except Exception as exc:
            return Health("postgres", False, (time.perf_counter() - start) * 1000, str(exc))
        return Health("postgres", True, (time.perf_counter() - start) * 1000)

    async def close(self) -> None:
        await self._pool.close()
