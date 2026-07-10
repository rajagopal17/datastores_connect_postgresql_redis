"""Datastores -- one interface over PostgreSQL, Redis, and Supabase.

REQUIRES:   config.py, errors.py, types.py. Adapter files as used.
PROVIDES:   Datastores, AsyncDatastores, and the public types
DELETE IF:  never. This is the interface.

    from datastores import Datastores, Distance

    with Datastores.from_env() as stores:
        hits = stores.postgres.search("documents", embedding, k=5, metric=Distance.COSINE)
        stores.redis.set("last_query", question, ttl_seconds=3600)

    # async
    async with await AsyncDatastores.from_env() as stores:
        hits = await stores.postgres.search("documents", embedding, k=5)

ADAPTERS ARE IMPORTED LAZILY, INSIDE EACH PROPERTY. That is deliberate, and it
is what lets you delete `supabase_store.py` from a project that doesn't use
Supabase without editing this file. An adapter you never touch is never
imported, so its driver never has to be installed. The cost is that a typo in
an adapter module surfaces on first access rather than at import; the benefit
is that this package can be trimmed to what a project actually uses, which is
the difference between a template and a framework.

CLOSING. Both facades are context managers, and you should use them as such.
Postgres holds a connection pool with a background worker thread; leaving it
open keeps the interpreter alive at exit. If you cannot use the context
manager, call `close()` yourself in a `finally`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import DatastoreConfig
from .errors import (
    ConfigError,
    ConnectionFailed,
    DatastoreError,
    QueryFailed,
    SchemaMismatch,
)
from .types import Distance, Health, Match, Row

if TYPE_CHECKING:  # import only for type checkers; no runtime cost, no hard dep
    from .postgres import AsyncPostgresStore, PostgresStore
    from .redis_store import AsyncRedisStore, RedisStore
    from .supabase_store import AsyncSupabaseStore, SupabaseStore

__all__ = [
    "Datastores",
    "AsyncDatastores",
    "DatastoreConfig",
    "Distance",
    "Match",
    "Health",
    "Row",
    "DatastoreError",
    "ConfigError",
    "ConnectionFailed",
    "QueryFailed",
    "SchemaMismatch",
]


def _missing(store: str, variables: str) -> ConfigError:
    return ConfigError(
        [
            f"{store} was accessed but is not configured. "
            f"Set {variables} in the environment, or stop reaching for "
            f"stores.{store}."
        ]
    )


class Datastores:
    """The synchronous facade. Construct with `from_env()`.

    Each store is built on first access and cached. A store that is not
    configured raises ConfigError *at the moment you reach for it*, not at
    startup -- a project that uses only Redis should not have to pretend to
    configure Postgres.
    """

    def __init__(self, config: DatastoreConfig) -> None:
        self._config = config
        self._postgres: Any = None
        self._redis: Any = None
        self._supabase: Any = None

    @classmethod
    def from_env(cls) -> "Datastores":
        """Read and validate the environment once. Raises ConfigError on any problem."""
        return cls(DatastoreConfig.from_env())

    @property
    def postgres(self) -> "PostgresStore":
        """The Postgres adapter. Opens a connection pool on first access."""
        if self._postgres is None:
            if self._config.postgres is None:
                raise _missing("postgres", "DB_DSN, or DB_NAME and DB_USER")
            from .postgres import PostgresStore

            self._postgres = PostgresStore(self._config.postgres)
        return self._postgres

    @property
    def redis(self) -> "RedisStore":
        """The Redis adapter. Connects lazily on first command."""
        if self._redis is None:
            if self._config.redis is None:
                raise _missing("redis", "REDIS_URL and REDIS_KEY_PREFIX")
            from .redis_store import RedisStore

            self._redis = RedisStore(self._config.redis)
        return self._redis

    @property
    def supabase(self) -> "SupabaseStore":
        """The Supabase adapter. Warns once if the key bypasses row-level security."""
        if self._supabase is None:
            if self._config.supabase is None:
                raise _missing("supabase", "SUPABASE_URL and SUPABASE_KEY")
            if self._config.supabase.is_service_key:
                import warnings

                warnings.warn(
                    "SUPABASE_KEY looks like a service-role key: this client "
                    "bypasses row-level security on every call. Do not expose "
                    "this process to a browser.",
                    stacklevel=2,
                )
            from .supabase_store import SupabaseStore

            self._supabase = SupabaseStore(self._config.supabase)
        return self._supabase

    def health(self) -> list[Health]:
        """Probe every *configured* store. Never raises.

        Only touches stores that are configured; does not construct one just to
        probe it. Suitable for a /health endpoint.
        """
        reports = []
        for name in ("postgres", "redis", "supabase"):
            if getattr(self._config, name) is None:
                continue
            reports.append(getattr(self, name).health())
        return reports

    def close(self) -> None:
        """Close every store that was actually constructed. Safe to call twice."""
        for attr in ("_postgres", "_redis", "_supabase"):
            store = getattr(self, attr)
            if store is not None:
                store.close()
                setattr(self, attr, None)

    def __enter__(self) -> "Datastores":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class AsyncDatastores:
    """The asynchronous facade. Construct with `await AsyncDatastores.from_env()`.

    ORDERING CONSTRAINT: the Postgres pool must be opened on a running event
    loop, so `from_env()` is a coroutine and the pool is opened there. This is
    the one place the async facade's shape differs from the sync one.

    Use it as an async context manager:

        async with await AsyncDatastores.from_env() as stores:
            ...
    """

    def __init__(self, config: DatastoreConfig) -> None:
        self._config = config
        self._postgres: Any = None
        self._redis: Any = None
        self._supabase: Any = None

    @classmethod
    async def from_env(cls) -> "AsyncDatastores":
        stores = cls(DatastoreConfig.from_env())
        if stores._config.postgres is not None:
            await stores.postgres.open()
        return stores

    @property
    def postgres(self) -> "AsyncPostgresStore":
        if self._postgres is None:
            if self._config.postgres is None:
                raise _missing("postgres", "DB_DSN, or DB_NAME and DB_USER")
            from .postgres import AsyncPostgresStore

            self._postgres = AsyncPostgresStore(self._config.postgres)
        return self._postgres

    @property
    def redis(self) -> "AsyncRedisStore":
        if self._redis is None:
            if self._config.redis is None:
                raise _missing("redis", "REDIS_URL and REDIS_KEY_PREFIX")
            from .redis_store import AsyncRedisStore

            self._redis = AsyncRedisStore(self._config.redis)
        return self._redis

    @property
    def supabase(self) -> "AsyncSupabaseStore":
        if self._supabase is None:
            if self._config.supabase is None:
                raise _missing("supabase", "SUPABASE_URL and SUPABASE_KEY")
            from .supabase_store import AsyncSupabaseStore

            self._supabase = AsyncSupabaseStore(self._config.supabase)
        return self._supabase

    async def health(self) -> list[Health]:
        reports = []
        for name in ("postgres", "redis", "supabase"):
            if getattr(self._config, name) is None:
                continue
            reports.append(await getattr(self, name).health())
        return reports

    async def close(self) -> None:
        for attr in ("_postgres", "_redis", "_supabase"):
            store = getattr(self, attr)
            if store is not None:
                await store.close()
                setattr(self, attr, None)

    async def __aenter__(self) -> "AsyncDatastores":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()
