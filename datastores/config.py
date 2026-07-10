"""Environment parsing and boot-time validation.

REQUIRES:   python-dotenv (optional; skipped cleanly if absent)
PROVIDES:   DatastoreConfig, PostgresConfig, RedisConfig, SupabaseConfig
DELETE IF:  never. This is the only place that reads os.environ.

Every variable is read exactly once, here, at `DatastoreConfig.from_env()`.
Nothing else in the package touches `os.environ`, and nothing calls
`os.getenv` at a call site. That is the rule this module exists to enforce.

Two consequences worth understanding before you edit it:

  * Missing configuration fails at startup with every problem listed at once,
    not at the first query with one problem at a time.
  * A test can construct `DatastoreConfig(...)` directly and never touch the
    environment. Config is data, not a global.

NAMING: this package reads `DB_*`. If your project already uses `PG_*`, pick
one and migrate -- do not support both. Two names for one concept is how a
codebase ends up with two default ports (5432 and 5434) pointing at what
everyone believed was the same database.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .errors import ConfigError

try:  # pragma: no cover - trivial
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # python-dotenv is a convenience, not a dependency. In production the
    # environment is populated by the runtime, not by a file on disk.
    pass


_UNSET = object()


def _get(name: str, default: Any = _UNSET) -> Any:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def _get_int(name: str, default: int, problems: list[str]) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        problems.append(f"{name}={raw!r} is not an integer")
        return default


@dataclass(frozen=True)
class PostgresConfig:
    """Connection parameters for PostgreSQL.

    Supply *either* `dsn` (via DB_DSN) or the discrete parts. If both are
    present, `dsn` wins and the parts are ignored -- one source of truth per
    connection, decided here rather than argued about at each call site.

    `statement_timeout_ms` is applied to every session on checkout. A query
    with no timeout is a query that can hold a pool connection until the
    process is killed; the default is deliberately not "unlimited".

    `pool_min`/`pool_max` size the connection pool. `pool_max` should be at
    least as large as your worker concurrency, and the sum across all processes
    must stay under Postgres's `max_connections` (default 100).
    """

    dsn: str
    connect_timeout_s: int = 10
    statement_timeout_ms: int = 30_000
    pool_min: int = 1
    pool_max: int = 10

    @classmethod
    def from_env(cls, problems: list[str]) -> "PostgresConfig | None":
        dsn = _get("DB_DSN")
        if dsn is _UNSET:
            host = _get("DB_HOST", "localhost")
            port = _get_int("DB_PORT", 5432, problems)
            name = _get("DB_NAME")
            user = _get("DB_USER")
            password = _get("DB_PASSWORD", "")

            missing = [
                var
                for var, val in (("DB_NAME", name), ("DB_USER", user))
                if val is _UNSET
            ]
            if missing:
                # Not an error yet -- Postgres may simply not be in use. The
                # facade decides whether an absent store is fatal.
                return None
            dsn = f"postgresql://{user}:{password}@{host}:{port}/{name}"

        return cls(
            dsn=dsn,
            connect_timeout_s=_get_int("DB_CONNECT_TIMEOUT_S", 10, problems),
            statement_timeout_ms=_get_int("DB_STATEMENT_TIMEOUT_MS", 30_000, problems),
            pool_min=_get_int("DB_POOL_MIN", 1, problems),
            pool_max=_get_int("DB_POOL_MAX", 10, problems),
        )


@dataclass(frozen=True)
class RedisConfig:
    """Connection parameters for Redis.

    `key_prefix` is prepended to every key the RedisStore touches, with a `:`
    separator. It is not optional and it is not cosmetic: it is what lets two
    applications share one Redis instance without one of them flushing the
    other's data. Set it to something that identifies *this* application.

    `decode_responses=True` is hardcoded in the adapter, not configurable.
    Every value this package stores is JSON text. Mixed bytes/str returns are
    a bug factory.
    """

    url: str
    key_prefix: str
    socket_timeout_s: int = 5

    @classmethod
    def from_env(cls, problems: list[str]) -> "RedisConfig | None":
        url = _get("REDIS_URL")
        if url is _UNSET:
            return None
        prefix = _get("REDIS_KEY_PREFIX")
        if prefix is _UNSET:
            problems.append(
                "REDIS_URL is set but REDIS_KEY_PREFIX is not. "
                "An unprefixed keyspace is shared with every other app on this "
                "Redis instance. Set it to your application name."
            )
            prefix = "unset"
        return cls(
            url=url,
            key_prefix=str(prefix).rstrip(":"),
            socket_timeout_s=_get_int("REDIS_SOCKET_TIMEOUT_S", 5, problems),
        )


@dataclass(frozen=True)
class SupabaseConfig:
    """Connection parameters for Supabase (PostgREST over HTTPS).

    SUPABASE_KEY may be an anon/publishable key or a service key. They are not
    interchangeable: a service key bypasses row-level security entirely. If
    this process is reachable from a browser, it must not hold a service key.

    We refuse to guess which you meant, but we do warn -- see `is_service_key`.
    """

    url: str
    key: str
    timeout_s: int = 30

    @property
    def is_service_key(self) -> bool:
        """True if the key looks like a service-role key.

        Heuristic, based on Supabase's current key prefixes. A false negative
        is possible; treat this as a smoke alarm, not a lock.
        """
        return self.key.startswith("sb_secret_") or "service_role" in self.key

    @classmethod
    def from_env(cls, problems: list[str]) -> "SupabaseConfig | None":
        url = _get("SUPABASE_URL")
        key = _get("SUPABASE_KEY")
        if url is _UNSET and key is _UNSET:
            return None
        if url is _UNSET or key is _UNSET:
            problems.append(
                "SUPABASE_URL and SUPABASE_KEY must be set together "
                f"(got url={'set' if url is not _UNSET else 'missing'}, "
                f"key={'set' if key is not _UNSET else 'missing'})"
            )
            return None
        return cls(
            url=url,
            key=key,
            timeout_s=_get_int("SUPABASE_TIMEOUT_S", 30, problems),
        )


@dataclass(frozen=True)
class DatastoreConfig:
    """The whole configuration. Absent stores are None, not empty objects.

    A `None` store is not an error here. It becomes one only when something
    reaches for that store -- see `Datastores.postgres`, which raises
    ConfigError at the moment of access rather than at import. This is what
    lets a project use Redis alone without pretending to configure Postgres.
    """

    postgres: PostgresConfig | None = None
    redis: RedisConfig | None = None
    supabase: SupabaseConfig | None = None

    @classmethod
    def from_env(cls) -> "DatastoreConfig":
        """Read and validate the environment. Raises ConfigError listing every problem.

        Called once, at process start. Calling it per-request is not wrong, but
        it is pointless -- the environment does not change under you.
        """
        problems: list[str] = []
        config = cls(
            postgres=PostgresConfig.from_env(problems),
            redis=RedisConfig.from_env(problems),
            supabase=SupabaseConfig.from_env(problems),
        )
        if problems:
            raise ConfigError(problems)
        return config
