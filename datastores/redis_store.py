"""Redis adapter. Sync and async.

REQUIRES:   redis >= 5.0  (the `redis.asyncio` submodule ships in the same package)
PROVIDES:   RedisStore (sync), AsyncRedisStore (async)
DELETE IF:  the project never touches Redis.

WHY THE FILE IS NAMED redis_store.py AND NOT redis.py
    A module named `datastores/redis.py` does not shadow the top-level `redis`
    package -- Python 3 imports are absolute, so `import redis` inside it still
    finds the driver. But `from datastores import redis` in a caller then binds
    a name that reads like the driver and isn't. The suffix costs nine
    characters and removes the ambiguity.

WHAT THIS MODULE OWNS
    - key namespacing, so two applications can share one Redis
    - JSON encoding of values, so nothing else deals in bytes
    - list trimming, so a conversation history cannot grow without bound

KEYS ARE NAMESPACED, ALWAYS. Every key this adapter touches is prefixed with
`{key_prefix}:`. There is no method to reach an unprefixed key. If you need
one, you are reaching past the interface, and the module is the wrong shape.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from .config import RedisConfig
from .errors import ConnectionFailed, QueryFailed
from .types import Health

try:
    import redis as _redis
    import redis.asyncio as _redis_async
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "RedisStore requires the redis package. Install with:\n"
        "    pip install 'redis>=5.0'\n"
        "Or delete datastores/redis_store.py if this project does not use Redis."
    ) from exc


def _classify(exc: Exception) -> Exception:
    if isinstance(exc, (_redis.ConnectionError, _redis.TimeoutError)):
        return ConnectionFailed(str(exc))
    if isinstance(exc, _redis.RedisError):
        return QueryFailed(str(exc))
    return exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _KeyMixin:
    _prefix: str

    def _key(self, name: str) -> str:
        """Namespace a caller's key. The only way keys are built in this module."""
        return f"{self._prefix}:{name}"


class RedisStore(_KeyMixin):
    """Synchronous Redis access.

    Construct via `Datastores.redis`. The facade owns the client's lifetime.

    VALUES ARE JSON. `set`/`get` round-trip any JSON-serialisable object.
    Passing something that isn't (a datetime, a dataclass) raises QueryFailed
    at the call, not a mangled value at read time.

    THREAD SAFETY: safe. redis-py's client holds an internal connection pool.
    """

    def __init__(self, config: RedisConfig) -> None:
        self._prefix = config.key_prefix
        self._client = _redis.Redis.from_url(
            config.url,
            decode_responses=True,
            socket_timeout=config.socket_timeout_s,
            socket_connect_timeout=config.socket_timeout_s,
        )

    def get(self, key: str) -> Any | None:
        """Return the decoded value, or None if the key is absent or expired."""
        try:
            raw = self._client.get(self._key(key))
        except Exception as exc:
            raise _classify(exc) from exc
        return None if raw is None else json.loads(raw)

    def set(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        """Store a JSON-serialisable value, optionally with an expiry.

        `ttl_seconds=None` means the key persists until deleted. Prefer setting
        a TTL: a cache without an expiry is a memory leak with extra steps.
        """
        try:
            payload = json.dumps(value)
        except TypeError as exc:
            raise QueryFailed(f"value for {key!r} is not JSON-serialisable: {exc}") from exc
        try:
            self._client.set(self._key(key), payload, ex=ttl_seconds)
        except Exception as exc:
            raise _classify(exc) from exc

    def delete(self, key: str) -> bool:
        """Remove a key. Returns True if it existed."""
        try:
            return bool(self._client.delete(self._key(key)))
        except Exception as exc:
            raise _classify(exc) from exc

    def append_to_list(self, key: str, value: Any, *, max_length: int = 100) -> None:
        """Append to a capped list. Oldest entries fall off past `max_length`.

        Stored newest-first internally (LPUSH + LTRIM) because trimming a list
        from the tail is O(1) in Redis and trimming from the head is not.
        `read_list` reverses on the way out, so callers see oldest-first and
        never learn about this.

        The push and the trim are not atomic. A crash between them leaves the
        list one element over the cap, which self-corrects on the next append.
        Wrapping them in MULTI/EXEC would be correct and is not worth it here.
        """
        entry = json.dumps({"value": value, "ts": _now()})
        full_key = self._key(key)
        try:
            self._client.lpush(full_key, entry)
            self._client.ltrim(full_key, 0, max_length - 1)
        except Exception as exc:
            raise _classify(exc) from exc

    def read_list(self, key: str) -> list[Any]:
        """Return list entries oldest-first. Empty list if the key is absent."""
        try:
            raw = self._client.lrange(self._key(key), 0, -1)
        except Exception as exc:
            raise _classify(exc) from exc
        entries = [json.loads(item)["value"] for item in raw]
        entries.reverse()
        return entries

    def health(self) -> Health:
        start = time.perf_counter()
        try:
            self._client.ping()
        except Exception as exc:
            return Health("redis", False, (time.perf_counter() - start) * 1000, str(exc))
        return Health("redis", True, (time.perf_counter() - start) * 1000)

    def close(self) -> None:
        self._client.close()


class AsyncRedisStore(_KeyMixin):
    """Asynchronous Redis access. Same interface, awaited.

    No `open()` step -- redis.asyncio connects lazily on first command, so
    there is nothing to do at startup. `close()` is still required.
    """

    def __init__(self, config: RedisConfig) -> None:
        self._prefix = config.key_prefix
        self._client = _redis_async.Redis.from_url(
            config.url,
            decode_responses=True,
            socket_timeout=config.socket_timeout_s,
            socket_connect_timeout=config.socket_timeout_s,
        )

    async def get(self, key: str) -> Any | None:
        try:
            raw = await self._client.get(self._key(key))
        except Exception as exc:
            raise _classify(exc) from exc
        return None if raw is None else json.loads(raw)

    async def set(self, key: str, value: Any, *, ttl_seconds: int | None = None) -> None:
        try:
            payload = json.dumps(value)
        except TypeError as exc:
            raise QueryFailed(f"value for {key!r} is not JSON-serialisable: {exc}") from exc
        try:
            await self._client.set(self._key(key), payload, ex=ttl_seconds)
        except Exception as exc:
            raise _classify(exc) from exc

    async def delete(self, key: str) -> bool:
        try:
            return bool(await self._client.delete(self._key(key)))
        except Exception as exc:
            raise _classify(exc) from exc

    async def append_to_list(self, key: str, value: Any, *, max_length: int = 100) -> None:
        """See RedisStore.append_to_list. Same non-atomicity caveat."""
        entry = json.dumps({"value": value, "ts": _now()})
        full_key = self._key(key)
        try:
            await self._client.lpush(full_key, entry)
            await self._client.ltrim(full_key, 0, max_length - 1)
        except Exception as exc:
            raise _classify(exc) from exc

    async def read_list(self, key: str) -> list[Any]:
        try:
            raw = await self._client.lrange(self._key(key), 0, -1)
        except Exception as exc:
            raise _classify(exc) from exc
        entries = [json.loads(item)["value"] for item in raw]
        entries.reverse()
        return entries

    async def health(self) -> Health:
        start = time.perf_counter()
        try:
            await self._client.ping()
        except Exception as exc:
            return Health("redis", False, (time.perf_counter() - start) * 1000, str(exc))
        return Health("redis", True, (time.perf_counter() - start) * 1000)

    async def close(self) -> None:
        await self._client.aclose()
