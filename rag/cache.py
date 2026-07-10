"""Redis-backed question/answer cache, capped at N entries.

REQUIRES:   datastores.RedisStore (or any object with append_to_list/read_list)
PROVIDES:   QACache
DELETE IF:  repeat questions should always re-run the full pipeline.

Answers are looked up by exact, normalised question text -- not by embedding
similarity. A paraphrase is a cache miss, on purpose: a wrong hit on a
near-duplicate question is a worse failure than one redundant LLM call.

The history is a single capped list (`append_to_list`/`read_list`, the same
primitive `datastores.redis_store` uses for conversation history), not one key
per question. That is what makes "keep the last 10" a one-line guarantee
instead of a TTL sweep the caller has to reason about.
"""

from __future__ import annotations

from typing import Any

_HISTORY_KEY = "qa_history"


def _normalise(question: str) -> str:
    return " ".join(question.strip().lower().split())


class QACache:
    """Construct with any store exposing `append_to_list`/`read_list` --
    `datastores.RedisStore`, `AsyncRedisStore` used synchronously via a thin
    wrapper, or `datastores.memory.InMemoryRedis` in tests.
    """

    def __init__(self, redis: Any, *, max_size: int = 10) -> None:
        self._redis = redis
        self._max_size = max_size

    def get(self, question: str) -> str | None:
        """Return the cached answer for this exact question, or None on a miss."""
        target = _normalise(question)
        for entry in self._redis.read_list(_HISTORY_KEY):
            if _normalise(entry["question"]) == target:
                return entry["answer"]
        return None

    def put(self, question: str, answer: str) -> None:
        """Record a question/answer pair. Oldest entries fall off past max_size."""
        self._redis.append_to_list(
            _HISTORY_KEY,
            {"question": question, "answer": answer},
            max_length=self._max_size,
        )
