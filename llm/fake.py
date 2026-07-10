"""Fake provider, for tests. Sync and async.

REQUIRES:   nothing (stdlib only)
PROVIDES:   FakeProvider, AsyncFakeProvider
DELETE IF:  you have no tests. Keep it.

WHY THIS FILE IS THE POINT OF THE PACKAGE
    A seam with one adapter is indirection. This is the second one. Without it,
    `LLM` is a wrapper around `openai` with extra steps; with it, every caller
    and every test cross the same interface, no test touches the network, and
    the retry loop itself becomes testable -- you can *script* a rate limit.

SCRIPTING
    Give it a list. Each item is consumed by one `complete()` call:

        str        -> a Completion with that text
        Completion -> returned as-is
        Exception  -> raised

    A scripted exception is how you test the retry loop, which is otherwise
    only exercised in production, at 3am:

        provider = FakeProvider(script=[
            ProviderUnavailable("rate limited"),   # retried
            ProviderUnavailable("rate limited"),   # retried
            "the answer",                          # succeeds on attempt 3
        ])

    Running past the end of the script raises AssertionError rather than
    looping the last item. A test that makes more calls than it scripted has a
    bug, and silently repeating the final response would hide it.

EMBEDDINGS ARE DETERMINISTIC, NOT RANDOM
    `embed()` hashes the text into a stable unit vector. The same text always
    yields the same vector, and different texts yield different ones -- so a
    test can assert that retrieval found the right chunk. Random vectors would
    make every retrieval test a coin flip.

    Pair it with `datastores.memory.InMemoryPostgres` to run a whole RAG
    pipeline in a unit test with no network and no database.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any, Sequence

from .errors import UnsupportedOperation
from .providers import CompletionRequest
from .types import Completion, EmbeddingResult, Usage


def _deterministic_vector(text: str, dimensions: int) -> list[float]:
    """A stable unit vector derived from `text`. Same text, same vector, always."""
    raw = b""
    counter = 0
    needed = dimensions * 4
    while len(raw) < needed:
        raw += hashlib.sha256(f"{text}:{counter}".encode()).digest()
        counter += 1
    ints = struct.unpack(f"{dimensions}I", raw[:needed])
    # Map to [-1, 1), then normalise so cosine distance behaves.
    vector = [(value / 2**31) - 1.0 for value in ints]
    norm = math.sqrt(sum(component * component for component in vector)) or 1.0
    return [component / norm for component in vector]


class FakeProvider:
    """A scriptable stand-in for a real provider.

    Records every request in `.requests`, so a test can assert on what was
    actually sent -- the model, the messages, the tool schemas.

    `token_count` is fixed per call rather than computed. Faking a tokeniser
    would be pretending to a precision this has no way to deliver; tests that
    care about real token counts must use a real provider.
    """

    name = "fake"

    def __init__(
        self,
        script: Sequence[Any] | None = None,
        *,
        embedding_dimensions: int = 1536,
        input_tokens: int = 10,
        output_tokens: int = 5,
        supports_embeddings: bool = True,
    ) -> None:
        self._script = list(script or [])
        self._cursor = 0
        self._dimensions = embedding_dimensions
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._supports_embeddings = supports_embeddings
        self.requests: list[CompletionRequest] = []
        self.embed_calls: list[tuple[list[str], str]] = []
        self.closed = False

    @property
    def call_count(self) -> int:
        """How many times `complete()` was entered, including scripted failures."""
        return self._cursor

    def _next(self, request: CompletionRequest) -> Completion:
        if self._cursor >= len(self._script):
            raise AssertionError(
                f"FakeProvider script exhausted: call {self._cursor + 1} was made, "
                f"but only {len(self._script)} response(s) were scripted."
            )
        item = self._script[self._cursor]
        self._cursor += 1

        if isinstance(item, Exception):
            raise item
        if isinstance(item, Completion):
            return item
        return Completion(
            text=str(item),
            usage=Usage(
                model=request.model,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                cost_usd=None,
            ),
            finish_reason="stop",
            raw={"fake": True},
        )

    def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        return self._next(request)

    def embed(self, texts: Sequence[str], model: str) -> EmbeddingResult:
        if not self._supports_embeddings:
            # Reproduce the real failure mode of a chat-only provider, so a
            # caller's `except UnsupportedOperation` is actually exercised.
            raise UnsupportedOperation(f"{self.name} does not provide embeddings")
        self.embed_calls.append((list(texts), model))
        return EmbeddingResult(
            [_deterministic_vector(text, self._dimensions) for text in texts],
            # Fixed per text, like `complete`. Faking a tokeniser would pretend
            # to a precision this cannot deliver -- but reporting *something*
            # keeps embeddings visible to the budget, which is the point.
            Usage(model, self._input_tokens * len(texts), 0, cost_usd=None),
        )

    def close(self) -> None:
        self.closed = True


class AsyncFakeProvider:
    """Async facade over FakeProvider. Same script, same recordings, awaited."""

    name = "fake"

    def __init__(self, script: Sequence[Any] | None = None, **kwargs: Any) -> None:
        self._sync = FakeProvider(script, **kwargs)

    @property
    def requests(self) -> list[CompletionRequest]:
        return self._sync.requests

    @property
    def embed_calls(self) -> list[tuple[list[str], str]]:
        return self._sync.embed_calls

    @property
    def call_count(self) -> int:
        return self._sync.call_count

    @property
    def closed(self) -> bool:
        return self._sync.closed

    async def complete(self, request: CompletionRequest) -> Completion:
        return self._sync.complete(request)

    async def embed(self, texts: Sequence[str], model: str) -> EmbeddingResult:
        return self._sync.embed(texts, model)

    async def close(self) -> None:
        self._sync.close()
