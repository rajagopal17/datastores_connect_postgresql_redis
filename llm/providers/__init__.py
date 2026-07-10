"""The provider seam.

REQUIRES:   ../types.py, ../errors.py
PROVIDES:   Provider, AsyncProvider, CompletionRequest
DELETE IF:  never. This is the seam.

A provider adapter does exactly two things, and nothing else:

    1. translate a CompletionRequest into a vendor call, and the vendor's
       response back into a Completion;
    2. translate the vendor's exceptions into this package's typed errors.

It does NOT retry, back off, break circuits, count tokens against a budget, or
decide what a model costs. Those are policy, they are identical across vendors,
and they live in the core. An adapter that retries internally is a bug: the
core will retry it again, and the two policies will multiply.

The (2) half is the interesting one. Only the OpenAI adapter knows that
`openai.RateLimitError` is worth retrying and `openai.BadRequestError` is not.
It encodes that once, as a type. The retry loop then reads `error.retryable`
and never learns a vendor's name.

ADDING A PROVIDER
    Implement `complete` and `embed`, plus a `classify` that maps the vendor's
    exceptions onto the error hierarchy. Register it in `llm/__init__.py`'s
    `_build_provider`. Nothing else changes -- not the retry loop, not the
    breaker, not the ledger, not a single caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

from ..types import Completion, EmbeddingResult, Message


@dataclass(frozen=True)
class CompletionRequest:
    """One chat request, in this package's vocabulary rather than a vendor's.

    `tools` is a list of JSON-schema tool definitions in OpenAI's shape, which
    has become the de-facto interchange format. Adapters for other vendors
    translate it. This is a pragmatic choice, not a principled one, and it is
    written down here so nobody has to reverse-engineer it later.
    """

    messages: Sequence[Message]
    model: str
    timeout_seconds: float
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Provider(Protocol):
    """What the synchronous core requires of an adapter."""

    name: str

    def complete(self, request: CompletionRequest) -> Completion:
        """Call the vendor. Raise a typed LLMError on failure -- never a vendor error."""
        ...

    def embed(self, texts: Sequence[str], model: str) -> EmbeddingResult:
        """Embed texts, reporting token usage. Raise UnsupportedOperation if unsupported.

        Returns usage as well as vectors so the core can bill embeddings against
        the same budget as completions. A provider that cannot report token
        counts must return `Usage(model, 0, 0)` and say so in its docstring --
        silently reporting nothing is how a budget stops enforcing anything.
        """
        ...

    def close(self) -> None: ...


@runtime_checkable
class AsyncProvider(Protocol):
    """What the asynchronous core requires of an adapter. Same contract, awaited."""

    name: str

    async def complete(self, request: CompletionRequest) -> Completion: ...

    async def embed(self, texts: Sequence[str], model: str) -> EmbeddingResult: ...

    async def close(self) -> None: ...
