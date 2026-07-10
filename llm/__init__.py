"""LLM -- one interface over every model call your project makes.

REQUIRES:   config.py, errors.py, types.py, resilience.py, pricing.py, providers/
PROVIDES:   LLM, AsyncLLM, and the public types
DELETE IF:  never. This is the interface.

    from llm import LLM, Message

    with LLM.from_env() as model:
        answer = model.chat([
            Message("system", "Answer from the context only."),
            Message("user", question),
        ])
        print(answer.text, model.usage.total_tokens)

    # embeddings feed straight into datastores
    vectors = model.embed([question])
    hits = stores.postgres.search("documents", vectors[0], k=5)

WHAT THE CALLER LEARNS:  chat, embed, usage, health, close.
WHAT THE CALLER NEVER LEARNS:  that the call was retried twice with jittered
exponential backoff, that the breaker was half-open, that the budget was
checked first, that a rate limit is retryable and a bad API key is not, or
which vendor served the request.

THE RETRY CONTRACT, STATED ONCE, HERE
    A call is retried if and only if the error it raised has `retryable = True`.
    Exactly one error type does: ProviderUnavailable. The provider adapter
    decides which vendor failures become that type; this file decides what
    happens next. Neither knows the other's business.

    This docstring describes what the code below actually does. A sibling
    project in this codebase carries a module docstring promising "exponential
    backoff on transient failures" above a function that has no retry at all.
    If you change the loop, change this paragraph.

PROVIDERS ARE IMPORTED LAZILY, inside `_build_provider`. A project that uses
OpenAI never imports `ollama`, and can delete `ollama_provider.py` outright.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

from .config import LLMConfig
from .errors import (
    AuthenticationFailed,
    BudgetExceeded,
    CircuitOpen,
    ConfigError,
    ContentFiltered,
    ContextTooLong,
    LLMError,
    LLMExhausted,
    ProviderUnavailable,
    RequestRejected,
    UnsupportedOperation,
)
from .providers import CompletionRequest
from .resilience import BudgetGuard, CircuitBreaker, backoff_delay
from .types import Completion, EmbeddingResult, Ledger, Message, ToolCall, Usage

__all__ = [
    "LLM",
    "AsyncLLM",
    "LLMConfig",
    "Message",
    "Completion",
    "ToolCall",
    "Usage",
    "Ledger",
    "LLMError",
    "ConfigError",
    "ProviderUnavailable",
    "AuthenticationFailed",
    "RequestRejected",
    "ContextTooLong",
    "ContentFiltered",
    "UnsupportedOperation",
    "BudgetExceeded",
    "CircuitOpen",
    "LLMExhausted",
]


def _build_provider(config: LLMConfig, *, is_async: bool) -> Any:
    """Construct the configured provider. The only place a vendor is named."""
    if config.provider == "openai":
        from .providers.openai_provider import AsyncOpenAIProvider, OpenAIProvider

        cls = AsyncOpenAIProvider if is_async else OpenAIProvider
        return cls(api_key=config.api_key, base_url=config.base_url, pricing=config.pricing)

    if config.provider == "ollama":
        from .providers.ollama_provider import AsyncOllamaProvider, OllamaProvider

        cls = AsyncOllamaProvider if is_async else OllamaProvider
        return cls(base_url=config.base_url, pricing=config.pricing)

    if config.provider == "fake":
        from .fake import AsyncFakeProvider, FakeProvider

        cls = AsyncFakeProvider if is_async else FakeProvider
        return cls(script=[])

    raise ConfigError([f"unknown LLM_PROVIDER={config.provider!r}"])


class LLM:
    """The synchronous facade. Construct with `from_env()`, or inject a provider.

    Injecting a provider is how you test:

        llm = LLM(config, provider=FakeProvider(script=["hi"]))

    `sleep` and `clock` are injected for the same reason -- a test of the retry
    loop that actually sleeps for 30 seconds is a test nobody runs.
    """

    def __init__(
        self,
        config: LLMConfig,
        provider: Any | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._provider = provider if provider is not None else _build_provider(config, is_async=False)
        self._sleep = sleep
        self._ledger = Ledger()
        self._breaker = CircuitBreaker(
            failure_threshold=config.breaker_failure_threshold,
            reset_seconds=config.breaker_reset_seconds,
            clock=clock,
        )
        self._budget = BudgetGuard(
            max_tokens=config.max_tokens_budget, max_usd=config.max_usd_budget
        )

    @classmethod
    def from_env(cls) -> "LLM":
        """Read and validate the environment once. Raises ConfigError on any problem."""
        return cls(LLMConfig.from_env())

    @property
    def usage(self) -> Ledger:
        """Running total for this instance. Live, not a snapshot."""
        return self._ledger

    @property
    def provider_name(self) -> str:
        return self._provider.name

    def chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **extra: Any,
    ) -> Completion:
        """Send a conversation, get a Completion. Retried per the contract above.

        `model` overrides LLM_MODEL for this call only. Reach for it rarely: a
        per-call model is how thirty call sites end up running four models.

        Raises, in the order you should think about them:
            BudgetExceeded      -- before anything is sent
            CircuitOpen         -- the provider is shedding load
            ContextTooLong      -- truncate your history and try again
            ContentFiltered     -- do not resend
            RequestRejected     -- your request is wrong
            AuthenticationFailed-- your key is wrong
            LLMExhausted        -- retries ran out; `__cause__` says why
        """
        request = CompletionRequest(
            messages=list(messages),
            model=model or self._config.model,
            timeout_seconds=self._config.timeout_seconds,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            extra=extra,
        )
        completion = self._execute(lambda: self._provider.complete(request))
        self._ledger.add(completion.usage)
        return completion

    def embed(self, texts: Sequence[str], *, model: str | None = None) -> list[list[float]]:
        """Embed texts. Result order matches input order.

        Raises UnsupportedOperation if the provider has no embedding API, and
        ConfigError if LLM_EMBED_MODEL was never set -- rather than silently
        falling back to the chat model, which is not an embedding model.

        Embeddings are retried on the same contract as chat, and their tokens
        are added to the same ledger and charged against the same budget. They
        are not free, and an ingest that embeds a corpus will say so.
        """
        embed_model = model or self._config.embed_model
        if not embed_model:
            raise ConfigError(["LLM_EMBED_MODEL is not set, and embed() was called"])
        result = self._execute(lambda: self._provider.embed(list(texts), embed_model))
        self._ledger.add(result.usage)
        return result.vectors

    def health(self) -> bool:
        """True if the breaker is closed. Does not call the provider. Never raises."""
        return not self._breaker.is_open

    def close(self) -> None:
        self._provider.close()

    def __enter__(self) -> "LLM":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ── the retry loop; the one place policy lives ───────────────────────────

    def _execute(self, call: Callable[[], Any]) -> Any:
        self._budget.check(self._ledger)

        last: Exception | None = None
        for attempt in range(1, self._config.max_attempts + 1):
            self._breaker.before_call()
            try:
                result = call()
            except LLMError as exc:
                last = exc
                # A failure that is the provider's fault trips the breaker.
                # A failure that is *our* fault -- a malformed request -- does
                # not: our bad JSON is no evidence that the provider is down.
                if exc.retryable or isinstance(exc, AuthenticationFailed):
                    self._breaker.record_failure()
                if not exc.retryable:
                    raise
            else:
                self._breaker.record_success()
                return result

            if attempt < self._config.max_attempts:
                self._sleep(
                    backoff_delay(
                        attempt,
                        base_seconds=self._config.backoff_base_seconds,
                        cap_seconds=self._config.backoff_cap_seconds,
                    )
                )

        assert last is not None
        raise LLMExhausted(self._config.max_attempts, last) from last


class AsyncLLM:
    """The asynchronous facade. Same interface, same contract, awaited.

    No `open()` step: the async providers connect lazily. `close()` is still
    required, and `async with` does it.
    """

    def __init__(
        self,
        config: LLMConfig,
        provider: Any | None = None,
        *,
        sleep: Callable[[float], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        import asyncio

        self._config = config
        self._provider = provider if provider is not None else _build_provider(config, is_async=True)
        self._sleep = sleep or asyncio.sleep
        self._ledger = Ledger()
        self._breaker = CircuitBreaker(
            failure_threshold=config.breaker_failure_threshold,
            reset_seconds=config.breaker_reset_seconds,
            clock=clock,
        )
        self._budget = BudgetGuard(
            max_tokens=config.max_tokens_budget, max_usd=config.max_usd_budget
        )

    @classmethod
    def from_env(cls) -> "AsyncLLM":
        return cls(LLMConfig.from_env())

    @property
    def usage(self) -> Ledger:
        return self._ledger

    @property
    def provider_name(self) -> str:
        return self._provider.name

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **extra: Any,
    ) -> Completion:
        """See LLM.chat. Identical semantics and identical error modes."""
        request = CompletionRequest(
            messages=list(messages),
            model=model or self._config.model,
            timeout_seconds=self._config.timeout_seconds,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            extra=extra,
        )
        completion = await self._execute(lambda: self._provider.complete(request))
        self._ledger.add(completion.usage)
        return completion

    async def embed(
        self, texts: Sequence[str], *, model: str | None = None
    ) -> list[list[float]]:
        """See LLM.embed."""
        embed_model = model or self._config.embed_model
        if not embed_model:
            raise ConfigError(["LLM_EMBED_MODEL is not set, and embed() was called"])
        result = await self._execute(lambda: self._provider.embed(list(texts), embed_model))
        self._ledger.add(result.usage)
        return result.vectors

    async def health(self) -> bool:
        return not self._breaker.is_open

    async def close(self) -> None:
        await self._provider.close()

    async def __aenter__(self) -> "AsyncLLM":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def _execute(self, call: Callable[[], Any]) -> Any:
        self._budget.check(self._ledger)

        last: Exception | None = None
        for attempt in range(1, self._config.max_attempts + 1):
            self._breaker.before_call()
            try:
                result = await call()
            except LLMError as exc:
                last = exc
                if exc.retryable or isinstance(exc, AuthenticationFailed):
                    self._breaker.record_failure()
                if not exc.retryable:
                    raise
            else:
                self._breaker.record_success()
                return result

            if attempt < self._config.max_attempts:
                await self._sleep(
                    backoff_delay(
                        attempt,
                        base_seconds=self._config.backoff_base_seconds,
                        cap_seconds=self._config.backoff_cap_seconds,
                    )
                )

        assert last is not None
        raise LLMExhausted(self._config.max_attempts, last) from last
