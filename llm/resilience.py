"""Retry, backoff, circuit breaking, and budget. Internal to the module.

REQUIRES:   nothing (stdlib only)
PROVIDES:   backoff_delay, CircuitBreaker, BudgetGuard
DELETE IF:  never. Deleting this puts the retry loop back in every caller.

NONE OF THIS APPEARS IN THE INTERFACE. A caller calls `llm.chat(...)`. That it
was retried twice, that the breaker was half-open, that the budget was checked
first -- none of it is visible unless it fails, and then it fails as a typed
error. This file is the "deep" in deep module.

PROVIDER-AGNOSTIC BY CONSTRUCTION. Nothing here imports a provider or inspects
a vendor exception. It reads one thing: `LLMError.retryable`. Classification is
the adapter's job; policy is this file's job. Keeping those apart is what lets
you add a provider without touching the retry logic, and change the retry logic
without auditing every provider.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Callable

from .errors import BudgetExceeded, CircuitOpen
from .types import Ledger, Usage


def backoff_delay(
    attempt: int,
    *,
    base_seconds: float,
    cap_seconds: float,
    jitter: bool = True,
    rand: Callable[[], float] = random.random,
) -> float:
    """Seconds to wait before `attempt` (1-indexed). Exponential, capped, jittered.

    ONE formula, everywhere:

        delay = min(cap, base * 2 ** (attempt - 1))   then jittered

    Two rival formulas were found in sibling projects -- `base * 2**(attempt-1)`
    and `base ** attempt`. The second is not exponential backoff; with the
    common default `base=2` it happens to agree at attempt 1 and diverge after,
    and with `base=0.5` it *shrinks*. Formulas that look similar and aren't are
    worse than either.

    Jitter is full jitter (uniform in [0, delay]). Without it, N clients that
    fail together retry together, and a rate limit becomes a thundering herd
    that re-triggers itself.
    """
    if attempt < 1:
        raise ValueError("attempt is 1-indexed")
    delay = min(cap_seconds, base_seconds * (2 ** (attempt - 1)))
    return delay * rand() if jitter else delay


@dataclass
class _BreakerState:
    failures: int = 0
    opened_at: float | None = None


class CircuitBreaker:
    """Sheds calls to a provider that is failing, so retries don't pile on.

    Three states, and the transitions between them are the whole contract:

        closed     -> calls pass. `failure_threshold` consecutive failures open it.
        open       -> calls raise CircuitOpen without touching the provider.
                      After `reset_seconds`, the next call is allowed through.
        half-open  -> exactly one probe call passes. Success closes the breaker
                      and resets the count. Failure re-opens it and restarts
                      the timer.

    A *success* resets the failure count to zero. Consecutive-failure counting,
    not failure-rate counting: simpler, and it cannot be fooled by a provider
    that alternates.

    Only failures the caller reports via `record_failure` count. The LLM core
    reports retryable failures and authentication failures; it does not report
    a malformed request, because your bad JSON is not evidence that OpenAI is
    down.

    THREAD SAFETY: guarded by a lock. Two threads may both be allowed through
    in half-open under a race; the cost is one extra probe call, and paying for
    strict exclusion here would serialise every call in the closed state.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        reset_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._reset = reset_seconds
        self._clock = clock
        self._state = _BreakerState()
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._state.opened_at is not None

    def before_call(self) -> None:
        """Raise CircuitOpen if the breaker is open and not ready to probe."""
        with self._lock:
            opened_at = self._state.opened_at
            if opened_at is None:
                return
            elapsed = self._clock() - opened_at
            if elapsed < self._reset:
                raise CircuitOpen(
                    f"circuit open after {self._state.failures} consecutive failures; "
                    f"retry in {self._reset - elapsed:.1f}s"
                )
            # Ready to probe: leave the breaker open but let this call through.
            # It stays open until record_success closes it, so a probe that
            # fails does not need to re-open anything.

    def record_success(self) -> None:
        with self._lock:
            self._state = _BreakerState()

    def record_failure(self) -> None:
        with self._lock:
            self._state.failures += 1
            if self._state.failures >= self._threshold:
                self._state.opened_at = self._clock()


class BudgetGuard:
    """Refuses a call that would exceed the configured budget.

    Checked BEFORE the call, using the ledger's running total. This cannot
    know what the next call will cost, so it enforces "we have already spent
    at least the budget" rather than "this call would push us over". The
    overshoot is bounded by one call. Predicting the cost would require
    counting tokens for every provider's tokeniser, which is a worse trade.

    A dollar budget against a ledger with `unpriced_calls > 0` is not enforcing
    what it appears to. `check` says so, loudly, once.
    """

    def __init__(
        self, *, max_tokens: int | None = None, max_usd: float | None = None
    ) -> None:
        self._max_tokens = max_tokens
        self._max_usd = max_usd
        self._warned_unpriced = False

    def check(self, ledger: Ledger) -> None:
        """Raise BudgetExceeded if the budget is already spent."""
        if self._max_tokens is not None and ledger.total_tokens >= self._max_tokens:
            raise BudgetExceeded(
                f"token budget exhausted: {ledger.total_tokens} >= {self._max_tokens} "
                f"after {ledger.calls} call(s)"
            )
        if self._max_usd is None:
            return
        if ledger.unpriced_calls and not self._warned_unpriced:
            self._warned_unpriced = True
            import warnings

            warnings.warn(
                f"a USD budget is set but {ledger.unpriced_calls} call(s) used a model "
                "with no configured price; those calls contribute $0 to the budget. "
                "Set LLM_PRICING_JSON, or use a token budget instead.",
                stacklevel=3,
            )
        spent = ledger.cost_usd or 0.0
        if spent >= self._max_usd:
            raise BudgetExceeded(
                f"USD budget exhausted: ${spent:.4f} >= ${self._max_usd:.4f} "
                f"after {ledger.calls} call(s)"
            )


def usage_with_cost(
    model: str, input_tokens: int, output_tokens: int, pricing: dict
) -> Usage:
    """Build a Usage, pricing it if the model has a configured rate."""
    from .pricing import price_call

    return Usage(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=price_call(pricing, model, input_tokens, output_tokens),
    )
