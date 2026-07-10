"""The exception hierarchy raised across the LLM interface.

REQUIRES:   nothing (stdlib only)
PROVIDES:   LLMError and its subclasses
DELETE IF:  never.

THIS FILE IS THE RETRY POLICY. Whether a failure is retried is decided by its
*type*, not by matching strings in its message. Exactly one subclass below is
retryable: `ProviderUnavailable`. Everything else propagates on the first
attempt.

That single rule replaces three different behaviours found in the wild:

  * one wrapper retried nothing, while its docstring promised backoff;
  * one retried *every* exception, including malformed requests and bad API
    keys -- burning the full retry budget on failures that could never succeed;
  * one decided by substring-matching the error text ("rate limit" in str(e)),
    which breaks the moment a vendor rewords a message.

Classification happens once, in the provider adapter, which is the only code
that knows what a vendor's exceptions mean. The retry loop never inspects a
vendor exception. That split is the point of the seam.
"""

from __future__ import annotations


class LLMError(Exception):
    """Base for everything this package raises. Catch this to catch it all."""

    #: Whether the retry loop may try this call again. Read by resilience.py.
    #: Do not override on an instance -- it is a property of the *kind* of
    #: failure, and making it per-instance is how a retry policy becomes
    #: unauditable.
    retryable: bool = False


class ConfigError(LLMError):
    """Environment is missing or malformed. Raised only from `LLM.from_env()`."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        joined = "\n  - ".join(problems)
        super().__init__(f"LLM configuration is invalid:\n  - {joined}")


class ProviderUnavailable(LLMError):
    """The provider could not serve this request, but might serve it later.

    THE ONLY RETRYABLE ERROR. Covers rate limits, timeouts, connection
    failures, and 5xx responses.

    A rate limit belongs here and an invalid API key does not, even though both
    arrive as HTTP errors: retrying the first eventually works, retrying the
    second is a busy-wait against a wall.
    """

    retryable = True


class AuthenticationFailed(LLMError):
    """The API key is missing, malformed, or rejected. Never retried."""


class RequestRejected(LLMError):
    """The provider understood the request and refused it. Never retried.

    Malformed parameters, an unknown model name, a tool schema the provider
    won't accept. The request is wrong; sending it again will not make it right.
    """


class ContextTooLong(LLMError):
    """The prompt exceeded the model's context window. Never retried.

    Its own type rather than a RequestRejected because callers *can* recover
    from it -- by truncating history or summarising -- and that recovery is
    worth an `except` clause of its own.
    """


class ContentFiltered(LLMError):
    """The provider's safety system refused the request or the response.

    Never retried: an identical request produces an identical refusal.
    """


class UnsupportedOperation(LLMError):
    """This provider does not offer the operation you asked for.

    Raised, for instance, when asking a chat-only provider to embed. Failing
    here is better than silently falling back to a different provider, which
    would put vectors from two different embedding spaces into one index --
    a corruption that produces plausible, wrong search results forever.
    """


class BudgetExceeded(LLMError):
    """The configured token or dollar budget would be exceeded by this call.

    Raised *before* the call is made, not after. A budget that only notices
    after spending the money is a receipt, not a budget.
    """


class CircuitOpen(LLMError):
    """The breaker is open; the provider is failing and calls are being shed.

    Not retryable at the call level -- retrying is precisely what the breaker
    exists to prevent. Wait for the reset timeout, or handle it by degrading.
    """


class LLMExhausted(LLMError):
    """Every retry attempt failed. The last underlying failure is chained.

    Inspect `__cause__` for what actually went wrong, and `attempts` for how
    many times it went wrong.
    """

    def __init__(self, attempts: int, last: Exception) -> None:
        self.attempts = attempts
        self.last = last
        super().__init__(f"exhausted {attempts} attempt(s); last failure: {last}")
