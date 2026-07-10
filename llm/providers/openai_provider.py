"""OpenAI adapter. Sync and async.

REQUIRES:   openai >= 1.0
PROVIDES:   OpenAIProvider, AsyncOpenAIProvider
DELETE IF:  the project never calls OpenAI. Imported lazily by llm/__init__.py.

Also serves any OpenAI-compatible endpoint (vLLM, LM Studio, Together, Groq)
via `LLM_BASE_URL`. That is why `base_url` is configuration rather than a
separate provider: the wire format is identical, so a second adapter would be a
copy of this one with a different default.

THE CLASSIFICATION TABLE IS THE POINT OF THIS FILE. It is the only place in the
package that knows what an `openai.RateLimitError` means. Get it wrong and the
core retries a bad API key forever, or gives up on a rate limit immediately --
both of which were real behaviours in the code this replaces.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from ..errors import (
    AuthenticationFailed,
    ContentFiltered,
    ContextTooLong,
    LLMError,
    ProviderUnavailable,
    RequestRejected,
)
from ..types import Completion, EmbeddingResult, Message, ToolCall, Usage
from . import CompletionRequest

try:
    import openai
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "OpenAIProvider requires the openai package. Install with:\n"
        "    pip install 'openai>=1.0'\n"
        "Or set LLM_PROVIDER to something else."
    ) from exc


def _classify(exc: Exception) -> LLMError:
    """Map an openai exception onto this package's error hierarchy.

    Order matters: the specific subclasses are tested before `APIStatusError`,
    which is their base.

    `BadRequestError` splits three ways on the error code, because a context
    overflow and a content filter are both 400s and callers recover from them
    very differently -- truncate the history, versus don't send this at all.
    """
    if isinstance(exc, openai.RateLimitError):
        return ProviderUnavailable(f"rate limited: {exc}")
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return ProviderUnavailable(f"provider unreachable: {exc}")
    if isinstance(exc, openai.InternalServerError):
        return ProviderUnavailable(f"provider error: {exc}")
    if isinstance(exc, openai.AuthenticationError):
        return AuthenticationFailed(f"API key rejected: {exc}")
    if isinstance(exc, openai.PermissionDeniedError):
        return AuthenticationFailed(f"permission denied: {exc}")
    if isinstance(exc, openai.NotFoundError):
        return RequestRejected(f"unknown model or endpoint: {exc}")
    if isinstance(exc, openai.BadRequestError):
        code = str(getattr(exc, "code", "") or "")
        text = str(exc).lower()
        if code == "context_length_exceeded" or "maximum context length" in text:
            return ContextTooLong(str(exc))
        if code == "content_filter" or "content management policy" in text:
            return ContentFiltered(str(exc))
        return RequestRejected(str(exc))
    if isinstance(exc, openai.APIStatusError):
        # Anything 5xx we haven't named is worth one more try; 4xx is not.
        status = getattr(exc, "status_code", 0)
        if status >= 500:
            return ProviderUnavailable(f"provider error {status}: {exc}")
        return RequestRejected(f"rejected with {status}: {exc}")
    if isinstance(exc, openai.APIError):
        return ProviderUnavailable(str(exc))
    raise exc  # not ours; let it escape rather than mislabel it


def _to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for message in messages:
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.tool_call_id:
            item["tool_call_id"] = message.tool_call_id
        if message.name:
            item["name"] = message.name
        wire.append(item)
    return wire


def _parse_tool_calls(choice: Any) -> list[ToolCall]:
    """Parse tool calls, turning malformed argument JSON into a typed error.

    A model that emits invalid JSON in `arguments` is a provider-level failure.
    Letting a JSONDecodeError escape from here would surface it deep inside the
    caller's tool loop, far from the cause.
    """
    raw_calls = getattr(choice.message, "tool_calls", None) or []
    calls = []
    for call in raw_calls:
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ProviderUnavailable(
                f"model returned malformed JSON for tool {call.function.name!r}: {exc}"
            ) from exc
        calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))
    return calls


def _to_completion(response: Any, model: str, pricing: dict) -> Completion:
    from ..resilience import usage_with_cost

    choice = response.choices[0]
    usage_obj = getattr(response, "usage", None)
    usage: Usage = usage_with_cost(
        model,
        getattr(usage_obj, "prompt_tokens", 0) or 0,
        getattr(usage_obj, "completion_tokens", 0) or 0,
        pricing,
    )
    finish = choice.finish_reason or "stop"
    if finish == "content_filter":
        raise ContentFiltered("the response was filtered by the provider's safety system")
    return Completion(
        text=choice.message.content or "",
        usage=usage,
        tool_calls=_parse_tool_calls(choice),
        finish_reason=finish,
        raw=response,
    )


def _embedding_usage(response: Any, model: str, pricing: dict) -> Usage:
    """Token usage for an embedding call. Output tokens are always 0 -- input-only billing."""
    from ..resilience import usage_with_cost

    usage_obj = getattr(response, "usage", None)
    return usage_with_cost(model, getattr(usage_obj, "prompt_tokens", 0) or 0, 0, pricing)


def _build_kwargs(request: CompletionRequest) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": request.model,
        "messages": _to_wire(request.messages),
        "timeout": request.timeout_seconds,
    }
    if request.temperature is not None:
        kwargs["temperature"] = request.temperature
    if request.max_tokens is not None:
        kwargs["max_tokens"] = request.max_tokens
    if request.tools:
        kwargs["tools"] = request.tools
    kwargs.update(request.extra)
    return kwargs


class OpenAIProvider:
    """Synchronous OpenAI adapter.

    The client is constructed once and reused. Constructing an `OpenAI()` per
    call -- which one project in this codebase does -- discards the underlying
    HTTP connection pool and pays a fresh TLS handshake every time.
    """

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str | None = None,
        pricing: dict | None = None,
    ) -> None:
        self._pricing = pricing or {}
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,  # the core retries; letting the SDK also retry
        )                   # would multiply the two policies together

    def complete(self, request: CompletionRequest) -> Completion:
        try:
            response = self._client.chat.completions.create(**_build_kwargs(request))
        except Exception as exc:
            raise _classify(exc) from exc
        return _to_completion(response, request.model, self._pricing)

    def embed(self, texts: Sequence[str], model: str) -> EmbeddingResult:
        """Embed texts in one request. Order of the result matches the input.

        The API returns results with an `index`; we sort by it rather than
        trusting arrival order, because a mis-ordered embedding batch corrupts
        a vector index silently and permanently.
        """
        if not texts:
            return EmbeddingResult([], Usage(model, 0, 0, cost_usd=None))
        try:
            response = self._client.embeddings.create(model=model, input=list(texts))
        except Exception as exc:
            raise _classify(exc) from exc
        ordered = sorted(response.data, key=lambda item: item.index)
        return EmbeddingResult(
            [item.embedding for item in ordered],
            _embedding_usage(response, model, self._pricing),
        )

    def close(self) -> None:
        self._client.close()


class AsyncOpenAIProvider:
    """Asynchronous OpenAI adapter. Identical semantics, awaited."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str | None = None,
        pricing: dict | None = None,
    ) -> None:
        self._pricing = pricing or {}
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=0
        )

    async def complete(self, request: CompletionRequest) -> Completion:
        try:
            response = await self._client.chat.completions.create(**_build_kwargs(request))
        except Exception as exc:
            raise _classify(exc) from exc
        return _to_completion(response, request.model, self._pricing)

    async def embed(self, texts: Sequence[str], model: str) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult([], Usage(model, 0, 0, cost_usd=None))
        try:
            response = await self._client.embeddings.create(model=model, input=list(texts))
        except Exception as exc:
            raise _classify(exc) from exc
        ordered = sorted(response.data, key=lambda item: item.index)
        return EmbeddingResult(
            [item.embedding for item in ordered],
            _embedding_usage(response, model, self._pricing),
        )

    async def close(self) -> None:
        await self._client.close()
