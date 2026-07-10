"""Value types crossing the LLM interface.

REQUIRES:   nothing (stdlib only)
PROVIDES:   Message, ToolCall, Completion, Usage, Ledger
DELETE IF:  never. Every provider returns these.

A provider adapter may hold whatever the vendor SDK gives it. What crosses the
seam is one of these. That is what lets a caller move from OpenAI to Ollama to
the fake without touching a line, and it is why `Completion.raw` exists: the
one escape hatch, clearly marked, for the caller who genuinely needs the vendor
payload and accepts the coupling that comes with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class Message:
    """One turn in a conversation.

    `tool_call_id` is required when `role == "tool"` and meaningless otherwise;
    it links a tool result back to the `ToolCall` that requested it. Providers
    reject a tool message without one, so this is checked at the seam rather
    than discovered as a 400 from the vendor.
    """

    role: Role
    content: str
    tool_call_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool message requires tool_call_id")


@dataclass(frozen=True)
class ToolCall:
    """A model's request to invoke a tool.

    `arguments` is already parsed. Providers hand back a JSON *string* here;
    parsing it is the adapter's job, because a model that emits malformed JSON
    is a provider-level failure and should be classified as one, not dumped on
    the caller as a `json.JSONDecodeError` from somewhere in their tool loop.
    """

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    """Token counts and cost for a single call.

    `cost_usd` is None when the model has no configured price. That is
    deliberate and it is not the same as zero: an unpriced model reporting
    $0.00 is how a budget silently stops enforcing anything. See pricing.py.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Completion:
    """What the model returned.

    `text` is "" when the model chose to call tools instead of speaking. Check
    `tool_calls` before assuming `text` is meaningful -- an empty string is a
    normal, successful outcome, not an error.

    `raw` is the untouched provider response. Reaching into it couples you to
    the vendor. It is here because sometimes that is the right trade, and
    hiding it would only make callers fork the adapter.
    """

    text: str
    usage: Usage
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    raw: Any = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@dataclass(frozen=True)
class EmbeddingResult:
    """Vectors, plus what they cost.

    Embeddings are not free, so the provider must report their token usage the
    same way a completion does. Returning bare vectors -- and dropping the
    `usage` the API already handed back -- is how an embedding-heavy ingest
    silently spends a budget that appears untouched.

    `usage.output_tokens` is always 0: embedding endpoints bill on input only.
    """

    vectors: list[list[float]]
    usage: Usage


@dataclass
class Ledger:
    """Running total of everything this LLM instance has spent.

    Mutable on purpose -- it is the one piece of state the module carries, and
    a caller reading `llm.usage` wants the current total, not a snapshot from
    construction time.

    `cost_usd` stays None until at least one priced call lands. Once any call
    is priced, unpriced calls are counted in tokens but contribute nothing to
    cost, and `unpriced_calls` records how many. A budget in dollars against a
    ledger with `unpriced_calls > 0` is not enforcing what you think it is.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    unpriced_calls: int = 0
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, usage: Usage) -> None:
        self.calls += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        if usage.cost_usd is None:
            self.unpriced_calls += 1
        else:
            self.cost_usd = (self.cost_usd or 0.0) + usage.cost_usd
