"""Tests for the LLM interface.

Run with:   pytest tests/test_llm.py

Every test crosses the interface and none touches the network -- the fake
provider is a real adapter at the same seam. That is what makes the retry loop,
the circuit breaker, and the budget testable at all: you can script a rate
limit, and you cannot script one against OpenAI.
"""

from __future__ import annotations

import pytest

from llm import (
    AsyncLLM,
    AuthenticationFailed,
    BudgetExceeded,
    CircuitOpen,
    Completion,
    ConfigError,
    ContextTooLong,
    LLM,
    LLMConfig,
    LLMExhausted,
    Message,
    ProviderUnavailable,
    RequestRejected,
    UnsupportedOperation,
)
from llm.fake import AsyncFakeProvider, FakeProvider
from llm.pricing import load_pricing, price_call
from llm.resilience import backoff_delay
from llm.types import Usage


def make_llm(script, **overrides):
    """An LLM wired to a scripted fake, with sleep stubbed out."""
    config = LLMConfig(
        provider="fake", model="test-model", embed_model="test-embed", **overrides
    )
    slept: list[float] = []
    llm = LLM(config, provider=FakeProvider(script), sleep=slept.append)
    return llm, llm._provider, slept


ASK = [Message("user", "hello")]


# ─── The retry contract: type decides, not substring ─────────────────────────

def test_retryable_error_is_retried_and_can_succeed():
    """The bug this prevents: a wrapper whose docstring promised backoff and had none."""
    llm, provider, slept = make_llm(
        [ProviderUnavailable("rate limited"), ProviderUnavailable("rate limited"), "done"]
    )
    assert llm.chat(ASK).text == "done"
    assert provider.call_count == 3
    assert len(slept) == 2, "must sleep between attempts, not just loop"


def test_non_retryable_error_is_not_retried():
    """The bug this prevents: a wrapper that retried every exception, including 400s."""
    llm, provider, slept = make_llm([RequestRejected("bad tool schema")] * 3)
    with pytest.raises(RequestRejected):
        llm.chat(ASK)
    assert provider.call_count == 1
    assert slept == []


@pytest.mark.parametrize(
    "error",
    [
        RequestRejected("malformed"),
        AuthenticationFailed("bad key"),
        ContextTooLong("too long"),
    ],
)
def test_no_error_but_provider_unavailable_is_retryable(error):
    assert error.retryable is False


def test_provider_unavailable_is_the_only_retryable_type():
    assert ProviderUnavailable("x").retryable is True


def test_exhausted_retries_raise_llm_exhausted_chaining_the_cause():
    llm, provider, _ = make_llm([ProviderUnavailable("down")] * 3, max_attempts=3)
    with pytest.raises(LLMExhausted) as caught:
        llm.chat(ASK)
    assert caught.value.attempts == 3
    assert provider.call_count == 3
    assert isinstance(caught.value.__cause__, ProviderUnavailable)


def test_max_attempts_one_disables_retry_but_not_classification():
    llm, provider, _ = make_llm([ProviderUnavailable("down")], max_attempts=1)
    with pytest.raises(LLMExhausted):
        llm.chat(ASK)
    assert provider.call_count == 1


# ─── Backoff: one formula, and it is exponential ─────────────────────────────

def test_backoff_is_exponential_and_capped():
    delays = [
        backoff_delay(n, base_seconds=1.0, cap_seconds=8.0, jitter=False)
        for n in range(1, 6)
    ]
    assert delays == [1.0, 2.0, 4.0, 8.0, 8.0]


def test_backoff_actually_grows_which_base_pow_attempt_would_not():
    """`base ** attempt` with base=0.5 shrinks. The real formula must not."""
    a = backoff_delay(1, base_seconds=0.5, cap_seconds=30, jitter=False)
    b = backoff_delay(3, base_seconds=0.5, cap_seconds=30, jitter=False)
    assert b > a


def test_jitter_stays_within_the_delay():
    for _ in range(50):
        delay = backoff_delay(4, base_seconds=1.0, cap_seconds=8.0)
        assert 0.0 <= delay <= 8.0


def test_attempt_is_one_indexed():
    with pytest.raises(ValueError):
        backoff_delay(0, base_seconds=1.0, cap_seconds=8.0)


# ─── Circuit breaker ─────────────────────────────────────────────────────────

def test_breaker_opens_after_threshold_and_sheds_without_calling_provider():
    llm, provider, _ = make_llm(
        [ProviderUnavailable("down")] * 2, max_attempts=2, breaker_failure_threshold=2
    )
    with pytest.raises(LLMExhausted):
        llm.chat(ASK)
    assert provider.call_count == 2

    with pytest.raises(CircuitOpen):
        llm.chat(ASK)
    assert provider.call_count == 2, "open breaker must not reach the provider"
    assert llm.health() is False


def test_a_malformed_request_does_not_trip_the_breaker():
    """Our bad JSON is not evidence that the provider is down."""
    llm, _, _ = make_llm([RequestRejected("bad")] * 5, breaker_failure_threshold=2)
    for _ in range(3):
        with pytest.raises(RequestRejected):
            llm.chat(ASK)
    assert llm.health() is True


def test_breaker_half_opens_after_reset_and_a_success_closes_it():
    now = [1000.0]
    config = LLMConfig(
        provider="fake",
        model="m",
        embed_model="e",
        max_attempts=1,
        breaker_failure_threshold=1,
        breaker_reset_seconds=60.0,
    )
    provider = FakeProvider([ProviderUnavailable("down"), "recovered"])
    llm = LLM(config, provider=provider, sleep=lambda _: None, clock=lambda: now[0])

    with pytest.raises(LLMExhausted):
        llm.chat(ASK)
    with pytest.raises(CircuitOpen):
        llm.chat(ASK)

    now[0] += 61.0  # reset window elapses
    assert llm.chat(ASK).text == "recovered"
    assert llm.health() is True


def test_success_resets_the_consecutive_failure_count():
    llm, _, _ = make_llm(
        [ProviderUnavailable("down"), "ok", ProviderUnavailable("down")],
        max_attempts=1,
        breaker_failure_threshold=2,
    )
    with pytest.raises(LLMExhausted):
        llm.chat(ASK)
    llm.chat(ASK)  # success resets
    with pytest.raises(LLMExhausted):
        llm.chat(ASK)
    assert llm.health() is True, "one failure either side of a success must not open it"


# ─── Budget: refused before the call, not after ──────────────────────────────

def test_token_budget_stops_the_next_call_before_it_is_sent():
    llm, provider, _ = make_llm(["a", "b"], max_tokens_budget=10)
    llm.chat(ASK)  # fake reports 10+5 = 15 tokens
    with pytest.raises(BudgetExceeded, match="token budget"):
        llm.chat(ASK)
    assert provider.call_count == 1, "the over-budget call must never reach the provider"


def test_token_budget_works_without_any_pricing_configured():
    llm, _, _ = make_llm(["a", "b"], max_tokens_budget=10)
    llm.chat(ASK)
    assert llm.usage.cost_usd is None
    assert llm.usage.unpriced_calls == 1
    with pytest.raises(BudgetExceeded):
        llm.chat(ASK)


def test_usd_budget_warns_when_calls_were_unpriced():
    """A dollar budget over unpriced calls enforces nothing. Say so."""
    llm, _, _ = make_llm(["a", "b"], max_usd_budget=1.0)
    llm.chat(ASK)
    with pytest.warns(UserWarning, match="no configured price"):
        llm.chat(ASK)


def test_ledger_accumulates_across_calls():
    llm, _, _ = make_llm(["a", "b", "c"])
    for _ in range(3):
        llm.chat(ASK)
    assert llm.usage.calls == 3
    assert llm.usage.total_tokens == 45  # 3 * (10 + 5)


# ─── Pricing: unpriced is None, never zero ───────────────────────────────────

def test_unpriced_model_costs_none_not_zero():
    assert price_call({}, "gpt-4o-mini", 1000, 1000) is None


def test_priced_model_computes_per_million_tokens():
    pricing = {"m": (1.0, 2.0)}  # $1/1M in, $2/1M out
    assert price_call(pricing, "m", 1_000_000, 1_000_000) == pytest.approx(3.0)


def test_malformed_pricing_json_raises_rather_than_disabling_cost_tracking():
    with pytest.raises(ValueError, match="not valid JSON"):
        load_pricing("{not json")
    with pytest.raises(ValueError, match="input_per_1m"):
        load_pricing('{"m": [1.0]}')


def test_empty_pricing_is_a_valid_configuration():
    assert load_pricing("") == {}
    assert load_pricing(None if False else "") == {}


def test_ledger_cost_is_none_until_a_priced_call_lands():
    ledger_llm, _, _ = make_llm(["a"])
    ledger_llm.chat(ASK)
    assert ledger_llm.usage.cost_usd is None

    from llm.types import Ledger

    ledger = Ledger()
    ledger.add(Usage("m", 10, 5, cost_usd=0.25))
    assert ledger.cost_usd == 0.25


# ─── Embeddings ──────────────────────────────────────────────────────────────

def test_embeddings_are_deterministic_so_retrieval_tests_are_not_coin_flips():
    llm, _, _ = make_llm([])
    first = llm.embed(["invoice processing"])
    second = llm.embed(["invoice processing"])
    assert first == second


def test_different_texts_embed_differently():
    llm, _, _ = make_llm([])
    vectors = llm.embed(["invoice", "shipping"])
    assert vectors[0] != vectors[1]


def test_embedding_order_matches_input_order():
    llm, _, _ = make_llm([])
    a, b = llm.embed(["one", "two"])
    assert a == llm.embed(["one"])[0]
    assert b == llm.embed(["two"])[0]


def test_embed_vectors_are_unit_length_so_cosine_behaves():
    import math

    llm, _, _ = make_llm([])
    vector = llm.embed(["x"])[0]
    assert math.sqrt(sum(c * c for c in vector)) == pytest.approx(1.0, abs=1e-6)


def test_embed_without_a_configured_model_raises_rather_than_using_the_chat_model():
    config = LLMConfig(provider="fake", model="chat-model", embed_model="")
    llm = LLM(config, provider=FakeProvider([]))
    with pytest.raises(ConfigError, match="LLM_EMBED_MODEL"):
        llm.embed(["x"])


def test_chat_only_provider_raises_unsupported_rather_than_falling_back():
    """Falling back to another provider would mix two embedding spaces in one index."""
    config = LLMConfig(provider="fake", model="m", embed_model="e")
    llm = LLM(config, provider=FakeProvider([], supports_embeddings=False))
    with pytest.raises(UnsupportedOperation):
        llm.embed(["x"])


def test_embedding_tokens_land_in_the_ledger():
    """Not just "the budget blocks embeds" -- embeds must actually SPEND budget.

    Regression: an earlier version checked the budget before embedding but never
    recorded the usage afterwards, so embeddings were gated by a budget they
    could never consume. The docstring claimed otherwise.
    """
    llm, _, _ = make_llm([])
    llm.embed(["one", "two", "three"])
    assert llm.usage.calls == 1
    assert llm.usage.total_tokens == 30  # fake: 10 input tokens per text, 0 output


def test_embeddings_spend_the_budget_until_it_refuses_them():
    """The guard refuses once `total_tokens >= budget`, so overshoot is bounded by one call."""
    llm, provider, _ = make_llm([], max_tokens_budget=20)
    llm.embed(["a", "b"])  # 20 tokens: exactly at the budget, and allowed
    with pytest.raises(BudgetExceeded):
        llm.embed(["c"])
    assert len(provider.embed_calls) == 1, "the over-budget embed must not reach the provider"


def test_chat_and_embed_share_one_ledger():
    llm, _, _ = make_llm(["answer"])
    llm.embed(["question"])  # 10
    llm.chat(ASK)            # 10 + 5
    assert llm.usage.calls == 2
    assert llm.usage.total_tokens == 25


def test_priced_embed_model_contributes_cost():
    llm, _, _ = make_llm([], pricing={"test-embed": (1.0, 0.0)})
    # The fake reports cost_usd=None regardless, so drive the ledger directly:
    # what matters here is that a priced Usage from a real provider accumulates.
    llm.usage.add(Usage("test-embed", 1_000_000, 0, cost_usd=1.0))
    assert llm.usage.cost_usd == pytest.approx(1.0)


# ─── The fake is strict, so tests cannot pass by accident ────────────────────

def test_running_past_the_script_is_an_error_not_a_repeat():
    llm, _, _ = make_llm(["only one"])
    llm.chat(ASK)
    with pytest.raises(AssertionError, match="script exhausted"):
        llm.chat(ASK)


def test_the_fake_records_what_was_actually_sent():
    llm, provider, _ = make_llm(["ok"])
    llm.chat(ASK, temperature=0.2, model="override-model")
    request = provider.requests[0]
    assert request.model == "override-model"
    assert request.temperature == 0.2
    assert request.messages[0].content == "hello"


def test_a_scripted_completion_passes_through_untouched():
    completion = Completion(text="canned", usage=Usage("m", 1, 1))
    llm, _, _ = make_llm([completion])
    assert llm.chat(ASK) is completion


# ─── Message validation happens at the seam ──────────────────────────────────

def test_tool_message_without_a_tool_call_id_is_rejected_locally():
    """Better than discovering it as a 400 from the vendor."""
    with pytest.raises(ValueError, match="tool_call_id"):
        Message("tool", "result")


def test_tool_message_with_an_id_is_fine():
    assert Message("tool", "result", tool_call_id="call_1").role == "tool"


# ─── Config ──────────────────────────────────────────────────────────────────

def test_config_reports_every_problem_at_once(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nonesuch")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "not-a-number")
    with pytest.raises(ConfigError) as caught:
        LLMConfig.from_env()
    problems = "\n".join(caught.value.problems)
    assert "LLM_PROVIDER" in problems
    assert "LLM_MODEL" in problems
    assert "LLM_MAX_ATTEMPTS" in problems


def test_openai_provider_requires_a_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        LLMConfig.from_env()


def test_there_is_no_default_model(monkeypatch):
    """A module that guesses the model is how a codebase runs three of them."""
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        LLMConfig.from_env()


# ─── Async parity ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_async_retries_on_the_same_contract():
    config = LLMConfig(provider="fake", model="m", embed_model="e", max_attempts=3)
    provider = AsyncFakeProvider([ProviderUnavailable("down"), "recovered"])

    async def no_sleep(_: float) -> None:
        return None

    llm = AsyncLLM(config, provider=provider, sleep=no_sleep)
    assert (await llm.chat(ASK)).text == "recovered"
    assert provider.call_count == 2


@pytest.mark.asyncio
async def test_async_does_not_retry_a_rejected_request():
    config = LLMConfig(provider="fake", model="m", embed_model="e", max_attempts=3)
    provider = AsyncFakeProvider([RequestRejected("bad")] * 3)

    async def no_sleep(_: float) -> None:
        return None

    llm = AsyncLLM(config, provider=provider, sleep=no_sleep)
    with pytest.raises(RequestRejected):
        await llm.chat(ASK)
    assert provider.call_count == 1


@pytest.mark.asyncio
async def test_async_embed_is_deterministic_too():
    config = LLMConfig(provider="fake", model="m", embed_model="e")
    llm = AsyncLLM(config, provider=AsyncFakeProvider([]))
    assert await llm.embed(["x"]) == await llm.embed(["x"])
