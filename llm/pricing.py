"""Model pricing. Configuration, not code.

REQUIRES:   nothing (stdlib only)
PROVIDES:   Pricing, price_call
DELETE IF:  never, but you may well leave PRICING empty. See below.

WHY THERE IS NO HARDCODED PRICE TABLE HERE

    A price table baked into source is wrong the day a vendor changes a rate,
    and nothing tells you. One project in this codebase carries a `PRICING`
    dict in its application file and enforces a $0.50 budget against it; the
    numbers have never been revisited.

    Prices are deployment configuration. They change without your code
    changing. So they load from the environment, and the *absence* of a price
    is represented honestly:

        an unpriced model has cost_usd = None, never 0.0

    Zero would silently disable a dollar budget while appearing to enforce it.
    None makes `Ledger.unpriced_calls` tick up, which is visible.

    A TOKEN budget needs no pricing and always works. Prefer it. Use a dollar
    budget only once you have configured rates and accept the duty of keeping
    them current.

HOW TO CONFIGURE

    LLM_PRICING_JSON='{"gpt-4o-mini": [0.15, 0.60], "gpt-4o": [2.50, 10.00]}'

    Values are USD per one million tokens, [input, output]. Look them up on
    your provider's pricing page today; do not trust a number you read in a
    code comment.

    Locally hosted models (Ollama) cost nothing per token. Give them [0, 0]
    explicitly if you want them to count as priced rather than unpriced.
"""

from __future__ import annotations

import json
import os
from typing import Mapping

#: model name -> (usd per 1M input tokens, usd per 1M output tokens)
Pricing = Mapping[str, tuple[float, float]]

_PER_MILLION = 1_000_000


def load_pricing(raw: str | None = None) -> dict[str, tuple[float, float]]:
    """Parse LLM_PRICING_JSON, or the string given.

    Returns an empty mapping when unset. An empty mapping is a valid, common
    configuration -- it means "count tokens, don't count dollars".

    Raises ValueError on malformed JSON rather than falling back to empty: a
    typo in your pricing config should stop the process, not quietly turn cost
    tracking off.
    """
    text = raw if raw is not None else os.environ.get("LLM_PRICING_JSON")
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM_PRICING_JSON is not valid JSON: {exc}") from exc

    table: dict[str, tuple[float, float]] = {}
    for model, rates in parsed.items():
        if not isinstance(rates, (list, tuple)) or len(rates) != 2:
            raise ValueError(
                f"LLM_PRICING_JSON[{model!r}] must be [input_per_1m, output_per_1m], "
                f"got {rates!r}"
            )
        table[model] = (float(rates[0]), float(rates[1]))
    return table


def price_call(
    pricing: Pricing, model: str, input_tokens: int, output_tokens: int
) -> float | None:
    """Cost of one call in USD, or None if the model has no configured price.

    None is not zero. A caller that treats it as zero has reintroduced the bug
    this module exists to prevent.
    """
    rates = pricing.get(model)
    if rates is None:
        return None
    input_rate, output_rate = rates
    return (input_tokens * input_rate + output_tokens * output_rate) / _PER_MILLION
