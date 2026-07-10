"""Environment parsing and boot-time validation.

REQUIRES:   python-dotenv (optional; skipped cleanly if absent)
PROVIDES:   LLMConfig
DELETE IF:  never. This is the only place that reads os.environ.

Every variable is read exactly once, at `LLMConfig.from_env()`. Nothing else in
the package touches the environment, and no model name is hardcoded at a call
site. That rule is why this file exists.

The codebase this came from hardcoded a model name at roughly thirty call sites
across four vendors -- `gpt-4o-mini` here, `gpt-4.1-nano` there, `gpt-4o` in a
third file -- so that "which model are we actually using" had no answer. Now it
has one: LLM_MODEL.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .errors import ConfigError
from .pricing import load_pricing

try:  # pragma: no cover - trivial
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


_PROVIDERS = ("openai", "ollama", "fake")


def _get_int(name: str, default: int, problems: list[str]) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        problems.append(f"{name}={raw!r} is not an integer")
        return default


def _get_float(name: str, default: float, problems: list[str]) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        problems.append(f"{name}={raw!r} is not a number")
        return default


def _get_optional_int(name: str, problems: list[str]) -> int | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        problems.append(f"{name}={raw!r} is not an integer")
        return None


def _get_optional_float(name: str, problems: list[str]) -> float | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        problems.append(f"{name}={raw!r} is not a number")
        return None


@dataclass(frozen=True)
class LLMConfig:
    """Everything the LLM module needs, resolved once.

    `max_attempts=3` means one call plus two retries. `max_attempts=1` disables
    retrying without disabling classification -- a ProviderUnavailable still
    surfaces as itself, wrapped in LLMExhausted.

    `timeout_seconds` is passed to the provider per request. A request with no
    timeout is a request that can hang a worker until the process is killed;
    there is no way to configure "no timeout" here, on purpose.

    `max_tokens_budget` / `max_usd_budget` are None by default -- no budget.
    Prefer the token budget: it works without pricing configured. See pricing.py.
    """

    provider: str
    model: str
    embed_model: str
    api_key: str | None = None
    base_url: str | None = None

    timeout_seconds: float = 60.0
    max_attempts: int = 3
    backoff_base_seconds: float = 0.5
    backoff_cap_seconds: float = 30.0

    breaker_failure_threshold: int = 5
    breaker_reset_seconds: float = 60.0

    max_tokens_budget: int | None = None
    max_usd_budget: float | None = None

    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Read and validate the environment. Raises ConfigError listing every problem."""
        problems: list[str] = []

        provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
        if provider not in _PROVIDERS:
            problems.append(
                f"LLM_PROVIDER={provider!r} is not one of {', '.join(_PROVIDERS)}"
            )

        model = os.environ.get("LLM_MODEL", "").strip()
        if not model:
            problems.append(
                "LLM_MODEL is not set. There is no default: a module that guesses "
                "the model is how a codebase ends up running three of them."
            )

        embed_model = os.environ.get("LLM_EMBED_MODEL", "").strip()

        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if provider == "openai" and not api_key:
            problems.append("LLM_PROVIDER=openai but neither LLM_API_KEY nor OPENAI_API_KEY is set")

        try:
            pricing = load_pricing()
        except ValueError as exc:
            problems.append(str(exc))
            pricing = {}

        max_attempts = _get_int("LLM_MAX_ATTEMPTS", 3, problems)
        if max_attempts < 1:
            problems.append(f"LLM_MAX_ATTEMPTS={max_attempts} must be at least 1")

        config = cls(
            provider=provider,
            model=model,
            embed_model=embed_model,
            api_key=api_key,
            base_url=os.environ.get("LLM_BASE_URL") or None,
            timeout_seconds=_get_float("LLM_TIMEOUT_SECONDS", 60.0, problems),
            max_attempts=max_attempts,
            backoff_base_seconds=_get_float("LLM_BACKOFF_BASE_SECONDS", 0.5, problems),
            backoff_cap_seconds=_get_float("LLM_BACKOFF_CAP_SECONDS", 30.0, problems),
            breaker_failure_threshold=_get_int("LLM_BREAKER_THRESHOLD", 5, problems),
            breaker_reset_seconds=_get_float("LLM_BREAKER_RESET_SECONDS", 60.0, problems),
            max_tokens_budget=_get_optional_int("LLM_MAX_TOKENS_BUDGET", problems),
            max_usd_budget=_get_optional_float("LLM_MAX_USD_BUDGET", problems),
            pricing=pricing,
        )

        if problems:
            raise ConfigError(problems)
        return config
