"""Token prices and cost arithmetic for estimates and for the actual spend of a run."""

from __future__ import annotations

from collections.abc import Mapping

# USD per 1M tokens (input, output). Check https://openai.com/api/pricing before relying on them.
PRICES: Mapping[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "text-embedding-3-small": (0.02, 0.0),
}
INPUT_SHARE = 0.85  # usage records total tokens only; prompts dominate (contexts, documents)
# Share of the input price paid for prompt tokens served from OpenAI's automatic prompt cache.
CACHED_PRICE = {"gpt-4o": 0.5, "gpt-4o-mini": 0.5}  # the gpt-4.1 family: 0.25


def usd(model: str, tokens: float, input_share: float = INPUT_SHARE, cached: float = 0) -> float:
    """Return the approximate cost of `tokens` total tokens on `model` (unknown models count as gpt-4o).

    `cached` of the input tokens were served from the provider's prompt cache at a discount.
    """
    price_in, price_out = PRICES.get(model, PRICES["gpt-4o"])
    full = tokens * (input_share * price_in + (1 - input_share) * price_out)
    discount = cached * price_in * (1 - CACHED_PRICE.get(model, 0.25))
    return max(full - discount, 0.0) / 1e6


# Labels whose calls go to another model than the generator's: PromptOptimizer uses gpt-4.1-nano; Guardian's
# checks use --check-model when one is given (set_check_model).
LABEL_MODELS: dict[str, str] = {"optimizer": "gpt-4.1-nano"}
CHECK_LABELS = ("claim_check", "premise_check", "calc_check", "cove", "critic")


def set_check_model(model: str) -> None:
    """Price the labels of Guardian's checks at `model`."""
    LABEL_MODELS.update(dict.fromkeys(CHECK_LABELS, model))


def usage_usd(model: str, tokens_by_label: Mapping[str, float], cached: float = 0) -> float:
    """Return the cost of a generator's usage, pricing each label at the model that served it.

    `cached` prompt tokens (served from the provider's cache) are discounted at the generator model's price.
    """
    full = sum(usd(LABEL_MODELS.get(label, model), tokens) for label, tokens in tokens_by_label.items())
    discount = cached * PRICES.get(model, PRICES["gpt-4o"])[0] * (1 - CACHED_PRICE.get(model, 0.25)) / 1e6
    return max(full - discount, 0.0)
