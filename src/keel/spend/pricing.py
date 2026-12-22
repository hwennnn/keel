"""What a live call costs, in dollars, before anyone is tempted to round it away.

Rates are the base input and output prices on the Claude pricing page,
read on 2026-11-22:

https://platform.claude.com/docs/en/about-claude/pricing

Cache writes and fast mode are not requested by this client. Cache reads
in a response are still billed here at the base input rate, which is
higher than the discounted rate. The ledger can run ahead of the
invoice. It does not run behind it.

Haiku 5.5 is more expensive once the prompt is over 100,000 tokens.
That threshold is Anthropic's, applied to the whole request.

A model id that is not in the table is priced as retired Opus 4.1,
the highest base rate still listed. An unknown id cannot slip under
the guard by being treated as free. Set ``KEEL_PRICE_IN_PER_MTOK``
and ``KEEL_PRICE_OUT_PER_MTOK`` to bill a model at its own rate
instead.

The client wrappers (``wrap_messages``, ``wrap_openai`` and their async forms) and the agent
SDK adapters' ``guarded_model`` do not use that fallback: they raise ``UnknownPrice`` before
the call for an id the table lacks, unless a rate was given (``require_price``). ``run()``,
``wrap`` and ``rates_for`` still price an unknown id at the highest rate.

OpenAI rates were read on 2026-11-23 from the GPT-5 mini model page
(https://developers.openai.com/api/docs/models/gpt-5-mini). That page
lists ``gpt-5-mini`` at $0.25 input and $2 output per million tokens,
and the same card's comparison rows for ``gpt-5.4-mini`` and
``gpt-5.4-nano``. Cached input is cheaper there ($0.025 for mini).
This client bills every input token at the full input rate, so a cache
hit costs more here than on the invoice. The page marks ``gpt-5-mini``
deprecated. It is the default OpenAI model here because it is the one
Keel's live smoke script (``scripts/smoke_live.py``) runs against; set
``KEEL_MODEL`` to use another.
"""

import os
from collections.abc import Mapping

from keel.errors import KeelError

# Current generation. The smoke path uses Haiku unless a model is set.
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
GPT5_MINI = "gpt-5-mini"
# FakeLLM's model id: it calls no provider, so it costs nothing unless it is given a price.
FAKE = "fake"

# Longer ids are matched first so ``claude-sonnet-5-5`` does not fall
# through to ``claude-sonnet-5``.
_TABLE: tuple[tuple[str, float, float], ...] = (
    ("gpt-5.4-mini", 0.75, 4.50),
    ("gpt-5.4-nano", 0.20, 1.25),
    ("gpt-5-mini", 0.25, 2.00),
    ("claude-opus-5-5", 4.0, 20.0),
    ("claude-opus-5", 5.0, 25.0),
    ("claude-opus-4-8", 5.0, 25.0),
    ("claude-opus-4-7", 5.0, 25.0),
    ("claude-opus-4-6", 5.0, 25.0),
    ("claude-opus-4-5", 5.0, 25.0),
    ("claude-opus-4-1", 15.0, 75.0),
    ("claude-opus-4", 15.0, 75.0),
    ("claude-sonnet-5-5", 2.0, 10.0),
    ("claude-sonnet-5", 2.0, 10.0),
    ("claude-sonnet-4-6", 3.0, 15.0),
    ("claude-sonnet-4-5", 3.0, 15.0),
    ("claude-sonnet-4", 3.0, 15.0),
    ("claude-haiku-4-5", 1.0, 5.0),
    ("claude-haiku-5-5", 0.10, 0.50),
)

# Prompts over this many input tokens use Haiku 5.5's higher tier.
HAIKU_LONG_CONTEXT = 100_000
_HAIKU_LONG = (0.50, 2.50)

# Highest listed base rate. Unknown ids pay this so the guard is conservative.
_UNKNOWN = (15.0, 75.0)


class UnknownPrice(KeelError, RuntimeError):
    """A model has no price here: its id is not in the table and no rate was given for it.

    Also raised when only one of the two override prices is set.
    """


# How an agent SDK adapter's ``guarded_model`` is told the price, for ``require_price``.
PRICED_AS_HINT = (
    "Pass priced_as= to guarded_model with one of the ids below, such as "
    'priced_as="claude-haiku-5-5": the token counts are then priced as that model.'
)


def priced_models() -> tuple[str, ...]:
    """The model ids the price table has, sorted. An id that starts with one is priced as it."""

    return tuple(sorted(prefix for prefix, _, _ in _TABLE))


def known_model(model: str) -> bool:
    """True when ``model`` is priced from the table: it starts with one of ``priced_models()``."""

    name = str(model or "").strip().lower()
    return any(name.startswith(prefix) for prefix, _, _ in _TABLE)


def require_price(model: str, how: str, env: Mapping[str, str] | None = None) -> None:
    """Raise ``UnknownPrice`` when ``model`` would be priced at the fallback rate.

    A model in the table passes, and so does any model while ``KEEL_PRICE_IN_PER_MTOK`` and
    ``KEEL_PRICE_OUT_PER_MTOK`` are set (``env`` defaults to ``os.environ``). ``how`` is the
    sentence that says how this caller gives a price.
    """

    if known_model(model):
        return
    source = os.environ if env is None else env
    if (
        source.get("KEEL_PRICE_IN_PER_MTOK", "").strip()
        and source.get("KEEL_PRICE_OUT_PER_MTOK", "").strip()
    ):
        return
    raise UnknownPrice(
        f"Keel has no price for model {model!r}, so its calls cannot be capped or billed "
        f"at the right rate. Nothing was sent. {how} Or set KEEL_PRICE_IN_PER_MTOK and "
        "KEEL_PRICE_OUT_PER_MTOK. The ids with a price (keel.spend.pricing.priced_models()): "
        f"{', '.join(priced_models())}."
    )


def rates_for(
    model: str,
    input_tokens: int,
    env: Mapping[str, str] | None = None,
) -> tuple[float, float]:
    """Input and output dollars per million tokens for this request."""

    if env is not None:
        raw_in = env.get("KEEL_PRICE_IN_PER_MTOK", "").strip()
        raw_out = env.get("KEEL_PRICE_OUT_PER_MTOK", "").strip()
        if raw_in or raw_out:
            if not raw_in or not raw_out:
                raise UnknownPrice(
                    "Set both KEEL_PRICE_IN_PER_MTOK and KEEL_PRICE_OUT_PER_MTOK, or neither."
                )
            return float(raw_in), float(raw_out)
    name = model.strip().lower()
    if name.startswith("claude-haiku-5-5") and input_tokens > HAIKU_LONG_CONTEXT:
        return _HAIKU_LONG
    for prefix, price_in, price_out in _TABLE:
        if name.startswith(prefix):
            return price_in, price_out
    return _UNKNOWN


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    env: Mapping[str, str] | None = None,
) -> float:
    """Dollar cost of one call. Tokens are the provider's counts when we have them."""

    price_in, price_out = rates_for(model, input_tokens, env)
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
