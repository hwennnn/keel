"""What a live call costs, in dollars, before anyone is tempted to round it away.

Every price is dollars per million tokens, copied from the provider's own page (never from
memory), at its standard rates. Batch, flex, priority and fast modes, regional processing
and tool fees are not priced. A request that asks for a priority or fast mode is refused
unless the caller gives a price (``premium`` in ``require_price``).

- Anthropic, read on 2026-12-23: https://platform.claude.com/docs/en/about-claude/pricing
- OpenAI, read on 2026-12-23: https://developers.openai.com/api/docs/pricing, and for the
  cache rules https://developers.openai.com/api/docs/guides/prompt-caching
- ``gpt-5-mini``, read on 2026-11-23:
  https://developers.openai.com/api/docs/models/gpt-5-mini. OpenAI shut the model down on
  2026-12-11 and its pricing page no longer lists it. The row stays because it is still the
  default OpenAI model here; set ``KEEL_MODEL``, or pass ``model=``, to use another.

A long prompt costs more, and the higher rates apply to the whole request: over 100,000
input tokens on Haiku 5.5, and over 272,000, cached ones included, on the OpenAI models with
``long`` rates.

A cache read costs the row's ``cached`` price; a row with none (``None``) charges it as any
input token. A cache write costs a multiple of the input price: 1.25 for Anthropic's 5-minute
and 2 for its 1-hour cache, 1.25 for OpenAI's 30-minute and 2.5 for its 12-hour cache on the
models that charge for writes. An Anthropic reply that says how many tokens it wrote without
saying for how long is billed at the 1-hour rate; an OpenAI one at the 30-minute rate, the
default, since only the Responses API writes for 12 hours and it says so. An agent SDK may drop
that from the reply; its adapter then reads the lifetime from the request.

One rule says which ids have a price (``table_id``): an id the table lists, or one the
table lists followed by a snapshot date or ``latest`` (``claude-sonnet-4-5-20250929``,
``claude-sonnet-4-5@20250929``, ``gpt-5-mini-2025-08-07``, ``claude-haiku-4-5-latest``). Keel
does not guess from the start of an id: ``gpt-6.2-sol-fast`` is not ``gpt-6.2-sol``, and one
family is not one price. OpenAI's ``chat-latest`` is left out: it names whichever model
ChatGPT uses, so its price moves.

An id with no price is never free, and a call that names one is not made: every way to call a
model raises ``UnknownPrice`` first (``require_price``). That is the client wrappers
(``wrap_messages``, ``wrap_openai`` and their async forms), the agent SDK adapters'
``guarded_model``, ``run()``, ``wrap``, ``live_complete`` and ``SpendGuard``. To give a model its
own price: ``rates=(input, output)`` on a client wrapper, ``priced_as=`` on ``guarded_model``, or
``KEEL_PRICE_IN_PER_MTOK`` and ``KEEL_PRICE_OUT_PER_MTOK`` for every call of the process.

Only a call that names no model id is held at a guess: a plain function, or a client with no
model name. It counts as $15 in and $75 out (``rates_for``), the rate of Opus 4.1, until a reply
says which model it was. A reply that names an id with no price is charged at that rate too: the
call was made, so it cannot be refused any more.
"""

import math
import os
import re
from collections.abc import Mapping
from typing import NamedTuple

from keel.errors import UnknownPrice as UnknownPrice

# Current generation. The smoke path uses Haiku unless a model is set.
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
GPT5_MINI = "gpt-5-mini"
# FakeLLM's model id: it calls no provider, so it costs nothing unless it is given a price.
FAKE = "fake"

# What a cache write costs, as a multiple of the input price: Anthropic's 5-minute and 1-hour
# caches, and OpenAI's 30-minute and 12-hour caches.
CACHE_WRITE_5M = 1.25
CACHE_WRITE_1H = 2.0
ANTHROPIC_WRITES = (CACHE_WRITE_5M, CACHE_WRITE_1H)
OPENAI_WRITES = (1.25, 2.5)
# What an Anthropic cache read costs, as a multiple of the input price, for a Claude model the
# table does not list (a caller's own ``rates=``). A listed model has its own ``cached`` price.
CACHE_READ = 0.1


class Price(NamedTuple):
    """One model's row, in dollars per million tokens."""

    model: str
    input: float
    output: float
    # What a token read from the cache costs; None when the page lists no such price.
    cached: float | None
    # Input and output for a request past the provider's long-prompt threshold.
    long: tuple[float, float] | None = None
    # What a cache write costs, as multiples of ``input``: the short-lived and the long-lived
    # cache. ``(1.0, 1.0)`` for a model that charges a write as any input token.
    writes: tuple[float, float] = (1.0, 1.0)


# Requests over this many input tokens pay the ``long`` rates.
HAIKU_LONG_CONTEXT = 100_000
OPENAI_LONG_CONTEXT = 272_000

# Each id is matched whole (``table_id``): ``claude-sonnet-5-5`` is its own row, not
# ``claude-sonnet-5`` with more after it.
# https://platform.claude.com/docs/en/about-claude/pricing, read on 2026-12-23.
_ANTHROPIC = (
    Price("claude-fable-5-2", 8.0, 40.0, 0.2, writes=ANTHROPIC_WRITES),
    Price("claude-mythos-5-2", 8.0, 40.0, 0.2, writes=ANTHROPIC_WRITES),
    Price("claude-fable-5-1", 10.0, 50.0, 0.25, writes=ANTHROPIC_WRITES),
    Price("claude-mythos-5-1", 10.0, 50.0, 0.25, writes=ANTHROPIC_WRITES),
    Price("claude-fable-5", 10.0, 50.0, 1.0, writes=ANTHROPIC_WRITES),
    Price("claude-mythos-5", 10.0, 50.0, 1.0, writes=ANTHROPIC_WRITES),
    Price("claude-opus-5-6", 4.0, 20.0, 0.2, writes=ANTHROPIC_WRITES),
    Price("claude-opus-5-5", 4.0, 20.0, 0.2, writes=ANTHROPIC_WRITES),
    Price("claude-opus-5", 5.0, 25.0, 0.5, writes=ANTHROPIC_WRITES),
    Price("claude-opus-4-8", 5.0, 25.0, 0.5, writes=ANTHROPIC_WRITES),
    Price("claude-opus-4-7", 5.0, 25.0, 0.5, writes=ANTHROPIC_WRITES),
    Price("claude-opus-4-6", 5.0, 25.0, 0.5, writes=ANTHROPIC_WRITES),
    Price("claude-opus-4-5", 5.0, 25.0, 0.5, writes=ANTHROPIC_WRITES),
    Price("claude-opus-4-1", 15.0, 75.0, 1.5, writes=ANTHROPIC_WRITES),
    Price("claude-opus-4", 15.0, 75.0, 1.5, writes=ANTHROPIC_WRITES),
    Price("claude-sonnet-5-6", 2.0, 10.0, 0.1, writes=ANTHROPIC_WRITES),
    Price("claude-sonnet-5-5", 2.0, 10.0, 0.1, writes=ANTHROPIC_WRITES),
    Price("claude-sonnet-5", 2.0, 10.0, 0.2, writes=ANTHROPIC_WRITES),
    Price("claude-sonnet-4-6", 3.0, 15.0, 0.3, writes=ANTHROPIC_WRITES),
    Price("claude-sonnet-4-5", 3.0, 15.0, 0.3, writes=ANTHROPIC_WRITES),
    Price("claude-sonnet-4", 3.0, 15.0, 0.3, writes=ANTHROPIC_WRITES),
    Price("claude-haiku-5-5", 0.10, 0.50, 0.01, long=(0.50, 2.50), writes=ANTHROPIC_WRITES),
    Price("claude-haiku-4-5", 1.0, 5.0, 0.10, writes=ANTHROPIC_WRITES),
)

# https://developers.openai.com/api/docs/pricing, read on 2026-12-23: the text models of the
# "Standard" tables. The last row has its own source (the top of this file).
_OPENAI = (
    Price("gpt-6.3-astra", 8.0, 40.0, 0.4, long=(16.0, 60.0), writes=OPENAI_WRITES),
    Price("gpt-6.2-sol", 2.0, 10.0, 0.1, long=(4.0, 15.0), writes=OPENAI_WRITES),
    Price("gpt-6.1-terra", 1.0, 5.0, 0.05, long=(2.0, 7.5), writes=OPENAI_WRITES),
    Price("gpt-6-luna", 0.1, 0.5, 0.01, long=(0.2, 0.75), writes=OPENAI_WRITES),
    Price("gpt-6.2-astra", 8.0, 40.0, 0.4, long=(16.0, 60.0), writes=OPENAI_WRITES),
    Price("gpt-6-astra", 10.0, 50.0, 1.0, long=(20.0, 75.0), writes=OPENAI_WRITES),
    Price("gpt-6.1-sol", 2.0, 10.0, 0.1, long=(4.0, 15.0), writes=OPENAI_WRITES),
    Price("gpt-6-sol", 2.0, 10.0, 0.2, long=(4.0, 15.0), writes=OPENAI_WRITES),
    Price("gpt-5.6-sol", 5.0, 30.0, 0.5, long=(10.0, 45.0), writes=OPENAI_WRITES),
    Price("gpt-5.6-terra", 2.0, 12.0, 0.2, long=(4.0, 18.0), writes=OPENAI_WRITES),
    Price("gpt-5.6-luna", 0.2, 1.2, 0.02, long=(0.4, 1.8), writes=OPENAI_WRITES),
    Price("gpt-5.5", 5.0, 30.0, 0.5, long=(10.0, 45.0)),
    Price("gpt-5.5-pro", 30.0, 180.0, None, long=(60.0, 270.0)),
    Price("gpt-5.4", 2.5, 15.0, 0.25, long=(5.0, 22.5)),
    Price("gpt-5.4-pro", 30.0, 180.0, None, long=(60.0, 270.0)),
    Price("gpt-5.4-mini", 0.75, 4.5, 0.075),
    Price("gpt-5.4-nano", 0.2, 1.25, 0.02),
    Price("gpt-5.2", 1.75, 14.0, 0.175),
    Price("gpt-5.2-pro", 21.0, 168.0, None),
    Price("gpt-5.1", 1.25, 10.0, 0.125),
    Price("gpt-4.1", 2.0, 8.0, 0.5),
    Price("gpt-4.1-mini", 0.4, 1.6, 0.1),
    Price("gpt-4o", 2.5, 10.0, 1.25),
    Price("gpt-4o-mini", 0.15, 0.6, 0.075),
    Price("gpt-6.2-cyber", 40.0, 200.0, 2.0, long=(80.0, 300.0), writes=OPENAI_WRITES),
    Price("gpt-6-cyber", 20.0, 100.0, 2.0, long=(40.0, 150.0), writes=OPENAI_WRITES),
    Price("gpt-5.6-cyber", 12.5, 75.0, 1.25, writes=OPENAI_WRITES),
    Price("gpt-5.5-cyber-preview", 12.5, 75.0, 1.25),
    Price("gpt-6-rosalind", 10.0, 50.0, 1.0, long=(20.0, 75.0), writes=OPENAI_WRITES),
    Price("gpt-rosalind-research", 5.0, 25.0, 0.5),
    Price("gpt-rosalind-discovery", 5.0, 25.0, 0.5),
    Price("gpt-6.3-astra-law", 8.0, 40.0, 0.4, long=(16.0, 60.0), writes=OPENAI_WRITES),
    Price("gpt-6.2-astra-law", 8.0, 40.0, 0.4, long=(16.0, 60.0), writes=OPENAI_WRITES),
    Price("gpt-6-astra-law", 10.0, 50.0, 1.0, long=(20.0, 75.0)),
    Price("gpt-6.3-astra-healthcare", 8.0, 40.0, 0.4, long=(16.0, 60.0), writes=OPENAI_WRITES),
    Price("gpt-6.2-astra-healthcare", 8.0, 40.0, 0.4, long=(16.0, 60.0), writes=OPENAI_WRITES),
    Price("gpt-6.2-sol-healthcare", 2.0, 10.0, 0.1, long=(4.0, 15.0), writes=OPENAI_WRITES),
    Price("gpt-6-astra-healthcare", 10.0, 50.0, 1.0, long=(20.0, 75.0)),
    Price("gpt-6.1-sol-healthcare", 2.0, 10.0, 0.1, long=(4.0, 15.0)),
    Price("gpt-6.1-terra-healthcare", 1.0, 5.0, 0.05, long=(2.0, 7.5), writes=OPENAI_WRITES),
    Price("gpt-6-luna-healthcare", 0.1, 0.5, 0.01, long=(0.2, 0.75), writes=OPENAI_WRITES),
    Price("gpt-5.3-codex", 1.75, 14.0, 0.175),
    Price("gpt-5-search-api", 1.25, 10.0, 0.125),
    Price("gpt-5-mini", 0.25, 2.0, 0.025),
)

_PRICES: dict[str, Price] = {price.model: price for price in (*_ANTHROPIC, *_OPENAI)}

# What may follow a listed id: a snapshot date (``-20250929``, ``@20250929``, ``-2025-08-07``)
# or ``latest``.
_SNAPSHOT = re.compile(r"(?:[-@]\d{8}|-\d{4}-\d{2}-\d{2}|[-@]latest)\Z")

# What an unknown id pays: the rate of Opus 4.1, well above the models in common use.
_UNKNOWN = (15.0, 75.0)


# How an agent SDK adapter's ``guarded_model`` is told the price, for ``require_price``.
PRICED_AS_HINT = (
    "Pass priced_as= to guarded_model with one of the ids below, such as "
    'priced_as="claude-haiku-5-5": the token counts are then priced as that model.'
)


def priced_models() -> tuple[str, ...]:
    """The model ids the price table has, sorted.

    Each is priced under its own name and under a dated snapshot of it (``table_id``).
    """

    return tuple(sorted(_PRICES))


def table_id(model: str) -> str | None:
    """The price table's id for ``model``, or None when the table has no price for it.

    ``model`` is priced when it is one of ``priced_models()``, or one of them followed by a
    snapshot date or ``latest``: ``claude-sonnet-4-5-20250929``, ``claude-sonnet-4-5@20250929``,
    ``gpt-5-mini-2025-08-07``, ``claude-haiku-4-5-latest``. Case and outer spaces are ignored.
    Nothing is guessed from the start of an id: ``gpt-6.2-sol-fast`` has no price here.
    """

    name = str(model or "").strip().lower()
    if name in _PRICES:
        return name
    base = _SNAPSHOT.sub("", name)
    return base if base != name and base in _PRICES else None


def known_model(model: str) -> bool:
    """True when ``model`` is priced from the table (``table_id``)."""

    return table_id(model) is not None


def require_price(
    model: str, how: str, env: Mapping[str, str] | None = None, *, premium: str = ""
) -> None:
    """Raise ``UnknownPrice`` when ``model`` would be priced at the fallback rate.

    A model in the table passes, and so does any model while ``KEEL_PRICE_IN_PER_MTOK`` and
    ``KEEL_PRICE_OUT_PER_MTOK`` are set (``env`` defaults to ``os.environ``). ``how`` is the
    sentence that says how this caller gives a price. ``premium`` is the setting that makes
    the call cost more than the table's standard rates (``service_tier='fast'``), if it has one:
    the table then has no price for the call.
    """

    if known_model(model) and not premium:
        return
    source = os.environ if env is None else env
    if (
        source.get("KEEL_PRICE_IN_PER_MTOK", "").strip()
        and source.get("KEEL_PRICE_OUT_PER_MTOK", "").strip()
    ):
        return
    if known_model(model):
        raise UnknownPrice(
            f"{premium} costs more than the standard rates Keel has for {model!r}, so the call "
            "cannot be capped or billed at the right rate. Nothing was sent. Leave it out, or "
            "give that mode's price: rates=(input, output) on wrap_messages or wrap_openai, or "
            "KEEL_PRICE_IN_PER_MTOK and KEEL_PRICE_OUT_PER_MTOK."
        )
    raise UnknownPrice(
        f"Keel has no price for model {model!r}, so its calls cannot be capped or billed "
        f"at the right rate. Nothing was sent. {how} Or set KEEL_PRICE_IN_PER_MTOK and "
        "KEEL_PRICE_OUT_PER_MTOK. The ids with a price, each also under a dated snapshot name "
        f"(keel.spend.pricing.priced_models()): {', '.join(priced_models())}."
    )


def rates_for(
    model: str,
    input_tokens: int,
    env: Mapping[str, str] | None = None,
) -> tuple[float, float]:
    """Input and output dollars per million tokens for this request.

    ``env`` defaults to ``os.environ``, as in ``require_price``: a price that lets a call pass
    there is the price it is charged at.
    """

    source = os.environ if env is None else env
    raw_in = source.get("KEEL_PRICE_IN_PER_MTOK", "").strip()
    raw_out = source.get("KEEL_PRICE_OUT_PER_MTOK", "").strip()
    if raw_in or raw_out:
        if not raw_in or not raw_out:
            raise UnknownPrice(
                "Set both KEEL_PRICE_IN_PER_MTOK and KEEL_PRICE_OUT_PER_MTOK, or neither."
            )
        return (
            _env_rate("KEEL_PRICE_IN_PER_MTOK", raw_in),
            _env_rate("KEEL_PRICE_OUT_PER_MTOK", raw_out),
        )
    listed = table_id(model)
    if listed is None:
        return _UNKNOWN
    price = _PRICES[listed]
    threshold = HAIKU_LONG_CONTEXT if listed == HAIKU else OPENAI_LONG_CONTEXT
    if price.long is not None and input_tokens > threshold:
        return price.long
    return price.input, price.output


def cache_factors(model: str) -> tuple[float, float, float] | None:
    """What a cached input token costs for ``model``, as multiples of its input price: written
    to the short-lived cache, written to the long-lived one, and read. None when the table does
    not list the model. A model with no published read price reads at the whole input price.
    """

    listed = table_id(model)
    if listed is None:
        return None
    price = _PRICES[listed]
    return (*price.writes, 1.0 if price.cached is None else price.cached / price.input)


def _env_rate(name: str, raw: str) -> float:
    """One price override, in dollars per million tokens: a finite number 0 or more."""

    try:
        rate = float(raw)
    except ValueError:
        rate = math.nan
    if not math.isfinite(rate) or rate < 0:
        raise UnknownPrice(
            f"{name} must be a finite number of dollars per million tokens, 0 or more, "
            f"got {raw!r}. Use a value such as 3 or 0.25, or unset both price variables."
        )
    return rate


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    env: Mapping[str, str] | None = None,
) -> float:
    """Dollar cost of one call. Tokens are the provider's counts when we have them."""

    price_in, price_out = rates_for(model, input_tokens, env)
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
