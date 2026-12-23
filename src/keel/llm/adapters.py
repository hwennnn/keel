"""Map a provider SDK response onto a completion and a dollar cost.

Pass the response object the SDK already returned. Nothing here calls the network or imports
an SDK, and the core install includes none.

``rates`` is ``(input dollars per million, output dollars per million)`` for one response.
Unset, the price comes from ``spend/pricing.py`` read against ``env`` (default ``os.environ``),
so ``KEEL_PRICE_IN_PER_MTOK``, ``KEEL_PRICE_OUT_PER_MTOK`` and the high
fallback for an unknown model id apply.

``model`` is the model the request named. A reply is priced as the model it names, and never
below the model that was asked for: a reply that names a cheaper model than the request, or
one the price table lacks, settles at the request's price. So a gateway that renames the
model cannot make a call cheaper than the one Keel reserved for.

Token counts a call cannot have (``keel.llm.counts.usage_problem``) are not priced: the
usage has no counts and no cost, and ``Usage.problem`` says what the reply reported, so the
caller settles the call at its estimate and keeps the reason.

These mappers do not retry or write to the ledger.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass

from keel.llm.counts import (
    attr_count,
    counts_missing,
    reported_count,
    sum_counts,
    usage_problem,
)
from keel.llm.types import Completion, ToolCall
from keel.spend.pricing import (
    ANTHROPIC_WRITES,
    CACHE_READ,
    OPENAI_WRITES,
    cache_factors,
    cost_usd,
    known_model,
    rates_for,
)

# What cached tokens cost for a model the price table does not list, as ``cache_factors`` says
# it: a caller's own ``rates=`` name no cache price. An unlisted OpenAI model's reads stay at
# the whole input price, since that discount differs from model to model.
_CLAUDE_CACHE = (*ANTHROPIC_WRITES, CACHE_READ)
_OPENAI_CACHE = (*OPENAI_WRITES, 1.0)


@dataclass(frozen=True)
class Usage:
    """Token counts and the dollars they cost."""

    model: str
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    # Why the reply's token counts were not used (``usage_problem``), else None.
    problem: str | None = None


@dataclass(frozen=True)
class ProviderCompletion:
    """One provider turn: text, tool calls, and the billed usage."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage

    def as_completion(self) -> Completion:
        """The turn with its counts, its measured price and any ``usage_problem``."""

        completion = Completion(content=self.text, tool_calls=list(self.tool_calls))
        completion.input_tokens = self.usage.input_tokens
        completion.output_tokens = self.usage.output_tokens
        if self.usage.cost_usd is not None:
            completion.priced_usd = self.usage.cost_usd
            completion.price_measured = True
        completion.usage_problem = self.usage.problem
        return completion


def anthropic_completion(
    response: object,
    *,
    rates: tuple[float, float] | None = None,
    env: Mapping[str, str] | None = None,
    model: str | None = None,
) -> ProviderCompletion:
    """Read an Anthropic message, counting cache tokens as input tokens.

    Cache writes cost more than input: the 5-minute and 1-hour counts in
    ``usage.cache_creation`` are priced at ``CACHE_WRITE_5M`` and ``CACHE_WRITE_1H`` times the
    input price, and written tokens the reply does not split are priced at the 1-hour rate.
    Cache reads (``cache_read_input_tokens``) cost the model's cached price in the table, or
    ``CACHE_READ`` times the input price for a model it does not list.
    """

    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in getattr(response, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(str(getattr(block, "text", "") or ""))
        elif kind == "tool_use":
            calls.append(
                ToolCall(
                    call_id=str(getattr(block, "id", "") or ""),
                    name=str(getattr(block, "name", "") or ""),
                    arguments=json.dumps(getattr(block, "input", None) or {}, sort_keys=True),
                )
            )
    usage = getattr(response, "usage", None)
    names = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    text = "".join(texts)
    return ProviderCompletion(
        text=text,
        tool_calls=tuple(calls),
        usage=_usage(
            response,
            model,
            {name: _field(usage, name) for name in (*names, "output_tokens")},
            sum_counts(*(attr_count(usage, name) for name in names)),
            attr_count(usage, "output_tokens"),
            bool(text or calls),
            rates,
            env,
            _cache_writes(usage),
            attr_count(usage, "cache_read_input_tokens") or 0,
        ),
    )


def openai_completion(
    response: object,
    *,
    rates: tuple[float, float] | None = None,
    env: Mapping[str, str] | None = None,
    model: str | None = None,
) -> ProviderCompletion:
    """Read an OpenAI chat completion, with ``prompt_tokens`` as the input count.

    Tokens read from and written to the cache (``prompt_tokens_details``) are in that count,
    and are priced at the model's own cache rates.

    Raises:
        ValueError: The response has no choices.
    """

    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("OpenAI response had no choices")
    choice = choices[0]
    message = choice.message
    calls: list[ToolCall] = []
    for call in getattr(message, "tool_calls", None) or []:
        function = call.function
        calls.append(
            ToolCall(
                call_id=str(call.id),
                name=str(function.name),
                arguments=str(function.arguments),
            )
        )
    usage = getattr(response, "usage", None)
    text = str(getattr(message, "content", "") or "")
    return ProviderCompletion(
        text=text,
        tool_calls=tuple(calls),
        usage=_usage(
            response,
            model,
            {name: _field(usage, name) for name in ("prompt_tokens", "completion_tokens")},
            attr_count(usage, "prompt_tokens"),
            attr_count(usage, "completion_tokens"),
            bool(text or calls),
            rates,
            env,
            *_openai_cache(_field(usage, "prompt_tokens_details")),
            _OPENAI_CACHE,
        ),
    )


def openai_responses_completion(
    response: object,
    *,
    rates: tuple[float, float] | None = None,
    env: Mapping[str, str] | None = None,
    model: str | None = None,
) -> ProviderCompletion:
    """Read an OpenAI Responses result, or any recorded object with ``output`` and ``usage``.

    ``input_tokens`` is the input count, and a missing usage block is not ``$0``. Tokens read
    from and written to the cache (``input_tokens_details``) are in that count, and are priced
    at the model's own cache rates.
    """

    texts: list[str] = []
    calls: list[ToolCall] = []
    for item in getattr(response, "output", None) or []:
        kind = getattr(item, "type", None)
        if kind == "function_call":
            call_id = getattr(item, "call_id", None) or getattr(item, "id", "")
            calls.append(
                ToolCall(
                    call_id=str(call_id or ""),
                    name=str(getattr(item, "name", "") or ""),
                    arguments=str(getattr(item, "arguments", "") or ""),
                )
            )
            continue
        if kind != "message":
            continue
        for block in getattr(item, "content", None) or []:
            block_type = getattr(block, "type", None)
            if block_type in {"output_text", "text"}:
                texts.append(str(getattr(block, "text", "") or ""))
    usage = getattr(response, "usage", None)
    text = "".join(texts)
    return ProviderCompletion(
        text=text,
        tool_calls=tuple(calls),
        usage=_usage(
            response,
            model,
            {name: _field(usage, name) for name in ("input_tokens", "output_tokens")},
            attr_count(usage, "input_tokens"),
            attr_count(usage, "output_tokens"),
            bool(text or calls),
            rates,
            env,
            *_openai_cache(_field(usage, "input_tokens_details")),
            _OPENAI_CACHE,
        ),
    )


def _field(usage: object, name: str) -> object:
    """One usage field as the reply gave it; a missing one is ``None``."""

    if isinstance(usage, Mapping):
        return usage.get(name)
    return getattr(usage, name, None)


def _usage(
    response: object,
    requested: str | None,
    reported: Mapping[str, object],
    input_tokens: int | None,
    output_tokens: int | None,
    replied: bool,
    rates: tuple[float, float] | None,
    env: Mapping[str, str] | None,
    cache_writes: tuple[int, int] = (0, 0),
    cache_reads: int = 0,
    unlisted: tuple[float, float, float] = _CLAUDE_CACHE,
) -> Usage:
    """The usage of one reply: its counts and price, or the reason they are not used."""

    model = str(getattr(response, "model", "") or "")
    problem = usage_problem(reported, input_tokens, output_tokens, replied)
    if problem is not None:
        return Usage(model, None, None, None, problem)
    if counts_missing(input_tokens, output_tokens):
        return Usage(model, input_tokens, output_tokens, None)
    counted_in = 0 if input_tokens is None else input_tokens
    counted_out = 0 if output_tokens is None else output_tokens
    cost = max(
        _cost(name, counted_in, counted_out, rates, env, cache_writes, cache_reads, unlisted)
        for name in _priced_as(model, requested)
    )
    return Usage(model, input_tokens, output_tokens, cost)


def _priced_as(model: str, requested: str | None) -> tuple[str, ...]:
    """The models a reply is priced as; it settles at the dearest.

    The reply's own model, and the model the request named. A reply's model the price table
    lacks is left out when the request named one: Keel checked that one's price before the
    call.
    """

    asked = (requested or "").strip()
    if not asked or asked == model:
        return (model,)
    return (asked, model) if known_model(model) else (asked,)


def _cache_writes(usage: object) -> tuple[int, int]:
    """Anthropic cache writes as ``(5-minute tokens, 1-hour tokens)``.

    From ``usage.cache_creation`` when the reply splits them. Written tokens it does not
    split (an older API version, a gateway) count as 1-hour writes, the dearer of the two.
    """

    total = attr_count(usage, "cache_creation_input_tokens") or 0
    split = _field(usage, "cache_creation")
    short = attr_count(split, "ephemeral_5m_input_tokens") or 0
    long = attr_count(split, "ephemeral_1h_input_tokens") or 0
    return short, long + max(0, total - short - long)


def _openai_cache(details: object) -> tuple[tuple[int, int], int]:
    """``((30-minute, 12-hour) tokens written, tokens read)`` from an OpenAI usage's input
    details. Written tokens it does not split are 30-minute ones, the default: only the
    Responses API writes for 12 hours, and it reports the split."""

    split = _field(details, "cache_write_tokens_details")
    long = attr_count(split, "ttl_12h_tokens") or 0
    written = attr_count(details, "cache_write_tokens") or 0
    short = max(attr_count(split, "ttl_30m_tokens") or 0, written - long)
    return (short, long), attr_count(details, "cached_tokens") or 0


def price_tokens(
    model: str,
    input_tokens: int,
    output_tokens: int,
    rates: tuple[float, float] | None = None,
) -> float:
    """What a reservation and a settle both price tokens at: ``rates``, else the table read
    with the ``KEEL_PRICE_IN_PER_MTOK`` and ``KEEL_PRICE_OUT_PER_MTOK`` overrides."""

    return _cost(model, input_tokens, output_tokens, rates)


def checked_counts(
    completion: Completion,
    model: str,
    *,
    replied: bool,
    cache_writes: tuple[int, int] = (0, 0),
    cache_reads: int = 0,
) -> Completion:
    """``completion`` as an agent SDK adapter hands it on, its token counts checked.

    The adapters read counts an SDK already summed, so they get the checks the provider
    mappers make. Counts a call cannot have (``usage_problem``: an SDK fills in zeros for a
    reply that reported no usage) are dropped, with the reason in ``usage_problem``, and the
    turn settles at its estimate. ``cache_writes`` are the input tokens written to the
    short-lived and the long-lived cache, and ``cache_reads`` the input tokens read from a
    cache whose rate Keel knows (``anthropic_cache_reads``): with any, the turn is priced here as
    ``model`` with the cache rates, since the counts alone no longer say what it cost.
    """

    reported = {"input_tokens": completion.input_tokens, "output_tokens": completion.output_tokens}
    incoming = reported_count(completion.input_tokens)
    outgoing = reported_count(completion.output_tokens)
    problem = usage_problem(reported, incoming, outgoing, replied)
    if problem is not None:
        completion.input_tokens = completion.output_tokens = None
        completion.usage_problem = problem
    elif (any(cache_writes) or cache_reads) and incoming is not None and outgoing is not None:
        completion.priced_usd = _cost(
            model, incoming, outgoing, None, None, cache_writes, cache_reads
        )
        completion.price_measured = True
    return completion


def anthropic_cache_reads(provider: str, model: str, reads: int | None) -> int:
    """``reads``, the input tokens a reply says came from a cache, when Keel knows their rate.

    An agent SDK reports cached input for every provider in one field. The count is used for a
    model the price table lists, and for any other Claude model, by the provider's name or the
    model's, which reads at Anthropic's usual ``CACHE_READ``. It is zero for the rest: that
    reply's cached input stays at the whole input price.
    """

    if not reads or reads < 0:
        return 0
    named = f"{provider} {model}".lower()
    return reads if known_model(model) or "anthropic" in named or "claude" in named else 0


def _cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    rates: tuple[float, float] | None,
    env: Mapping[str, str] | None = None,
    cache_writes: tuple[int, int] = (0, 0),
    cache_reads: int = 0,
    unlisted: tuple[float, float, float] = _CLAUDE_CACHE,
) -> float:
    """Price one response with ``rates``, else with the price table read against ``env``.

    ``env`` defaults to ``os.environ``, as in ``SpendGuard``, so the price override applies.
    ``cache_writes`` are the input tokens written to the short-lived and the long-lived cache,
    and ``cache_reads`` the ones read from it. They cost the model's ``cache_factors`` times the
    input price, or ``unlisted`` for a model the table lacks. Both are counted in
    ``input_tokens``; reads past that count are not believed.
    """

    source = os.environ if env is None else env
    price_in, price_out = rates if rates is not None else rates_for(model, input_tokens, source)
    short, long = cache_writes
    read = min(max(0, cache_reads), max(0, input_tokens - short - long))
    by_short, by_long, by_read = cache_factors(model) or unlisted
    surcharge = short * (by_short - 1) + long * (by_long - 1) + read * (by_read - 1)
    if rates is None and not surcharge:
        return cost_usd(model, input_tokens, output_tokens, source)
    return ((input_tokens + surcharge) * price_in + output_tokens * price_out) / 1_000_000
