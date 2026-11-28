"""Map a provider SDK response onto a completion and a dollar cost.

Pass the response object the SDK already returned. Nothing here calls the network or imports
an SDK, and the core install includes none.

``rates`` is ``(input dollars per million, output dollars per million)`` for one response.
Unset, the price comes from ``spend/pricing.py`` read against ``env`` (default ``os.environ``),
so ``KEEL_PRICE_IN_PER_MTOK``, ``KEEL_PRICE_OUT_PER_MTOK`` and the high
fallback for an unknown model id apply.

These mappers do not retry or write to the ledger.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass

from keel.llm.counts import attr_count, counts_missing, sum_counts
from keel.llm.types import Completion, ToolCall
from keel.spend.pricing import cost_usd


@dataclass(frozen=True)
class Usage:
    """Token counts and the dollars they cost."""

    model: str
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


@dataclass(frozen=True)
class ProviderCompletion:
    """One provider turn: text, tool calls, and the billed usage."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage

    def as_completion(self) -> Completion:
        return Completion(content=self.text, tool_calls=list(self.tool_calls))


def anthropic_completion(
    response: object,
    *,
    rates: tuple[float, float] | None = None,
    env: Mapping[str, str] | None = None,
) -> ProviderCompletion:
    """Read an Anthropic message, counting cache tokens as input tokens."""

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
    input_tokens = _anthropic_input(usage)
    output_tokens = attr_count(usage, "output_tokens")
    model = str(getattr(response, "model", "") or "")
    return ProviderCompletion(
        text="".join(texts),
        tool_calls=tuple(calls),
        usage=Usage(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=_measured_cost(model, input_tokens, output_tokens, rates, env),
        ),
    )


def openai_completion(
    response: object,
    *,
    rates: tuple[float, float] | None = None,
    env: Mapping[str, str] | None = None,
) -> ProviderCompletion:
    """Read an OpenAI chat completion, with ``prompt_tokens`` as the input count.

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
    input_tokens = attr_count(usage, "prompt_tokens")
    output_tokens = attr_count(usage, "completion_tokens")
    model = str(getattr(response, "model", "") or "")
    return ProviderCompletion(
        text=str(getattr(message, "content", "") or ""),
        tool_calls=tuple(calls),
        usage=Usage(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=_measured_cost(model, input_tokens, output_tokens, rates, env),
        ),
    )


def openai_responses_completion(
    response: object,
    *,
    rates: tuple[float, float] | None = None,
    env: Mapping[str, str] | None = None,
) -> ProviderCompletion:
    """Read an OpenAI Responses result, or any recorded object with ``output`` and ``usage``.

    ``input_tokens`` is the input count, and a missing usage block is not ``$0``.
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
    input_tokens = attr_count(usage, "input_tokens")
    output_tokens = attr_count(usage, "output_tokens")
    model = str(getattr(response, "model", "") or "")
    return ProviderCompletion(
        text="".join(texts),
        tool_calls=tuple(calls),
        usage=Usage(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=_measured_cost(model, input_tokens, output_tokens, rates, env),
        ),
    )


def _measured_cost(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    rates: tuple[float, float] | None,
    env: Mapping[str, str] | None,
) -> float | None:
    """The price of the counts, or ``None`` when they are not a measurement."""

    if counts_missing(input_tokens, output_tokens):
        return None
    return _cost(
        model,
        0 if input_tokens is None else input_tokens,
        0 if output_tokens is None else output_tokens,
        rates,
        env,
    )


def _anthropic_input(usage: object) -> int | None:
    return sum_counts(
        attr_count(usage, "input_tokens"),
        attr_count(usage, "cache_read_input_tokens"),
        attr_count(usage, "cache_creation_input_tokens"),
    )


def price_tokens(
    model: str,
    input_tokens: int,
    output_tokens: int,
    rates: tuple[float, float] | None = None,
) -> float:
    """What a reservation and a settle both price tokens at: ``rates``, else the table read
    with the ``KEEL_PRICE_IN_PER_MTOK`` and ``KEEL_PRICE_OUT_PER_MTOK`` overrides."""

    return _cost(model, input_tokens, output_tokens, rates)


def _cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    rates: tuple[float, float] | None,
    env: Mapping[str, str] | None = None,
) -> float:
    """Price one response with ``rates``, else with ``cost_usd`` against ``env``.

    ``env`` defaults to ``os.environ``, as in ``SpendGuard``, so the price override applies.
    """

    if rates is not None:
        price_in, price_out = rates
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
    return cost_usd(model, input_tokens, output_tokens, os.environ if env is None else env)
