"""What a call is estimated at, priced at and capped by, wherever the number comes from."""

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support import empty_store

import keel
from keel import (
    BudgetExceeded,
    FakeLLM,
    FakeMessages,
    Policy,
    Retry,
    ScriptedTurn,
    Step,
    durable_tool,
    run_report,
    run_status,
    wrap_messages,
    wrap_openai,
)
from keel.cli import main as keel_main
from keel.errors import PolicyError, WrapError
from keel.llm.adapters import (
    anthropic_cache_reads,
    anthropic_completion,
    checked_counts,
    openai_completion,
    openai_responses_completion,
)
from keel.llm.counts import MOST_TOKENS, reported_count
from keel.llm.factory import live_complete
from keel.llm.types import Completion, CompletionRequest, Message, ToolSpec
from keel.ops.holds import void_billed_charge
from keel.ops.tick import start_run
from keel.policy import check_operator_policy
from keel.runtime.permissions import resolve_tenant_cap
from keel.runtime.run import Task
from keel.runtime.tasks import Call
from keel.serve.app import Service
from keel.serve.cli import main as serve_main
from keel.spend.guard import (
    IMAGE_TOKENS,
    SpendGuard,
    estimate_input_tokens,
    estimate_payload_tokens,
)
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import (
    CACHE_READ,
    CACHE_WRITE_1H,
    CACHE_WRITE_5M,
    UnknownPrice,
    known_model,
    priced_models,
    rates_for,
    table_id,
)

SONNET_45 = "claude-sonnet-4-5"
# 600,000 characters: about 150,000 tokens, $0.45 of input on Sonnet 4.5.
BIG = "word " * 120_000
HI = [{"role": "user", "content": "hi"}]


class _Anthropic:
    """An Anthropic client that answers every call with one reply and counts the calls."""

    def __init__(self, usage: Any = None, *, model: str | None = None, text: str = "ok") -> None:
        self.messages = self
        self.usage = usage
        self.model = model
        self.text = text
        self.sent: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.sent.append(kwargs)
        reply = SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            stop_reason="end_turn",
            model=self.model or kwargs["model"],
        )
        if self.usage is not None:
            reply.usage = SimpleNamespace(**self.usage)
        return reply


class _OpenAI:
    """An OpenAI client for both APIs; it counts the calls it was sent."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.responses = SimpleNamespace(create=self._response)
        self.sent: list[dict[str, Any]] = []

    def _chat(self, **kwargs: Any) -> Any:
        self.sent.append(kwargs)
        message = SimpleNamespace(content="ok", tool_calls=None)
        choice = SimpleNamespace(message=message, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=5, completion_tokens=1)
        return SimpleNamespace(choices=[choice], usage=usage, model=kwargs["model"])

    def _response(self, **kwargs: Any) -> Any:
        self.sent.append(kwargs)
        usage = SimpleNamespace(input_tokens=5, output_tokens=1)
        return SimpleNamespace(id="resp_1", output=[], usage=usage, model=kwargs["model"])


_BIG_TOOL = {
    "name": "t",
    "description": "d",
    "input_schema": {
        "type": "object",
        "properties": {"x": {"type": "string", "description": BIG}},
    },
}
_BIG_DOCUMENT = {
    "type": "document",
    "source": {"type": "text", "media_type": "text/plain", "data": BIG},
}


@pytest.mark.parametrize(
    "where",
    [
        {"system": BIG, "messages": HI},
        {"system": [{"type": "text", "text": BIG}], "messages": HI},
        {"messages": [{"role": "user", "content": [_BIG_DOCUMENT]}]},
        {"messages": HI, "tools": [_BIG_TOOL]},
        {"messages": [{"role": "user", "content": BIG}]},
    ],
    ids=["system", "system-blocks", "document", "tool-schema", "message"],
)
def test_a_messages_call_too_big_for_the_cap_is_refused_wherever_its_text_is(
    where: dict[str, Any], tmp_path: Path
) -> None:
    client = _Anthropic({"input_tokens": 150_000, "output_tokens": 1})
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(BudgetExceeded, match="spend_cap"):
        with wrap_messages(client, store=store, spend_cap=0.05, run_id="r") as guarded:
            guarded.messages.create(model=SONNET_45, max_tokens=100, **where)
    assert client.sent == []
    assert run_status(store, "r").charged_usd == 0


@pytest.mark.parametrize(
    "api, where",
    [
        ("chat", {"messages": [{"role": "system", "content": BIG}, *HI]}),
        (
            "chat",
            {
                "messages": HI,
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "t", "parameters": _BIG_TOOL["input_schema"]},
                    }
                ],
            },
        ),
        ("responses", {"instructions": BIG, "input": "hi"}),
        ("responses", {"input": BIG}),
    ],
    ids=["system-message", "tool-parameters", "instructions", "input"],
)
def test_an_openai_call_too_big_for_the_cap_is_refused_wherever_its_text_is(
    api: str, where: dict[str, Any], tmp_path: Path
) -> None:
    client = _OpenAI()
    with pytest.raises(BudgetExceeded, match="spend_cap"):
        with wrap_openai(
            client, store=str(tmp_path / "s.sqlite"), spend_cap=0.05, run_id="r"
        ) as guarded:
            if api == "chat":
                guarded.chat.completions.create(model="gpt-5.4-mini", **where)
            else:
                guarded.responses.create(model="gpt-5.4-mini", **where)
    assert client.sent == []


def test_the_estimate_counts_schemas_and_pictures_and_not_plain_options() -> None:
    assert estimate_payload_tokens([HI]) == estimate_payload_tokens([HI, None, True]) == 4
    # A tool's schema: the names in it are text the model reads.
    schema = {"type": "object", "properties": {"city_name": {"type": "string"}}}
    assert estimate_payload_tokens({"tools": [{"name": "t", "input_schema": schema}]}) > 8
    # A picture counts the same whatever its bytes, in each API's shape.
    data = "A" * 1_000_000
    for picture in (
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
        {"type": "input_image", "image_url": "data:image/png;base64," + data},
    ):
        assert estimate_payload_tokens([picture]) == IMAGE_TOKENS
    # A request's own count never lowers the estimate, and its tools' schemas are counted.
    request = CompletionRequest(messages=[Message("user", "hi")])
    low = estimate_input_tokens(request)
    request.input_estimate = 1
    assert estimate_input_tokens(request) == low
    request.input_estimate = 50_000
    assert estimate_input_tokens(request) == 50_000
    tooled = CompletionRequest(
        messages=[Message("user", "hi")], tools=[ToolSpec("t", "d", {"description": BIG})]
    )
    assert estimate_input_tokens(tooled) > 250_000


def test_a_plain_option_of_the_call_does_not_change_its_estimate(tmp_path: Path) -> None:
    reserved = []
    for n, extra in enumerate(({}, {"temperature": 0.25, "metadata": {"user_id": "u"}})):
        client = _Anthropic()  # no usage: the call settles at its estimate
        store = str(tmp_path / f"{n}.sqlite")
        with wrap_messages(client, store=store, spend_cap=1, run_id="r") as guarded:
            guarded.messages.create(model=SONNET_45, max_tokens=100, messages=HI, **extra)
        reserved.append(run_status(store, "r").charged_usd)
    assert reserved[1] >= reserved[0] > 0
    assert reserved[1] - reserved[0] < 0.0001


def _cached(**usage: Any) -> Any:
    reply = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")], model=SONNET_45, stop_reason="end_turn"
    )
    reply.usage = SimpleNamespace(**usage)
    return reply


def test_cache_writes_cost_more_than_input() -> None:
    assert (CACHE_WRITE_5M, CACHE_WRITE_1H) == (1.25, 2.0)
    split = _cached(
        input_tokens=100,
        cache_read_input_tokens=10_000,
        cache_creation_input_tokens=3_000,
        cache_creation=SimpleNamespace(
            ephemeral_5m_input_tokens=2_000, ephemeral_1h_input_tokens=1_000
        ),
        output_tokens=50,
    )
    usage = anthropic_completion(split).usage
    assert usage.input_tokens == 13_100
    # Sonnet 4.5: $3 in, $15 out. Reads cost a tenth of the input price.
    owed = 100 * 3 + 10_000 * 3 * 0.1 + 2_000 * 3 * 1.25 + 1_000 * 3 * 2 + 50 * 15
    assert usage.cost_usd == pytest.approx(owed / 1e6)
    # A reply that does not say how long the write lives is billed the 1-hour rate.
    unsplit = _cached(input_tokens=0, cache_creation_input_tokens=1_000_000, output_tokens=10)
    assert anthropic_completion(unsplit).usage.cost_usd == pytest.approx(6.00015)
    # A dict, as a stored reply has it, and the caller's own rates.
    as_dict = _cached(
        input_tokens=0,
        cache_creation_input_tokens=1_000,
        cache_creation={"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 0},
        output_tokens=1,
    )
    rated = anthropic_completion(as_dict, rates=(10.0, 20.0)).usage
    assert rated.cost_usd == pytest.approx((1_000 * 10 * 1.25 + 20) / 1e6)


def test_anthropic_cache_reads_cost_a_tenth_of_the_input_price(tmp_path: Path) -> None:
    assert CACHE_READ == 0.1
    # Sonnet 4.5: $3 in, $15 out. A million tokens read from the cache cost $0.30, not $3.
    read = {"input_tokens": 1_000, "cache_read_input_tokens": 1_000_000, "output_tokens": 10}
    usage = anthropic_completion(_cached(**read)).usage
    assert usage.input_tokens == 1_001_000
    assert usage.cost_usd == pytest.approx((1_000 * 3 + 1_000_000 * 3 * 0.1 + 10 * 15) / 1e6)
    # The caller's own rates take the same discount.
    rated = anthropic_completion(_cached(**read), rates=(10.0, 20.0)).usage
    assert rated.cost_usd == pytest.approx((1_000 * 10 + 1_000_000 * 10 * 0.1 + 10 * 20) / 1e6)
    # Under the wrapper the turn settles at that price: a $1 cap holds what $3 would not.
    store = str(tmp_path / "s.sqlite")
    with wrap_messages(_Anthropic(read), store=store, spend_cap=1, run_id="r") as guarded:
        guarded.messages.create(model=SONNET_45, max_tokens=100, messages=HI)
    assert run_status(store, "r").settled_usd == pytest.approx(0.30315)
    # An agent SDK adapter hands the count on for a Claude model and for one the table lists;
    # any other model's cached input has no known rate and stays at the whole input price.
    assert anthropic_cache_reads("anthropic", "claude-sonnet-4-5", 500) == 500
    assert anthropic_cache_reads("langchain", "claude-sonnet-4-5", 500) == 500
    assert anthropic_cache_reads("openai", "gpt-5-mini", 500) == 500
    assert anthropic_cache_reads("openai", "some-gateway-model-v9", 500) == 0
    assert anthropic_cache_reads("anthropic", "claude-sonnet-4-5", None) == 0
    turn = checked_counts(
        Completion("ok", input_tokens=1_001_000, output_tokens=10),
        SONNET_45,
        replied=True,
        cache_reads=1_000_000,
    )
    assert turn.priced_usd == pytest.approx(0.30315)
    # A count of reads past the input tokens is not believed: no token is priced below a tenth.
    odd = checked_counts(
        Completion("ok", input_tokens=100, output_tokens=0),
        SONNET_45,
        replied=False,
        cache_reads=5_000,
    )
    assert odd.priced_usd == pytest.approx(100 * 3 * 0.1 / 1e6)


def test_a_cache_write_settles_above_the_input_price_under_the_wrapper(tmp_path: Path) -> None:
    client = _Anthropic(
        {"input_tokens": 0, "cache_creation_input_tokens": 1_000_000, "output_tokens": 10}
    )
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(BudgetExceeded):
        with wrap_messages(client, store=store, spend_cap=5, run_id="r") as guarded:
            guarded.messages.create(model=SONNET_45, max_tokens=100, messages=HI)
            guarded.messages.create(
                model=SONNET_45,
                max_tokens=100,
                messages=[*HI, {"role": "assistant", "content": "x"}, *HI],
            )
    assert len(client.sent) == 1
    assert run_status(store, "r").charged_usd == pytest.approx(6.00015)


def _openai_reply(api: str, model: str, sent: int, **cache: Any) -> Any:
    """What a reply of ``sent`` input and 1,000 output tokens settles at, on either API."""

    details = SimpleNamespace(**cache)
    if api == "chat":
        message = SimpleNamespace(content="ok", tool_calls=None)
        usage = SimpleNamespace(
            prompt_tokens=sent, completion_tokens=1_000, prompt_tokens_details=details
        )
        choice = SimpleNamespace(message=message, finish_reason="stop")
        reply = SimpleNamespace(choices=[choice], usage=usage, model=model)
        return openai_completion(reply).usage.cost_usd
    usage = SimpleNamespace(input_tokens=sent, output_tokens=1_000, input_tokens_details=details)
    reply = SimpleNamespace(id="r", output=[], usage=usage, model=model)
    return openai_responses_completion(reply).usage.cost_usd


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_openai_calls_settle_at_the_published_prices(api: str) -> None:
    # GPT-6.2 Sol: $2 in, $10 out, $0.10 cached. Cached tokens are part of the input count.
    assert _openai_reply(api, "gpt-6.2-sol", 100_000) == pytest.approx(0.2 + 0.01)
    assert _openai_reply(api, "gpt-6.2-sol", 100_000, cached_tokens=90_000) == pytest.approx(
        (10_000 * 2 + 90_000 * 0.1 + 1_000 * 10) / 1e6
    )
    # Past 272,000 input tokens the whole request pays $4 in and $15 out, and twice as much
    # for what it reads from the cache.
    assert _openai_reply(api, "gpt-6.2-sol", 300_000, cached_tokens=100_000) == pytest.approx(
        (200_000 * 4 + 100_000 * 0.2 + 1_000 * 15) / 1e6
    )
    # A cache write costs 1.25 times the input price, or 2.5 when the reply says it is the
    # 12-hour cache. A model that charges nothing extra for a write pays the input price.
    assert _openai_reply(api, "gpt-6.2-sol", 100_000, cache_write_tokens=100_000) == pytest.approx(
        (100_000 * 2.5 + 1_000 * 10) / 1e6
    )
    long_lived = SimpleNamespace(ttl_12h_tokens=60_000, ttl_30m_tokens=40_000)
    assert _openai_reply(
        api,
        "gpt-6.2-sol",
        100_000,
        cache_write_tokens=100_000,
        cache_write_tokens_details=long_lived,
    ) == pytest.approx((60_000 * 5 + 40_000 * 2.5 + 1_000 * 10) / 1e6)
    assert _openai_reply(api, "gpt-5.4-mini", 100_000, cache_write_tokens=100_000) == (
        pytest.approx((100_000 * 0.75 + 1_000 * 4.5) / 1e6)
    )
    # The page lists no cached price for GPT-5.4 Pro: a read costs what any input token does.
    assert _openai_reply(api, "gpt-5.4-pro", 1_000, cached_tokens=1_000) == pytest.approx(
        (1_000 * 30 + 1_000 * 180) / 1e6
    )


def test_a_cache_read_costs_what_its_own_model_lists() -> None:
    read = {"input_tokens": 0, "cache_read_input_tokens": 100_000, "output_tokens": 1_000}
    # Opus 5.6 reads at a twentieth of its input price, Opus 4.8 at a tenth.
    for model, owed in (("claude-opus-5-6", 0.02 + 0.02), ("claude-opus-4-8", 0.05 + 0.025)):
        reply = _cached(**read)
        reply.model = model
        assert anthropic_completion(reply).usage.cost_usd == pytest.approx(owed)


def test_only_a_listed_id_or_a_dated_snapshot_of_one_has_a_price() -> None:
    for name in priced_models():
        assert table_id(name) == name
    for dated in (
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-5@20250929",
        "gpt-5-mini-2025-08-07",
        "claude-haiku-4-5-latest",
        " Claude-Opus-4-1-20250805 ",
    ):
        assert known_model(dated), dated
    assert rates_for("claude-sonnet-4-5-20250929", 10) == rates_for(SONNET_45, 10)
    assert rates_for("claude-haiku-5-5-20261001", 200_000) == (0.50, 2.50)
    for guessed in (
        "claude-opus-9",
        "gpt-6.2-sol-fast",
        "chat-latest",
        "claude-opus-4-9",
        "claude-sonnet-4-fast-preview",
        "gpt-5-mini-high",
        "claude-opus-5-5x",
        "gpt-5",
        "fake",
        "",
    ):
        assert not known_model(guessed), guessed
        # Never free and never a neighbour's price: the highest rate listed.
        assert rates_for(guessed, 10) == (15.0, 75.0)


@pytest.mark.parametrize("model", ["claude-opus-9", "claude-sonnet-4-fast-preview"])
def test_an_id_with_no_price_is_refused_before_sending_unless_a_price_is_given(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _Anthropic({"input_tokens": 1_000, "output_tokens": 1_000})
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(UnknownPrice, match="rates=") as refused:
        with wrap_messages(client, store=store, spend_cap=1, run_id="r") as guarded:
            guarded.messages.create(model=model, max_tokens=10, messages=HI)
    assert client.sent == [] and "Nothing was sent" in str(refused.value)
    with wrap_messages(client, store=store, spend_cap=1, run_id="r", rates=(2.0, 10.0)) as priced:
        priced.messages.create(model=model, max_tokens=10, messages=HI)
    assert run_status(store, "r").charged_usd == pytest.approx(0.012)
    # The two variables price every call of the process.
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "1")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "1")
    with wrap_messages(client, store=store, spend_cap=1, run_id="env") as by_env:
        by_env.messages.create(model=model, max_tokens=10, messages=HI)
    assert run_status(store, "env").charged_usd == pytest.approx(0.002)


class _Live:
    """A client of the caller's own for ``run()`` and ``wrap``, on the model it is given."""

    def __init__(self, model: str | None) -> None:
        if model is not None:
            self.model = model
        self.sent = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        self.sent += 1
        return Completion(content="ok", input_tokens=1_000, output_tokens=1_000)


def _run_client(store: str, model: Any, run_id: str = "r", **step: Any) -> Any:
    steps = [Step("draft", **step)]
    return keel.run(name="t", goal="g", steps=steps, model=model, store=store, run_id=run_id)


@pytest.mark.parametrize("model", ["gpt-6.2-sol-fast", "gpt-7-pro"])
def test_run_refuses_a_client_on_a_model_with_no_price_until_it_has_one(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = _Live(model), str(tmp_path / "s.sqlite")
    with pytest.raises(UnknownPrice, match="Nothing was sent") as refused:
        _run_client(store, client, retry=Retry(max_attempts=3, backoff=60.0))
    assert repr(model) in str(refused.value) and "KEEL_PRICE_IN_PER_MTOK" in str(refused.value)
    # Nothing is held or charged, and it is not tried again: another try would only repeat it.
    status = run_status(store, "r")
    assert (status.status, status.charged_usd, status.reserved) == ("failed", 0.0, 0)
    assert client.sent == 0
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "100")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "400")
    done = _run_client(store, client, retry=Retry(max_attempts=3, backoff=60.0))
    assert done.status == "done" and client.sent == 1
    assert done.charged_usd == pytest.approx(0.50)
    # A finished step is replayed, not sent, so it needs no price.
    monkeypatch.delenv("KEEL_PRICE_IN_PER_MTOK")
    monkeypatch.delenv("KEEL_PRICE_OUT_PER_MTOK")
    assert _run_client(store, client).status == "done" and client.sent == 1


def test_run_holds_a_model_dearer_than_the_fallback_at_its_own_price(tmp_path: Path) -> None:
    client = _Live("gpt-5.5-pro")
    with pytest.raises(BudgetExceeded):
        keel.run(
            name="t",
            goal="g",
            steps=[Step("draft")],
            model=client,
            store=str(tmp_path / "s.sqlite"),
            run_id="r",
            # The 1,024 output tokens held cost $0.077 at the fallback and $0.18 at its price.
            spend_cap=0.10,
        )
    assert client.sent == 0


def test_fakes_and_models_that_name_no_id_need_no_price(tmp_path: Path) -> None:
    for number, model in enumerate(
        (lambda step: "ok", FakeLLM({"draft": "ok"}), _Live(None), _Live("fake"))
    ):
        store = str(tmp_path / f"{number}.sqlite")
        assert _run_client(store, model).status == "done"


def test_wrap_and_live_complete_refuse_a_model_with_no_price(tmp_path: Path) -> None:
    client = _Live("gpt-7-pro")
    store = str(tmp_path / "s.sqlite")
    ask = CompletionRequest(messages=[Message(role="user", content="hi")], step="s")
    with keel.wrap(client, spend_cap=1.0, store=store, run_id="r") as wrapped:
        with pytest.raises(UnknownPrice, match="gpt-7-pro"):
            asyncio.run(wrapped.complete(ask))
    with pytest.raises(UnknownPrice, match="gpt-7-pro"):
        live_complete("hi", client=client, env={"KEEL_LEDGER_PATH": str(tmp_path / "l.sqlite")})
    assert client.sent == 0


@pytest.mark.parametrize("raw", ["nan", "-1", "inf", "cheap"])
def test_a_price_variable_that_is_no_price_is_refused(raw: str) -> None:
    env = {"KEEL_PRICE_IN_PER_MTOK": raw, "KEEL_PRICE_OUT_PER_MTOK": "1"}
    with pytest.raises(UnknownPrice, match="KEEL_PRICE_IN_PER_MTOK"):
        rates_for("anything", 10, env)


@pytest.mark.parametrize(
    "replied, owed",
    [
        # A cheaper model than was asked for: the price of the one asked for.
        ("claude-haiku-5-5", (1_000 * 15 + 1_000 * 75) / 1e6),
        # A name the table lacks (a gateway's own): the price of the one asked for.
        ("some-gateway-model-v9", (1_000 * 15 + 1_000 * 75) / 1e6),
        ("claude-opus-4-1-20250805", (1_000 * 15 + 1_000 * 75) / 1e6),
    ],
)
def test_a_reply_never_settles_below_the_model_that_was_asked_for(
    replied: str, owed: float, tmp_path: Path
) -> None:
    client = _Anthropic({"input_tokens": 1_000, "output_tokens": 1_000}, model=replied)
    store = str(tmp_path / "s.sqlite")
    with wrap_messages(client, store=store, spend_cap=1, run_id="r") as guarded:
        guarded.messages.create(model="claude-opus-4-1", max_tokens=10, messages=HI)
    assert run_status(store, "r").charged_usd == pytest.approx(owed)


def test_a_reply_that_names_a_dearer_model_settles_at_that_model() -> None:
    reply = _cached(input_tokens=1_000, output_tokens=1_000)
    reply.model = "claude-opus-4-1"
    usage = anthropic_completion(reply, model="claude-haiku-5-5").usage
    assert usage.cost_usd == pytest.approx(0.09)
    # With no request model, a mapper prices the reply's own, as before.
    assert anthropic_completion(_cached(input_tokens=10, output_tokens=1)).usage.cost_usd == (
        pytest.approx(45 / 1e6)
    )


@pytest.mark.parametrize(
    "value, count",
    [
        (0, 0),
        (12, 12),
        (12.0, 12),
        ("12", 12),
        (None, None),
        (-1, None),
        (-1e9, None),
        (0.9, None),
        (float("nan"), None),
        (float("inf"), None),
        (2**63, None),
        (10**30, None),
        (MOST_TOKENS + 1, None),
        (True, None),
        ([3], None),
        ("many", None),
    ],
)
def test_a_value_no_token_count_can_be_is_not_a_count(value: object, count: int | None) -> None:
    assert reported_count(value) == count


@pytest.mark.parametrize(
    "usage",
    [
        {"input_tokens": 0, "output_tokens": 0},
        {"input_tokens": -1_000_000_000, "output_tokens": -1_000_000_000},
        {"input_tokens": 0.9, "output_tokens": 0.9},
        {"input_tokens": 40, "output_tokens": 0},
        {"input_tokens": -5, "output_tokens": 30},
        {"input_tokens": 2**63, "output_tokens": 1},
        {"input_tokens": float("inf"), "output_tokens": 1},
    ],
    ids=["zeros", "negative", "fractions", "no-output", "half-negative", "huge", "inf"],
)
def test_usage_no_call_can_have_settles_at_the_estimate_and_the_report_says_so(
    usage: dict[str, Any], tmp_path: Path
) -> None:
    store = str(tmp_path / "s.sqlite")
    client = _Anthropic(usage)
    sent = 0
    with pytest.raises(BudgetExceeded):
        with wrap_messages(client, store=store, spend_cap=0.01, run_id="r") as guarded:
            for turn in range(30):
                history = [*HI, *({"role": "assistant", "content": "ok"}, *HI) * turn]
                guarded.messages.create(model="claude-opus-4-1", max_tokens=16, messages=history)
                sent += 1
    # Each call cost what was reserved for it, so the cap stopped the loop.
    assert 0 < sent < 30
    charged = run_status(store, "r").charged_usd
    assert 0 < charged <= 0.01
    report = run_report(store, "r")
    first = report["steps"][0]["attempts"][-1]
    assert first["charge_usd"] > 0
    assert "token counts no call can have" in first["usage_problem"]
    assert "input_tokens=" in first["usage_problem"]
    text = keel.render_report(report)
    assert "at Keel's estimate: the provider reported token counts no call can have" in text


@pytest.mark.parametrize("usage", [{"input_tokens": 0, "output_tokens": 0}, None])
@pytest.mark.parametrize("model", [SONNET_45, "a-gateway-model"])
def test_a_reply_with_no_usable_counts_settles_at_what_was_reserved_with_rates(
    usage: dict[str, Any] | None, model: str, tmp_path: Path
) -> None:
    store = str(tmp_path / "s.sqlite")
    reserved: list[float] = []

    class Looks(_Anthropic):
        def create(self, **request: Any) -> Any:
            reserved.append(run_status(store, "r").reserved_usd)
            return super().create(**request)

    client = Looks(usage)
    with wrap_messages(client, store=store, spend_cap=5, run_id="r", rates=(300, 1500)) as guarded:
        guarded.messages.create(model=model, max_tokens=1000, messages=HI)
    assert reserved[0] > 1.5
    assert run_status(store, "r").charged_usd == pytest.approx(reserved[0])


@pytest.mark.parametrize("kind", [{"type": "string"}, ["string", "null"]])
def test_a_tool_with_a_parameter_named_type_can_be_sent(kind: Any, tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"type": kind, "a_long_name": {"type": "string"}}}
    tool = {"name": "find", "description": "Find.", "input_schema": schema}
    client = _Anthropic({"input_tokens": 5, "output_tokens": 5})
    store = str(tmp_path / "s.sqlite")
    with wrap_messages(client, store=store, spend_cap=1, run_id="r") as guarded:
        guarded.messages.create(model=SONNET_45, max_tokens=16, messages=HI, tools=[tool])
    assert run_status(store, "r").settled == 1
    # The names beside it are text the model reads, and count.
    shorter = {"type": "object", "properties": {"type": kind, "a": {"type": "string"}}}
    assert estimate_payload_tokens(schema) > estimate_payload_tokens(shorter)


def test_usage_a_call_can_have_is_what_it_settles_at(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    with wrap_messages(
        _Anthropic({"input_tokens": 40, "output_tokens": 0}, text=""),
        store=store,
        spend_cap=1,
        run_id="r",
    ) as guarded:
        guarded.messages.create(model=SONNET_45, max_tokens=16, messages=HI)
    assert run_status(store, "r").charged_usd == pytest.approx(40 * 3 / 1e6)
    assert "usage_problem" not in run_report(store, "r")["steps"][0]["attempts"][-1]
    # An OpenAI reply's zeros are no measurement either, and a missing usage is only missing.
    message = SimpleNamespace(content="ok", tool_calls=None)
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
        model="gpt-5-mini",
    )
    assert "prompt_tokens=0" in str(openai_completion(reply).usage.problem)
    reply.usage = None
    assert openai_completion(reply).usage.problem is None


def _one_step(store: str, run_id: str, **more: Any) -> Any:
    return keel.run(
        name="note",
        goal="g",
        steps=(Step("answer"),),
        model=lambda step: "hi",
        store=store,
        run_id=run_id,
        **{"call_cost": 0.02, **more},
    )


def test_the_account_cap_variable_holds_wrapped_calls_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "s.sqlite")
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "0.03")
    assert _one_step(store, "first").status == "done"
    # The second run of the store would pass the account's cap.
    with pytest.raises(BudgetExceeded, match=r"exceeds KEEL_ACCOUNT_CAP \$0.03") as refused:
        _one_step(store, "second")
    assert refused.value.kind == "account"
    client = FakeMessages([ScriptedTurn(content="x")])
    with pytest.raises(BudgetExceeded, match="KEEL_ACCOUNT_CAP"):
        with wrap_messages(client, store=store, spend_cap=1, run_id="wrapped") as guarded:
            guarded.messages.create(model=SONNET_45, max_tokens=4096, messages=HI)
    assert client.calls == []
    # A tighter cap in the policy still holds, and is the one named.
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "5")
    with pytest.raises(BudgetExceeded, match=r"exceeds account_cap \$0.03"):
        _one_step(store, "third", policy=Policy(spend_cap=1, account_cap=0.03))
    # Unset, the built-in default holds, and a store that has spent $0.04 is far under it.
    monkeypatch.delenv("KEEL_ACCOUNT_CAP")
    assert _one_step(store, "fourth").status == "done"


def test_the_default_account_cap_holds_every_call_until_one_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no account cap given the store may spend $10 a day: a ``run()``, a wrapped model
    call and a priced tool are refused past it alike, and the refusal says how to give one."""

    monkeypatch.delenv("KEEL_ACCOUNT_CAP", raising=False)
    store = str(tmp_path / "s.sqlite")
    said = (
        r"exceeds the built-in account cap \$10\.00 per day \(no account cap is set, so the "
        r"built-in one holds\. It resets at .* UTC\. To set your own, set KEEL_ACCOUNT_CAP, "
    )

    def six_dollars(run_id: str, **more: Any) -> Any:
        return _one_step(store, run_id, **{"call_cost": 6.0, "spend_cap": 8, **more})

    assert six_dollars("first").status == "done"
    with pytest.raises(BudgetExceeded, match=said) as refused:
        six_dollars("second")
    assert (refused.value.kind, refused.value.limit) == ("account", 10.0)
    # A wrapped model call: $6 spent, and the call reserves more than the $4 left.
    client = FakeMessages([ScriptedTurn(content="x")])
    with pytest.raises(BudgetExceeded, match=said):
        with wrap_messages(client, store=store, spend_cap=8, run_id="wrapped") as guarded:
            guarded.messages.create(model=SONNET_45, max_tokens=300_000, messages=HI)
    assert client.calls == []
    # A priced tool, in a block and pinned to a run of its own.
    ran: list[int] = []
    paid = durable_tool(lambda: ran.append(1), name="paid", cost=5.0)
    with pytest.raises(BudgetExceeded, match=said):
        with wrap_messages(client, store=store, spend_cap=8, run_id="tooled"):
            paid()
    with pytest.raises(BudgetExceeded, match=said):
        own = durable_tool(
            lambda: ran.append(1), name="paid", cost=5.0, store=store, run_id="own", spend_cap=8
        )
        own()
    assert ran == []
    # A cap in code takes the default's place, smaller or larger.
    with pytest.raises(BudgetExceeded, match=r"exceeds account_cap \$7"):
        six_dollars("third", account_cap=7)
    assert six_dollars("fourth", account_cap=13).status == "done"
    # So does the variable, for the run, the wrapped call and the tool.
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "30")
    assert six_dollars("fifth").status == "done"
    with wrap_messages(client, store=store, spend_cap=8, run_id="wrapped2") as guarded:
        guarded.messages.create(model=SONNET_45, max_tokens=300_000, messages=HI)
        paid()
    assert ran == [1]
    # Past the variable's cap the refusal names the variable.
    with pytest.raises(BudgetExceeded, match=r"exceeds KEEL_ACCOUNT_CAP \$30\.00 \(set in the"):
        for at in range(3):
            six_dollars(f"more-{at}")


@pytest.mark.parametrize("raw", ["nan", "-1", "inf", "lots"])
def test_a_cap_variable_that_is_no_amount_is_refused(
    raw: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", raw)
    with pytest.raises(PolicyError, match="KEEL_ACCOUNT_CAP must be a finite number"):
        _one_step(str(tmp_path / "s.sqlite"), "r")
    client = FakeMessages([ScriptedTurn(content="x")])
    with pytest.raises(PolicyError, match="KEEL_ACCOUNT_CAP"):
        with wrap_messages(
            client, store=str(tmp_path / "w.sqlite"), spend_cap=1, run_id="r"
        ) as guarded:
            guarded.messages.create(model=SONNET_45, max_tokens=16, messages=HI)
    assert client.calls == []
    for name in ("KEEL_ACCOUNT_CAP", "KEEL_SPEND_CAP", "KEEL_OPENAI_CAP"):
        with pytest.raises(PolicyError, match=name):
            SpendGuard.from_env({name: raw, "KEEL_LEDGER_PATH": str(tmp_path / "l.sqlite")})
    with pytest.raises(PolicyError, match="KEEL_MAX_OUTPUT_TOKENS"):
        SpendGuard.from_env(
            {"KEEL_MAX_OUTPUT_TOKENS": raw, "KEEL_LEDGER_PATH": str(tmp_path / "l.sqlite")}
        )


def _note(call: Call) -> Any:
    return _one_step(call.store, call.run_id, spend_cap=call.spend_cap)


TASKS = {"note": _note}


@pytest.mark.parametrize("cap", [math.nan, -1.0, math.inf, True, "1"])
def test_a_cap_that_is_no_amount_is_refused_wherever_it_is_passed(cap: Any, tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(ValueError, match="spend_cap must be a finite number of dollars"):
        Task("t", "g", (Step("a"),), spend_cap=cap)
    with pytest.raises(ValueError, match="spend_cap must be a finite number of dollars"):
        _one_step(store, "r", spend_cap=cap)
    with pytest.raises(ValueError, match="spend_cap must be a finite number of dollars"):
        start_run(TASKS, "note", "r", store=store, spend_cap=cap)
    with pytest.raises(ValueError, match="spend_cap must be a finite number of dollars"):
        Service(store, tasks=TASKS, spend_cap=cap)
    with pytest.raises(WrapError, match="spend_cap must be a finite number of dollars"):
        wrap_messages(_Anthropic(), store=store, spend_cap=cap, run_id="r")
    with pytest.raises(ValueError, match="cost"):
        durable_tool(lambda: 1, name="paid", store=store, run_id="r", cost=cap)()
    assert not Path(store).exists() or run_status(store, "r").charged_usd == 0


@pytest.mark.parametrize("cap", ["nan", "-1", "inf", "-inf", "lots"])
@pytest.mark.parametrize("command", ["start", "tick"])
def test_the_cli_refuses_a_spend_cap_that_is_no_amount(
    command: str, cap: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "s.sqlite")
    app = "tests.money.test_prices_and_estimates:TASKS"
    args = ["runs", command, *(["note", "r"] if command == "start" else [])]
    with pytest.raises(SystemExit) as stopped:
        keel_main([*args, "--app", app, "--store", store, f"--spend-cap={cap}"])
    assert stopped.value.code == 2
    assert "cap must be a finite number >= 0" in capsys.readouterr().err
    assert not Path(store).exists()


def _policy_file(tmp_path: Path, body: Any) -> str:
    path = tmp_path / "policy.json"
    path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
    return str(path)


_TENANTS = {"acme": {"tenant_cap": 0.03}}


@pytest.mark.parametrize(
    "body, named",
    [
        ({"tools": ["crm"], "tenant": _TENANTS}, "unknown policy field 'tenant'"),
        ({"tenants": _TENANTS, "acount_cap": 0.01}, "unknown policy field 'acount_cap'"),
        ({"tenants": _TENANTS, "spend_cap": "lots"}, "spend_cap"),
        ({"tenants": _TENANTS, "account_cap": -1}, "account_cap"),
        ({"tenants": _TENANTS, "account_cap_per": "week"}, "account_cap_per"),
        ({"tenants": _TENANTS, "provider_caps": {"openai": "ten"}}, "provider_caps.openai"),
        ('{"tenants": {"acme": {"tenant_cap": NaN}}}', "tenant_cap"),
        ({"tenants": {"acme": {"tenant_cpa": 1}}}, "tenants.acme"),
    ],
)
def test_a_policy_file_the_operator_mistyped_is_refused_by_name(
    body: Any, named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _policy_file(tmp_path, body)
    env = {"KEEL_POLICY": path}
    with pytest.raises(PolicyError, match=named) as refused:
        resolve_tenant_cap(None, "acme", env)
    assert path in str(refused.value)
    with pytest.raises(PolicyError, match=named):
        check_operator_policy(env)
    # A run of that tenant does not start uncapped.
    monkeypatch.setenv("KEEL_POLICY", path)
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(PolicyError, match=named):
        _one_step(store, "r", tenant_id="acme")
    assert not Path(store).exists() or run_status(store, "r").charged_usd == 0


def test_a_policy_file_that_is_right_caps_its_tenant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_POLICY", _policy_file(tmp_path, {"tools": [], "tenants": _TENANTS}))
    check_operator_policy()
    store = str(tmp_path / "s.sqlite")
    assert _one_step(store, "r1", tenant_id="acme").status == "done"
    with pytest.raises(BudgetExceeded, match="tenant acme"):
        _one_step(store, "r2", tenant_id="acme")


@pytest.mark.parametrize(
    "body, said",
    [
        (None, "does not exist"),
        ("{not json", "is not valid JSON"),
        ("[1]", "must contain a JSON object"),
        ({"tenant": _TENANTS}, "unknown policy field 'tenant'"),
    ],
)
def test_serve_does_not_start_with_a_policy_file_it_cannot_use(
    body: Any,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("jinja2")
    monkeypatch.delenv("KEEL_POLICY", raising=False)
    monkeypatch.setattr("keel.serve.handler.bind", lambda *a, **k: pytest.fail("it bound a port"))
    path = str(tmp_path / "nope.json") if body is None else _policy_file(tmp_path, body)
    args = ["--store", str(tmp_path / "s.sqlite"), "--token", "t" * 24, "--port", "0"]
    app = "tests.money.test_prices_and_estimates:TASKS"
    # ``--policy`` sets the variable for the process; the test puts it back.
    monkeypatch.setenv("KEEL_POLICY", "")
    assert serve_main([*args, "--app", app, "--policy", path]) == 1
    err = capsys.readouterr().err
    assert err.startswith("keel serve: ") and said in err and err.count("\n") == 1


def test_a_spend_cap_refusal_from_a_paid_tool_stops_the_block_when_it_is_swallowed(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    client = FakeMessages([ScriptedTurn(content="x"), ScriptedTurn(content="y")])
    ran: list[str] = []

    @durable_tool(cost=0.30)
    def search(q: str) -> str:
        ran.append(q)
        return q

    @durable_tool
    def send(to: str) -> str:
        ran.append("sent " + to)
        return to

    with wrap_messages(client, store=store, spend_cap=0.50, run_id="r") as guarded:
        assert search("one") == "one"
        try:
            search("two")
        except Exception as refused:  # the usual line: let the model read the error
            assert isinstance(refused, BudgetExceeded)
        # The run has stopped: nothing later is sent, run or billed.
        with pytest.raises(BudgetExceeded):
            guarded.messages.create(model=SONNET_45, max_tokens=16, messages=HI)
        with pytest.raises(BudgetExceeded):
            send("sam")
    assert ran == ["one"]
    assert client.calls == []
    assert run_status(store, "r").charged_usd == pytest.approx(0.30)
    report = run_report(store, "r")
    assert report["status"] == "failed" and report["stopped_by_cap"] is True


class _TimesOut(FakeMessages):
    fail = True

    def create(self, **kwargs: Any) -> Any:
        if self.fail:
            raise TimeoutError("the read timed out")
        return super().create(**kwargs)


def test_a_failed_try_shows_its_estimate_and_the_id_that_voids_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    store = str(tmp_path / "s.sqlite")
    client = _TimesOut([ScriptedTurn(content="hi")])

    def call() -> None:
        with wrap_messages(client, store=store, spend_cap=0.5, run_id="r") as guarded:
            guarded.messages.create(model="claude-haiku-5-5", max_tokens=4000, messages=HI)

    with pytest.raises(TimeoutError):
        call()
    report = run_report(store, "r")
    tries = report["steps"][0]["attempts"]
    assert [one["outcome"] for one in tries] == ["error", "error", "error"]
    # The tries add up to the run's settled spend, each with the row that holds its charge.
    assert sum(one["charge_usd"] for one in tries) == pytest.approx(report["spend"]["settled_usd"])
    rows = [one["estimate_rows"] for one in tries]
    assert all(len(ids) == 1 for ids in rows) and len({ids[0] for ids in rows}) == 3
    text = keel.render_report(report)
    assert f"keel runs void-charge {rows[0][0]} --by NAME --note WHY" in text
    assert text.count("at Keel's estimate, as the call may have been billed") == 3
    assert keel_main(["traces", "r", "--store", store]) == 0
    assert f"spend:{rows[1][0]}" in capsys.readouterr().out
    # The id the report gives is the one the void takes.
    voided = void_billed_charge(store, rows[0][0], by="sam", note="the provider billed nothing")
    assert voided.cost_usd == pytest.approx(tries[0]["charge_usd"])
    # A later good start: the reply's try is charged the reply, not the failures before it.
    client.fail = False
    call()
    after = run_report(store, "r")["steps"][0]["attempts"]
    assert [one["outcome"] for one in after] == ["error", "error", "error", "done"]
    assert after[-1]["charge_usd"] < 0.0001 and "estimate_rows" not in after[-1]
    assert [one.get("estimate_rows") for one in after[:3]] == [None, rows[1], rows[2]]


async def _no_sleep(_seconds: float) -> None:
    return None


def test_a_guard_refuses_a_model_with_no_price_and_reserves_nothing(tmp_path: Path) -> None:
    def guard(**env: str) -> SpendGuard:
        return SpendGuard(
            SpendLedger(empty_store(tmp_path / "s.sqlite")),
            account_cap=100,
            spend_cap=100,
            max_output_tokens=1_000_000,
            env=env,
        )

    call = {"run_id": "r", "provider": "other", "input_tokens": 0}
    held = guard()
    with pytest.raises(UnknownPrice, match="gpt-9-new.*KEEL_PRICE_IN_PER_MTOK"):
        held.authorize(model="gpt-9-new", **call)  # type: ignore[arg-type]
    with pytest.raises(UnknownPrice), held.authorized(model="gpt-9-new", **call):  # type: ignore[arg-type]
        pytest.fail("the block ran")
    assert held.ledger.rows() == []
    # No model name is the one guess left: a million output tokens at $75.
    row = held.authorize(model="", **call)  # type: ignore[arg-type]
    assert held.ledger.total() == 75.0
    held.release(row)
    held.ledger.close()
    priced = guard(KEEL_PRICE_IN_PER_MTOK="1", KEEL_PRICE_OUT_PER_MTOK="2")
    priced.authorize(model="gpt-9-new", **call)  # type: ignore[arg-type]
    assert priced.ledger.total() == 2.0
    priced.ledger.close()


@pytest.mark.parametrize("model", ["gpt-9-new", "claude-haiku-5-5"])
def test_a_guard_built_by_hand_charges_the_prices_the_environment_sets(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "1")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "2")
    guard = SpendGuard(
        SpendLedger(":memory:"), account_cap=100, spend_cap=100, max_output_tokens=1000
    )
    row = guard.authorize(run_id="r", provider="other", model=model, input_tokens=1_000_000)
    assert guard.ledger.total() == pytest.approx(1.002)
    paid = guard.settle(row, model=model, input_tokens=1_000_000, output_tokens=500)
    assert paid == guard.ledger.total() == pytest.approx(1.001)
    guard.ledger.close()


def test_an_empty_env_given_in_code_does_not_read_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listed = rates_for("claude-haiku-5-5", 1000, {})
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "1000")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "2000")
    assert rates_for("claude-haiku-5-5", 1000, {}) == listed
    assert rates_for("claude-haiku-5-5", 1000) == (1000, 2000)


def test_a_price_given_in_code_wins_over_the_environments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "1000")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "2000")
    store = empty_store(tmp_path / "s.sqlite")
    with wrap_messages(
        FakeMessages([ScriptedTurn(content="hi")]),
        store=store,
        run_id="r",
        spend_cap=5,
        rates=(1, 2),
    ) as ai:
        ai.messages.create(
            model="gpt-9-new", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert 0 < run_status(store, "r").charged_usd < 0.001
