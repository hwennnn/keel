"""Provider calls are priced, retried, charged per request and closed."""

import asyncio
import contextlib
import contextvars
import dataclasses
import gc
import importlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
import types
import uuid
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Thread
from types import ModuleType, SimpleNamespace
from typing import Any

import anthropic
import httpx
import openai
import pytest
from tests.byo_messages import EXAMPLE_ANSWER, client_for, run_loop
from tests.byo_openai import client_for as openai_client_for
from tests.byo_openai import run_chat
from tests.left_by_0_1 import outcome_alone
from tests.race import Worker
from tests.support import empty_store, request_of, store_case

import keel
import keel.llm.step_bind as step_bind
import keel.wrappers.middleware as middleware
import keel.wrappers.store_layers as store_layers
from keel import App, FakeLLM, ScriptedTurn, Step, provider_client, run_status, wrap, wrap_model
from keel._clock import with_retry_clock
from keel.errors import BudgetExceeded, LeaseHeld, WrapError
from keel.llm.adapters import (
    anthropic_completion,
    openai_completion,
    openai_responses_completion,
    price_tokens,
)
from keel.llm.factory import live_complete
from keel.llm.fake import ScriptExhausted, chat_reply, messages_reply, responses_reply
from keel.llm.openai_models import GPT6_LUNA
from keel.llm.provider import (
    MissingProviderConfig,
    NetworkDisabled,
    SdkClient,
)
from keel.llm.retry import CallError, RetryPolicy, classify_failure
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall, ToolSpec
from keel.ops.holds import void_billed_charge
from keel.policy import Policy
from keel.runtime.drain import clear_drain
from keel.serve.app import Service
from keel.spend.guard import DEFAULT_MAX_OUTPUT_TOKENS, SpendGuard, estimate_input_tokens
from keel.spend.ledger import HoldLost, SpendLedger
from keel.spend.pricing import GPT5_MINI, HAIKU, SONNET, cost_usd
from keel.store.db import Store
from keel.store.idempotency import renew_until
from keel.wrappers.byo import plain, sdk_object, sdk_raw
from keel.wrappers.middleware import RetryLayer, cap, retry
from keel.wrappers.openai_loop import OpenAIModel
from keel.wrappers.sends import count_requests, sending, stop_watching, watch
from keel.wrappers.store_layers import checkpoint

# The real ``httpx`` clients, taken at import, before conftest's ``_no_http`` blocks them for
# each test: these tests send only through a ``MockTransport`` that counts what reached it.
_HTTPX_CLIENTS = (httpx.Client, httpx.AsyncClient)
MSG = [{"role": "user", "content": "hi"}]
KINDS = ["anthropic", "async_anthropic", "openai", "async_openai"]


@pytest.fixture
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """No backoff between tries, and the real ``httpx`` classes, which anthropic 0.x and openai
    1.x check ``http_client`` against."""

    made = RetryLayer.__init__

    def quick(self: RetryLayer, policy: RetryPolicy | None = None) -> None:
        made(self, policy)
        self._clock = SimpleNamespace(time=lambda: 0.0, sleep=lambda seconds: None)

    monkeypatch.setattr(RetryLayer, "__init__", quick)
    monkeypatch.setattr(httpx, "Client", _HTTPX_CLIENTS[0])
    monkeypatch.setattr(httpx, "AsyncClient", _HTTPX_CLIENTS[1])


def _lib(cls: type) -> tuple[ModuleType, Any, Any]:
    base = vars(importlib.import_module(cls.__module__.split(".")[0] + "._base_client"))
    if "httpx2" in base:
        lib = base["httpx2"]
        return lib, lib.Client, lib.AsyncClient
    return httpx, *_HTTPX_CLIENTS


def _client(kind: str, sent: list[Any], timeouts: list[Any] | None = None, **options: Any) -> Any:
    sdk = pytest.importorskip("anthropic" if kind.endswith("anthropic") else "openai")
    names = {"anthropic": "Anthropic", "async_anthropic": "AsyncAnthropic"}
    cls = getattr(sdk, {**names, "openai": "OpenAI", "async_openai": "AsyncOpenAI"}[kind])
    lib, client_cls, async_cls = _lib(cls)

    def handle(request: Any) -> Any:
        sent.append(request)
        if timeouts is not None:
            timeouts.append(request.extensions.get("timeout"))
        raise lib.ReadTimeout("read timed out", request=request)

    async def ahandle(request: Any) -> Any:
        return handle(request)

    if kind.startswith("async"):
        http = async_cls(transport=lib.MockTransport(ahandle))
    else:
        http = client_cls(transport=lib.MockTransport(handle))
    key = "sk-ant-test" if kind.endswith("anthropic") else "sk-test"
    return cls(api_key=key, http_client=http, **options)


def _call(kind: str, client: Any, store: str, run_id: str, **extra: Any) -> BaseException | None:
    on_messages = kind.endswith("anthropic")
    args: dict[str, Any] = {"model": "claude-haiku-4-5", "max_tokens": 100}
    if not on_messages:
        args = {"model": "gpt-5-mini", "max_completion_tokens": 100}
    args.update(messages=MSG, **extra)
    wrapper = {
        "anthropic": keel.wrap_messages,
        "async_anthropic": keel.wrap_async_messages,
        "openai": keel.wrap_openai,
        "async_openai": keel.wrap_async_openai,
    }[kind]
    opened = wrapper(client, store=store, spend_cap=50.0, run_id=run_id)

    def create(w: Any) -> Any:
        return (w.messages if on_messages else w.chat.completions).create(**args)

    async def go() -> None:
        async with opened as w:
            await create(w)

    try:
        if kind.startswith("async"):
            asyncio.run(go())
        else:
            with opened as w:
                create(w)
    except Exception as exc:
        return exc
    return None


def _charged(store: str, run_id: str) -> list[float]:
    with SpendLedger(store) as ledger:
        return [row.cost_usd for row in ledger.rows(run_id) if row.status == "settled"]


_RETRIES = [
    pytest.param({}, 3, id="default-retries"),
    pytest.param({"max_retries": 0}, 1, id="no-retries"),
]


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize(("options", "requests"), _RETRIES)
def test_openai_agents_charges_each_request(
    tmp_path: Path, options: dict[str, int], requests: int
) -> None:
    pytest.importorskip("agents")
    from agents import Agent, ModelSettings, set_tracing_disabled
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    from keel.integrations.openai_agents import guarded_model, run_agent

    set_tracing_disabled(True)
    sent: list[Any] = []
    sdk = _client("async_openai", sent, **options)
    inner = OpenAIChatCompletionsModel(model="gpt-5-mini", openai_client=sdk)
    store = empty_store(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="a", spend_cap=5.0) as model:
        agent = Agent(name="a", model=model, model_settings=ModelSettings(max_tokens=100))
        with pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error, however wrapped
            asyncio.run(run_agent(agent, "hi"))
    assert len(sent) == len(_charged(store, "a")) == requests


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize(("options", "requests"), _RETRIES)
def test_pydantic_ai_charges_each_request(
    tmp_path: Path, kind: str, options: dict[str, int], requests: int
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent

    from keel.integrations.pydantic_ai import guarded_model

    sent: list[Any] = []
    sdk = _client(f"async_{kind}", sent, **options)
    if kind == "openai":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        inner: Any = OpenAIChatModel("gpt-5.4-mini", provider=OpenAIProvider(openai_client=sdk))
    else:
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        inner = AnthropicModel("claude-haiku-4-5", provider=AnthropicProvider(anthropic_client=sdk))
    store = empty_store(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="p", spend_cap=5.0) as model:
        with pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error, however wrapped
            # ``asyncio.run`` closes its loop; ``run_sync`` leaves one open for the next test.
            asyncio.run(Agent(model).run("hi", model_settings={"max_tokens": 100}))
    assert len(sent) == len(_charged(store, "p")) == requests


@pytest.mark.usefixtures("_no_backoff")
def test_a_request_pydantic_ai_refuses_itself_is_not_charged(tmp_path: Path) -> None:
    pydantic_ai = pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model, guarded_tool

    def send(to: str) -> str:
        return "sent"

    sent: list[Any] = []
    provider = OpenAIProvider(openai_client=_client("async_openai", sent))
    store = empty_store(tmp_path / "k.sqlite")
    # Chat Completions takes tools for this model only with its reasoning off, and Pydantic AI
    # says so before it sends anything.
    inner = OpenAIChatModel("gpt-6-luna", provider=provider)
    with guarded_model(inner, store=store, run_id="p", spend_cap=5.0) as model:
        agent = pydantic_ai.Agent(model, tools=[guarded_tool(send, system="mail")])
        with pytest.raises(pydantic_ai.ModelRequestRejectedError):
            asyncio.run(agent.run("hi"))
    assert sent == []
    assert _charged(store, "p") == []


def _langchain_model(kind: str, sent: list[Any], options: dict[str, int]) -> Any:
    """A LangChain chat model that sends through a counted transport: the provider package's
    own (``ChatOpenAI``, ``ChatAnthropic``), or a model of the same shape, which holds an
    ``openai`` client and the ``chat.completions`` made from it."""

    if kind == "langchain_openai":
        chat = pytest.importorskip("langchain_openai").ChatOpenAI
        http = _client("openai", sent)._client
        return chat(model="gpt-5-mini", api_key="sk-test", http_client=http, **options)
    if kind == "langchain_anthropic":
        chat = pytest.importorskip("langchain_anthropic").ChatAnthropic
        made = chat(model="claude-haiku-4-5", api_key="sk-ant-test", max_tokens=100, **options)
        # ``ChatAnthropic`` builds its client on first use, from its own ``max_retries``.
        sdk = _client("anthropic", sent, max_retries=made.max_retries)
        made.__dict__["_client"] = sdk
        return made
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Shaped(BaseChatModel):
        model_name: str = "gpt-5-mini"
        max_retries: int | None = None
        root_client: Any = None
        client: Any = None

        @property
        def _llm_type(self) -> str:
            return "shaped"

        def _generate(self, messages: Any, stop: Any = None, **kwargs: Any) -> ChatResult:
            reply = self.client.create(
                model=self.model_name, messages=MSG, max_completion_tokens=100
            )
            text = reply.choices[0].message.content
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    sdk = _client("openai", sent, **options)
    return Shaped(root_client=sdk, client=sdk.chat.completions, **options)


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("kind", ["shaped", "langchain_openai", "langchain_anthropic"])
@pytest.mark.parametrize(("options", "requests"), _RETRIES)
def test_langgraph_charges_each_request(
    tmp_path: Path, kind: str, options: dict[str, int], requests: int
) -> None:
    pytest.importorskip("langchain_core")
    from keel.integrations.langgraph import guarded_model

    sent: list[Any] = []
    inner = _langchain_model(kind, sent, options)
    store = empty_store(tmp_path / "k.sqlite")
    with guarded_model(
        inner, store=store, run_id="g", spend_cap=5.0, max_output_tokens=100
    ) as model:
        with pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error, however wrapped
            model.invoke("hi")
    assert len(sent) == len(_charged(store, "g")) == requests
    # The caller's own model keeps the retries it was made with.
    assert inner.max_retries == options.get("max_retries", inner.max_retries)


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("options", "requests"), _RETRIES)
def test_each_request_sent_is_charged_once(
    kind: str, options: dict[str, int], requests: int, tmp_path: Path
) -> None:
    sent: list[Any] = []
    store = empty_store(tmp_path / "k.sqlite")
    assert _call(kind, _client(kind, sent, **options), store, "r") is not None
    assert len(sent) == len(_charged(store, "r")) == requests


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("kind", KINDS)
def test_with_options_on_the_wrapped_client_sets_the_tries_and_the_timeout(
    kind: str, tmp_path: Path
) -> None:
    sent: list[Any] = []
    timeouts: list[Any] = []
    store = empty_store(tmp_path / "k.sqlite")
    on_messages = kind.endswith("anthropic")
    args: dict[str, Any] = {"model": "claude-haiku-4-5", "max_tokens": 100, "messages": MSG}
    if not on_messages:
        args = {"model": "gpt-5-mini", "max_completion_tokens": 100, "messages": MSG}
    wrapper = getattr(
        keel, {"anthropic": "wrap_messages", "openai": "wrap_openai"}.get(kind, ""), None
    )
    if wrapper is None:
        wrapper = keel.wrap_async_messages if on_messages else keel.wrap_async_openai
    opened = wrapper(_client(kind, sent, timeouts), store=store, spend_cap=50.0, run_id="r")

    def create(client: Any) -> Any:
        view = client.with_options(timeout=7.5, max_retries=4)
        return (view.messages if on_messages else view.chat.completions).create(**args)

    async def go() -> None:
        async with opened as client:
            await create(client)

    with pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error
        if kind.startswith("async"):
            asyncio.run(go())
        else:
            with opened as client:
                create(client)
    # Five tries, each sent once and charged under the run, each with the view's timeout.
    assert len(sent) == len(_charged(store, "r")) == 5
    assert all(t is not None and t.get("read") == 7.5 for t in timeouts)


def test_a_long_anthropic_call_says_to_pass_a_timeout_and_then_goes_through(
    tmp_path: Path, _no_backoff: None
) -> None:
    sdk = pytest.importorskip("anthropic")
    lib, client_cls, _ = _lib(sdk.Anthropic)
    sent: list[Any] = []
    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    def handle(request: Any) -> Any:
        sent.append(request)
        return lib.Response(200, json=reply)

    client = sdk.Anthropic(
        api_key="sk-ant-test", http_client=client_cls(transport=lib.MockTransport(handle))
    )
    store = empty_store(tmp_path / "k.sqlite")
    asked: dict[str, Any] = {"model": "claude-haiku-4-5", "max_tokens": 128_000, "messages": MSG}
    with keel.wrap_messages(client, store=store, spend_cap=50.0, run_id="r") as wrapped:
        with pytest.raises(keel.TimeoutRequired, match=r"timeout=900.*max_tokens") as refused:
            wrapped.messages.create(**asked)
        # The SDK's own error is a ``ValueError``; code that caught that still does.
        assert isinstance(refused.value, ValueError)
        assert isinstance(refused.value, keel.KeelError)
        assert "max_tokens=128000" in str(refused.value)
        assert sent == [] and _charged(store, "r") == []
        assert wrapped.messages.create(**asked, timeout=900).content[0].text == "ok"
    assert len(sent) == len(_charged(store, "r")) == 1
    assert run_status(store, "r").status == "done"


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("kind", ["anthropic", "openai"])
def test_a_with_options_chain_keeps_its_retries_and_timeout(kind: str, tmp_path: Path) -> None:
    sent: list[Any] = []
    timeouts: list[Any] = []
    client = _client(kind, sent, timeouts).with_options(timeout=7.5, max_retries=4)
    store = empty_store(tmp_path / "k.sqlite")
    assert _call(kind, client, store, "r") is not None
    assert len(sent) == len(_charged(store, "r")) == 5
    assert all(t is not None and t.get("read") == 7.5 for t in timeouts)


@pytest.mark.usefixtures("_no_backoff")
def test_a_call_the_sdk_refuses_before_sending_is_released(tmp_path: Path) -> None:
    # anthropic refuses a non-streaming call that may take over 10 minutes before it sends.
    sdk = pytest.importorskip("anthropic")
    if not hasattr(sdk.Anthropic, "_calculate_nonstreaming_timeout"):
        pytest.skip("this anthropic version sends a long non-streaming call")
    sent: list[Any] = []
    store = empty_store(tmp_path / "k.sqlite")
    with keel.wrap_messages(
        _client("anthropic", sent), store=store, spend_cap=10.0, run_id="big"
    ) as w:
        for turn in range(3):
            with pytest.raises(ValueError, match="(?i)streaming"):
                w.messages.create(
                    model="claude-sonnet-4-5",
                    max_tokens=64000,
                    messages=[{"role": "user", "content": f"hi {turn}"}],
                )
    assert sent == []
    with SpendLedger(store) as ledger:
        assert ledger.total("big") == 0
        assert {row.status for row in ledger.rows("big")} == {"released"}


@pytest.mark.usefixtures("_no_backoff")
@pytest.mark.parametrize("kind", ["openai", "async_openai", "async_anthropic"])
def test_a_call_with_a_missing_argument_is_released(kind: str, tmp_path: Path) -> None:
    sent: list[Any] = []
    store = empty_store(tmp_path / "k.sqlite")
    assert isinstance(_call(kind, _client(kind, sent), store, "m", bogus=1), TypeError)
    assert sent == []
    assert _charged(store, "m") == []


@pytest.mark.usefixtures("_no_backoff")
def test_an_error_answer_is_not_charged_and_the_reply_is(tmp_path: Path) -> None:
    """A 429 the provider does not bill is retried and not charged; the reply settles once."""

    sdk = pytest.importorskip("anthropic")
    lib, client_cls, _async = _lib(sdk.Anthropic)
    sent: list[Any] = []
    message = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5"}
    message.update(content=[{"type": "text", "text": "hello"}], stop_reason="end_turn")
    message.update(stop_sequence=None, usage={"input_tokens": 10, "output_tokens": 5})

    def handle(request: Any) -> Any:
        sent.append(request)
        if len(sent) == 1:
            return lib.Response(429, json={"type": "error", "error": {"type": "rate_limit"}})
        return lib.Response(200, json=message)

    http = client_cls(transport=lib.MockTransport(handle))
    store = empty_store(tmp_path / "k.sqlite")
    with keel.wrap_messages(
        sdk.Anthropic(api_key="sk-ant-test", http_client=http),
        store=store,
        spend_cap=5.0,
        run_id="ok",
    ) as w:
        reply = w.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=MSG)
    assert reply.content[0].text == "hello"
    assert (len(sent), len(_charged(store, "ok"))) == (2, 1)


class _Raising:
    """A client of your own with no HTTP client Keel can hook; each call raises ``error()``."""

    def __init__(self, error: Callable[[], Exception]) -> None:
        self.messages = self
        self.error = error

    def create(self, **_kwargs: Any) -> Any:
        raise self.error()


class _ProviderBilled(Exception):
    """An error the provider answered and billed: it says what it cost (``billed_usd``)."""

    status_code = 500

    def __init__(self) -> None:
        super().__init__("upstream failed after generating; billed")
        self.billed_usd = 0.42


def _raise_through_wrap(store: str, run_id: str, error: Callable[[], Exception]) -> None:
    with keel.wrap_messages(_Raising(error), store=store, spend_cap=10.0, run_id=run_id) as w:
        with pytest.raises(type(error())):
            w.messages.create(model="claude-haiku-4-5", max_tokens=100, messages=MSG)


@pytest.mark.usefixtures("_no_backoff")
def test_a_client_with_no_http_client_is_judged_by_its_error(tmp_path: Path) -> None:
    """With no hook, a try that raised an error that proves nothing is charged."""

    store = empty_store(tmp_path / "k.sqlite")
    _raise_through_wrap(store, "f", lambda: ValueError("refused inside a client Keel cannot see"))
    assert len(_charged(store, "f")) == 1


@pytest.mark.usefixtures("_no_backoff")
def test_void_refuses_a_bill_the_provider_reported(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "k.sqlite")
    _raise_through_wrap(store, "p", _ProviderBilled)
    with SpendLedger(store) as ledger:
        rows, total = ledger.rows("p"), ledger.total("p")
    reported = [row for row in rows if row.cost_usd == pytest.approx(0.42)]
    assert len(reported) == 3
    for row in reported:
        with pytest.raises(ValueError, match="the provider reported"):
            void_billed_charge(store, row.id, by="ops", note="looked like a timeout")
    with SpendLedger(store) as ledger:
        assert ledger.total("p") == pytest.approx(total)


def test_void_refuses_a_call_s_own_charge(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "k.sqlite")
    with SpendLedger(store) as ledger:
        row = {"provider": "anthropic", "model": HAIKU, "input_tokens": 1, "output_tokens": 1}
        own = ledger.reserve(run_id="o", cost_usd=0.01, settled=True, step_key="o:plan", **row)
    with pytest.raises(ValueError, match="a call's own charge"):
        void_billed_charge(store, own, by="ops", note="mine")


def test_a_hook_found_untrusted_stays_untrusted_for_every_wrapper_of_the_client() -> None:
    def wrapper_of(http: httpx.Client) -> Any:
        return count_requests(SimpleNamespace(_client=http))

    http, other = (
        httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200)))
        for _ in range(2)
    )
    first = wrapper_of(http)
    assert first is not None and bool(first)
    # A try that answers with no request seen by the hook: the client sends some other way.
    _sends, token = watch()
    with sending(counted=first):
        pass
    stop_watching(token)
    assert not first
    again = wrapper_of(http)
    assert again is first and not again
    assert wrapper_of(other)
    http.close()
    other.close()


def _reserve(ledger: SpendLedger, **fields: Any) -> int:
    """``reserve_within`` with a one-cent default row of run ``job``; ``fields`` override it."""

    row: dict[str, Any] = {"account_cap": 10.0, "spend_cap": 10.0, "run_id": "job"}
    row.update(provider="openai", model="gpt-5-mini", input_tokens=1, output_tokens=1)
    return ledger.reserve_within(**{**row, "cost_usd": 0.01, **fields})


def _hold(ledger: SpendLedger, run_id: str, token: str, lease: float, **fields: Any) -> int:
    """A row of ``run_id`` that ``token`` holds on step ``plan``, or on ``step_key``."""

    held = {"step_key": f"{run_id}:plan", "owner_token": token, "lease_seconds": lease}
    return _reserve(ledger, run_id=run_id, **{**held, **fields})


_BILL = 0.02


def _settled_bills(store: str, run_id: str) -> list[tuple[str | None, float, bool]]:
    with SpendLedger(store) as ledger:
        return [
            (row.step_key, row.cost_usd, bool(row.late_billed))
            for row in ledger.rows(run_id)
            if row.status == "settled"
        ]


def test_workers_that_replay_one_reply_0_1_left_unsettled_charge_it_once(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "charge-twice")
    with SpendLedger(store) as ledger:
        row_id = _hold(ledger, run_id, "dead", 30, cost_usd=0.05)
    start = threading.Barrier(4)

    def replay() -> bool:
        with SpendLedger(store) as ledger:
            start.wait(10)
            return ledger.settle_stored(row_id, owner_token="dead", cost_usd=_BILL, tokens=(7, 3))

    assert sorted(worker.result() for worker in [Worker(replay) for _ in range(4)]) == [
        *(False, False, False),
        True,
    ]
    assert _settled_bills(store, run_id) == [(f"{run_id}:plan", _BILL, False)]


_NAMES = [f"s{index}" for index in range(6)]


def _run_six(store: str, run_id: str, model: Any) -> None:
    steps = tuple(Step(name) for name in _NAMES)
    result = keel.run(
        name="t", goal="g", steps=steps, store=store, run_id=run_id, model=model, call_cost=0.01
    )
    assert result.status == "done"


def _live_fake() -> Callable[[Any], str]:
    client = FakeLLM([ScriptedTurn("ok")], call_cost=0.01)
    return lambda step: live_complete(step.step, client=client)


@pytest.mark.parametrize(
    "model",
    [lambda: FakeLLM(dict.fromkeys(_NAMES, "ok"), call_cost=0.01), _live_fake],
    ids=["client", "live_complete"],
)
def test_model_calls_open_no_connection_a_function_run_does_not(
    tmp_path: Path, backend: str, model: Callable[[], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "conns")
    _run_six(store, f"{run_id}-warm", lambda step: "ok")  # creates the store and its catalog
    opened: list[str] = []
    for cls in (Store, SpendLedger):
        original = cls.__init__

        def counting(self, *args, _original=original, _name=cls.__name__, **kwargs) -> None:
            opened.append(_name)
            _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", counting)

    _run_six(store, f"{run_id}-function", lambda step: "ok")
    function_run = list(opened)
    opened.clear()
    _run_six(store, f"{run_id}-calls", model())

    assert opened == function_run
    assert run_status(store, f"{run_id}-calls").settled == len(_NAMES)


_TRIAGE = (Step("classify", prompt="Routine or not?"), Step("summary", prompt="Summarise."))


def _triage(store: str, run_id: str, model: FakeLLM, **extra: Any) -> Any:
    goal = "Triage the renewal."
    return keel.run(
        name="triage", goal=goal, steps=_TRIAGE, store=store, run_id=run_id, model=model, **extra
    )


@pytest.mark.parametrize("price", [0.0, 0.02], ids=["free", "priced"])
def test_a_dict_answers_each_step_by_name_and_costs_its_call_cost(
    tmp_path: Path, backend: str, price: float
) -> None:
    store, run_id = store_case(tmp_path, backend, f"by-name-{price}")
    model = FakeLLM(
        {"classify": "routine", "summary": ScriptedTurn(content="Renew as is.")}, call_cost=price
    )

    # The run's own call_cost prices a function, never a client.
    result = _triage(store, run_id, model, call_cost=0.01)

    assert result.outputs == {"classify": {"text": "routine"}, "summary": {"text": "Renew as is."}}
    assert result.charged_usd == pytest.approx(2 * price)
    with SpendLedger(store) as ledger:
        rows = [row for row in ledger.rows(run_id) if row.status != "released"]
    assert {row.model for row in rows} == {"fake"}
    assert [row.cost_usd for row in rows] == [price, price]
    assert all(row.output_tokens > 0 for row in rows)


def test_a_dict_names_the_step_it_has_no_reply_for(tmp_path: Path) -> None:
    model = FakeLLM({"classify": "routine"})
    with pytest.raises(ScriptExhausted, match="no reply for step 'summary'"):
        _triage(str(tmp_path / "missing.sqlite"), "missing", model)
    with pytest.raises(ScriptExhausted, match="keyed by step name"):
        asyncio.run(model.complete(_request(text="hello")))


def test_fake_answers_from_the_transcript_not_from_a_counter() -> None:
    llm = FakeLLM(
        [
            ScriptedTurn(tool_calls=(ToolCall("a", "get_contact", '{"contact_id": "c_1"}'),)),
            ScriptedTurn(content="Hi Dana."),
        ]
    )
    first = _request(text="go")
    assert asyncio.run(llm.complete(first)).tool_calls[0].call_id == "a"
    assert asyncio.run(llm.complete(first)).tool_calls[0].call_id == "a"
    second = CompletionRequest(
        messages=[
            *first.messages,
            Message(role="assistant", tool_calls=[ToolCall("a", "get_contact", "{}")]),
            Message(role="tool", content="{}", tool_call_id="a"),
        ]
    )
    final = asyncio.run(llm.complete(second))
    assert (final.content, final.tool_calls) == ("Hi Dana.", [])
    # Replies report token usage, and a fake is free.
    assert final.input_tokens is not None and final.input_tokens > 0
    assert final.output_tokens is not None and final.output_tokens > 0
    assert (final.priced_usd, llm.model) == (0, "fake")
    # One turn past the script raises.
    done = CompletionRequest(messages=[*second.messages, Message("assistant", "Hi Dana.")])
    with pytest.raises(ScriptExhausted):
        asyncio.run(llm.complete(done))


# claude-opus-4-1 output is $75 per million tokens: 30000 tokens is $2.25.
_LIVE_COST = 30_000 * 75 / 1_000_000


class _Priced:
    provider = "anthropic"
    model = "claude-opus-4-1"

    def __init__(self, *, max_output_tokens: int = 1024) -> None:
        self.settings = type("Settings", (), {"max_output_tokens": max_output_tokens})()
        self.calls = 0

    async def complete(self, request: Any) -> Completion:
        del request
        self.calls += 1
        return Completion(content="billed", input_tokens=0, output_tokens=30_000)


def _live(priced: _Priced) -> Callable[[], str]:
    return lambda: live_complete("Email Dana", client=priced)


def _run_reply(path: str, body: Callable[[], str], *, spend_cap: float = 10, run_id: str = "run"):
    task = {"name": "note", "goal": "Email Dana", "steps": (Step("draft"),), "tools": ()}
    app = App(**task, spend_cap=spend_cap, store=path, model=lambda step: body(), call_cost=0.01)
    app.run(run_id)
    return run_status(path, run_id, spend_cap=spend_cap)


def _ledger_env(ledger: Path, run_id: str) -> dict[str, str]:
    caps = {"KEEL_SPEND_CAP": "10", "KEEL_ACCOUNT_CAP": "10"}
    return {"KEEL_LEDGER_PATH": str(ledger), "KEEL_RUN_ID": run_id, **caps}


def _ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> Path:
    ledger = tmp_path / f"{name}.sqlite"
    for key, value in _ledger_env(ledger, name).items():
        monkeypatch.setenv(key, value)
    return ledger


def _unused(ledger: Path, run_id: str) -> bool:
    return not ledger.is_file() or run_status(str(ledger), run_id, spend_cap=10).settled == 0


def _ledger_charge(ledger: Path, run_id: str) -> float:
    return run_status(str(ledger), run_id, spend_cap=10).charged_usd


def _in_thread(call: Callable[[], str]) -> str:
    return Worker(call).result()


def _in_pool(call: Callable[[], str]) -> str:
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(call).result()


def _via_to_thread(call: Callable[[], str]) -> str:
    async def go() -> str:
        return await asyncio.to_thread(call)

    return asyncio.run(go())


def _copied_context_and_to_thread(call: Callable[[], str]) -> str:
    ctx = contextvars.copy_context()
    return _in_thread(lambda: ctx.run(call)) + _via_to_thread(call)


def _nested_pools(call: Callable[[], str]) -> str:
    with ThreadPoolExecutor(max_workers=1) as outer, ThreadPoolExecutor(max_workers=1) as inner:
        return outer.submit(lambda: inner.submit(call).result()).result()


_MARK: contextvars.ContextVar[int] = contextvars.ContextVar("keel_mark", default=0)


def _mapped(call: Callable[[], str]) -> str:
    _MARK.set(9)

    def work(_prompt: str) -> str:
        assert _MARK.get() == 9
        return call()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return "".join(pool.map(work, ["Email Dana"]))


def _as_completed(call: Callable[[], str]) -> str:
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(call) for _ in range(2)]
        return "".join(item.result() for item in as_completed(futures))


class _KeptPool(ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        return super().submit(fn, *args, **kwargs)


def _subclass_pool(call: Callable[[], str]) -> str:
    with _KeptPool(max_workers=1) as pool:
        return pool.submit(call).result()


def _layered_submit(call: Callable[[], str]) -> str:
    original = ThreadPoolExecutor.submit

    def layered(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        return original(self, fn, *args, **kwargs)

    ThreadPoolExecutor.submit = layered  # type: ignore[method-assign]
    try:
        return _in_pool(call)
    finally:
        ThreadPoolExecutor.submit = original  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("body", "calls"),
    [
        pytest.param(lambda call: " ".join(call() for _ in range(3)), 3, id="three-calls"),
        pytest.param(_in_thread, 1, id="raw-thread"),
        pytest.param(_in_pool, 1, id="pool"),
        pytest.param(_copied_context_and_to_thread, 2, id="copy-context-and-to-thread"),
        pytest.param(_nested_pools, 1, id="nested-submit"),
        pytest.param(_mapped, 1, id="map"),
        pytest.param(_as_completed, 2, id="as-completed"),
        pytest.param(_subclass_pool, 1, id="pool-subclass"),
        pytest.param(_layered_submit, 1, id="later-submit-wrapper"),
    ],
)
def test_live_calls_inside_reply_charge_the_step(
    tmp_path: Path, body: Callable[[Callable[[], str]], str], calls: int
) -> None:
    """Each call settles at its usage, not at the step's flat $0.01 estimate."""

    path, priced = str(tmp_path / "task.sqlite"), _Priced()
    status = _run_reply(path, lambda: body(_live(priced)))
    assert priced.calls == status.settled == calls
    assert status.charged_usd == pytest.approx(_LIVE_COST * calls)
    assert status.over_cap is False
    with SpendLedger(path) as ledger:
        rows = ledger.rows("run")
    settled = [r for r in rows if r.status == "settled"]
    assert [(r.output_tokens, r.cost_usd) for r in settled] == [
        (30_000, pytest.approx(_LIVE_COST))
    ] * calls
    # Each asks the same, so the names count up from 1 behind one hash.
    names = sorted(str(r.step_key).rpartition(":") for r in settled)
    assert {name[0].rpartition(":")[0] for name in names} == {"run:draft:live"}
    assert [name[2] for name in names] == [str(n) for n in range(1, calls + 1)]
    assert [row.cost_usd for row in rows if row.status == "released"] == [0]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(lambda call: call(), id="direct"),
        pytest.param(_in_thread, id="raw-thread"),
        pytest.param(_via_to_thread, id="to-thread"),
    ],
)
def test_an_estimate_over_the_cap_is_refused_before_the_call(
    tmp_path: Path, body: Callable[[Callable[[], str]], str]
) -> None:
    path = str(tmp_path / "refuse.sqlite")
    priced = _Priced(max_output_tokens=200_000)
    with pytest.raises(BudgetExceeded):
        _run_reply(path, lambda: body(_live(priced)), spend_cap=0.50)
    status = run_status(path, "run", spend_cap=0.50)
    assert (priced.calls, status.settled, status.charged_usd) == (0, 0, 0)


def test_usage_over_the_cap_is_kept_and_stops_the_reply(tmp_path: Path) -> None:
    path = str(tmp_path / "stop.sqlite")
    priced = _Priced()
    with pytest.raises(BudgetExceeded):
        _run_reply(path, lambda: _live(priced)() + _live(priced)(), spend_cap=1.00)
    status = run_status(path, "run", spend_cap=1.00)
    assert (priced.calls, status.over_cap) == (1, True)
    assert status.charged_usd == pytest.approx(_LIVE_COST)


@pytest.mark.parametrize("in_loop", [False, True], ids=["plain-script", "running-loop"])
def test_a_plain_script_records_the_call_on_its_ledger(tmp_path: Path, in_loop: bool) -> None:
    """Outside run, the row is on KEEL_LEDGER_PATH, not the home file; from inside a running
    loop the call is made on a worker thread."""

    ledger = tmp_path / "plain.sqlite"
    env = _ledger_env(ledger, "plain-1")
    priced = _Priced()

    async def inside() -> str:
        return live_complete("Email Dana", env=env, client=priced)

    said = asyncio.run(inside()) if in_loop else live_complete("Email Dana", env=env, client=priced)
    assert said == "billed"
    status = run_status(str(ledger), "plain-1", spend_cap=10)
    assert (priced.calls, status.settled) == (1, 1)
    assert status.charged_usd == pytest.approx(_LIVE_COST)


def test_a_call_past_the_default_spend_cap_is_stored_and_refused(tmp_path: Path) -> None:
    ledger = tmp_path / "over.sqlite"
    env = {"KEEL_LEDGER_PATH": str(ledger), "KEEL_RUN_ID": "plain-over"}
    priced = _Priced()
    for _ in range(2):
        with pytest.raises(BudgetExceeded):
            live_complete("Email Dana", env=env, client=priced)
    status = run_status(str(ledger), "plain-over", spend_cap=1)
    assert (priced.calls, status.settled, status.over_cap) == (1, 1, True)
    assert status.charged_usd == pytest.approx(_LIVE_COST)


def test_concurrent_runs_and_a_call_beside_them_each_charge_their_own_ledger(
    tmp_path: Path,
) -> None:
    path, ledger = str(tmp_path / "both.sqlite"), tmp_path / "beside.sqlite"
    gate = Barrier(3)
    left, right, beside = _Priced(), _Priced(), _Priced()

    def after_gate(call: Callable[[], str]) -> Callable[[], str]:
        def body() -> str:
            gate.wait(timeout=5)
            return call()

        return body

    def other() -> str:
        gate.wait(timeout=5)
        return live_complete("Email Dana", env=_ledger_env(ledger, "beside"), client=beside)

    runs = [
        Worker(lambda: _run_reply(path, after_gate(_live(left)), run_id="run-left")),
        Worker(lambda: _run_reply(path, after_gate(_live(right)), run_id="run-right")),
    ]
    outside = Worker(other)
    for worker in runs:
        assert worker.result().charged_usd == pytest.approx(_LIVE_COST)
    assert outside.result() == "billed"
    assert left.calls == right.calls == beside.calls == 1
    assert _ledger_charge(ledger, "beside") == pytest.approx(_LIVE_COST)


def test_the_thread_hook_is_installed_once() -> None:
    step_bind.install_thread_hook()
    init = threading.Thread.__init__
    bootstrap = threading.Thread._bootstrap_inner  # type: ignore[attr-defined]
    step_bind.install_thread_hook()
    assert threading.Thread.__init__ is init
    assert threading.Thread._bootstrap_inner is bootstrap  # type: ignore[attr-defined]
    assert step_bind.inherits()
    # Only thread pools bind the submitter's step; a process pool's submit is left alone.
    assert getattr(ThreadPoolExecutor.submit, "_keel_thread_hook", False)
    assert not getattr(ProcessPoolExecutor.submit, "_keel_thread_hook", False)


@pytest.mark.parametrize("flag", ["0", "false", "no", "off", "Off"])
def test_disabling_the_thread_hook_refuses_the_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    monkeypatch.setenv("KEEL_THREAD_HOOK", flag)
    path = str(tmp_path / "hook-off.sqlite")
    priced = _Priced()
    with pytest.raises(RuntimeError, match="did not inherit"):
        _run_reply(path, lambda: _in_thread(_live(priced)))
    assert priced.calls == 0
    assert run_status(path, "run", spend_cap=10).charged_usd == 0


@contextmanager
def _thread_methods(init: Any, boot: Any) -> Iterator[None]:
    saved_init = threading.Thread.__init__
    saved_boot = threading.Thread._bootstrap_inner  # type: ignore[attr-defined]
    threading.Thread.__init__ = init  # type: ignore[method-assign]
    threading.Thread._bootstrap_inner = boot  # type: ignore[attr-defined]
    try:
        step_bind.install_thread_hook()
        yield
    finally:
        threading.Thread.__init__ = saved_init  # type: ignore[method-assign]
        threading.Thread._bootstrap_inner = saved_boot  # type: ignore[attr-defined]
        step_bind._INHERIT = step_bind.bootstrap_usable(saved_boot)
        step_bind.install_thread_hook()


def test_a_prepatched_thread_still_inherits_the_step(tmp_path: Path) -> None:
    seen: list[str] = []
    saved_init = threading.Thread.__init__
    saved_boot = threading.Thread._bootstrap_inner  # type: ignore[attr-defined]

    def pre_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append("init")
        return saved_init(self, *args, **kwargs)

    def pre_boot(self):  # type: ignore[no-untyped-def]
        seen.append("boot")
        return saved_boot(self)

    with _thread_methods(pre_init, pre_boot):
        priced = _Priced()
        status = _run_reply(str(tmp_path / "pre.sqlite"), lambda: _in_thread(_live(priced)))
        assert {"init", "boot"} <= set(seen)
        assert priced.calls == 1
        assert status.charged_usd == pytest.approx(_LIVE_COST)


def test_a_non_function_bootstrap_is_left_alone() -> None:
    assert step_bind.bootstrap_usable(lambda self: None)
    assert not step_bind.bootstrap_usable(None)
    assert not step_bind.bootstrap_usable(len)
    saved_init = threading.Thread.__init__
    sentinel = object()

    def plain_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return saved_init(self, *args, **kwargs)

    with _thread_methods(plain_init, sentinel):
        assert threading.Thread._bootstrap_inner is sentinel  # type: ignore[attr-defined]
        assert step_bind._INHERIT is False


def _late_thread(call: Callable[[], str]) -> tuple[Callable[[], Worker], threading.Event]:
    """A thread the reply starts and leaves running; it calls once ``go`` is set."""

    started, go = threading.Event(), threading.Event()

    def late() -> str:
        started.set()
        assert go.wait(timeout=5)
        return call()

    def start() -> Worker:
        worker = Worker(late)
        assert started.wait(timeout=5)
        return worker

    return start, go


def _refused_after_settle(late: Worker) -> None:
    late.join()
    assert isinstance(late.raised, RuntimeError) and "settled" in str(late.raised)


def test_a_daemon_after_preview_does_not_call_the_provider(tmp_path: Path) -> None:
    priced = _Priced()
    start, go = _late_thread(_live(priced))
    started: list[Worker] = []

    status = _run_reply(str(tmp_path / "late.sqlite"), lambda: started.append(start()) or "noted")
    go.set()
    _refused_after_settle(started[0])

    assert (priced.calls, status.settled) == (0, 1)
    assert status.charged_usd == pytest.approx(0.01)


def test_a_pool_created_before_preview_charges_the_submitting_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submit time binds the step, even when the workers already exist."""

    ledger = _ledger(monkeypatch, tmp_path, "pool-before")
    priced = _Priced()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: None).result()
        path = str(tmp_path / "task.sqlite")
        status = _run_reply(path, lambda: pool.submit(_live(priced)).result())
    assert priced.calls == 1
    assert status.charged_usd == pytest.approx(_LIVE_COST)
    assert _unused(ledger, "pool-before")


def test_a_reused_pool_follows_the_submitter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _ledger(monkeypatch, tmp_path, "pool-reuse")
    path = str(tmp_path / "task.sqlite")
    first, later, capped = _Priced(), _Priced(), _Priced(max_output_tokens=200_000)
    pools: list[ThreadPoolExecutor] = []

    def on_pool(priced: _Priced) -> Callable[[], str]:
        return lambda: pools[0].submit(_live(priced)).result()

    def reply() -> str:
        pools.append(ThreadPoolExecutor(max_workers=1))
        return on_pool(first)()

    assert _run_reply(path, reply, run_id="run-a").charged_usd == pytest.approx(_LIVE_COST)
    try:
        assert on_pool(later)() == "billed"
        assert later.calls == 1
        assert _ledger_charge(ledger, "pool-reuse") == pytest.approx(_LIVE_COST)
        status = _run_reply(path, on_pool(first), run_id="run-b")
        assert status.charged_usd == pytest.approx(_LIVE_COST)
        with pytest.raises(BudgetExceeded):
            _run_reply(path, on_pool(capped), spend_cap=0.50, run_id="run-c")
        assert capped.calls == 0
        assert run_status(path, "run-c", spend_cap=0.50).charged_usd == 0
    finally:
        pools[0].shutdown(wait=True)


def test_hook_off_a_worker_born_in_a_step_cannot_spend_once_the_step_settled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hook_off_worker_born_in_a_step(tmp_path, monkeypatch)


def _hook_off_worker_born_in_a_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the hook off a raw thread inside the step is refused, and neither a pool worker nor
    a thread born in the step can spend after it settles, or inside a later run."""

    monkeypatch.setenv("KEEL_THREAD_HOOK", "off")
    ledger = _ledger(monkeypatch, tmp_path, "hook-off")
    path = str(tmp_path / "task.sqlite")
    priced = _Priced()
    start, go = _late_thread(_live(priced))
    born: list[Any] = []
    refused: list[RuntimeError] = []

    def reply() -> str:
        with pytest.raises(RuntimeError, match="did not inherit"):
            _in_thread(_live(priced))
        pool = ThreadPoolExecutor(max_workers=1)
        pool.submit(lambda: None).result()
        born.extend([pool, start()])
        return "noted"

    def second() -> str:
        try:
            born[0].submit(_live(priced)).result()
        except RuntimeError as exc:
            refused.append(exc)
        return "noted"

    first = _run_reply(path, reply, run_id="1")
    pool, late = born
    go.set()
    try:
        _refused_after_settle(late)
        with pytest.raises(RuntimeError, match="settled"):
            pool.submit(_live(priced)).result()
        later = _run_reply(path, second, run_id="2")
    finally:
        pool.shutdown(wait=True)
    assert len(refused) == 1 and "settled" in str(refused[0])
    assert priced.calls == 0
    assert first.charged_usd == later.charged_usd == pytest.approx(0.01)
    assert _unused(ledger, "hook-off")


_PROCESS_POOL_CASE = """
import operator, os, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import keel.llm.step_bind as step_bind
from keel import App, Step, run_status
from keel.llm.factory import live_complete
from keel.llm.types import Completion

class Priced:
    provider, model = "anthropic", "claude-opus-4-1"
    settings = type("Settings", (), {"max_output_tokens": 1024})()
    async def complete(self, request):
        return Completion(content="billed", input_tokens=0, output_tokens=30000)

def ledger_env(ledger, run_id):
    caps = {"KEEL_SPEND_CAP": "10", "KEEL_ACCOUNT_CAP": "10"}
    os.environ.update(KEEL_LEDGER_PATH=ledger, KEEL_RUN_ID=run_id, **caps)

def job(ledger, run_id):
    ledger_env(ledger, run_id)
    return live_complete("Email Dana", client=Priced())

def main():
    method, store, ledger, run = sys.argv[1:5]
    ledger_env(ledger, run)
    context = get_context(method)
    step_bind.install_thread_hook()
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        assert pool.submit(operator.add, 1, 1).result() == 2
    box = {}

    def reply(step):
        pool = ProcessPoolExecutor(max_workers=1, mp_context=context)
        try:
            box["text"] = pool.submit(job, ledger, run).result()
            return box["text"]
        except RuntimeError as exc:
            box["error"] = str(exc)
            return "noted"
        finally:
            pool.shutdown(wait=True)

    App(name="note", goal="Email Dana", steps=(Step("draft"),), spend_cap=10, store=store,
        model=reply, call_cost=0.01).run("run-" + method)
    parent = run_status(store, "run-" + method, spend_cap=10)
    assert abs(parent.charged_usd - 0.01) < 1e-9, (method, parent.charged_usd)
    if method == "fork":
        assert "forked" in box.get("error", ""), box
        if os.path.isfile(ledger):
            assert run_status(ledger, run, spend_cap=10).settled == 0
    else:
        assert box.get("text") == "billed", box
        side = run_status(ledger, run, spend_cap=10)
        assert abs(side.charged_usd - 2.25) < 1e-6, (method, side.charged_usd)

if __name__ == "__main__":
    main()
"""


def test_a_process_pool_does_not_charge_the_parent(tmp_path: Path) -> None:
    """fork refuses the copied step. spawn and forkserver use the plain ledger. Under every
    start method a process pool still takes a plain job once Keel's thread hook is in."""

    import multiprocessing as mp

    script = tmp_path / "pool_case.py"
    script.write_text(_PROCESS_POOL_CASE)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2] / "src"), env.get("PYTHONPATH", "")]
    )
    for method in ("fork", "spawn", "forkserver"):
        if method not in mp.get_all_start_methods():
            continue
        case = tmp_path / method
        case.mkdir()
        files = [str(case / "task.sqlite"), str(case / "ledger.sqlite"), f"proc-{method}"]
        proc = subprocess.run(
            [sys.executable, str(script), method, *files],
            cwd=case,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if method == "forkserver" and proc.returncode != 0:
            lowered = (proc.stderr + proc.stdout).lower()
            if "not implemented" in lowered or "unavailable" in lowered:
                continue
        assert proc.returncode == 0, proc.stdout + proc.stderr


def test_to_thread_after_settle_uses_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _ledger(monkeypatch, tmp_path, "to-thread-late")
    priced, later = _Priced(), _Priced()
    pool = ThreadPoolExecutor(max_workers=1)
    loop = asyncio.new_event_loop()
    loop.set_default_executor(pool)

    def on_loop(priced: _Priced) -> str:
        return loop.run_until_complete(asyncio.to_thread(_live(priced)))

    try:
        status = _run_reply(str(tmp_path / "task.sqlite"), lambda: on_loop(priced))
        assert on_loop(later) == "billed"
    finally:
        # loop.close shuts down its default executor. Detach the pool first so that shutdown
        # is the one below, after the assertions.
        loop._default_executor = None  # type: ignore[attr-defined]
        loop.close()
        pool.shutdown(wait=True)
    assert priced.calls == later.calls == 1
    assert status.charged_usd == pytest.approx(_LIVE_COST)
    assert _ledger_charge(ledger, "to-thread-late") == pytest.approx(_LIVE_COST)


def _rerun_with_thread_inherit_context(tmp_path: Path, test: str) -> None:
    if getattr(sys.flags, "thread_inherit_context", 0):
        return
    flags = ["-X", "thread_inherit_context=1", "-m", "pytest", f"{__file__}::{test}", "-q"]
    flags += ["--tb=short", "-p", "no:cacheprovider", "--basetemp"]
    proc = subprocess.run(
        [sys.executable, *flags, str(tmp_path / "inherit-context")],
        cwd=str(Path(__file__).resolve().parents[2]),
        # ``-n`` in there would run the test in a worker, which has no ``-X`` and starts it again.
        env={k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _passed_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, hook: str) -> None:
    if hook == "off":
        monkeypatch.setenv("KEEL_THREAD_HOOK", "off")
    else:
        monkeypatch.delenv("KEEL_THREAD_HOOK", raising=False)
    child_var: contextvars.ContextVar[str] = contextvars.ContextVar("keel_child", default="")
    user_ctx = contextvars.copy_context()
    priced = _Priced()
    box: dict[str, Any] = {}

    def reply() -> str:
        def work() -> None:
            child_var.set("child")
            try:
                box["text"] = _live(priced)()
            except Exception as exc:
                box["error"] = exc

        thread = Thread(target=work, context=user_ctx)  # type: ignore[call-arg]
        thread.start()
        thread.join()
        return box.get("text", "noted")

    status = _run_reply(str(tmp_path / f"ctx-{hook}.sqlite"), reply)

    assert user_ctx.run(child_var.get) == "child"
    assert user_ctx.run(step_bind.current) is None
    if hook == "on":
        assert box.get("text") == "billed" and "error" not in box
        assert priced.calls == 1
        assert status.charged_usd == pytest.approx(_LIVE_COST)
    else:
        assert isinstance(box.get("error"), RuntimeError)
        assert "did not inherit" in str(box["error"])
        assert priced.calls == 0
        assert status.charged_usd == pytest.approx(0.01)


@pytest.mark.skipif(sys.version_info < (3, 14), reason="Thread(context=) is 3.14")
def test_a_passed_thread_context_is_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rerun_with_thread_inherit_context(tmp_path, "test_a_passed_thread_context_is_not_written")
    _passed_context(tmp_path, monkeypatch, hook="on")
    _passed_context(tmp_path, monkeypatch, hook="off")


@pytest.mark.skipif(sys.version_info < (3, 14), reason="thread_inherit_context is 3.14")
def test_hook_off_with_thread_inherit_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rerun_with_thread_inherit_context(tmp_path, "test_hook_off_with_thread_inherit_context")
    if getattr(sys.flags, "thread_inherit_context", 0):
        _hook_off_worker_born_in_a_step(tmp_path, monkeypatch)


def _raised_thread_clears_the_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_THREAD_HOOK", raising=False)
    ledger = _ledger(monkeypatch, tmp_path, "raise-thread")
    later = _Priced()
    child_var: contextvars.ContextVar[str] = contextvars.ContextVar("keel_raised", default="")
    user_ctx = contextvars.copy_context()
    raised: list[BaseException | None] = []

    def reply() -> str:
        def work() -> None:
            child_var.set("child")
            raise RuntimeError("boom")

        thread = Thread(target=work, context=user_ctx)  # type: ignore[call-arg]
        thread.start()
        thread.join()
        return "noted"

    previous = threading.excepthook
    threading.excepthook = lambda args: raised.append(args.exc_value)
    try:
        status = _run_reply(str(tmp_path / "task.sqlite"), reply)
    finally:
        threading.excepthook = previous

    assert isinstance(raised[0], RuntimeError)
    assert user_ctx.run(child_var.get) == "child"
    assert user_ctx.run(step_bind.current) is None
    assert user_ctx.run(_live(later)) == "billed"
    assert later.calls == 1
    assert status.charged_usd == pytest.approx(0.01)
    assert _ledger_charge(ledger, "raise-thread") == pytest.approx(_LIVE_COST)


def _raised_pool_job_does_not_keep_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KEEL_THREAD_HOOK", raising=False)
    ledger = _ledger(monkeypatch, tmp_path, "raise-pool")
    later = _Priced()
    child_var: contextvars.ContextVar[str] = contextvars.ContextVar("keel_pool_raised", default="")
    seen: list[str] = []
    pool = ThreadPoolExecutor(max_workers=1)

    def job() -> None:
        child_var.set("child")
        seen.append(child_var.get())
        raise RuntimeError("boom")

    def reply() -> str:
        with pytest.raises(RuntimeError, match="boom"):
            pool.submit(job).result()
        return "noted"

    try:
        status = _run_reply(str(tmp_path / "task.sqlite"), reply)
        assert seen == ["child"]
        assert pool.submit(_live(later)).result() == "billed"
    finally:
        pool.shutdown(wait=True)
    assert later.calls == 1
    assert status.charged_usd == pytest.approx(0.01)
    assert _ledger_charge(ledger, "raise-pool") == pytest.approx(_LIVE_COST)


def test_a_raised_pool_job_uses_the_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A raising pool job is bound when it is submitted, not by bootstrap, so the next submit
    outside the step writes the plain ledger."""

    _raised_pool_job_does_not_keep_the_step(tmp_path, monkeypatch)


@pytest.mark.skipif(sys.version_info < (3, 14), reason="Thread(context=) is 3.14")
def test_a_raised_target_still_clears_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rerun_with_thread_inherit_context(tmp_path, "test_a_raised_target_still_clears_the_step")
    root = tmp_path / f"inherit-{getattr(sys.flags, 'thread_inherit_context', 0)}"
    (root / "pool").mkdir(parents=True)
    _raised_thread_clears_the_context(root, monkeypatch)
    _raised_pool_job_does_not_keep_the_step(root / "pool", monkeypatch)


def test_a_key_without_network_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("KEEL_ALLOW_NETWORK", raising=False)
    with pytest.raises(NetworkDisabled, match="KEEL_ALLOW_NETWORK=1"):
        provider_client()
    with pytest.raises(NetworkDisabled, match="KEEL_ALLOW_NETWORK=1"):
        provider_client(env={"ANTHROPIC_API_KEY": "sk-test"})
    allowed = provider_client({"ANTHROPIC_API_KEY": "sk-test", "KEEL_ALLOW_NETWORK": "1"})
    assert allowed.provider == "anthropic"


def test_chat_request_keeps_tool_calls_and_their_ids() -> None:
    spec = ToolSpec(
        name="get_contact",
        description="Look up a contact.",
        parameters={"type": "object", "properties": {"contact_id": {"type": "string"}}},
    )
    call = ToolCall("call_1", "get_contact", '{"contact_id": "c_1"}')
    request = CompletionRequest(
        messages=[
            Message(role="system", content="Be careful."),
            Message(role="user", content="Draft an intro."),
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", content='{"ok": true}', tool_call_id="call_1"),
        ],
        tools=[spec],
    )
    body = keel.llm.provider.build_chat_request(request, model="some-model")
    assert (body["model"], body["tool_choice"]) == ("some-model", "auto")
    assert body["tools"][0]["function"]["name"] == "get_contact"
    assistant = body["messages"][2]
    assert assistant["content"] is None
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"contact_id": "c_1"}'
    assert body["messages"][3]["tool_call_id"] == "call_1"


_OK = Completion(content="ok", input_tokens=2, output_tokens=1)


def _openai_reply(content: str | None = "pong", *, calls: Any = None, **usage: int) -> Any:
    message = SimpleNamespace(content=content, tool_calls=calls)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(**usage), model=GPT5_MINI)


def _anthropic_reply(text: str = "pong", **usage: Any) -> Any:
    """A reply shaped like an Anthropic message; with no ``usage`` it has no usage at all."""

    content = [SimpleNamespace(type="text", text=text)]
    reply = SimpleNamespace(content=content, stop_reason="end_turn", model=HAIKU)
    if usage:
        reply.usage = SimpleNamespace(**usage)
    return reply


class _Model:
    """A model of your own. Each call plays the next of ``outcomes``, and the last one again once
    they run out: a reply, an error to raise, or a function that returns the reply."""

    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self, *outcomes: Any, delay: float = 0.0) -> None:
        self.outcomes = list(outcomes) or [_OK]
        self.delay = delay
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        del request
        self.calls += 1
        outcome = self.outcomes[min(self.calls, len(self.outcomes)) - 1]
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            outcome = outcome()
        return dataclasses.replace(outcome)


class _Rising:
    """Each call reports a distinct price, ``0.1 * calls``, and ``calls`` input tokens."""

    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self) -> None:
        self.calls = 0
        self.prices: list[float] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        del request
        self.calls += 1
        self.prices.append(0.1 * self.calls)
        return Completion(
            content="ok", input_tokens=self.calls, output_tokens=1, priced_usd=self.prices[-1]
        )


class _Kill(BaseException):
    """A process death. It is not an Exception, so the hold stays reserved."""


def _request(step: str | None = None, *, text: str = "hi") -> CompletionRequest:
    return CompletionRequest(messages=[Message(role="user", content=text)], step=step)


def _expire(ledger: SpendLedger) -> None:
    ledger._conn.execute("UPDATE spend SET lease_expires_at = '0' WHERE status = 'reserved'")


def _settled_rows(ledger: SpendLedger, run_id: str) -> list[Any]:
    return [row for row in ledger.rows(run_id) if row.status == "settled" and not row.late_billed]


def _layered(model: Any, store: Path, run_id: str, *layers: Any) -> Any:
    chain = [cap(1, run_id=run_id), *layers]
    return wrap_model(model, middleware=chain, spend_cap=1, store=store, run_id=run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "settles_at"),
    [
        pytest.param(Completion("free", input_tokens=0, output_tokens=0), 0.0, id="explicit-zero"),
        pytest.param(Completion("no usage"), None, id="missing-usage"),
        pytest.param(Completion("half", input_tokens=None, output_tokens=0), None, id="half-usage"),
        pytest.param(Completion("zero", priced_usd=0.0), None, id="unmeasured-zero-price"),
        pytest.param(Completion("unmarked", priced_usd=0.40), None, id="unmeasured-price"),
        pytest.param(
            Completion("measured", priced_usd=0.40, price_measured=True), 0.40, id="measured"
        ),
    ],
)
async def test_an_explicit_zero_settles_at_zero_and_missing_usage_uses_the_estimate(
    tmp_path: Path, reply: Completion, settles_at: float | None
) -> None:
    request = _request()
    estimate = cost_usd("gpt-5-mini", estimate_input_tokens(request), DEFAULT_MAX_OUTPUT_TOKENS)
    assert estimate > 0 and estimate != pytest.approx(0.40)
    with wrap(_Model(reply), spend_cap=1, store=tmp_path / "s.sqlite", run_id="job") as wrapped:
        await wrapped.complete(request)
        (row,) = [row for row in wrapped.guard.ledger.rows("job") if row.status == "settled"]
    assert row.cost_usd == pytest.approx(estimate if settles_at is None else settles_at)


class _Probe:
    def __init__(self, name: str, seen: list[str]) -> None:
        self.name = name
        self.seen = seen

    async def __call__(self, request: CompletionRequest, nxt: Any) -> Completion:
        self.seen.append(f"enter {self.name}")
        result = await nxt(request)
        self.seen.append(f"leave {self.name}")
        return result


def test_the_list_is_outside_in(tmp_path: Path) -> None:
    seen: list[str] = []
    layers = [_Probe(name, seen) for name in ("cap", "retry", "trace")]
    model = _Model(lambda: seen.append("model") or _OK)

    asyncio.run(wrap_model(model, middleware=layers, spend_cap=None).complete(_request()))

    entered = ["enter cap", "enter retry", "enter trace"]
    assert seen == [*entered, "model", "leave trace", "leave retry", "leave cap"]
    with wrap(_Model(), spend_cap=1, store=tmp_path / "order.sqlite") as preset:
        assert [layer.name for layer in preset._layers] == ["cap", "retry", "checkpoint", "trace"]


def test_wrap_requires_a_spend_cap_and_only_wrap_model_can_omit_it(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    model = _Model()
    with pytest.raises(TypeError, match="spend_cap"):
        wrap(model, store=tmp_path / "x.sqlite")
    with pytest.raises(TypeError, match="store"):
        wrap(model, spend_cap=1)
    with pytest.raises(WrapError, match="requires a spend cap") as omitted:
        wrap(model, spend_cap=None, store=tmp_path / "x.sqlite")
    assert "spend_cap=None" in str(omitted.value)
    with pytest.raises(WrapError, match="spend_cap=None"):
        wrap_model(model)
    with pytest.raises(WrapError, match="greater than 0"):
        wrap(model, spend_cap=0, store=tmp_path / "x.sqlite")
    with caplog.at_level(logging.WARNING, logger="keel.wrappers.middleware"):
        bare = wrap_model(model, spend_cap=None)
    assert "cap is off" in caplog.text
    assert asyncio.run(bare.complete(_request())).content == "ok"


@pytest.mark.asyncio
async def test_a_wrapped_fake_refuses_before_the_call_when_the_cap_is_full(tmp_path: Path) -> None:
    model = _Model()
    with wrap(model, spend_cap=0.0000001, store=tmp_path / "cap.sqlite", run_id="cap") as wrapped:
        with pytest.raises(BudgetExceeded, match=r"exceeds spend_cap \$0\.0000001\b"):
            await wrapped.complete(_request())
        assert model.calls == 0
        assert wrapped.guard.ledger.total("cap") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "tries", "status"),
    [
        pytest.param(CallError("down", status=500, kind="server"), 3, "settled", id="recovers"),
        pytest.param(CallError("still down", status=503, kind="server"), 2, "released", id="stops"),
    ],
)
async def test_a_retry_reuses_one_reservation_and_a_retry_that_stops_leaves_no_hold(
    tmp_path: Path, first: CallError, tries: int, status: str
) -> None:
    model = _Model(first, _OK) if status == "settled" else _Model(first)
    retrying = retry(RetryPolicy(max_attempts=tries, base_delay=0))
    with _layered(model, tmp_path / "retry.sqlite", "again", retrying) as wrapped:
        if status == "settled":
            assert (await wrapped.complete(_request())).content == "ok"
        else:
            with pytest.raises(CallError, match="still down"):
                await wrapped.complete(_request())
        assert model.calls == 2
        assert [row.status for row in wrapped.guard.ledger.rows("again")] == [status]
        assert (wrapped.guard.ledger.total("again") > 0) is (status == "settled")


@pytest.mark.asyncio
async def test_the_retry_wait_doubles_and_is_never_shorter_than_retry_after(
    tmp_path: Path,
) -> None:
    slept: list[float] = []
    clock = SimpleNamespace(time=lambda: sum(slept), sleep=slept.append)
    slow = [CallError("slow down", status=429, retry_after=None) for _ in range(2)]
    model = _Model(*slow, CallError("slow down", status=429, retry_after=7.0), _OK)
    retrying = with_retry_clock(retry(RetryPolicy(max_attempts=4, base_delay=0.5)), clock)
    with _layered(model, tmp_path / "waits.sqlite", "waits", retrying) as wrapped:
        assert (await wrapped.complete(_request())).content == "ok"
        assert slept == [0.5, 1.0, 7.0]


@pytest.mark.asyncio
async def test_a_crash_mid_call_charges_the_estimate_and_frees_the_step(tmp_path: Path) -> None:
    # The call may have reached the provider, so its estimate stays counted.
    model = _Model(RuntimeError("connection reset mid-call"))
    with _layered(model, tmp_path / "crash.sqlite", "crash") as wrapped:
        with pytest.raises(RuntimeError, match="mid-call"):
            await wrapped.complete(_request())
        rows = wrapped.guard.ledger.rows("crash")
        # A call with no step is charged at its estimate on a row named by its reservation,
        # which an operator can void.
        assert [(row.status, row.step_key) for row in rows] == [
            ("released", None),
            ("settled", f"loose:{rows[0].id}#est#billed"),
        ]
        assert wrapped.guard.ledger.total("crash") == rows[1].cost_usd > 0


@pytest.mark.asyncio
async def test_a_disallowed_provider_is_refused_before_a_reservation(tmp_path: Path) -> None:
    model = _Model()
    path = tmp_path / "policy.sqlite"
    Store(path).close()
    policy = Policy(spend_cap=5, providers=frozenset({"anthropic"}))
    with wrap(model, spend_cap=5, store=path, policy=policy, run_id="nope") as wrapped:
        with pytest.raises(keel.errors.PolicyError, match="not allowed") as raised:
            await wrapped.complete(_request())
        assert "before a reservation" in str(raised.value)
        assert model.calls == 0
        assert wrapped.guard.ledger.rows("nope") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_id", "second_calls"),
    [pytest.param(None, 1, id="own-run-ids"), pytest.param("job", 0, id="same-run-id")],
)
async def test_a_second_wrap_replays_a_step_only_under_the_same_run_id(
    tmp_path: Path, run_id: str | None, second_calls: int
) -> None:
    store = tmp_path / "shared.sqlite"
    named = {} if run_id is None else {"run_id": run_id}
    first_model, second_model = _Model(), _Model()
    with (
        wrap(first_model, spend_cap=1, store=store, **named) as first,
        wrap(second_model, spend_cap=1, store=store, **named) as second,
    ):
        await first.complete(_request("plan"))
        await second.complete(_request("plan"))
        assert (first_model.calls, second_model.calls) == (1, second_calls)
        assert (first.run_id != second.run_id) is (run_id is None)


def _kill(self: SpendLedger, row_id: int, **kwargs: object) -> None:
    raise _Kill()


@pytest.mark.asyncio
@pytest.mark.parametrize("settled", [True, False])
async def test_a_checkpoint_stored_for_another_request_is_not_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settled: bool
) -> None:
    store = tmp_path / "shared.sqlite"
    first_model, second_model = _Model(), _Model()
    asked = CompletionRequest(messages=[Message("user", "hi")], step="0", request_hash="a")
    other = CompletionRequest(messages=[Message("user", "bye")], step="0", request_hash="b")
    with (
        wrap(first_model, spend_cap=1, store=store, run_id="job") as first,
        wrap(second_model, spend_cap=1, store=store, run_id="job") as second,
    ):
        with monkeypatch.context() as patch:
            if not settled:
                # The first worker dies between its checkpoint and its settle.
                patch.setattr(SpendLedger, "settle", _kill)
            try:
                await first.complete(asked)
            except _Kill:
                _expire(second.guard.ledger)
        # The checkpoint was stored after this caller looked for it.
        with pytest.raises(keel.errors.StepMismatch):
            await second.complete(other)
        assert (first_model.calls, second_model.calls) == (1, 0)
        rows = second.guard.ledger.rows("job")
    # The stored call is billed once, at its own usage, either way.
    assert [(row.status, row.input_tokens, row.output_tokens) for row in rows] == [
        ("settled", 2, 1)
    ]


def test_a_checkpoint_layer_without_a_store_names_the_argument() -> None:
    with pytest.raises(WrapError, match="checkpoint needs a store") as raised:
        wrap_model(_Model(), middleware=[checkpoint(), cap(1)], spend_cap=1)
    assert "store=" in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "input_tokens"),
    [
        pytest.param(_openai_reply(prompt_tokens=4, completion_tokens=1), 4, id="openai"),
        pytest.param(
            _anthropic_reply(
                input_tokens=5,
                output_tokens=2,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            5,
            id="anthropic",
        ),
    ],
)
async def test_a_callable_returning_a_provider_response_is_adapted_without_the_sdk(
    tmp_path: Path, response: Any, input_tokens: int
) -> None:
    with _layered(lambda request: response, tmp_path / "adapt.sqlite", "adapt") as wrapped:
        completion = await wrapped.complete(_request())
        assert (completion.content, completion.input_tokens) == ("pong", input_tokens)
        (row,) = wrapped.guard.ledger.rows("adapt")
        assert (row.status, row.input_tokens) == ("settled", input_tokens)


@pytest.mark.asyncio
async def test_a_crashed_hold_is_reclaimed_instead_of_counted_twice(tmp_path: Path) -> None:
    model = _Model(_Kill("worker died"), Completion("back", input_tokens=1, output_tokens=1))
    store = tmp_path / "crash.sqlite"
    with wrap(model, spend_cap=1, store=store, run_id="job", lease_seconds=30) as wrapped:
        with pytest.raises(_Kill):
            await wrapped.complete(_request("plan"))
        (held,) = wrapped.guard.ledger.rows("job")
        assert (held.status, held.step_key) == ("reserved", "job:plan")
        with pytest.raises(LeaseHeld, match="is held by another process"):
            await wrapped.complete(_request("plan"))
        assert [row.id for row in wrapped.guard.ledger.rows("job")] == [held.id]
        _expire(wrapped.guard.ledger)
        assert (await wrapped.complete(_request("plan"))).content == "back"
        assert model.calls == 2
        rows = wrapped.guard.ledger.rows("job")
        assert [(row.id, row.status) for row in rows] == [(held.id, "settled")]


@pytest.mark.asyncio
async def test_retry_backoff_lets_another_task_run(tmp_path: Path) -> None:
    finished: list[float] = []
    retried: list[float] = []

    async def other() -> None:
        await asyncio.sleep(0.05)
        finished.append(asyncio.get_running_loop().time())

    def back() -> Completion:
        retried.append(asyncio.get_running_loop().time())
        return _OK

    task = asyncio.create_task(other())
    model = _Model(CallError("later", status=503, kind="server", retry_after=0.4), back)
    retrying = retry(RetryPolicy(max_attempts=2, base_delay=0))
    with _layered(model, tmp_path / "wait.sqlite", "wait", retrying) as wrapped:
        assert (await wrapped.complete(_request())).content == "ok"
        await task
    # The other task finished while the retry waited out retry_after.
    assert finished[0] < retried[0]


def _settle_fails(self: SpendLedger, row_id: int, **kwargs: object) -> None:
    raise RuntimeError("disk")


def _second_price_fails(model: str, incoming: int, outgoing: int, rates: Any = None) -> float:
    if getattr(_second_price_fails, "priced", False):
        raise ValueError("no rate")
    _second_price_fails.priced = True  # type: ignore[attr-defined]
    return price_tokens(model, incoming, outgoing, rates)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner", "name", "broken", "error"),
    [
        pytest.param(SpendLedger, "settle", _settle_fails, "disk", id="settle-error"),
        pytest.param(middleware, "price_tokens", _second_price_fails, "no rate", id="no-rate"),
    ],
)
async def test_a_settle_error_after_completion_keeps_the_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner: Any, name: str, broken: Any, error: str
) -> None:
    monkeypatch.setattr(owner, name, broken)
    monkeypatch.setattr(_second_price_fails, "priced", False, raising=False)
    with wrap(_Model(), spend_cap=5, store=tmp_path / "s.sqlite", run_id="job") as wrapped:
        with pytest.raises(Exception, match=error):
            await wrapped.complete(_request())
        row = wrapped.guard.ledger.rows("job")[0]
        assert row.status == "reserved" and row.cost_usd > 0
        assert wrapped.guard.ledger.total("job") == pytest.approx(row.cost_usd)


def test_a_billed_failure_needs_no_second_write_to_keep_the_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = SpendLedger(tmp_path / "extra.sqlite")
    row_id = _reserve(ledger)
    real_settle = ledger.settle

    def boom(row: int, **kwargs: object) -> None:
        if row != row_id:
            raise RuntimeError("disk")
        real_settle(row, **kwargs)

    monkeypatch.setattr(ledger, "settle", boom)
    bound = {
        middleware._ledger: ledger,
        middleware._row: row_id,
        middleware._spend_cap: 10.0,
        middleware._account: 10.0,
        middleware._provider_cap: None,
    }
    tokens = [(var, var.set(value)) for var, value in bound.items()]
    try:
        assert middleware._note_billed(0.02, RuntimeError("billed")) is True
        by_id = {row.id: row for row in ledger.rows()}
        (extra,) = [row for key, row in by_id.items() if key != row_id]
        assert (extra.status, extra.cost_usd) == ("settled", pytest.approx(0.02))
        assert (by_id[row_id].status, by_id[row_id].cost_usd) == ("reserved", pytest.approx(0.01))
        assert ledger.total("job") == pytest.approx(0.03)
    finally:
        for var, token in tokens:
            var.reset(token)
        ledger.close()


def _stored_lease(ledger: SpendLedger, row_id: int) -> float:
    query = "SELECT lease_expires_at FROM spend WHERE id = ?"
    return float(ledger._conn.execute(query, (row_id,)).fetchone()[0])


def test_a_zero_lease_is_already_due(tmp_path: Path) -> None:
    """Fifty passes. Text rounding must not keep a zero lease inside the cap."""

    for index in range(50):
        with SpendLedger(tmp_path / f"zero-{index}.sqlite") as ledger:
            row_id = _hold(ledger, "job", "owner", 0, cost_usd=0.30)
            assert ledger.total("job") == 0
            assert ledger.claim(row_id, "job:plan", "next", 0) is True


def test_a_subsecond_lease_is_fractional_and_stays_owned(tmp_path: Path, backend: str) -> None:
    """An integer SQLite clock, or Postgres float4, would make a
    0.3s lease due at the next second."""

    store, run_id = store_case(tmp_path, backend, "subsecond")
    clock = {"t": 0.0}
    with SpendLedger(store, clock=lambda: clock["t"]) as ledger:
        clock["t"] = 1_700_000_000.8
        key = f"{run_id}:plan"
        row_id = _hold(ledger, run_id, "owner", 0.3, account_cap=1e9)
        assert _stored_lease(ledger, row_id) == pytest.approx(1_700_000_001.1)
        clock["t"] = 1_700_000_001.0
        assert ledger.claim(row_id, key, "other", 0.3) is False
        assert ledger.renew_hold(row_id, "owner", 0.3) is True
        clock["t"] = 1_700_000_001.0 + 0.3 + 0.01
        # The other holder takes the expired row first. This owner then cannot renew it.
        assert ledger.claim(row_id, key, "other", 0.3) is True
        assert ledger.renew_hold(row_id, "owner", 0.3) is False


class _Holds:
    provider = "openai"
    model = "gpt-5-mini"

    def __init__(self, clock: dict[str, float]) -> None:
        self.clock = clock
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        del request
        self.calls += 1
        self.clock["t"] = 1_700_000_001.0
        self.started.set()
        await self.release.wait()
        return Completion(content="done", input_tokens=1, output_tokens=1)


@pytest.mark.asyncio
async def test_a_live_lease_is_renewed_so_a_second_wrap_cannot_settle_it(tmp_path: Path) -> None:
    path = tmp_path / "renew.sqlite"
    clock = {"t": 1_700_000_000.8}
    original, other = _Holds(clock), _Model()
    with (
        wrap(original, spend_cap=5, store=path, run_id="job", lease_seconds=0.3) as first,
        wrap(other, spend_cap=5, store=path, run_id="job", lease_seconds=0.3) as second,
    ):
        first.guard.ledger._clock = lambda: clock["t"]
        second.guard.ledger._clock = lambda: clock["t"]
        task = asyncio.create_task(first.complete(_request("plan")))
        await original.started.wait()
        with pytest.raises(LeaseHeld, match="KEEL_RUN_ID"):
            await second.complete(_request("plan"))
        original.release.set()
        assert (await task).content == "done"
        assert (original.calls, other.calls) == (1, 0)
        assert [row.status for row in first.guard.ledger.rows("job")] == ["settled"]


def test_a_renew_that_does_not_extend_does_not_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SpendLedger, "renew_hold", lambda self, row_id, token, lease: False)
    store = tmp_path / "stuck.sqlite"
    with wrap(_Model(), spend_cap=5, store=store, run_id="job", lease_seconds=30) as wrapped:
        with pytest.raises(HoldLost):
            asyncio.run(wrapped.complete(_request("plan")))
        rows = wrapped.guard.ledger.rows("job")
        assert rows
        # The model was not called, so nothing is charged and the step is free again.
        assert [(row.step_key, row.status) for row in rows] == [("job:plan", "released")]


def test_a_renew_error_gives_up_after_three_tries() -> None:
    waits = iter(range(1, 100))
    stop = SimpleNamespace(wait=lambda timeout: next(waits) > 5, set=lambda: None)

    def renew() -> bool:
        raise RuntimeError("locked")

    lost = threading.Event()
    renew_until(stop, renew, lost, 0.1)
    assert lost.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "rows"),
    [
        pytest.param(
            "lease_expires_at = '1'", [("job:plan", "settled", False)], id="expired-unclaimed"
        ),
        pytest.param(
            "owner_token = 'other'",
            [("job:plan", "reserved", False), ("job:plan#late", "settled", True)],
            id="reclaimed",
        ),
        pytest.param(
            "status = 'settled', owner_token = 'other'",
            [("job:plan", "settled", False), ("job:plan#late", "settled", True)],
            id="settled-by-another",
        ),
    ],
)
async def test_a_hold_lost_during_the_call_is_billed_apart_and_one_nobody_took_is_kept(
    tmp_path: Path, change: str, rows: list[tuple[str, str, bool]]
) -> None:
    ledgers: list[SpendLedger] = []

    def lose_the_hold() -> Completion:
        ledgers[0]._conn.execute(f"UPDATE spend SET {change} WHERE status = 'reserved'")
        return Completion(content="ok", input_tokens=1, output_tokens=1)

    store = tmp_path / "lost.sqlite"
    model = _Model(lose_the_hold)
    with wrap(model, spend_cap=5, store=store, run_id="job", lease_seconds=30) as wrapped:
        ledgers.append(wrapped.guard.ledger)
        if len(rows) == 1:
            assert (await wrapped.complete(_request("plan"))).content == "ok"
        else:
            with pytest.raises(HoldLost):
                await wrapped.complete(_request("plan"))
            with Store(store) as db:
                assert db.fetchone("SELECT key FROM idempotency WHERE key = 'job:plan'") is None
        found = wrapped.guard.ledger.rows("job")
        assert [(row.step_key, row.status, row.late_billed) for row in found] == rows


@pytest.mark.asyncio
async def test_cancellation_releases_the_hold(tmp_path: Path) -> None:
    model = _Model(asyncio.CancelledError(), Completion("after", input_tokens=1, output_tokens=1))
    store = tmp_path / "cancel.sqlite"
    with wrap(model, spend_cap=5, store=store, run_id="job", lease_seconds=30) as wrapped:
        with pytest.raises(asyncio.CancelledError):
            await wrapped.complete(_request("plan"))
        assert wrapped.guard.ledger.rows("job")[0].status == "released"
        assert (await wrapped.complete(_request("plan"))).content == "after"
        assert model.calls == 2


@pytest.mark.asyncio
async def test_step_less_calls_reserve_independently(tmp_path: Path) -> None:
    model = _Model(delay=0.02)
    with wrap(model, spend_cap=10, store=tmp_path / "plain.sqlite", run_id="job") as wrapped:
        results = await asyncio.gather(*(wrapped.complete(_request()) for _ in range(4)))
        assert [item.content for item in results] == ["ok"] * 4
        assert model.calls == 4
        rows = wrapped.guard.ledger.rows("job")
        assert len(rows) == 4
        assert {row.status for row in rows} == {"settled"}
        assert all(row.step_key in (None, "") for row in rows)


class _Boom(BaseException):
    pass


@contextmanager
def _killed(where: str) -> Iterator[None]:
    """The worker dies ``before_checkpoint``, ``after_settle``, or ``after_checkpoint``: with
    the reply stored and the row not settled, as a worker of Keel 0.1 could."""

    with pytest.MonkeyPatch.context() as patch:
        real_save = store_layers._save_checkpoint

        def boom() -> None:
            raise _Boom(where)

        def die(*args: Any, **kwargs: Any) -> None:
            if where == "after_settle":
                real_save(*args, **kwargs)
            boom()

        if where == "after_checkpoint":
            outcome_alone(patch, boom)
        else:
            patch.setattr(store_layers, "_save_checkpoint", die)
        with pytest.raises(_Boom):
            yield


def _wrap_gap(model: Any, path: Path) -> Any:
    return wrap(model, spend_cap=1, store=path, run_id="gap", lease_seconds=30)


def _reserved(ledger: SpendLedger) -> tuple[int, str]:
    query = "SELECT id, owner_token FROM spend WHERE status = 'reserved'"
    row = ledger._conn.execute(query).fetchone()
    return int(row["id"]), str(row["owner_token"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("where", "calls", "paid"),
    [
        pytest.param("after_checkpoint", 1, 0, id="between-checkpoint-and-settle"),
        pytest.param("before_checkpoint", 2, 1, id="before-checkpoint"),
        pytest.param("after_settle", 1, 0, id="after-settle"),
    ],
)
async def test_a_wrapped_turn_killed_anywhere_is_billed_once_for_the_call_it_kept(
    tmp_path: Path, where: str, calls: int, paid: int
) -> None:
    """A stored checkpoint is the provider's result, so the resume settles it once; with none,
    the resume calls again and only that call is billed."""

    model = _Rising()
    with _wrap_gap(model, tmp_path / "gap.sqlite") as wrapped:
        ledger = wrapped.guard.ledger
        with _killed(where):
            await wrapped.complete(_request("draft"))
        assert model.calls == 1
        if where == "after_settle":
            assert len(_settled_rows(ledger, "gap")) == 1
        else:
            assert [row.status for row in ledger.rows("gap")] == ["reserved"]

        _expire(ledger)
        assert (await wrapped.complete(_request("draft"))).content == "ok"
        assert model.calls == calls
        (settled,) = _settled_rows(ledger, "gap")
        assert (settled.input_tokens, settled.output_tokens) == (paid + 1, 1)
        assert settled.cost_usd == pytest.approx(model.prices[paid])
        assert ledger.total("gap") == pytest.approx(model.prices[paid])


@pytest.mark.asyncio
async def test_a_late_bill_is_the_charge_so_resume_does_not_settle_again(tmp_path: Path) -> None:
    model = _Rising()
    with _wrap_gap(model, tmp_path / "late.sqlite") as wrapped:
        with _killed("after_checkpoint"):
            await wrapped.complete(_request("draft"))
        ledger = wrapped.guard.ledger
        row_id, token = _reserved(ledger)
        assert ledger.settle_late(row_id, owner_token=token, cost_usd=model.prices[0])
        await wrapped.complete(_request("draft"))
        assert model.calls == 1
        (settled,) = [item for item in ledger.rows("gap") if item.status == "settled"]
        assert settled.late_billed
        assert settled.cost_usd == pytest.approx(model.prices[0])
        assert ledger.total("gap") == pytest.approx(model.prices[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("late_billed", [True, False], ids=["late-billed", "reserved-after-lookup"])
async def test_a_row_already_on_the_step_stops_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late_billed: bool
) -> None:
    """A late bill with no checkpoint is not settled again; a row reserved after the hold
    lookup is a live hold, retryable, and not a finished charge."""

    path = tmp_path / "gap.sqlite"
    with SpendLedger(path) as ledger:
        row = _hold(ledger, "gap", "other", 30, step_key="gap:draft", cost_usd=0.1)
    if late_billed:
        with SpendLedger(path) as other:  # a ledger that holds no fence for the row
            assert other.settle_late(row, owner_token="other", cost_usd=0.1)
    else:
        monkeypatch.setattr(SpendLedger, "reserved", lambda self, run_id, step_key: None)
    model = _Rising()
    with _wrap_gap(model, path) as wrapped:
        error, match = (
            (WrapError, "already charged")
            if late_billed
            else (LeaseHeld, "is held by another process")
        )
        with pytest.raises(error, match=match):
            await wrapped.complete(_request("draft"))
        assert model.calls == 0
        if late_billed:
            assert wrapped.guard.ledger.total("gap") == pytest.approx(0.1)
        else:
            assert [row.status for row in wrapped.guard.ledger.rows("gap")] == ["reserved"]


@pytest.mark.asyncio
async def test_a_stale_owner_cannot_settle_a_checkpointed_charge(tmp_path: Path) -> None:
    model = _Rising()
    path = tmp_path / "fence.sqlite"
    with _wrap_gap(model, path) as wrapped:
        with _killed("after_checkpoint"):
            await wrapped.complete(_request("draft"))
        ledger = wrapped.guard.ledger
        row_id, old_token = _reserved(ledger)
        stale = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 9}
        _expire(ledger)
        with SpendLedger(path) as thief:
            assert thief.claim(row_id, "gap:draft", "thief", 30)
            assert ledger.renew_hold(row_id, old_token, 30) is False
            with pytest.raises(HoldLost):
                ledger.settle(row_id, owner_token=old_token, **stale)

            _expire(ledger)
            await wrapped.complete(_request("draft"))
            assert model.calls == 1
            (settled,) = _settled_rows(ledger, "gap")
            assert settled.cost_usd == pytest.approx(model.prices[0])
            assert ledger.total("gap") == pytest.approx(model.prices[0])
            assert thief.renew_hold(row_id, "thief", 30) is False
            with pytest.raises(HoldLost):
                thief.settle(row_id, owner_token="thief", **stale)


@pytest.mark.asyncio
async def test_an_expired_unnamed_hold_does_not_block_the_account_cap(tmp_path: Path) -> None:
    path = tmp_path / "strand.sqlite"
    Store(path).close()
    policy = Policy(spend_cap=10, account_cap=0.003)
    crashing = _Model(_Boom("gone"))
    with wrap(crashing, spend_cap=10, store=path, policy=policy, lease_seconds=30) as crashed:
        with pytest.raises(_Boom):
            await crashed.complete(_request("plan"))
        _expire(crashed.guard.ledger)
        assert crashed.guard.ledger.total() == 0
        later = _Model()
        with wrap(later, spend_cap=10, store=path, policy=policy, lease_seconds=30) as resumed:
            assert (await resumed.complete(_request("other"))).content == "ok"
            assert later.calls == 1


def test_openai_cap_ignores_anthropic_spend(tmp_path: Path) -> None:
    with SpendLedger(tmp_path / "spend.sqlite") as ledger:
        row = {"provider": "anthropic", "model": HAIKU, "input_tokens": 1, "output_tokens": 1}
        ledger.reserve(run_id="old", cost_usd=100, **row)
        guard = SpendGuard(
            ledger, account_cap=1000, spend_cap=1000, max_output_tokens=10_000_000, openai_cap=40
        )
        for _ in range(2):
            guard.authorize(run_id="oa", provider="openai", model=GPT5_MINI, input_tokens=0)
        with pytest.raises(BudgetExceeded, match="KEEL_OPENAI_CAP"):
            guard.authorize(run_id="oa", provider="openai", model=GPT5_MINI, input_tokens=0)
        assert ledger.total(provider="openai") == pytest.approx(40)
        assert ledger.total(provider="anthropic") == pytest.approx(100)


def _reserve_provider(ledger: SpendLedger, provider: str, *, cost: float, cap: float) -> int:
    caps = {"account_cap": 100, "spend_cap": 100, "provider_cap": cap}
    return _reserve(ledger, run_id="capped", provider=provider, model="m", cost_usd=cost, **caps)


@pytest.mark.parametrize(
    ("provider", "named"),
    [("openai", "KEEL_OPENAI_CAP"), ("anthropic", "provider_caps.anthropic")],
)
def test_a_provider_cap_refusal_names_where_that_cap_is_set(
    tmp_path: Path, provider: str, named: str
) -> None:
    with SpendLedger(tmp_path / f"{provider}.sqlite") as ledger:
        with pytest.raises(BudgetExceeded) as refused:
            _reserve_provider(ledger, provider, cost=2, cap=1)
    message = str(refused.value)
    assert message.startswith(f"{provider} spend ")
    assert f"exceeds {named} $1.00" in message
    if provider != "openai":
        assert "OPENAI" not in message


def test_openai_cap_is_inside_the_same_transaction(tmp_path: Path) -> None:
    path = tmp_path / "race.sqlite"
    SpendLedger(path).close()

    def attempt(_index: int) -> str:
        with SpendLedger(path) as ledger:
            try:
                _reserve_provider(ledger, "openai", cost=1, cap=3)
            except BudgetExceeded:
                return "over"
            return "ok"

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(attempt, range(16)))
    assert results.count("ok") == 3
    with SpendLedger(path) as saved:
        assert saved.total(provider="openai") == pytest.approx(3)


@pytest.fixture
def _no_http() -> None:
    """Let ``httpx`` reach the local fake on 127.0.0.1, unlike conftest's fixture of this name."""


class _Fake(BaseHTTPRequestHandler):
    refuse = False
    on_request: Callable[[], None] | None = None

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        if type(self).on_request is not None:
            type(self).on_request()
        message = {"role": "assistant", "content": "hi"}
        body: dict[str, Any] = {"error": {"message": "bad request"}}
        if not type(self).refuse:
            body = {"id": "x", "object": "chat.completion", "model": "fake"}
            body["choices"] = [{"index": 0, "message": message, "finish_reason": "stop"}]
            body["usage"] = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        self.send_response(400 if type(self).refuse else 200)
        sent = json.dumps(body).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(sent)))
        self.end_headers()
        self.wfile.write(sent)

    def log_message(self, *args: object) -> None:
        del args


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[_Fake]]:
    handler = type("Fake", (_Fake,), {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("KEEL_ALLOW_NETWORK", "1")
    monkeypatch.setenv("KEEL_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("KEEL_MODEL", "fake")
    monkeypatch.setenv("KEEL_API_KEY", "x")
    try:
        yield handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


class _KeepsAlive(BaseHTTPRequestHandler):
    """Both APIs over HTTP/1.1, which leaves the connection open after a reply. A path with
    ``/no/`` in it is refused."""

    protocol_version = "HTTP/1.1"
    asked: list[str]

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.asked.append(self.path)
        reply = messages_reply if self.path.endswith("/messages") else chat_reply
        said = Completion(content="hi", input_tokens=5, output_tokens=1)
        sent = json.dumps(plain(reply(said, "m"))).encode()
        self.send_response(400 if "/no/" in self.path else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(sent)))
        self.end_headers()
        self.wfile.write(sent)

    def log_message(self, *args: object) -> None:
        del args


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.usefixtures("_no_http")
def test_one_client_sends_each_model_step_once(provider: str, tmp_path: Path) -> None:
    """Each model step has an event loop of its own. A connection left open by one step
    failed in the next with ``Event loop is closed``, or was sent again."""

    asked: list[str] = []
    handler = type("Server", (_KeepsAlive,), {"asked": asked})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    env = {"KEEL_ALLOW_NETWORK": "1", "KEEL_PROVIDER": provider}
    env |= {"ANTHROPIC_API_KEY": "x", "ANTHROPIC_BASE_URL": url}
    env |= {"OPENAI_API_KEY": "x", "OPENAI_BASE_URL": f"{url}/v1"}
    store = str(tmp_path / "s.sqlite")
    try:
        done = keel.run(
            name="p",
            goal="hi",
            steps=[Step(f"s{n}") for n in range(5)],
            model=provider_client(env=env),
            store=store,
            spend_cap=1.0,
            run_id="r",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
    assert done.status == "done"
    assert len(asked) == 5
    assert len(_charged(store, "r")) == 5


def _outside(ask: Callable[[], str], store: str) -> str:
    return ask()


def _on_a_loop(ask: Callable[[], str], store: str) -> str:
    async def main() -> str:
        return ask()

    return asyncio.run(main())


def _in_a_model_step(ask: Callable[[], str], store: str) -> str:
    said: list[str] = []

    def reply(step: Any) -> str:
        said.append(ask())
        return said[0]

    keel.run(
        name="t", goal="g", steps=[Step("s")], model=reply, store=store, run_id="r", spend_cap=1.0
    )
    return said[0]


def _in_a_tool_step(ask: Callable[[], str], store: str) -> str:
    step = Step("s", tool="look", system="crm")
    given = {"tools": [keel.Tool("look", lambda: {"said": ask()})], "tool_allow": "crm"}
    done = keel.run(
        name="t", goal="g", steps=[step], store=store, run_id="r", spend_cap=1.0, **given
    )
    return str(done.outputs["s"]["said"])


def _in_a_loop(ask: Callable[[], str], store: str) -> str:
    with keel.wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id="r").as_run():
        return ask()


def _in_a_tool_of_a_loop(ask: Callable[[], str], store: str) -> str:
    with keel.wrap(FakeLLM([]), spend_cap=1.0, store=store, run_id="r").as_run():
        return str(keel.durable_tool(ask, name="look")())


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The clients Keel builds in the test."""

    from keel.llm import factory

    build, made = factory.build_provider_client, []

    def noted(*args: Any) -> Any:
        made.append(build(*args))
        return made[-1]

    monkeypatch.setattr(factory, "build_provider_client", noted)
    return made


@pytest.fixture
def both_apis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """The environment of a local server that answers both SDKs and keeps its connections."""

    handler = type("Server", (_KeepsAlive,), {"asked": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    ledger = str(tmp_path / "ledger.sqlite")
    monkeypatch.setenv("KEEL_LEDGER_PATH", ledger)
    env = {"ANTHROPIC_API_KEY": "x", "ANTHROPIC_BASE_URL": url, "KEEL_LEDGER_PATH": ledger}
    try:
        yield {"KEEL_ALLOW_NETWORK": "1", "OPENAI_API_KEY": "x", "OPENAI_BASE_URL": url, **env}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.mark.parametrize("ending", ["replies", "refused", "cancelled"])
@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize(
    "where",
    [_outside, _on_a_loop, _in_a_model_step, _in_a_tool_step, _in_a_loop, _in_a_tool_of_a_loop],
)
def test_live_complete_closes_the_client_it_built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built: list[Any],
    both_apis: dict[str, str],
    where: Callable[..., str],
    provider: str,
    ending: str,
) -> None:
    env = {**both_apis, "KEEL_PROVIDER": provider}
    store = str(tmp_path / "s.sqlite")
    if ending == "refused":
        env |= {name: f"{env[name]}/no" for name in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL")}
    elif ending == "cancelled":

        async def cancelled(self: object, request: object) -> None:
            raise asyncio.CancelledError

        monkeypatch.setattr("keel.llm.provider.SdkClient.complete", cancelled)

    def ask() -> str:
        return live_complete("hi", env=env)

    if ending == "replies":
        assert where(ask, store) == "hi"
    else:
        refused = (anthropic.BadRequestError, openai.BadRequestError)
        with pytest.raises(refused if ending == "refused" else asyncio.CancelledError):
            where(ask, store)
    assert built and all(_sdk_of(client).is_closed() for client in built)


def test_live_complete_closes_a_client_that_the_cap_never_let_send(
    built: list[Any], both_apis: dict[str, str]
) -> None:
    with pytest.raises(BudgetExceeded):
        live_complete("hi", env={**both_apis, "KEEL_SPEND_CAP": "0.0000001"})
    assert [_sdk_of(client).is_closed() for client in built] == [True]


def test_live_complete_leaves_your_client_open(
    tmp_path: Path, built: list[Any], both_apis: dict[str, str]
) -> None:
    yours = provider_client(env=both_apis)
    store = str(tmp_path / "s.sqlite")
    for where in (_outside, _in_a_model_step, _in_a_loop):
        assert where(lambda: live_complete("hi", client=yours), store + where.__name__) == "hi"
    assert built == [yours] and not _sdk_of(yours).is_closed()


def test_a_client_that_fails_to_close_does_not_cost_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, both_apis: dict[str, str]
) -> None:
    async def close(self: object) -> None:
        raise OSError("close failed")

    with monkeypatch.context() as patched:
        patched.setattr("keel.llm.provider.SdkClient.close", close)
        assert live_complete("hi", env=both_apis) == "hi"


def _open(conn: sqlite3.Connection) -> bool:
    try:
        conn.in_transaction  # noqa: B018 - raises once the connection is closed
    except sqlite3.ProgrammingError:
        return False
    return True


@contextmanager
def _closes_everything(backend: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail unless every connection the block opened is closed when it ends, without a warning.

    SQLite connections are recorded as they open; Postgres sessions are counted in
    ``pg_stat_activity`` under an application name of their own, set through ``PGAPPNAME``.
    """

    opened: list[sqlite3.Connection] = []
    name = f"keel-leak-{uuid.uuid4().hex[:12]}"
    real = sqlite3.connect
    if backend == "sqlite":

        def recording(*args: object, **kwargs: object) -> sqlite3.Connection:
            conn = real(*args, **kwargs)  # type: ignore[arg-type]
            opened.append(conn)
            return conn

        monkeypatch.setattr(sqlite3, "connect", recording)
    else:
        monkeypatch.setenv("PGAPPNAME", name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        yield
        gc.collect()
    if backend == "sqlite":
        monkeypatch.setattr(sqlite3, "connect", real)
        left = [conn for conn in opened if _open(conn)]
        for conn in left:
            conn.close()
        assert opened, "the block opened no SQLite connection, so it checked nothing"
        assert left == [], f"{len(left)} of {len(opened)} SQLite connections are still open"
    else:
        assert _sessions(name) == 0
    leaked = [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]
    assert leaked == []


def _sessions(application: str) -> int:
    import psycopg

    count = -1
    dsn = os.environ["KEEL_TEST_POSTGRES"]
    query = "SELECT count(*) FROM pg_stat_activity WHERE application_name = %s"
    with psycopg.connect(dsn, autocommit=True, application_name="keel-leak-probe") as conn:
        for _ in range(50):
            count = int(conn.execute(query, (application,)).fetchone()[0])
            if count == 0:
                return 0
            time.sleep(0.1)
    return count


_HELLO = Step("hello", prompt="Say hi")
_AGAIN = Step("again", prompt="Say hi again")


def _leak_args(store: str, run_id: str, *steps: Step, **kwargs: Any) -> dict[str, Any]:
    if "model" not in kwargs:
        kwargs["model"] = provider_client()
    task = {"name": "leak", "goal": "g", "steps": list(steps or (_HELLO,))}
    return {**task, "store": store, "run_id": run_id, **kwargs}


def _leak_app(store: str, *steps: Step) -> App:
    return App(
        name="leak", goal="g", steps=list(steps) or [_HELLO], store=store, model=provider_client()
    )


def _chat_is_down(prior: dict) -> dict:
    raise RuntimeError("chat is down")


@pytest.mark.usefixtures("_no_http")
@pytest.mark.parametrize(
    "act",
    [
        "run",
        "async-run",
        "failed-call",
        "cancelled-during-the-call",
        "refused-by-its-cap",
        "tool-raises-after-a-model-step",
        "app-run",
    ],
)
def test_run_closes_the_connections_its_model_layers_opened(
    tmp_path: Path, backend: str, fake: type[_Fake], monkeypatch: pytest.MonkeyPatch, act: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "leak")
    send = Step("send", tool="send", system="chat")
    with _closes_everything(backend, monkeypatch):
        if act == "run":
            result = keel.run(**_leak_args(store, run_id))
            assert (result.status, result.outputs["hello"]["text"]) == ("done", "hi")
        elif act == "async-run":
            assert asyncio.run(keel.async_run(**_leak_args(store, run_id))).status == "done"
        elif act == "failed-call":
            fake.refuse = True
            with pytest.raises(Exception, match="400"):
                keel.run(**_leak_args(store, run_id))
        elif act == "cancelled-during-the-call":
            fake.on_request = lambda: keel.cancel_run(store, run_id, by="dana")
            assert keel.run(**_leak_args(store, run_id, _HELLO, _AGAIN)).status == "cancelled"
        elif act == "refused-by-its-cap":
            with pytest.raises(BudgetExceeded):
                keel.run(**_leak_args(store, run_id, spend_cap=0.000_000_01))
        elif act == "tool-raises-after-a-model-step":
            tools = {"tools": [keel.Tool("send", _chat_is_down)], "tool_allow": {"chat"}}
            with pytest.raises(RuntimeError, match="down"):
                keel.run(**_leak_args(store, run_id, _HELLO, send, **tools))
        else:
            assert _leak_app(store).run(run_id).status == "done"
    if act == "failed-call":
        assert keel.run_status(store, run_id).status == "failed"


@pytest.mark.usefixtures("_no_http")
def test_a_cancelled_await_closes_its_connections_once_the_step_ends(
    tmp_path: Path, backend: str, fake: type[_Fake], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "await")
    inside, release = threading.Event(), threading.Event()

    def hold() -> None:
        inside.set()
        assert release.wait(10)

    fake.on_request = hold

    async def main() -> None:
        task = asyncio.ensure_future(keel.async_run(**_leak_args(store, run_id, _HELLO, _AGAIN)))
        while not inside.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

    # asyncio.run returns once its worker thread has finished the step in flight.
    with _closes_everything(backend, monkeypatch):
        asyncio.run(main())
    assert keel.run_status(store, run_id).status != "running"


@pytest.mark.usefixtures("_no_http")
def test_tick_closes_the_connections_of_the_runs_it_starts(
    tmp_path: Path, backend: str, fake: type[_Fake], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "tick")
    app = _leak_app(store, Step("ok", approval=True), _HELLO)
    assert app.run(run_id).status == "waiting"
    keel.approve(store, run_id, "ok", by="lead", request=request_of(store, run_id, "ok"))
    with _closes_everything(backend, monkeypatch):
        ticked = keel.tick({"leak": app})
    assert [(t.run_id, t.outcome) for t in ticked if t.run_id == run_id] == [(run_id, "done")]


@pytest.mark.usefixtures("_no_http")
def test_serve_closes_the_connections_of_every_request(
    tmp_path: Path, backend: str, fake: type[_Fake], monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    store, run_id = store_case(tmp_path, backend, "serve")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with _closes_everything(backend, monkeypatch):
        service = Service(store, tasks={"leak": _leak_app(store)})
        _host, port = service.start()
        try:
            for n in range(3):
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/runs",
                    data=json.dumps({"task": "leak", "run_id": f"{run_id}-{n}"}).encode(),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with opener.open(request, timeout=10) as response:
                    assert json.loads(response.read())["status"] == "done"
        finally:
            service.stop()
            clear_drain()


@pytest.mark.usefixtures("_no_http")
def test_one_client_passed_to_three_runs_charges_each_run_on_its_own_store(
    tmp_path: Path, fake: type[_Fake], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = provider_client()
    stores = [str(tmp_path / f"run-{n}.sqlite") for n in range(3)]
    with _closes_everything("sqlite", monkeypatch):
        for n, store in enumerate(stores):
            keel.run(**_leak_args(store, f"r{n}", model=client))
    for n, store in enumerate(stores):
        with SpendLedger(store) as ledger:
            rows = ledger.rows()
        assert {row.run_id for row in rows} == {f"r{n}"}
        assert [row.provider for row in rows if row.status == "settled"] == ["openai-compatible"]


def test_an_anthropic_message_maps_to_the_usage_cost() -> None:
    pytest.importorskip("anthropic")
    from anthropic.types import Message as AnthropicMessage
    from anthropic.types import TextBlock, ToolUseBlock, Usage

    message = AnthropicMessage(
        id="msg_1",
        content=[
            TextBlock(text="Noted.", type="text"),
            ToolUseBlock(id="toolu_1", name="lookup", input={"q": "note"}, type="tool_use"),
        ],
        model="claude-haiku-5-5",
        role="assistant",
        stop_reason="tool_use",
        type="message",
        usage=Usage(input_tokens=10, output_tokens=4, cache_read_input_tokens=5),
    )
    mapped = anthropic_completion(message)
    assert mapped.text == "Noted."
    call = mapped.tool_calls[0]
    assert (call.name, call.arguments) == ("lookup", '{"q": "note"}')
    assert (mapped.usage.input_tokens, mapped.usage.output_tokens) == (15, 4)
    # 10 * $0.10 + 5 read from the cache at a tenth of it + 4 * $0.50, per million.
    assert mapped.usage.cost_usd == pytest.approx(0.00000305)
    overridden = anthropic_completion(message, rates=(1.0, 2.0))
    assert overridden.usage.cost_usd == pytest.approx((10.5 * 1.0 + 4 * 2.0) / 1_000_000)


def test_an_openai_chat_completion_maps_to_the_usage_cost() -> None:
    pytest.importorskip("openai")
    try:
        from openai.types.chat import chat_completion_message_tool_call as tool_calls
    except ImportError:
        pytest.skip("this openai build has no function tool-call type")
    from openai.types.chat import ChatCompletion
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message import ChatCompletionMessage
    from openai.types.completion_usage import CompletionUsage

    # ``ChatCompletionMessageFunctionToolCall`` from openai 1.100, ``...ToolCall`` before.
    function_type = getattr(tool_calls, "Function", None)
    tool_call_type = getattr(tool_calls, "ChatCompletionMessageFunctionToolCall", None)
    tool_call_type = tool_call_type or getattr(tool_calls, "ChatCompletionMessageToolCall", None)
    if tool_call_type is None or function_type is None:
        pytest.skip("this openai build has no function tool-call type")
    call = tool_call_type(
        id="call_1",
        type="function",
        function=function_type(name="lookup", arguments='{"q": "note"}'),
    )
    message = ChatCompletionMessage(role="assistant", content="Noted.", tool_calls=[call])
    completion = ChatCompletion(
        id="chatcmpl_1",
        choices=[Choice(index=0, finish_reason="tool_calls", message=message)],
        created=0,
        model="gpt-5-mini",
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=4, total_tokens=14),
    )
    mapped = openai_completion(completion)
    assert mapped.text == "Noted."
    first = mapped.tool_calls[0]
    assert (first.call_id, first.name, first.arguments) == ("call_1", "lookup", '{"q": "note"}')
    assert (mapped.usage.input_tokens, mapped.usage.output_tokens) == (10, 4)
    # 10 * $0.25 + 4 * $2, per million.
    assert mapped.usage.cost_usd == pytest.approx(0.0000105)


def test_the_price_override_changes_the_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _anthropic_reply(input_tokens=15, output_tokens=4)
    # 15 * $0.10 + 4 * $0.50, per million. An empty env does not override.
    assert anthropic_completion(message, env={}).usage.cost_usd == pytest.approx(0.0000035)
    monkeypatch.setenv("KEEL_PRICE_IN_PER_MTOK", "10")
    monkeypatch.setenv("KEEL_PRICE_OUT_PER_MTOK", "20")
    # 15 * $10 + 4 * $20, per million. The default env is the process environment.
    assert anthropic_completion(message).usage.cost_usd == pytest.approx(0.00023)
    rated = anthropic_completion(message, rates=(1.0, 2.0))
    assert rated.usage.cost_usd == pytest.approx((15 * 1.0 + 4 * 2.0) / 1_000_000)


def test_missing_usage_has_no_cost_and_a_zero_no_reply_can_have_is_no_measurement() -> None:
    missing = anthropic_completion(_anthropic_reply("Noted."))
    assert (missing.usage.input_tokens, missing.usage.output_tokens) == (None, None)
    assert missing.usage.cost_usd is None and missing.usage.problem is None
    half = anthropic_completion(_anthropic_reply("Noted.", input_tokens=None, output_tokens=0))
    assert half.usage.cost_usd is None
    # A reply with text used input and output tokens: zeros are not what it cost.
    explicit = openai_completion(_openai_reply("Noted.", prompt_tokens=0, completion_tokens=0))
    assert (explicit.usage.input_tokens, explicit.usage.output_tokens) == (None, None)
    assert explicit.usage.cost_usd is None
    assert "prompt_tokens=0" in str(explicit.usage.problem)
    for empty in (SimpleNamespace(), SimpleNamespace(choices=[]), SimpleNamespace(choices=None)):
        with pytest.raises(ValueError, match="no choices"):
            openai_completion(empty)


@pytest.mark.parametrize("kind", ["messages", "chat", "responses"])
def test_a_reply_that_is_not_json_is_an_error_that_shows_it(tmp_path: Path, kind: str) -> None:
    """A provider SDK returns the body as text when the reply does not say it is JSON, as a
    gateway's error page does not. It read as an empty message, and the run as done."""

    page = "<html><body>502 Bad Gateway</body></html>" + "x" * 500
    create = SimpleNamespace(create=lambda **kwargs: page)
    store = str(tmp_path / "s.sqlite")
    asked: dict[str, Any] = {"messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(ValueError) as caught:
        if kind == "messages":
            client = SimpleNamespace(messages=create)
            with keel.wrap_messages(client, store=store, spend_cap=1.0, run_id="r") as wrapped:
                wrapped.messages.create(model=HAIKU, max_tokens=64, **asked)
        else:
            client = SimpleNamespace(chat=SimpleNamespace(completions=create), responses=create)
            with keel.wrap_openai(client, store=store, spend_cap=1.0, run_id="r") as wrapped:
                if kind == "chat":
                    wrapped.chat.completions.create(model=GPT6_LUNA, **asked)
                else:
                    wrapped.responses.create(model=GPT6_LUNA, input="hi")
    said = str(caught.value)
    assert "not JSON" in said and "502 Bad Gateway" in said and len(said) < 500
    status = run_status(store, "r")
    # The request was sent, so it stays charged at its estimate.
    assert status.status == "failed" and status.charged_usd > 0


def test_a_json_reply_with_no_message_is_an_error_on_every_api() -> None:
    """A gateway can answer 200 with an error object. It has no message field, and on
    Messages and Responses it read as an empty reply."""

    refused = SimpleNamespace(error={"message": "upstream away"}, usage=None)
    for read in (anthropic_completion, openai_responses_completion):
        with pytest.raises(ValueError, match="holds no message: it is an error object") as said:
            read(refused)
        assert "upstream away" in str(said.value) and "charged at its estimate" in str(said.value)
    with pytest.raises(ValueError, match="no choices"):
        openai_completion(refused)
    # A choice with no message is no reply either.
    for choice in (SimpleNamespace(finish_reason="stop"), SimpleNamespace(message=None)):
        with pytest.raises(ValueError, match="holds no message: it has no 'message'"):
            openai_completion(SimpleNamespace(choices=[choice], usage=None))
    with pytest.raises(ValueError, match="holds no message: it has no 'content'"):
        anthropic_completion(SimpleNamespace(id="m", usage=None))
    with pytest.raises(ValueError, match="holds no message: it has no 'output'"):
        openai_responses_completion(SimpleNamespace(id="r", usage=None))
    # A message with nothing in it is still a message, and so is one with ``error`` unset.
    assert anthropic_completion(SimpleNamespace(content=[], error=None)).text == ""
    assert openai_responses_completion(SimpleNamespace(output=[], error=None)).text == ""


_CUT = {"messages": "max_tokens", "chat": "length", "responses": "max_output_tokens"}


def _cut_reply(kind: str, text: str = "") -> Any:
    made = Completion(content=text, stop_reason=_CUT[kind], input_tokens=12, output_tokens=64)
    build = {"messages": messages_reply, "chat": chat_reply, "responses": responses_reply}[kind]
    return build(made, HAIKU if kind == "messages" else GPT6_LUNA)


def _ask(kind: str, reply: Any, store: str, sent: list[int]) -> Any:
    def answer(**kwargs: Any) -> Any:
        sent.append(1)
        return reply

    create = SimpleNamespace(create=answer)
    asked: dict[str, Any] = {"messages": [{"role": "user", "content": "hi"}]}
    if kind == "messages":
        client = SimpleNamespace(messages=create)
        with keel.wrap_messages(client, store=store, spend_cap=1.0, run_id="r") as wrapped:
            return wrapped.messages.create(model=HAIKU, max_tokens=64, **asked)
    client = SimpleNamespace(chat=SimpleNamespace(completions=create), responses=create)
    with keel.wrap_openai(client, store=store, spend_cap=1.0, run_id="r") as wrapped:
        if kind == "chat":
            return wrapped.chat.completions.create(model=GPT6_LUNA, max_tokens=64, **asked)
        return wrapped.responses.create(model=GPT6_LUNA, max_output_tokens=64, input="hi")


@pytest.mark.parametrize("kind", sorted(_CUT))
def test_a_reply_cut_at_the_output_limit_with_nothing_in_it_is_an_error(
    tmp_path: Path, kind: str
) -> None:
    """A model that reasons first can spend the whole limit on that. The reply then has no
    text and no tool call, and read as an empty answer."""

    store = str(tmp_path / "s.sqlite")
    sent: list[int] = []
    with pytest.raises(ValueError) as caught:
        _ask(kind, _cut_reply(kind), store, sent)
    said = str(caught.value)
    assert "was cut at 64 output tokens by its output limit" in said
    assert "KEEL_MAX_OUTPUT_TOKENS" in said and repr(_CUT[kind]) in said
    assert "keel runs retry RUN STEP" in said
    # Charged for what it used, once: 12 tokens in and 64 out, not the estimate.
    model = HAIKU if kind == "messages" else GPT6_LUNA
    status = run_status(store, "r")
    assert status.status == "failed" and status.settled == 1
    assert status.charged_usd == pytest.approx(cost_usd(model, 12, 64))
    # Asked again, the stored reply answers with the same error: no second call or charge.
    with pytest.raises(ValueError, match="was cut at 64 output tokens"):
        _ask(kind, _cut_reply(kind), store, sent)
    assert sent == [1]
    assert run_status(store, "r").charged_usd == pytest.approx(cost_usd(model, 12, 64))


@pytest.mark.parametrize("kind", sorted(_CUT))
def test_a_cut_reply_that_has_text_is_returned_as_it_is(tmp_path: Path, kind: str) -> None:
    reply = _ask(kind, _cut_reply(kind, "The first half of"), str(tmp_path / "s.sqlite"), [])
    assert "The first half of" in json.dumps(plain(reply))


def test_a_model_step_whose_reply_was_cut_empty_fails_and_is_not_called_again(
    tmp_path: Path,
) -> None:
    pytest.importorskip("openai")
    env = {"KEEL_ALLOW_NETWORK": "1", "KEEL_MODEL": GPT6_LUNA, "KEEL_API_KEY": "sk-test"}
    client = provider_client(env={**env, "KEEL_BASE_URL": "https://gateway.example/v1"})
    sent: list[dict[str, Any]] = []

    async def create(**kwargs: Any) -> Any:
        sent.append(kwargs)
        made = Completion(content="", stop_reason="length", input_tokens=12, output_tokens=4096)
        return chat_reply(made, GPT6_LUNA)

    client._model._create = create  # type: ignore[attr-defined]
    store = str(tmp_path / "s.sqlite")
    app = App(name="t", goal="g", steps=(Step("answer"),), store=store, model=client, spend_cap=1.0)
    for _ in range(2):
        with pytest.raises(ValueError, match="was cut at 4,096 output tokens"):
            app.run("r")
    # Keel set the limit that cut it, and a second start sends nothing: the reply is stored.
    assert [call["max_tokens"] for call in sent] == [4096]
    status = run_status(store, "r")
    assert (status.status, status.settled) == ("failed", 1)
    assert status.charged_usd == pytest.approx(cost_usd(GPT6_LUNA, 12, 4096))


def _openai_answering(replies: list[dict[str, Any]], sent: list[Any], awaited: bool) -> Any:
    """The OpenAI SDK's own client: request n is answered with reply n, with no network."""

    cls = openai.AsyncOpenAI if awaited else openai.OpenAI
    lib, client_cls, async_cls = _lib(cls)

    def handle(request: Any) -> Any:
        sent.append(json.loads(request.content))
        return lib.Response(200, json=replies[len(sent) - 1])

    async def ahandle(request: Any) -> Any:
        return handle(request)

    transport = lib.MockTransport(ahandle if awaited else handle)
    http = (async_cls if awaited else client_cls)(transport=transport)
    return cls(api_key="sk-test", http_client=http)


def _chat_body(finish: str = "tool_calls", **message: Any) -> dict[str, Any]:
    said = {"role": "assistant", **message}
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": GPT6_LUNA,
        "choices": [{"index": 0, "finish_reason": finish, "message": said}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _loop(client: Any, store: str, awaited: bool, *results: str) -> list[Any]:
    """One start of a loop on run "r": a turn, then one more for each tool result."""

    async def go() -> list[Any]:
        wrapper = keel.wrap_async_openai if awaited else keel.wrap_openai
        replies: list[Any] = []
        messages: list[Any] = list(MSG)
        opened = wrapper(client, store=store, spend_cap=1.0, run_id="r")
        async with opened if awaited else contextlib.AsyncExitStack() as stack:
            wrapped = opened if awaited else stack.enter_context(contextlib.closing(opened))
            for result in (None, *results):
                if result is not None:
                    said = replies[-1].choices[0].message
                    messages.append(said)
                    for call in said.tool_calls:
                        messages.append(
                            {"role": "tool", "tool_call_id": call.id, "content": result}
                        )
                made = wrapped.chat.completions.create(
                    model=GPT6_LUNA, max_completion_tokens=64, messages=messages
                )
                replies.append(await made if awaited else made)
        return replies

    return asyncio.run(go())


_CUSTOM = {"id": "c1", "type": "custom", "custom": {"name": "sql", "input": "select 1"}}
_FUNCTION = {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}
_LATER_KIND = {"id": "c1", "type": "hologram", "hologram": {"a": 1}}
_TURN_USD = cost_usd(GPT6_LUNA, 10, 5)


@pytest.mark.parametrize("awaited", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_chat_body(tool_calls=[_CUSTOM]), id="custom"),
        pytest.param(_chat_body(tool_calls=[_LATER_KIND]), id="later-kind"),
        pytest.param(_chat_body(tool_calls=[_FUNCTION, _CUSTOM], content="hi"), id="mixed"),
        pytest.param(_chat_body("length", tool_calls=[_CUSTOM]), id="cut"),
    ],
)
def test_wrap_openai_hands_back_a_tool_call_that_is_no_function_call_and_pays_once(
    tmp_path: Path, body: dict[str, Any], awaited: bool
) -> None:
    """It raised after OpenAI was paid and before the reply was stored: every start paid again."""

    store = str(tmp_path / "s.sqlite")
    sent: list[Any] = []
    client = _openai_answering([body], sent, awaited)
    for _ in range(2):
        (reply,) = _loop(client, store, awaited)
        assert type(reply).__name__ == "ChatCompletion"
        assert reply.model_dump(mode="json", exclude_none=True, warnings=False) == body
    assert len(sent) == 1
    assert _charged(store, "r") == [pytest.approx(_TURN_USD)]


def test_a_custom_tool_call_from_a_dearer_model_is_charged_at_its_price(tmp_path: Path) -> None:
    """The loop asks for ``GPT6_LUNA``, and the reply says that another model answered."""

    store, dearer = str(tmp_path / "s.sqlite"), "gpt-6.2-sol"
    sent: list[Any] = []
    client = _openai_answering([{**_chat_body(tool_calls=[_CUSTOM]), "model": dearer}], sent, False)
    for _ in range(2):
        _loop(client, store, False)
    assert len(sent) == 1
    paid = cost_usd(dearer, 10, 5)
    assert paid > _TURN_USD
    assert _charged(store, "r") == [pytest.approx(paid)]


@pytest.mark.parametrize("awaited", [False, True], ids=["sync", "async"])
def test_a_loop_goes_on_after_a_custom_tool_call_and_replays(tmp_path: Path, awaited: bool) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[Any] = []
    bodies = [_chat_body(tool_calls=[_CUSTOM, _FUNCTION]), _chat_body("stop", content="done")]
    client = _openai_answering(bodies, sent, awaited)
    for _ in range(2):
        replies = _loop(client, store, awaited, "1")
        assert [call.type for call in replies[0].choices[0].message.tool_calls] == [
            "custom",
            "function",
        ]
        assert replies[1].choices[0].message.content == "done"
    assert len(sent) == 2
    assert sent[1]["messages"][1]["tool_calls"] == [_CUSTOM, _FUNCTION]
    assert _charged(store, "r") == [pytest.approx(_TURN_USD)] * 2


def test_a_reply_with_no_choices_is_not_stored_and_the_next_start_asks_again(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[Any] = []
    empty = {**_chat_body(), "choices": []}
    client = _openai_answering([empty, _chat_body("stop", content="hi")], sent, False)
    with pytest.raises(ValueError, match="had no choices"):
        _loop(client, store, False)
    for _ in range(2):
        (reply,) = _loop(client, store, False)
        assert reply.choices[0].message.content == "hi"
    assert len(sent) == 2


def test_an_unknown_responses_item_is_handed_back_and_paid_once(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    sent: list[Any] = []
    body = {"id": "r", "object": "response", "created_at": 1, "status": "completed"}
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    items = [{"type": "hologram", "a": 1}]
    client = _openai_answering(
        [{**body, "model": GPT6_LUNA, "output": items, "usage": usage}], sent, False
    )
    for _ in range(2):
        with keel.wrap_openai(client, store=store, spend_cap=1.0, run_id="r") as wrapped:
            reply = wrapped.responses.create(model=GPT6_LUNA, max_output_tokens=64, input="hi")
        assert reply.model_dump(mode="json", exclude_none=True, warnings=False)["output"] == items
    assert len(sent) == 1
    assert _charged(store, "r") == [pytest.approx(_TURN_USD)]


def test_a_wrapped_function_and_a_live_model_still_raise_on_a_custom_tool_call(
    tmp_path: Path,
) -> None:
    """Their caller gets text, which has no place for the call: nothing may read as an answer."""

    sent: list[Any] = []
    client = _openai_answering([_chat_body(tool_calls=[_CUSTOM])] * 2, sent, True)
    create = client.chat.completions.create

    async def ask(request: CompletionRequest) -> Any:
        return await create(model=GPT6_LUNA, messages=MSG)

    live = OpenAIModel(create, model=GPT6_LUNA, rates=None, kind="chat", client=client)
    live_client = SdkClient(live, lambda request: {"model": GPT6_LUNA, "messages": MSG}, 64)
    for number, model in enumerate((ask, live_client)):
        store = str(tmp_path / f"{number}.sqlite")
        with wrap(model, spend_cap=1.0, store=store, run_id="r") as wrapped:
            asked = CompletionRequest([Message("user", "hi")], step="one")
            with pytest.raises(AttributeError):
                asyncio.run(wrapped.complete(asked))


class _V1Message:
    """Shaped like an Anthropic response under pydantic 1."""

    def __init__(self, **body: Any) -> None:
        self.body = body or {"id": "m1", "content": [{"type": "text", "text": "hi"}]}

    def model_dump(self, mode: str = "python", **options: Any) -> dict[str, Any]:
        if "warnings" in options:
            raise ValueError("warnings is only supported in Pydantic v2")
        return dict(self.body)

    @classmethod
    def construct(cls, **body: Any) -> "_V1Message":
        return cls(**body)


class _Broken(_V1Message):
    def model_dump(self, mode: str = "python", **options: Any) -> dict[str, Any]:
        raise TypeError("cannot serialize")


def test_a_pydantic_1_response_is_stored_and_rebuilt(monkeypatch: pytest.MonkeyPatch) -> None:
    # A stand-in ``anthropic.types`` module, so no SDK is needed.
    package, module = types.ModuleType("anthropic"), types.ModuleType("anthropic.types")
    for cls in (_V1Message, _Broken):
        cls.__module__ = "anthropic.types"
        setattr(module, cls.__qualname__, cls)
    package.types = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", package)
    monkeypatch.setitem(sys.modules, "anthropic.types", module)

    raw = sdk_raw(_V1Message())
    assert raw == {
        "type": "anthropic.types:_V1Message",
        "body": {"id": "m1", "content": [{"type": "text", "text": "hi"}]},
    }
    assert isinstance(sdk_object(raw), _V1Message)
    assert plain([_V1Message()]) == [raw["body"]]
    with pytest.raises(WrapError, match="could not be stored"):
        sdk_raw(_Broken())
    with pytest.raises(WrapError, match="matched on replay"):
        plain({"content": [_Broken()]})


def test_a_stored_response_never_makes_this_process_import_a_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only a module already loaded is read, so a row naming ``anthropic.<something>`` runs
    nothing."""

    with pytest.raises(WrapError, match="has not loaded"):
        sdk_object({"type": "anthropic.nowhere:Message", "body": {"id": "m"}})
    # A turn a fake stored has no SDK object, and the plain shape is built instead.
    assert sdk_object(None) is None

    root = tmp_path / "anthropic"
    root.mkdir()
    marker = tmp_path / "ran"
    touch = f"open({str(marker)!r}, 'w').close()\n"
    (root / "reset_db.py").write_text(f"{touch}\n\nclass Message:\n    pass\n", encoding="utf-8")
    (root / "__main__.py").write_text(touch, encoding="utf-8")
    package = types.ModuleType("anthropic")
    package.__path__ = [str(root)]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", package)
    monkeypatch.delitem(sys.modules, "anthropic.reset_db", raising=False)
    for module in ("anthropic.reset_db", "anthropic.__main__"):
        with pytest.raises(WrapError, match="has not loaded"):
            sdk_object({"type": f"{module}:Message", "body": {"id": "m"}})
    assert not marker.exists()
    assert "anthropic.reset_db" not in sys.modules


def test_wrappers_tools_and_waits_close_their_connections_when_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``wrap_messages`` block, ``close`` on a ``wrap_openai`` (both its resources), a
    ``durable_tool`` kept between calls, and a ``wait_for`` outside a block."""

    store = str(tmp_path / "m.sqlite")
    with _closes_everything("sqlite", monkeypatch):
        with keel.wrap_messages(client_for(), store=store, spend_cap=1.0, run_id="m") as w:
            assert run_loop(w) == EXAMPLE_ANSWER

    store = str(tmp_path / "o.sqlite")
    lookup = keel.durable_tool(lambda q: "note", store=store, run_id="o", name="lookup")
    with _closes_everything("sqlite", monkeypatch):
        with closing(
            keel.wrap_openai(openai_client_for(), store=store, spend_cap=1.0, run_id="o")
        ) as client:
            assert client.chat is not None and client.responses is not None
            run_chat(client, lookup)

    tool = keel.durable_tool(
        lambda n: n * 2, store=str(tmp_path / "t.sqlite"), run_id="t", name="dbl"
    )
    with _closes_everything("sqlite", monkeypatch):
        assert [tool(1), tool(2)] == [2, 4]

    with _closes_everything("sqlite", monkeypatch), pytest.raises(keel.RunSuspended):
        keel.wait_for("laptop", store=str(tmp_path / "w.sqlite"), run_id="w")


def _env(**values: str) -> dict[str, str]:
    return {"KEEL_ALLOW_NETWORK": "1", **values}


def _sdk_of(client: Any) -> Any:
    sdk = client._model.client if client.provider == "anthropic" else client._model._client
    assert sdk.max_retries == 0
    return sdk


def _base_url(client: Any) -> str:
    return str(_sdk_of(client).base_url)


def test_an_anthropic_key_builds_the_anthropic_sdk_on_haiku() -> None:
    client = provider_client(env=_env(ANTHROPIC_API_KEY="sk-test"))
    sdk = _sdk_of(client)
    assert isinstance(sdk, anthropic.AsyncAnthropic)
    assert (client.provider, client.model, sdk.api_key) == ("anthropic", HAIKU, "sk-test")
    assert _base_url(client).startswith("https://api.anthropic.com")
    moved = provider_client(
        env=_env(
            KEEL_API_KEY="sk-fallback",
            KEEL_PROVIDER="anthropic",
            KEEL_MODEL=SONNET,
            ANTHROPIC_BASE_URL="https://anthropic.example",
        )
    )
    assert (moved.model, _sdk_of(moved).api_key) == (SONNET, "sk-fallback")
    assert _base_url(moved).startswith("https://anthropic.example")


def test_openai_reads_only_its_own_key_and_host() -> None:
    anthropic_only = {
        "ANTHROPIC_API_KEY": "sk-ant",
        "KEEL_API_KEY": "sk-ant-fallback",
        "KEEL_BASE_URL": "https://api.anthropic.com",
    }
    with pytest.raises(MissingProviderConfig) as caught:
        provider_client(env=_env(KEEL_PROVIDER="openai", **anthropic_only))
    assert caught.value.missing == ["OPENAI_API_KEY"]

    client = provider_client(env=_env(KEEL_PROVIDER="openai", OPENAI_API_KEY="sk-oa"))
    sdk = _sdk_of(client)
    assert isinstance(sdk, openai.AsyncOpenAI)
    assert (client.provider, client.model, sdk.api_key) == ("openai", GPT6_LUNA, "sk-oa")
    assert _base_url(client).startswith("https://api.openai.com/v1")
    hosted = _env(OPENAI_API_KEY="sk-oa", OPENAI_BASE_URL="https://openai.example/v1")
    assert _base_url(provider_client(env=hosted)).startswith("https://openai.example/v1")


def test_an_unknown_provider_name_is_refused() -> None:
    """A misspelt name was passed over, and the prompt went to Anthropic."""

    keys = {"ANTHROPIC_API_KEY": "sk-ant", "OPENAI_API_KEY": "sk-oa"}
    for more in (keys, {"OPENAI_API_KEY": "sk-oa"}, {}):
        with pytest.raises(ValueError, match="KEEL_PROVIDER is 'opnai'") as caught:
            provider_client(env=_env(KEEL_PROVIDER="opnai", **more))
        assert "anthropic, openai, gemini or anthropic-compatible" in str(caught.value)
    # A policy reads the same setting as a list of the providers it allows.
    both = _env(KEEL_PROVIDER="openai, anthropic", ANTHROPIC_API_KEY="sk-ant")
    assert provider_client(env=both).provider == "anthropic"
    # A base URL of its own says where the call goes, whatever the provider is called there.
    named = _env(
        KEEL_PROVIDER="groq", KEEL_API_KEY="k", KEEL_BASE_URL="http://h/v1", KEEL_MODEL="m"
    )
    assert _base_url(provider_client(env=named)).startswith("http://h/v1")


def test_a_compatible_endpoint_needs_a_key_and_a_model() -> None:
    with pytest.raises(MissingProviderConfig) as caught:
        provider_client(env=_env(KEEL_PROVIDER="gemini", KEEL_API_KEY="k"))
    assert caught.value.missing == ["KEEL_MODEL"]
    with pytest.raises(MissingProviderConfig) as nothing:
        provider_client(env=_env())
    assert nothing.value.missing == ["KEEL_API_KEY", "KEEL_BASE_URL", "KEEL_MODEL"]
    # Someone who has set nothing most likely has one of these two keys.
    said = str(nothing.value)
    assert said.index("ANTHROPIC_API_KEY or OPENAI_API_KEY") < said.index("KEEL_API_KEY")
    assert "OPENAI_API_KEY" not in str(caught.value)

    gemini = provider_client(env=_env(KEEL_PROVIDER="gemini", KEEL_API_KEY="k", KEEL_MODEL="g"))
    assert _base_url(gemini).startswith(keel.llm.provider.COMPATIBLE_BASES["gemini"])
    assert gemini.provider == "openai-compatible"
    claude = provider_client(
        env=_env(KEEL_PROVIDER="anthropic-compatible", KEEL_API_KEY="k", KEEL_MODEL="c")
    )
    assert _sdk_of(claude).default_headers["anthropic-version"] == "2023-06-01"
    local = _env(KEEL_API_KEY="k", KEEL_BASE_URL="http://127.0.0.1:9/v1", KEEL_MODEL="m")
    assert _base_url(provider_client(env=local)).startswith("http://127.0.0.1:9/v1")


@pytest.mark.parametrize(
    ("sdk", "key"), [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY")]
)
def test_a_missing_extra_names_the_install_line(
    sdk: str, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, sdk, None)
    with pytest.raises(keel.errors.MissingExtra) as caught:
        provider_client(env=_env(KEEL_PROVIDER=sdk, **{key: "test-key-not-real"}))
    assert caught.value.extra == sdk
    assert f'pip install "keel-runtime[{sdk}]"' in str(caught.value)


class _Recorder:
    def __init__(self, response: object) -> None:
        self.calls: list[dict[str, Any]] = []
        self.response = response

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        return self.response


@pytest.mark.asyncio
async def test_a_call_is_billed_at_its_usage_and_the_next_one_past_the_cap_is_not_sent(
    tmp_path: Path,
) -> None:
    client = provider_client(env=_env(ANTHROPIC_API_KEY="sk-test", KEEL_MAX_OUTPUT_TOKENS="64"))
    recorder = _Recorder(_anthropic_reply(input_tokens=11, output_tokens=2))
    client._model.client = SimpleNamespace(messages=recorder)
    with wrap(client, spend_cap=1.0, store=tmp_path / "s.sqlite", run_id="r1") as wrapped:
        assert (await wrapped.complete(_request(text="Reply with pong."))).content == "pong"
        assert (recorder.calls[0]["model"], recorder.calls[0]["max_tokens"]) == (HAIKU, 64)
        assert wrapped.guard.ledger.total("r1") == pytest.approx(cost_usd(HAIKU, 11, 2))
    with wrap(client, spend_cap=0.0000001, store=tmp_path / "t.sqlite", run_id="r2") as tiny:
        with pytest.raises(BudgetExceeded):
            await tiny.complete(_request(text="again"))
    assert len(recorder.calls) == 1


@pytest.mark.asyncio
async def test_a_chat_call_sends_the_transcript_and_reads_the_tool_call(tmp_path: Path) -> None:
    client = provider_client(env=_env(KEEL_PROVIDER="openai", OPENAI_API_KEY="sk-oa"))
    function = SimpleNamespace(name="get_contact", arguments='{"contact_id": "c_1"}')
    call = SimpleNamespace(id="call_1", type="function", function=function)
    reply = _openai_reply(None, calls=[call], prompt_tokens=20, completion_tokens=8)
    reply.model = GPT6_LUNA
    recorder = _Recorder(reply)
    client._model._create = recorder.create
    with wrap(client, spend_cap=5, store=tmp_path / "s.sqlite", run_id="oa") as wrapped:
        completion = await wrapped.complete(_request(text="Look up c_1."))
        assert completion.tool_calls[0].name == "get_contact"
        assert recorder.calls[0]["model"] == GPT6_LUNA
        assert recorder.calls[0]["messages"] == [{"role": "user", "content": "Look up c_1."}]
        row = wrapped.guard.ledger.rows("oa")[0]
        assert (row.provider, row.status) == ("openai", "settled")
        assert row.cost_usd == pytest.approx(cost_usd(GPT6_LUNA, 20, 8))


def test_a_messages_body_merges_the_tool_results_into_one_user_turn() -> None:
    body = keel.llm.provider.build_messages_body(
        CompletionRequest(
            messages=[
                Message(role="system", content="Be brief."),
                Message(role="user", content="Draft an intro."),
                Message(role="assistant", tool_calls=[ToolCall("call_1", "get_contact", "{}")]),
                Message(role="tool", content='{"name": "Dana"}', tool_call_id="call_1"),
                Message(role="tool", content="no news", tool_call_id="call_2"),
            ]
        ),
        HAIKU,
        1024,
    )
    assert (body["system"], body["model"], body["max_tokens"]) == ("Be brief.", HAIKU, 1024)
    user = body["messages"][-1]
    assert user["role"] == "user"
    assert [block["type"] for block in user["content"]] == ["tool_result", "tool_result"]


def _error(name: str, *, status: int | None = None, retry_after: str | None = None, body=None):  # type: ignore[no-untyped-def]
    """An exception of class ``name``, shaped as an SDK error by its fields alone."""

    error = type(name, (Exception,), {})(name)
    if status is not None:
        error.status_code = status
    if retry_after is not None:
        error.response = SimpleNamespace(headers={"Retry-After": retry_after})
    if body is not None:
        error.body = body
    return error


_QUOTA = {"error": {"type": "insufficient_quota", "code": "insufficient_quota"}}


@pytest.mark.parametrize(
    ("error", "kind", "retryable", "retry_after"),
    [
        pytest.param(
            _error("QuotaError", status=429, body=_QUOTA), "quota", False, None, id="quota-429"
        ),
        pytest.param(CallError("no", status=400), "bad_request", False, None, id="400"),
        pytest.param(CallError("no", status=401), "auth", False, None, id="401"),
        pytest.param(
            _error("ServerError", status=502, retry_after="0.25"), "server", True, 0.25, id="5xx"
        ),
        pytest.param(
            _error("RateLimitError", status=429, retry_after="1.5"),
            "rate_limit",
            True,
            1.5,
            id="duck-typed-rate-limit",
        ),
        pytest.param(CallError("slow", status=429, retry_after=2), "rate_limit", True, 2, id="429"),
        pytest.param(_error("APIConnectionError"), "connection", True, None, id="connection"),
        pytest.param(_error("APITimeoutError"), "timeout", True, None, id="timeout"),
        pytest.param(httpx.ConnectError("reset"), "connection", True, None, id="httpx-connect"),
        pytest.param(httpx.TimeoutException("slow"), "timeout", True, None, id="httpx-timeout"),
    ],
)
def test_a_failure_is_classified_and_only_a_passing_one_is_retried(
    error: Exception, kind: str, retryable: bool, retry_after: float | None
) -> None:
    failure = classify_failure(error)
    assert (failure.kind, failure.retryable) == (kind, retryable)
    assert failure.retry_after == (None if retry_after is None else pytest.approx(retry_after))


@pytest.mark.parametrize("raw", ["n/a", float("nan"), float("inf"), float("-inf"), -1.5])
def test_an_unreadable_charge_is_no_bill(raw: object) -> None:
    assert classify_failure(CallError("bad bill", status=400, billed_usd=raw)).billed_usd is None
    in_body = _error("BadBill", status=400, body={"usage": {"cost_usd": raw}})
    assert classify_failure(in_body).billed_usd is None
    assert classify_failure(CallError("charged", status=500, billed_usd=0.3)).billed_usd == 0.3


def _kind_of(error: Exception) -> tuple[str, bool]:
    failure = classify_failure(error)
    return failure.kind, failure.retryable


def test_provider_spend_limits_are_quota() -> None:
    sdk = pytest.importorskip("anthropic")
    names = [
        "EnforcedSpendLimitReachedError",
        "ContractSpendLimitReachedError",
        "RampLimitExceededError",
        "LinkedOrganizationSpendLimitReachedError",
        "PaymentRequiredError",
    ]
    missing = [name for name in names if not hasattr(sdk, name)]
    if missing:
        pytest.skip("anthropic is missing " + ", ".join(missing))
    request = httpx.Request("POST", "https://example.invalid/v1/messages")

    def sdk_error(name: str, status: int, kind: str) -> Exception:
        response = httpx.Response(status, request=request)
        body = {"error": {"type": kind, "message": "limited"}}
        return getattr(sdk, name)("limited", response=response, body=body)

    for name in names:
        status = 402 if "Payment" in name or "Linked" in name else 429
        assert _kind_of(sdk_error(name, status, "error")) == ("quota", False), name
    limited = sdk_error("RateLimitError", 429, "rate_limit_error")
    assert _kind_of(limited) == ("rate_limit", True)


def test_openai_insufficient_quota_is_not_retried() -> None:
    sdk = pytest.importorskip("openai")
    quota = sdk.RateLimitError(
        "quota",
        response=httpx.Response(429, request=httpx.Request("POST", "https://example.invalid/v1")),
        body={"error": {"message": "bill", **_QUOTA["error"]}},
    )
    assert _kind_of(quota) == ("quota", False)
