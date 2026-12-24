"""The default OpenAI model, and the models that take tools on Chat Completions under a rule."""

import asyncio
import importlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from keel import FakeOpenAI, ScriptedTurn, ToolsRefused, provider_client, wrap, wrap_openai
from keel.errors import StepMismatch
from keel.llm import openai_models
from keel.llm.openai_models import GPT6_LUNA, chat_body
from keel.llm.types import CompletionRequest, Message, ToolSpec
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import GPT5_MINI

_HI = [{"role": "user", "content": "hi"}]
_TOOLS = [
    {
        "type": "function",
        "function": {"name": "add", "parameters": {"type": "object", "properties": {}}},
    }
]


def _rows(store: Path, run_id: str = "r") -> list[Any]:
    with SpendLedger(store) as ledger:
        return ledger.rows(run_id)


def _sdk(sent: list[dict[str, Any]], base_url: str | None = None) -> Any:
    """The SDK's own client. Each request body goes to ``sent``, and no socket opens."""

    openai = pytest.importorskip("openai")
    # httpx or httpx2, whichever this SDK sends through.
    lib = importlib.import_module(openai.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])

    def reply(request: Any) -> Any:
        body = json.loads(request.content)
        sent.append(body)
        if request.url.path.endswith("/responses"):
            said = {"type": "output_text", "text": "ok", "annotations": []}
            item = {"type": "message", "id": "m1", "role": "assistant", "status": "completed"}
            usage = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
            answer = {"id": "r1", "object": "response", "created_at": 1, "status": "completed"}
            output = [{**item, "content": [said]}]
            return lib.Response(
                200, json={**answer, "model": body["model"], "output": output, "usage": usage}
            )
        message = {"role": "assistant", "content": "ok"}
        return lib.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    http = openai.DefaultHttpxClient(transport=lib.MockTransport(reply))
    return openai.OpenAI(api_key="sk-test", base_url=base_url, http_client=http)


@pytest.mark.parametrize("model", [GPT6_LUNA, "gpt-6-sol", " GPT-6-Luna "])
def test_tools_are_sent_with_no_reasoning_where_the_model_needs_it(model: str) -> None:
    body = {"model": model, "messages": _HI, "tools": _TOOLS}
    assert chat_body(body) == {**body, "reasoning_effort": "none"}
    assert "reasoning_effort" not in body


@pytest.mark.parametrize(
    "more",
    [
        {},
        {"tools": []},
        {"tools": None},
        {"tools": _TOOLS, "reasoning_effort": "high"},
        {"tools": _TOOLS, "extra_body": {"reasoning_effort": "low"}},
    ],
)
def test_a_request_without_tools_or_with_an_effort_is_sent_as_given(more: dict[str, Any]) -> None:
    body = {"model": GPT6_LUNA, "messages": _HI, **more}
    assert chat_body(body) == body


@pytest.mark.parametrize(
    "model", [GPT5_MINI, "gpt-6.2-sol", "gpt-5.4-mini", "gpt-6-luna-high", "openai/gpt-6-luna"]
)
def test_a_model_off_the_lists_is_sent_as_given(model: str) -> None:
    body = {"model": model, "messages": _HI, "tools": _TOOLS}
    assert chat_body(body) == body


def test_the_sdks_own_unset_values_count_as_not_given() -> None:
    openai = pytest.importorskip("openai")
    body = {"model": GPT6_LUNA, "messages": _HI, "tools": _TOOLS}
    assert chat_body({**body, "reasoning_effort": openai.omit})["reasoning_effort"] == "none"
    unset = {**body, "tools": openai.omit}
    assert chat_body(unset) == unset


@pytest.mark.parametrize("base_url", [None, "https://eu.api.openai.com/v1"])
@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6.1-sol"])
def test_tools_on_a_responses_only_model_are_refused_before_sending(
    tmp_path: Path, model: str, base_url: str | None
) -> None:
    store = tmp_path / "s.sqlite"
    sent: list[dict[str, Any]] = []
    with wrap_openai(_sdk(sent, base_url), store=store, spend_cap=1.0, run_id="r") as client:
        with pytest.raises(ToolsRefused) as caught:
            client.chat.completions.create(model=model, messages=_HI, tools=_TOOLS)
        assert sent == []
        said = str(caught.value)
        assert model in said and GPT6_LUNA in said and "\n" not in said
        assert [row for row in _rows(store) if row.status != "released"] == []
        # Without tools the model is called, and tools go through on Responses.
        client.chat.completions.create(model=model, messages=_HI)
    assert sent == [{"model": model, "messages": _HI}]
    with wrap_openai(_sdk(sent, base_url), store=store, spend_cap=1.0, run_id="r2") as client:
        client.responses.create(model=model, input="hi", tools=_TOOLS)
    assert sent[1:] == [{"model": model, "input": "hi", "tools": _TOOLS}]


def test_the_rule_changes_what_is_sent_and_not_what_is_stored(tmp_path: Path) -> None:
    """``none`` is added after the request is hashed, so the stored turn is the caller's."""

    store = tmp_path / "s.sqlite"
    sent: list[dict[str, Any]] = []
    for _ in range(2):
        with wrap_openai(_sdk(sent), store=store, spend_cap=1.0, run_id="r") as client:
            client.chat.completions.create(messages=_HI, tools=_TOOLS)
    assert [(call["model"], call["reasoning_effort"]) for call in sent] == [(GPT6_LUNA, "none")]
    with wrap_openai(_sdk(sent), store=store, spend_cap=1.0, run_id="r") as client:
        with pytest.raises(StepMismatch):
            client.chat.completions.create(messages=_HI, tools=_TOOLS, reasoning_effort="none")


@pytest.mark.parametrize("model", [GPT6_LUNA, "gpt-6-sol", "gpt-6.1-terra", "gpt-6.1-sol"])
@pytest.mark.parametrize(
    "base_url", ["https://gateway.example/v1", "https://api.openai.com.gateway.example/v1"]
)
def test_a_gateway_gets_the_request_as_the_caller_made_it(
    tmp_path: Path, model: str, base_url: str
) -> None:
    sent: list[dict[str, Any]] = []
    asked = {"model": model, "messages": _HI, "tools": _TOOLS}
    client = _sdk(sent, base_url)
    with wrap_openai(client, store=tmp_path / "s.sqlite", spend_cap=1.0, run_id="r") as wrapped:
        wrapped.chat.completions.create(**asked)
    assert sent == [asked]


def test_provider_client_follows_both_rules_on_openais_host_only(tmp_path: Path) -> None:
    pytest.importorskip("openai")
    env = {"KEEL_ALLOW_NETWORK": "1", "KEEL_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"}
    gateway = {"OPENAI_BASE_URL": "https://gateway.example/v1"}
    other = {
        "KEEL_PROVIDER": "",
        "OPENAI_API_KEY": "",
        "KEEL_API_KEY": "sk-test",
        "KEEL_BASE_URL": "https://gateway.example/v1",
    }
    request = CompletionRequest(
        messages=[Message(role="user", content="hi")],
        tools=[ToolSpec(name="add", description="Add.", parameters={"type": "object"})],
    )
    fake = FakeOpenAI([ScriptedTurn(content="ok")], awaitable=True)

    def ask(run_id: str, model: str, more: dict[str, str]) -> None:
        client = provider_client(env={**env, "KEEL_MODEL": model, **more})
        client._model._create = fake.chat.completions.create  # type: ignore[attr-defined]
        with wrap(client, spend_cap=1.0, store=tmp_path / "s.sqlite", run_id=run_id) as wrapped:
            asyncio.run(wrapped.complete(request))

    ask("luna", GPT6_LUNA, {})
    assert fake.calls.pop()["reasoning_effort"] == "none"
    with pytest.raises(ToolsRefused):
        ask("terra", "gpt-6.1-terra", {})
    assert fake.calls == []
    assert [r for r in _rows(tmp_path / "s.sqlite", "terra") if r.status != "released"] == []
    for name, host in (("a", gateway), ("b", other)):
        for model in (GPT6_LUNA, "gpt-6.1-terra"):
            ask(f"{name}-{model}", model, host)
            call = fake.calls.pop()
            assert call["model"] == model and call["tools"]
            assert "reasoning_effort" not in call


@pytest.mark.parametrize(
    ("more", "name"),
    [
        ({"KEEL_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"}, "max_completion_tokens"),
        ({"KEEL_API_KEY": "sk-test", "KEEL_BASE_URL": "https://gateway.example/v1"}, "max_tokens"),
    ],
    ids=["openai", "compatible"],
)
def test_provider_client_sends_the_output_limit_its_estimate_assumes(
    tmp_path: Path, more: dict[str, str], name: str
) -> None:
    pytest.importorskip("openai")
    env = {"KEEL_ALLOW_NETWORK": "1", "KEEL_MODEL": GPT6_LUNA, **more}
    fake = FakeOpenAI([ScriptedTurn(content="ok")] * 3, awaitable=True)

    def ask(run_id: str, env: dict[str, str], limit: int | None = None) -> tuple[int, int]:
        client = provider_client(env=env)
        client._model._create = fake.chat.completions.create  # type: ignore[attr-defined]
        request = CompletionRequest(
            messages=[Message(role="user", content="hi")], max_output_tokens=limit
        )
        with wrap(client, spend_cap=1.0, store=tmp_path / "s.sqlite", run_id=run_id) as wrapped:
            asyncio.run(wrapped.complete(request))
        return client.max_output_tokens, fake.calls.pop()[name]

    # What a call reserves for its output is what the provider is told it may write.
    assert ask("default", env) == (4096, 4096)
    assert ask("set", {**env, "KEEL_MAX_OUTPUT_TOKENS": "300"}) == (300, 300)
    assert ask("asked", env, limit=50) == (4096, 50)


@pytest.fixture
def _not_said(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai_models, "_said_shut_down", False)


@pytest.mark.usefixtures("_not_said")
def test_a_send_to_the_shut_down_model_says_so_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sent: list[dict[str, Any]] = []
    store = tmp_path / "s.sqlite"

    def said() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.name == openai_models.__name__]

    def ask(client: Any, run_id: str) -> None:
        with wrap_openai(client, store=store, spend_cap=1.0, run_id=run_id) as wrapped:
            wrapped.chat.completions.create(model=GPT5_MINI, messages=_HI)

    caplog.set_level(logging.WARNING)
    ask(FakeOpenAI([ScriptedTurn(content="ok")], model=GPT5_MINI), "fake")
    ask(_sdk(sent, "https://gateway.example/v1"), "gateway")
    ask(_sdk(sent), "fake")
    assert len(sent) == 1
    assert said() == []
    ask(_sdk(sent), "live")
    ask(_sdk(sent), "live-2")
    assert len(sent) == 3
    (line,) = said()
    assert "shut down gpt-5-mini on 2026-12-11" in line and GPT6_LUNA in line


def _ask(client: Any, kind: str, more: dict[str, Any], previous: Any = None) -> Any:
    if kind == "responses":
        if previous is not None:
            more = {**more, "previous_response_id": previous.id}
        return client.responses.create(input="hi", **more)
    messages = list(_HI)
    if previous is not None:
        messages += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "go"}]
    return client.chat.completions.create(messages=messages, **more)


@pytest.mark.parametrize("kind", ["chat", "responses"])
def test_a_turn_stored_under_the_old_default_replays_as_it_was(tmp_path: Path, kind: str) -> None:
    """0.1 hashed a call that names no model with ``gpt-5-mini``, as ``model=`` does here."""

    store = tmp_path / "s.sqlite"
    turns = [ScriptedTurn(content="one"), ScriptedTurn(content="two")]
    old = FakeOpenAI(turns, model=GPT5_MINI)
    with wrap_openai(old, store=store, spend_cap=1.0, run_id="r", model=GPT5_MINI) as client:
        first = _ask(client, kind, {})
    before = _rows(store)

    new = FakeOpenAI(turns)
    with wrap_openai(new, store=store, spend_cap=1.0, run_id="r") as client:
        again = _ask(client, kind, {})
        assert again.model_dump() == first.model_dump()
        assert again.model == GPT5_MINI
        assert new.calls == [] and _rows(store) == before
        assert _ask(client, kind, {}, previous=again).model == GPT6_LUNA
    assert [call["model"] for call in new.calls] == [GPT6_LUNA]
    assert [row.model for row in _rows(store)] == [GPT5_MINI, GPT6_LUNA]

    # The third start replays one turn of each.
    with wrap_openai(new, store=store, spend_cap=1.0, run_id="r") as client:
        replayed = _ask(client, kind, {})
        assert _ask(client, kind, {}, previous=replayed).model == GPT6_LUNA
    assert len(new.calls) == 1


@pytest.mark.parametrize("named", [{"model": GPT6_LUNA}, {"temperature": 0.5}])
def test_another_request_than_the_old_one_is_still_refused(
    tmp_path: Path, named: dict[str, Any]
) -> None:
    store = tmp_path / "s.sqlite"
    fake = FakeOpenAI([ScriptedTurn(content="one")])
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="r", model=GPT5_MINI) as client:
        _ask(client, "chat", {})
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="r") as client:
        with pytest.raises(StepMismatch):
            _ask(client, "chat", named)
    # A wrapper told its model has no earlier default.
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="r", model=GPT6_LUNA) as client:
        with pytest.raises(StepMismatch):
            _ask(client, "chat", {})
    assert len(fake.calls) == 1


def test_a_crash_before_the_settle_keeps_the_old_model_on_the_row(tmp_path: Path) -> None:
    """The turn is stored and its row is still reserved: the replay settles it as it was."""

    store = tmp_path / "s.sqlite"
    fake = FakeOpenAI([ScriptedTurn(content="one")], model=GPT5_MINI)
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="r", model=GPT5_MINI) as client:
        _ask(client, "chat", {})
    (settled,) = _rows(store)
    db = sqlite3.connect(store)
    with db:
        db.execute("UPDATE spend SET status = 'reserved'")
    db.close()
    with wrap_openai(fake, store=store, spend_cap=1.0, run_id="r") as client:
        _ask(client, "chat", {})
    (row,) = _rows(store)
    assert (row.status, row.model) == ("settled", GPT5_MINI)
    assert row.cost_usd == pytest.approx(settled.cost_usd)
