"""The estimate is made from the request that is sent: ``extra_body``, ``n`` and every limit."""

import asyncio
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.store.test_catalog_migrate import pg_db  # noqa: F401

import keel
from keel import provider_client, run_status, wrap
from keel.errors import BudgetExceeded, PolicyError, StreamRefused, UnknownPrice, WrapError
from keel.llm.openai_models import chat_body
from keel.llm.types import CompletionRequest, Message
from keel.policy import Policy
from keel.spend.ledger import SpendLedger
from keel.wrappers.byo import sent_request

MSG = [{"role": "user", "content": "hi"}]
LUNA = "gpt-6-luna"
HAIKU = "claude-haiku-5-5"
TOOLS = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]


def _answer(path: str, body: dict[str, Any]) -> dict[str, Any]:
    """A reply that used every output token the request allows, for each choice it asks for."""

    model = body["model"]
    if path.endswith("/messages"):
        usage = {"input_tokens": 1, "output_tokens": int(body["max_tokens"])}
        made = {"id": "m", "type": "message", "role": "assistant", "stop_reason": "end_turn"}
        return {**made, "model": model, "content": [{"type": "text", "text": "x"}], "usage": usage}
    if path.endswith("/responses"):
        wrote = int(body["max_output_tokens"])
        usage = {"input_tokens": 1, "output_tokens": wrote, "total_tokens": 1 + wrote}
        said = {"type": "output_text", "text": "x", "annotations": []}
        item = {"type": "message", "id": "m", "role": "assistant", "status": "completed"}
        made = {"id": "r", "object": "response", "created_at": 1, "status": "completed"}
        return {**made, "model": model, "output": [{**item, "content": [said]}], "usage": usage}
    limit = max(body.get("max_completion_tokens") or 0, body.get("max_tokens") or 0) or 1024
    n = int(body.get("n") or 1)
    message = {"role": "assistant", "content": "x"}
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": i, "finish_reason": "stop", "message": message} for i in range(n)],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": int(limit) * n,
            "total_tokens": 1 + int(limit) * n,
        },
    }


def _client(api: str, seen: Callable[[dict[str, Any]], None], *, is_async: bool = False) -> Any:
    """The SDK's own client. Each request body goes to ``seen``, and no socket opens."""

    sdk = pytest.importorskip("anthropic" if api == "messages" else "openai")
    http = sdk.DefaultAsyncHttpxClient if is_async else sdk.DefaultHttpxClient
    lib = importlib.import_module(http.__mro__[1].__module__.split(".")[0])

    def reply(request: Any) -> Any:
        body = json.loads(request.content)
        seen(body)
        return lib.Response(200, json=_answer(request.url.path, body))

    async def areply(request: Any) -> Any:
        return reply(request)

    name = ("Async" if is_async else "") + ("Anthropic" if api == "messages" else "OpenAI")
    transport = lib.MockTransport(areply if is_async else reply)
    return getattr(sdk, name)(api_key="k", max_retries=0, http_client=http(transport=transport))


def _call(
    api: str,
    store: str,
    cap: float,
    args: dict[str, Any],
    *,
    is_async: bool = False,
    seen: Callable[[dict[str, Any]], None] | None = None,
    **options: Any,
) -> list[dict[str, Any]]:
    """Make one capped call and return the bodies that were sent."""

    sent: list[dict[str, Any]] = []

    def note(body: dict[str, Any]) -> None:
        sent.append(body)
        if seen is not None:
            seen(body)

    client = _client(api, note, is_async=is_async)
    family = "messages" if api == "messages" else "openai"
    wrapper = getattr(keel, f"wrap_{'async_' if is_async else ''}{family}")
    opened = wrapper(client, store=store, run_id="r", spend_cap=cap, **options)
    prompt = {"input": "hi"} if api == "responses" else {"messages": MSG}
    given = {"model": HAIKU if api == "messages" else LUNA, **prompt, **args}

    def create(held: Any) -> Any:
        at = {"messages": held.messages} if api == "messages" else {"responses": held.responses}
        return (at.get(api) or held.chat.completions).create(**given)

    async def go() -> None:
        async with opened as held:
            await create(held)

    try:
        if is_async:
            asyncio.run(go())
        else:
            with opened as held:
                create(held)
    except Exception as error:
        error.sent = sent  # type: ignore[attr-defined]
        raise
    return sent


# Calls whose fields outside the plain limit decide the price, and a cap each would pass.
COSTLY = [
    pytest.param("chat", {"n": 64, "max_completion_tokens": 10_000}, 0.05, id="n"),
    pytest.param("chat", {"n": 200}, 0.05, id="n-and-no-limit"),
    pytest.param("chat", {"max_tokens": 5, "extra_body": {"n": 128}}, 0.0003, id="extra-n"),
    pytest.param(
        "chat",
        {"max_completion_tokens": 5, "extra_body": {"max_completion_tokens": 200_000}},
        0.05,
        id="extra-max-completion-tokens",
    ),
    pytest.param(
        "chat",
        {"max_completion_tokens": 5, "extra_body": {"max_tokens": 200_000}},
        0.05,
        id="the-other-limit",
    ),
    pytest.param(
        "chat",
        {"max_completion_tokens": 1000, "extra_body": {"model": "gpt-6.3-astra"}},
        0.02,
        id="extra-model-chat",
    ),
    pytest.param(
        "responses",
        {"max_output_tokens": 5, "extra_body": {"max_output_tokens": 200_000}},
        0.05,
        id="extra-max-output-tokens",
    ),
    pytest.param(
        "messages",
        {"max_tokens": 10, "timeout": 5, "extra_body": {"max_tokens": 60_000}},
        0.02,
        id="extra-max-tokens",
    ),
    pytest.param(
        "messages",
        {"max_tokens": 1000, "extra_body": {"model": "claude-opus-4-1"}},
        0.02,
        id="extra-model",
    ),
]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("api", "args", "cap"), COSTLY)
def test_a_call_that_could_pass_the_cap_is_not_sent(
    tmp_path: Path, api: str, args: dict[str, Any], cap: float, is_async: bool
) -> None:
    store = str(tmp_path / "k.sqlite")
    with pytest.raises(BudgetExceeded) as refused:
        _call(api, store, cap, args, is_async=is_async)
    assert refused.value.sent == []  # type: ignore[attr-defined]
    assert run_status(store, "r").charged_usd == 0


@pytest.mark.parametrize("database", ["sqlite", "postgres"])
@pytest.mark.parametrize(("api", "args", "cap"), COSTLY)
def test_the_estimate_is_at_least_what_the_call_costs(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    api: str,
    args: dict[str, Any],
    cap: float,
    database: str,
) -> None:
    path = str(tmp_path / "k.sqlite")
    store = path if database == "sqlite" else request.getfixturevalue("pg_db")
    held: list[float] = []

    def look(body: dict[str, Any]) -> None:
        with SpendLedger(store) as ledger:
            held.extend(row.cost_usd for row in ledger.rows("r") if row.status == "reserved")

    assert len(_call(api, store, 9.0, args, seen=look)) == 1
    charged = run_status(store, "r").charged_usd
    assert len(held) == 1 and held[0] >= charged > cap


@pytest.mark.parametrize(
    ("api", "args"),
    [
        ("chat", {"n": "64"}),
        ("chat", {"n": 2.5}),
        ("chat", {"n": True}),
        ("chat", {"extra_body": {"n": [3]}}),
        ("chat", {"max_completion_tokens": "90000"}),
        ("chat", {"max_completion_tokens": 5, "extra_body": {"max_tokens": "90000"}}),
        ("responses", {"max_output_tokens": float("inf")}),
        ("messages", {"max_tokens": "90000"}),
        ("messages", {"max_tokens": 5, "extra_body": {"max_tokens": 90000.5}}),
    ],
)
def test_a_count_that_is_not_a_whole_number_is_refused(
    tmp_path: Path, api: str, args: dict[str, Any]
) -> None:
    with pytest.raises(WrapError, match="is not a whole number") as refused:
        _call(api, str(tmp_path / "k.sqlite"), 9.0, args)
    assert refused.value.sent == []  # type: ignore[attr-defined]


@pytest.mark.parametrize("args", [{"n": None}, {"n": 0}, {"n": -4}, {"n": 1.0}])
def test_no_count_of_replies_makes_the_estimate_smaller_than_one(
    tmp_path: Path, args: dict[str, Any]
) -> None:
    given = {"max_completion_tokens": 200_000, **args}
    with pytest.raises(BudgetExceeded):
        _call("chat", str(tmp_path / "k.sqlite"), 0.05, given)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("api", ["chat", "responses", "messages"])
def test_a_stream_asked_for_in_extra_body_is_refused(
    tmp_path: Path, api: str, is_async: bool
) -> None:
    args = {"max_tokens": 5, "extra_body": {"stream": True}}
    with pytest.raises(StreamRefused, match="extra_body") as refused:
        _call(api, str(tmp_path / "k.sqlite"), 9.0, args, is_async=is_async)
    assert refused.value.sent == []  # type: ignore[attr-defined]


def test_the_prompt_and_tools_in_extra_body_are_counted(tmp_path: Path) -> None:
    long = "word " * 40_000
    for extra in ({"messages": [{"role": "user", "content": long}]}, {"system": long}):
        with pytest.raises(BudgetExceeded):
            args = {"max_tokens": 5, "extra_body": extra}
            _call("messages", str(tmp_path / "k.sqlite"), 0.005, args)
    # What ``extra_body`` replaces is not sent, so it is not counted.
    small = {"max_tokens": 5, "system": long, "extra_body": {"system": "short"}}
    assert len(_call("messages", str(tmp_path / "s.sqlite"), 0.005, small)) == 1


def test_a_policy_reads_the_model_that_is_sent(tmp_path: Path) -> None:
    args = {"max_tokens": 5, "extra_body": {"model": "claude-opus-4-1"}}
    policy = Policy(spend_cap=9.0, models=frozenset({HAIKU}))
    with pytest.raises(PolicyError) as refused:
        _call("messages", str(tmp_path / "k.sqlite"), 9.0, args, policy=policy)
    assert refused.value.sent == []  # type: ignore[attr-defined]


def test_a_model_with_no_price_in_extra_body_is_refused(tmp_path: Path) -> None:
    args = {"max_tokens": 5, "extra_body": {"model": "claude-next"}}
    with pytest.raises(UnknownPrice, match="claude-next"):
        _call("messages", str(tmp_path / "k.sqlite"), 9.0, args)


@pytest.mark.parametrize("where", ["argument", "extra_body"])
@pytest.mark.parametrize(
    ("api", "mode"),
    [
        ("messages", {"speed": "fast"}),
        ("chat", {"service_tier": "priority"}),
        ("responses", {"service_tier": "fast"}),
        ("responses", {"service_tier": "ultrafast"}),
    ],
)
def test_a_faster_mode_needs_a_price_of_its_own(
    tmp_path: Path, api: str, mode: dict[str, Any], where: str
) -> None:
    limit = "max_output_tokens" if api == "responses" else "max_tokens"
    args = {limit: 1000, **(mode if where == "argument" else {"extra_body": mode})}
    store = str(tmp_path / "k.sqlite")
    with pytest.raises(UnknownPrice, match="standard rates") as refused:
        _call(api, store, 9.0, args)
    assert refused.value.sent == []  # type: ignore[attr-defined]
    assert len(_call(api, store, 9.0, args, rates=(1.0, 100.0))) == 1
    assert run_status(store, "r").charged_usd == pytest.approx(0.100001)


def test_a_cheaper_tier_is_sent(tmp_path: Path) -> None:
    for index, tier in enumerate(("auto", "default", "flex", None)):
        args = {"max_tokens": 5, "service_tier": tier}
        assert len(_call("chat", str(tmp_path / f"{index}.sqlite"), 9.0, args)) == 1


def test_the_tool_rules_read_the_request_that_is_sent() -> None:
    body = {"model": "gpt-4.1", "messages": MSG, "extra_body": {"model": LUNA, "tools": TOOLS}}
    assert chat_body(body) == {**body, "reasoning_effort": "none"}
    with pytest.raises(keel.ToolsRefused):
        chat_body({**body, "extra_body": {"model": "gpt-6.1-terra", "tools": TOOLS}})
    # A model the rule names, replaced by one it does not.
    other = {"model": LUNA, "messages": MSG, "tools": TOOLS, "extra_body": {"model": "gpt-4.1"}}
    assert chat_body(other) == other


@pytest.mark.parametrize("api", ["chat", "messages"])
def test_extra_body_is_merged_as_the_sdk_merges_it(tmp_path: Path, api: str) -> None:
    extra = {"max_tokens": 7, "metadata": {"a": "1"}, "top_k": 3}
    args = {"max_tokens": 5, "metadata": {"b": "2"}, "extra_body": extra}
    (sent,) = _call(api, str(tmp_path / "k.sqlite"), 9.0, args)
    model = HAIKU if api == "messages" else LUNA
    assert sent_request({"model": model, "messages": MSG, **args}) == sent


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"])
def test_a_live_client_reserves_the_output_limit_it_was_given(tmp_path: Path, name: str) -> None:
    env = {name: "k", "KEEL_ALLOW_NETWORK": "1", "KEEL_MAX_OUTPUT_TOKENS": "200000"}
    client = provider_client(env)
    store = str(tmp_path / "k.sqlite")
    request = CompletionRequest(messages=[Message("user", "hi")])
    with wrap(client, store=store, run_id="r", spend_cap=0.05) as model:
        with pytest.raises(BudgetExceeded):
            asyncio.run(model.complete(request))


@pytest.mark.parametrize(
    ("env", "field"),
    [
        ({"ANTHROPIC_API_KEY": "k"}, "max_tokens"),
        ({"OPENAI_API_KEY": "k"}, "max_completion_tokens"),
        ({"KEEL_PROVIDER": "gemini", "KEEL_API_KEY": "k", "KEEL_MODEL": "m"}, "max_tokens"),
    ],
)
def test_a_live_client_sends_the_limit_a_request_sets(env: dict[str, str], field: str) -> None:
    client: Any = provider_client({**env, "KEEL_ALLOW_NETWORK": "1"})
    hello = [Message("user", "hi")]
    assert client._body(CompletionRequest(messages=hello, max_output_tokens=9))[field] == 9


# --- the agent SDK adapters ----------------------------------------------------------------------


def _shaped(sent: list[Any], **fields: Any) -> Any:
    """A LangChain chat model with the fields ``ChatOpenAI`` has."""

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Shaped(BaseChatModel):
        model_name: str = LUNA
        max_tokens: int | None = None
        n: int | None = None
        service_tier: str | None = None
        extra_body: dict[str, Any] | None = None
        model_kwargs: dict[str, Any] = {}

        @property
        def _llm_type(self) -> str:
            return "shaped"

        def _generate(self, messages: Any, stop: Any = None, **kwargs: Any) -> ChatResult:
            sent.append(kwargs)
            usage = {"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000}
            message = AIMessage(content="x", usage_metadata=usage)
            return ChatResult(generations=[ChatGeneration(message=message)])

    return Shaped(**fields)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("fields", "bound", "options", "error"),
    [
        ({"max_tokens": 5000, "n": 64}, {}, {}, BudgetExceeded),
        ({"extra_body": {"max_tokens": 200_000}}, {}, {}, BudgetExceeded),
        ({"model_kwargs": {"max_completion_tokens": 200_000}}, {}, {}, BudgetExceeded),
        ({}, {"max_tokens": 200_000}, {}, BudgetExceeded),
        ({}, {}, {"max_tokens": 200_000}, BudgetExceeded),
        ({}, {}, {"extra_body": {"model": "gpt-5.5-pro"}}, BudgetExceeded),
        ({}, {}, {"extra_body": {"system": "word " * 200_000}}, BudgetExceeded),
        ({"service_tier": "priority"}, {}, {}, UnknownPrice),
        ({}, {}, {"n": "64"}, WrapError),
        ({"extra_body": {"stream": True}}, {}, {}, StreamRefused),
    ],
)
def test_langgraph_reserves_for_the_request_that_is_sent(
    tmp_path: Path,
    fields: dict[str, Any],
    bound: dict[str, Any],
    options: dict[str, Any],
    error: type[Exception],
    is_async: bool,
) -> None:
    pytest.importorskip("langchain_core")
    from keel.integrations.langgraph import guarded_model

    sent: list[Any] = []
    inner = _shaped(sent, **fields)
    store = str(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="r", spend_cap=0.05) as model:
        used = model.bind(**bound) if bound else model
        with pytest.raises(error):
            if is_async:
                asyncio.run(used.ainvoke("hi", **options))
            else:
                used.invoke("hi", **options)
    assert sent == [] and run_status(store, "r").charged_usd == 0


def test_langgraph_charges_the_model_extra_body_names(tmp_path: Path) -> None:
    pytest.importorskip("langchain_core")
    from keel.integrations.langgraph import guarded_model

    store = str(tmp_path / "k.sqlite")
    inner = _shaped([], extra_body={"model": "gpt-6.2-sol"})
    with guarded_model(inner, store=store, run_id="r", spend_cap=1.0) as model:
        model.invoke("hi")
    assert run_status(store, "r").charged_usd == pytest.approx(0.012)


# Settings each SDK sends beside the messages, and the error they meet under a $0.05 cap.
_SETTINGS = [
    ({"max_tokens": 5, "extra_body": {"n": 128, "max_tokens": 9000}}, BudgetExceeded),
    ({"max_tokens": 5, "extra_body": {"max_completion_tokens": 200_000}}, BudgetExceeded),
    ({"max_tokens": 900, "extra_body": {"model": "gpt-5.5-pro"}}, BudgetExceeded),
    ({"max_tokens": 5, "extra_body": {"service_tier": "fast"}}, UnknownPrice),
    ({"max_tokens": 5, "extra_body": {"stream": True}}, StreamRefused),
    ({"max_tokens": 5, "extra_body": {"n": "3"}}, WrapError),
]


@pytest.mark.parametrize(
    ("settings", "error"), [*_SETTINGS, ({"openai_service_tier": "priority"}, UnknownPrice)]
)
@pytest.mark.parametrize("on_model", [False, True], ids=["run", "model"])
def test_pydantic_ai_reserves_for_the_request_that_is_sent(
    tmp_path: Path, settings: dict[str, Any], error: type[Exception], on_model: bool
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model

    sent: list[Any] = []
    provider = OpenAIProvider(openai_client=_client("chat", sent.append, is_async=True))
    own: Any = settings if on_model else None
    inner = OpenAIChatModel(LUNA, provider=provider, settings=own)
    store = str(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="r", spend_cap=0.05) as model:
        with pytest.raises(error):
            given: Any = None if on_model else settings
            asyncio.run(Agent(model).run("hi", model_settings=given))
    assert sent == [] and run_status(store, "r").charged_usd == 0


def test_pydantic_ai_reads_a_tier_as_the_provider_does() -> None:
    pytest.importorskip("pydantic_ai")
    from keel.integrations.pydantic_ai import _as_named_by_the_api

    tier = {"service_tier": "priority"}
    # Pydantic AI sends the general "priority" to Anthropic as "auto", at the standard price.
    assert _as_named_by_the_api(tier, "anthropic") == {}
    assert _as_named_by_the_api(tier, "openai") == tier
    own = {"openai_service_tier": "flex", **tier}
    assert _as_named_by_the_api(own, "openai")["service_tier"] == "flex"
    assert _as_named_by_the_api({"anthropic_speed": "fast"}, "anthropic")["speed"] == "fast"


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        *_SETTINGS,
        ({"extra_args": {"n": 128, "max_completion_tokens": 9000}}, BudgetExceeded),
        ({"extra_args": {"extra_body": {"n": 128, "max_tokens": 9000}}}, BudgetExceeded),
    ],
)
def test_openai_agents_reserves_for_the_request_that_is_sent(
    tmp_path: Path, settings: dict[str, Any], error: type[Exception]
) -> None:
    pytest.importorskip("agents")
    from agents import Agent, ModelSettings, set_tracing_disabled
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    from keel.integrations.openai_agents import guarded_model, run_agent

    set_tracing_disabled(True)
    sent: list[Any] = []
    sdk = _client("chat", sent.append, is_async=True)
    inner = OpenAIChatCompletionsModel(model=LUNA, openai_client=sdk)
    store = str(tmp_path / "k.sqlite")
    with guarded_model(inner, store=store, run_id="r", spend_cap=0.05) as model:
        agent = Agent(name="a", model=model, model_settings=ModelSettings(**settings))
        with pytest.raises(error):
            asyncio.run(run_agent(agent, "hi"))
    assert sent == [] and run_status(store, "r").charged_usd == 0
