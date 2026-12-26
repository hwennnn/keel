"""Which tool calls a stored model reply asks for, so that a retry of its turn names them: every
kind of call the loop runs, and none that the provider runs."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support import store_case

import keel
from keel import RetryRefused, durable_tool, retry_from
from keel.ops.asked_calls import asked_calls
from keel.store.db import Store

MODEL = "gpt-6-luna"


def _item(kind: str, **fields: Any) -> dict[str, Any]:
    return {"type": kind, "id": f"i_{kind}", **fields}


OURS = [
    _item("function_call", call_id="c", name="send", arguments="{}"),
    _item("custom_tool_call", call_id="c", name="send", input="x"),
    _item("local_shell_call", call_id="c", action={"type": "exec", "command": ["ls"], "env": {}}),
    _item("shell_call", call_id="c", action={"commands": ["ls"]}, environment=None),
    _item("shell_call", call_id="c", action={}, environment={"type": "local"}),
    _item("apply_patch_call", call_id="c", operation={"type": "delete_file", "path": "a"}),
    _item("computer_call", call_id="c", action={"type": "click"}, pending_safety_checks=[]),
    _item("tool_search_call", call_id="c", execution="client", arguments={}),
    _item("some_later_call", call_id="c"),
]
THEIRS = [
    _item("web_search_call", action={"type": "search"}),
    _item("file_search_call", queries=[]),
    _item("code_interpreter_call", code="1", container_id="x"),
    _item("image_generation_call", result=None),
    _item("mcp_call", name="send", arguments="{}", server_label="mail"),
    _item("clock_call", call_id="c"),
    _item("tool_search_call", call_id="c", execution="server", arguments={}),
    _item("shell_call", call_id="c", environment={"type": "container_reference"}),
    _item("some_later_call"),
    _item("mcp_approval_request", name="send", arguments="{}", server_label="mail"),
    _item("custom_tool_call_output", call_id="c", output="x"),
    _item("message", content=[]),
    _item("reasoning", summary=[]),
]


def _label(item: dict[str, Any]) -> str:
    return "-".join(
        [item["type"], str(item.get("execution") or (item.get("environment") or {}).get("type"))]
    )


@pytest.mark.parametrize("item", OURS, ids=_label)
def test_a_call_of_a_responses_reply_that_the_loop_runs_is_named(item: dict[str, Any]) -> None:
    reply = {"tool_calls": [], "raw": {"type": "openai:Response", "body": {"output": [item]}}}
    assert asked_calls("responses:0", reply) == {f"tool:{item.get('name') or item['type']}:id-c"}


@pytest.mark.parametrize("item", THEIRS, ids=_label)
def test_an_item_the_provider_answers_itself_is_not_named(item: dict[str, Any]) -> None:
    reply = {"tool_calls": [], "raw": {"type": "openai:Response", "body": {"output": [item]}}}
    assert asked_calls("responses:0", reply) == set()


def test_a_call_whose_output_is_in_the_same_reply_ran_there() -> None:
    items = [
        _item("shell_call", call_id="c"),
        _item("shell_call_output", call_id="c", output=[]),
        _item("shell_call", call_id="d"),
    ]
    assert asked_calls("r", {"raw": {"body": {"output": items}}}) == {"tool:shell_call:id-d"}


def test_every_call_of_a_chat_reply_is_named_once() -> None:
    function = {"id": "a", "type": "function", "function": {"name": "send", "arguments": "{}"}}
    custom = {"id": "b", "type": "custom", "custom": {"name": "edit", "input": "x"}}
    later = {"id": "c", "type": "later"}
    choices = [
        {"message": {"tool_calls": [function, custom, later]}},
        # ``n=2``: the loop is handed both.
        {"message": {"tool_calls": [{**function, "id": "d"}]}},
        {"message": {"function_call": {"name": "old", "arguments": "{}"}, "tool_calls": None}},
    ]
    kept = [
        {"call_id": one, "name": name, "arguments": ""}
        for one, name in (("a", "send"), ("b", "edit"), ("c", "later"))
    ]
    assert asked_calls("chat:0", {"tool_calls": kept, "raw": {"body": {"choices": choices}}}) == {
        "tool:send:id-a",
        "tool:edit:id-b",
        "tool:later:id-c",
        "tool:send:id-d",
        "tool:old:id-chat.0.0",
    }


def test_the_calls_of_an_anthropic_message_are_named() -> None:
    blocks = [
        {"type": "text", "text": "hi"},
        {"type": "tool_use", "id": "a", "name": "send", "input": {}},
        {"type": "server_tool_use", "id": "b", "name": "web_search", "input": {}},
        {"type": "mcp_tool_use", "id": "c", "name": "send", "input": {}},
    ]
    assert asked_calls("0", {"raw": {"body": {"content": blocks}}}) == {"tool:send:id-a"}


def test_an_id_that_is_no_text_does_not_stop_the_retry() -> None:
    items = [
        _item("function_call", id=None, call_id=["a"], name="send"),
        _item("shell_call_output", call_id={"b": 1}),
    ]
    named = asked_calls("r", {"tool_calls": [], "raw": {"body": {"output": items}}})
    assert named == {"tool:send:id-r.0"}
    # Half of a surrogate pair, which JSON can hold.
    (name,) = asked_calls("r", {"tool_calls": [{"call_id": "\ud800", "name": "send"}]})
    assert name.startswith("tool:send:id-h")


def test_two_calls_without_an_id_are_two_names() -> None:
    call = {"call_id": "", "name": "send", "arguments": "{}"}
    item = _item("function_call", id=None, call_id=None, name="send")
    stored = {"tool_calls": [call, call], "raw": {"body": {"output": [item, item]}}}
    named = {"tool:send:id-responses.0.0", "tool:send:id-responses.0.1"}
    assert asked_calls("responses:0", stored) == named


@pytest.mark.parametrize("raw", [None, "x", {"body": None}, {"body": {"output": "x"}}])
def test_a_reply_with_nothing_to_read_asks_for_nothing(raw: object) -> None:
    assert asked_calls("chat:0", {"tool_calls": None, "raw": raw}) == set()


def _acts_and_raises(acted: list[str]) -> None:
    acted.append("sent")
    raise RuntimeError("after the mail went out")


@pytest.mark.parametrize("item", OURS[1:7], ids=_label)
@pytest.mark.parametrize("by_id", [True, False], ids=["by-id", "by-place"])
def test_a_tool_a_responses_reply_asked_for_and_that_raised_is_named(
    tmp_path: Path, backend: str, item: dict[str, Any], by_id: bool
) -> None:
    pytest.importorskip("openai")
    from openai.types.responses import Response

    store, run_id = store_case(tmp_path, backend, "responses")
    acted: list[str] = []
    sent: list[int] = []

    def create(**_kwargs: Any) -> Any:
        sent.append(1)
        body: dict[str, Any] = {
            "id": f"r{len(sent)}",
            "object": "response",
            "created_at": 1,
            "model": MODEL,
            "status": "completed",
            "output": [{**item, "call_id": f"c{len(sent)}", "status": "completed"}],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
        return Response.construct(**body)

    name = str(item.get("name") or item["type"])
    sdk = SimpleNamespace(responses=SimpleNamespace(create=create))
    with (
        pytest.raises(RuntimeError, match="after the mail"),
        keel.wrap_openai(sdk, store=store, run_id=run_id, spend_cap=1.0) as client,
    ):
        reply = client.responses.create(model=MODEL, max_output_tokens=64, input="hi")
        named: dict[str, Any] = {"call_id": lambda: reply.output[0].call_id} if by_id else {}
        durable_tool(_acts_and_raises, name=name, retry=True, **named)(acted)
    assert acted == ["sent"]
    with pytest.raises(RetryRefused, match="Nothing was changed") as refused:
        retry_from(store, run_id, "responses:0", by="sam")
    assert refused.value.only == (f"tool:{name}:id-c1",)
    retry_from(store, run_id, "responses:0", by="sam", only=refused.value.only)


def test_a_reply_stored_as_0_4_and_0_5_did_is_read_without_the_sdk(
    tmp_path: Path, backend: str
) -> None:
    """The process that retries need not have the SDK, nor be the version that ran the loop."""

    store, run_id = store_case(tmp_path, backend, "stored")
    fake = SimpleNamespace(
        create=lambda **_kwargs: SimpleNamespace(
            id="r1",
            output=[],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            status="completed",
            model=MODEL,
        )
    )
    with keel.wrap_openai(
        SimpleNamespace(responses=fake), store=store, run_id=run_id, spend_cap=1.0
    ) as client:
        client.responses.create(model=MODEL, max_output_tokens=64, input="hi")
    key = f"{run_id}:responses:0"
    with Store(store, policy=None) as db, db.transaction() as conn:
        (row,) = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchall()
        kept = json.loads(row["result"])
        kept["raw"] = {
            "type": "openai.types.responses.response:Response",
            "body": {"output": [OURS[1], THEIRS[0]]},
        }
        conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(kept), key))
    with pytest.raises(RetryRefused) as refused:
        retry_from(store, run_id, "responses:0", by="sam")
    assert refused.value.only == ("tool:send:id-c",)
