"""A tool's result is the same value on the start that ran it and on every replay."""

from __future__ import annotations

import enum
import html
import json
import logging
import time
from collections import OrderedDict, namedtuple
from pathlib import Path
from typing import Any

import pytest
from tests.support import store_case

from keel import (
    Retry,
    Step,
    Tool,
    ToolResultError,
    durable_tool,
    run,
    run_report,
    run_status,
    signal,
)
from keel.integrations._guard import guard
from keel.ops.readmodel import load_graph
from keel.ops.report import render_report
from keel.runtime.keys import json_form
from keel.serve.ui.run import RunPage, render_page
from keel.store.readonly import open_readonly


class Color(enum.IntEnum):
    RED = 1


Point = namedtuple("Point", "x y")

# What a tool returns, and what every step and every start reads.
FORMS: list[tuple[Any, Any]] = [
    ((1, 2), [1, 2]),
    ({1: "one", "two": (2,)}, {"1": "one", "two": [2]}),
    ({None: 1, True: 2, 1.5: 3}, {"null": 1, "true": 2, "1.5": 3}),
    ({"at": Point(1, 2)}, {"at": [1, 2]}),
    (OrderedDict(b=1, a=2), {"b": 1, "a": 2}),
    ({"color": Color.RED}, {"color": 1}),
    ("text", "text"),
    (None, None),
]
IDS = ["tuple", "int-key", "odd-keys", "namedtuple", "ordered", "enum", "text", "none"]


def _same(left: Any, right: Any) -> bool:
    """Equal and of the same types all the way down: ``(1,) != [1]`` but ``Color.RED == 1``."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return list(left) == list(right) and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_same, left, right))
    return left == right


@pytest.mark.parametrize(("given", "read"), FORMS, ids=IDS)
def test_a_durable_tool_returns_the_stored_form_at_once(
    tmp_path: Path, backend: str, given: Any, read: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "form")

    def call() -> Any:
        return durable_tool(name="t", store=store, run_id=run_id)(lambda: given)()

    first, again = call(), call()
    assert _same(first, read)
    assert _same(again, read)


@pytest.mark.parametrize(("given", "read"), FORMS, ids=IDS)
def test_a_step_and_the_steps_after_it_read_the_stored_form(
    tmp_path: Path, backend: str, given: Any, read: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "step")
    want = read if isinstance(read, dict) else {"value": read}
    saw: list[Any] = []

    def look(prior: dict) -> dict:
        saw.append(prior["make"])
        return {}

    def start():
        return run(
            name="t",
            goal="g",
            steps=[
                Step("make", tool="make", system="s", access="read"),
                Step("look", tool="look", system="s", access="read"),
                Step("hold", wait=True),
                Step("again", tool="look", system="s", access="read"),
            ],
            tools=[Tool("make", lambda: given), Tool("look", look)],
            tool_allow=["s"],
            store=store,
            run_id=run_id,
        )

    assert _same(start().outputs["make"], want)
    signal(store, run_id, "hold", {})
    assert _same(start().outputs["make"], want)
    assert len(saw) == 2
    assert all(_same(one, want) for one in saw)
    made = next(one for one in run_report(store, run_id)["steps"] if one["name"] == "make")
    assert made["result"] == want


LOSES = [
    ({1: "a", "1": "b"}, "'1'"),
    ({"rows": [{"in": {True: 1, "true": 2}}]}, "'true'"),
    ({None: 1, "null": 2}, "'null'"),
]


@pytest.mark.parametrize(("given", "key"), LOSES, ids=["int", "nested", "none"])
@pytest.mark.parametrize("how", ["plain", "retry", "reconcile", "encode"])
def test_a_call_that_ran_is_kept_when_two_keys_are_one(
    tmp_path: Path, backend: str, given: Any, key: str, how: str, caplog: Any
) -> None:
    """The write was made, so it is stored and charged once, and what JSON dropped is said."""

    store, run_id = store_case(tmp_path, backend, "loses")
    ran: list = []
    more: dict[str, Any] = {
        "plain": {},
        "retry": {"retry": Retry(max_attempts=3)},
        "reconcile": {"reconcile": lambda: ran.append(1) or given},
        "encode": {"encode": lambda value: value, "decode": lambda value: value},
    }[how]

    def call() -> Any:
        options = {"name": "t", "store": store, "run_id": run_id, "cost": 0.01, "spend_cap": 1.0}
        return durable_tool(**options, **more)(lambda: ran.append(1) or given)()

    want = json.loads(json.dumps(given))
    with caplog.at_level(logging.WARNING, logger="keel.runtime.tool_step"):
        assert _same(call(), want)
        assert _same(call(), want)
        assert _same(call(), want)
    assert len(ran) == 1
    assert run_status(store, run_id).settled_usd == pytest.approx(0.01)
    assert caplog.text.count(f"both {key} in JSON") == 1
    (line,) = run_report(store, run_id)["steps"]
    assert key in line["attempts"][-1]["warning"]
    assert f"Warning: a dict has two keys that are both {key}" in render_report(
        run_report(store, run_id)
    )


@pytest.mark.parametrize(("given", "key"), LOSES, ids=["int", "nested", "none"])
@pytest.mark.parametrize("found", [False, True])
def test_a_step_that_ran_is_kept_when_two_keys_are_one(
    tmp_path: Path, backend: str, given: Any, key: str, found: bool, caplog: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "loses2")
    ran: list = []

    def make() -> Any:
        ran.append(1)
        return given

    def start():
        return run(
            name="t",
            goal="g",
            steps=[Step("make", tool="make", system="s", access="write")],
            tools=[Tool("make", make, reconcile=make if found else None)],
            tool_allow=["s:write"],
            store=store,
            run_id=run_id,
        )

    want = json.loads(json.dumps(given))
    with caplog.at_level(logging.WARNING, logger="keel.runtime.steps"):
        for _ in range(3):
            assert _same(start().outputs["make"], want)
    assert len(ran) == 1
    assert caplog.text.count(f"both {key} in JSON") == 1
    report = run_report(store, run_id)
    (line,) = report["steps"]
    assert key in line["attempts"][-1]["warning"]
    # On the run page the step says it: a single try that went well has no line of its own.
    with open_readonly(store) as reader:
        page = render_page(RunPage(), load_graph(reader, run_id), report=report)
    assert f"<p class='said bad'>a dict has two keys that are both {key}" in html.unescape(page)


def test_a_check_of_the_keys_reads_the_value_once() -> None:
    """20,000 double keys took 1.8 s, a time that grew with the square of their number."""

    size = 200_000
    twice = {**{n: n for n in range(size)}, **{str(n): -n for n in range(size)}}
    began = time.perf_counter()
    plain = json.loads(json.dumps(twice))
    bare = time.perf_counter() - began
    began = time.perf_counter()
    formed, lost = json_form(twice)
    assert formed == plain
    assert lost is not None
    assert "'0', '1', '2' and 199997 more" in lost
    assert time.perf_counter() - began < 10 * bare + 1


def test_a_signal_with_two_keys_that_are_one_is_refused(tmp_path: Path, backend: str) -> None:
    """Nothing has run, so the sender can name each value."""

    store, run_id = store_case(tmp_path, backend, "signal")
    with pytest.raises(ToolResultError, match="'1'.*Nothing was stored"):
        signal(store, run_id, "go", {1: "a", "1": "b"})
    signal(store, run_id, "go", {"a": 1})


def test_decode_gives_the_first_call_what_it_gives_a_replay(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "decode")

    def call() -> Any:
        tool = durable_tool(
            name="t",
            store=store,
            run_id=run_id,
            encode=lambda p: {"x": p.x, "y": (p.y,)},
            decode=lambda d: Point(d["x"], d["y"]),
        )
        return tool(lambda: Point(1, 2))()

    assert call() == call() == Point(1, [2])


def test_encode_alone_returns_what_was_stored(tmp_path: Path) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "encode")

    def call() -> Any:
        return durable_tool(name="t", store=store, run_id=run_id, encode=lambda p: p._asdict())(
            lambda: Point(1, 2)
        )()

    assert call() == call() == {"x": 1, "y": 2}


@pytest.mark.parametrize("retry", [False, Retry(max_attempts=3)], ids=["plain", "retry"])
def test_a_decode_that_fails_does_not_run_the_tool_again(
    tmp_path: Path, backend: str, retry: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "bad")
    ran = []

    def call(decode: Any) -> Any:
        tool = durable_tool(
            name="t",
            store=store,
            run_id=run_id,
            cost=0.01,
            spend_cap=1.0,
            decode=decode,
            retry=retry,
        )
        return tool(lambda: ran.append(1) or 5)()

    def broken(_value: object) -> object:
        raise KeyError("version")

    for _ in range(2):
        with pytest.raises(KeyError):
            call(broken)
    # The result was stored before it was decoded, so a fixed decode reads it.
    assert (call(lambda v: v + 1), len(ran)) == (6, 1)
    assert run_status(store, run_id).settled_usd == pytest.approx(0.01)


def test_changing_a_result_changes_no_later_read(tmp_path: Path) -> None:
    """The caller's value is its own: what the tool kept is not what it got back."""

    store, run_id = store_case(tmp_path, "sqlite", "own")
    kept = {"rows": [1]}
    got = durable_tool(name="t", store=store, run_id=run_id)(lambda: kept)()
    got["rows"].append(2)
    assert kept == {"rows": [1]}


def test_a_model_step_is_not_touched(tmp_path: Path) -> None:
    done = run(
        name="t",
        goal="g",
        steps=[Step("say")],
        model=lambda _asked: "hi",
        store=str(tmp_path / "m.sqlite"),
        run_id="m",
    )
    assert done.outputs["say"]["text"] == "hi"


def test_an_agent_sdks_tool_gives_the_model_one_text_on_every_start(tmp_path: Path) -> None:
    """The three adapters make their tools with ``guard``. An SDK writes the result into the
    next request, which a replayed turn is matched by, so it must not change between starts."""

    store, run_id = store_case(tmp_path, "sqlite", "sdk")

    def call() -> str:
        options = {"name": "count", "store": store, "run_id": run_id}
        return str(guard(lambda: {1: ("a", "b")}, None, options)())

    assert call() == call() == "{'1': ['a', 'b']}"
