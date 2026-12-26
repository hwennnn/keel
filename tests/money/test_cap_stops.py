"""A spend cap that stops a run stops it only until the cap has room.

The tools on the way to the refused call store nothing, as with a wait, so a start with a higher
cap goes on. The stop an earlier start left is dropped by the first call that fits.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import inspect
import json
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.chaos_run import expire_leases
from tests.support import empty_store, store_case

from keel import (
    FakeMessages,
    LoopLimit,
    Policy,
    Retry,
    RunSuspended,
    ScriptedTurn,
    Step,
    Tool,
    approve,
    durable_tool,
    note_tool_cost,
    pending_approvals,
    render_report,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    wait_for,
    wait_for_async,
    wrap_messages,
)
from keel.errors import BudgetExceeded
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion
from keel.ops import cli as runs_cli
from keel.ops.health import check_health
from keel.ops.readmodel import load_graph
from keel.ops.report import run_view
from keel.ops.tick import start_run, tick
from keel.runtime.control import view_run
from keel.serve.ui.run import RunPage, render_page
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.idempotency import put_completed
from keel.store.readonly import open_readonly

_KINDS = pytest.mark.parametrize("kind", ["sync", "async"])
_RETRIES = pytest.mark.parametrize(
    "retry", [None, True, Retry(max_attempts=3)], ids=["once", "retry-true", "retry"]
)


def _block(store: str, run_id: str, cap: float, turns: Any = (), **more: Any) -> Any:
    fake = FakeMessages(list(turns))
    return wrap_messages(fake, store=store, run_id=run_id, spend_cap=cap, **more)


def _go(tool: Any, *args: Any) -> Any:
    value = tool(*args)
    return asyncio.run(value) if inspect.iscoroutine(value) else value


def _rows(store: str, run_id: str) -> list[Any]:
    ledger = SpendLedger(store)
    try:
        return ledger.rows(run_id)
    finally:
        ledger.close()


def _paid(store: str, run_id: str) -> float:
    return round(sum(r.cost_usd for r in _rows(store, run_id) if r.status == "settled"), 6)


def _stored(store: str, run_id: str) -> list[str]:
    """The run's stored tool outcomes, attempts and all, by key without the run id."""

    with Store(store, policy=None) as db:
        rows = db.fetchall("SELECT key FROM idempotency WHERE result IS NOT NULL")
    head = f"{run_id}:tool:"
    return sorted(str(r["key"])[len(head) :] for r in rows if str(r["key"]).startswith(head))


def _stopped(store: str, run_id: str) -> tuple[str, bool]:
    now = run_status(store, run_id)
    return now.status, now.stopped_by_cap


def _nested(calls: list[str], kind: str, **outer: Any) -> Any:
    """``out``, which calls the $0.60 tool ``in``."""

    def pay() -> str:
        calls.append("in")
        return "paid"

    async def pay_async() -> str:
        return pay()

    inner: Any = durable_tool(pay if kind == "sync" else pay_async, name="in", cost=0.6)

    def out() -> str:
        calls.append("out")
        return inner()

    async def out_async() -> str:
        calls.append("out")
        return await inner()

    return durable_tool(out if kind == "sync" else out_async, name="out", **outer)


@_KINDS
@_RETRIES
def test_a_cap_stop_inside_a_tool_stores_nothing_for_the_outer_tool(
    tmp_path: Path, backend: str, kind: str, retry: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "nested-cap")
    calls: list[str] = []

    def start(cap: float) -> Any:
        with _block(store, run_id, cap, max_tool_calls=2):
            return _go(_nested(calls, kind, retry=retry))

    for _ in range(2):
        with pytest.raises(BudgetExceeded):
            start(0.5)
        assert _stored(store, run_id) == []
        assert _stopped(store, run_id) == ("failed", True)
        # The outer tool's hold is let go, and it is not tried again under the same cap.
        assert not [r for r in _rows(store, run_id) if r.status == "reserved"]
    assert calls == ["out", "out"]
    assert start(1.0) == "paid"
    assert start(1.0) == "paid"
    assert calls == ["out", "out", "out", "in"]
    assert _paid(store, run_id) == 0.6
    assert _stopped(store, run_id) == ("done", False)


@_KINDS
def test_a_tool_beside_the_refused_one_that_reaches_its_wait_keeps_nothing(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-cap")

    def start(cap: float) -> Any:
        refused = asyncio.Event()

        async def beside() -> str:
            await refused.wait()
            if kind == "sync":
                wait_for("b")
            else:
                await wait_for_async("b")
            return "b"

        async def pay() -> str:
            return "a"

        async def first() -> Any:
            await asyncio.sleep(0.2)
            try:
                return await durable_tool(pay, name="a", cost=0.6)()
            finally:
                refused.set()

        async def both() -> list[Any]:
            with _block(store, run_id, cap):
                tool = durable_tool(beside, name="b")
                found = await asyncio.gather(first(), tool(), return_exceptions=True)
                for one in found:
                    if isinstance(one, BaseException):
                        raise one
                return found

        return asyncio.run(both())

    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert _stored(store, run_id) == []
    with pytest.raises(RunSuspended):
        start(1.0)
    signal(store, run_id, "b", {})
    assert start(1.0) == ["a", "b"]
    assert _paid(store, run_id) == 0.6


@_RETRIES
def test_what_the_outer_tool_noted_before_the_cap_stop_is_billed(
    tmp_path: Path, backend: str, retry: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "nested-noted")

    def out() -> Any:
        note_tool_cost(0.1)
        return durable_tool(lambda: "paid", name="in", cost=0.6)()

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            return durable_tool(out, name="out", cost=0.2, retry=retry)()

    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert _paid(store, run_id) == 0.1
    assert start(5.0) == "paid"
    assert _paid(store, run_id) == 0.8  # Two calls of ``out`` at $0.10 and one of ``in``.


def test_a_call_paid_before_the_refused_one_is_not_paid_again(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "nested-two")
    paid: list[str] = []
    pay = durable_tool(lambda what: paid.append(what) or what, name="pay", cost=0.6)

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            mid = durable_tool(lambda: [pay("a"), pay("b")], name="mid")
            return durable_tool(lambda: mid(), name="out")()

    with pytest.raises(BudgetExceeded):
        start(1.0)
    assert start(2.0) == ["a", "b"]
    assert paid == ["a", "b"]
    assert _paid(store, run_id) == 1.2


@pytest.mark.parametrize("ledger", ["same", "second"])
def test_a_model_call_the_cap_refuses_inside_a_tool_goes_on(
    tmp_path: Path, backend: str, ledger: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "nested-model")
    # ``Policy.ledger`` keeps the spend in a second database: the call is still this run's.
    second = str(tmp_path / "spend.sqlite")
    empty_store(second)
    empty_store(store)
    more = (
        {"policy": Policy(spend_cap=1.0, ledger=second, tools=["crm"])}
        if ledger == "second"
        else {}
    )
    ask = {"model": "claude-haiku-5-5", "max_tokens": 1000}

    def start(cap: float) -> Any:
        with _block(store, run_id, cap, [ScriptedTurn(content="ok")], **more) as client:

            def out() -> str:
                said = client.messages.create(messages=[{"role": "user", "content": "hi"}], **ask)
                return str(said.content[0].text)

            return durable_tool(out, name="out", system="crm")()

    with pytest.raises(BudgetExceeded):
        start(0.000001)
    assert _stored(store, run_id) == []
    assert start(1.0) == "ok"
    assert _stopped(store, run_id) == ("done", False)
    spent_in = second if ledger == "second" else store
    assert len([r for r in _rows(spent_in, run_id) if r.status == "settled"]) == 1


def test_a_cap_stop_in_a_tool_inside_a_run_step_goes_on(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "step-tool")

    def start(cap: float) -> Any:
        return _step_run(store, run_id, cap, lambda: _nested([], "sync")())

    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert _stopped(store, run_id) == ("failed", True)
    assert start(1.0).status == "done"
    assert _paid(store, run_id) == 0.6


@pytest.mark.parametrize("bill", [0.6, 0.1], ids=["refused", "usage-past-the-cap"])
def test_a_live_complete_the_cap_stops_inside_a_tool_goes_on(
    tmp_path: Path, backend: str, bill: float
) -> None:
    # Reserved at ``bill`` and settled at $0.60, so the second one is over only once it answered.
    store, run_id = store_case(tmp_path, backend, "live-in-tool")
    sent: list[object] = []

    class Client(FakeLLM):
        async def complete(self, request: Any) -> Completion:
            sent.append(request)
            return Completion(content="paid", priced_usd=0.6, price_measured=True)

    client = Client([], call_cost=bill)

    def reply(step: object) -> str:
        pinned = {"store": store, "run_id": run_id}
        return durable_tool(lambda: live_complete("hi", client=client), name="out", **pinned)()

    def start(cap: float) -> Any:
        return run(
            name="job",
            goal="g",
            steps=[Step("s")],
            model=reply,
            store=store,
            run_id=run_id,
            spend_cap=cap,
            call_cost=0.0,
        )

    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert _stored(store, run_id) == []
    assert start(1.0).status == "done"
    assert (len(sent), _paid(store, run_id)) == (1, 0.6)


@pytest.mark.parametrize("stop", ["cap", "wait"])
@pytest.mark.parametrize("does", ["returns", "raises"])
def test_a_tool_that_catches_the_stop_keeps_its_own_outcome(
    tmp_path: Path, backend: str, stop: str, does: str
) -> None:
    # The same for a cap stop as for a wait: what the function made of it is its result.
    store, run_id = store_case(tmp_path, backend, f"caught-{stop}-{does}")
    calls: list[int] = []

    def out() -> Any:
        calls.append(1)
        try:
            return wait_for("go") if stop == "wait" else _nested([], "sync")()
        except (BudgetExceeded, RunSuspended) as exc:
            if does == "raises":
                raise LookupError("my own") from exc
            return "my own"

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            try:
                return durable_tool(out, name="keeps")()
            except LookupError as exc:
                return str(exc)

    assert start(0.5) == "my own"
    assert run_status(store, run_id).status == ("waiting" if stop == "wait" else "failed")
    signal(store, run_id, "go", {})
    assert start(5.0) == "my own"
    assert len(calls) == 1


@pytest.mark.parametrize("whose", ["user", "other-run", "other-store"])
def test_a_budget_exceeded_that_is_not_this_runs_is_the_tools_own_failure(
    tmp_path: Path, backend: str, whose: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"foreign-{whose}")
    calls: list[int] = []

    def out() -> Any:
        calls.append(1)
        if whose == "user":
            raise BudgetExceeded("my own budget", kind="run", spent=1.0, amount=1.0, limit=1.0)
        where = store if whose == "other-run" else str(tmp_path / "other.sqlite")
        other = f"{run_id}-other" if whose == "other-run" else run_id
        pinned = {"store": where, "run_id": other, "spend_cap": 0.1}
        return durable_tool(lambda: 1, name="in", cost=0.6, **pinned)()

    for _ in range(2):
        with pytest.raises(BudgetExceeded) as stopped, _block(store, run_id, 5.0):
            durable_tool(out, name="out")()
        assert _stored(store, run_id) == ["out:0"]
    assert calls == [1]
    _says_it_is_kept(stopped.value, store, run_id, "tool:out:0")


def test_a_pinned_retry_tool_called_again_in_one_process_keeps_its_place(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "pinned-retry")
    cost = [9.0]

    def out() -> Any:
        inner = {"store": store, "run_id": run_id, "spend_cap": 1.0}
        return durable_tool(lambda: "paid", name="in", cost=cost[0], **inner)()

    pinned = {"store": store, "run_id": run_id}
    tool = durable_tool(out, name="out", retry=Retry(max_attempts=2), **pinned)
    with pytest.raises(BudgetExceeded):
        tool()
    cost[0] = 0.6
    assert tool() == "paid"
    assert [key for key in _stored(store, run_id) if key.startswith("out")] == [
        "out:0",
        "out:0:attempts",
    ]


def _says_it_is_kept(exc: BudgetExceeded, store: str, run_id: str, step: str) -> None:
    said = f'is not called again, because it may have acted.*new run id.*run_id, "{step}"'
    assert re.search(said, " ".join(exc.__notes__))
    assert "stored as the outcome" not in str(exc)  # The text a loop hands its model is the same.
    with open_readonly(store) as reader:
        failed = view_run(reader, run_id).failed
    assert failed is not None and re.search(said, failed["message"])


# What Keel 0.4.1 stored for ``out`` when the run's own $0.50 cap refused ``in`` inside it.
_BY_0_4_1 = {
    "ok": False,
    "args_hash": "a33bb5c1d9628a4279e357764d523b5bc6dc0aed96b9d82965d53ce91a8f4afe",
    "error_type": "BudgetExceeded",
    "error_module": "keel.errors",
    "error_qualname": "BudgetExceeded",
    "error_message": "run r spend $0.00 plus $0.60 exceeds the spend cap $0.50",
    "error_repr": "BudgetExceeded('run r spend $0.00 plus $0.60 exceeds the spend cap $0.50')",
    "error_mro": [
        ["keel.errors", "KeelError"],
        ["builtins", "RuntimeError"],
        ["builtins", "Exception"],
        ["builtins", "BaseException"],
    ],
    "error_args": ["run r spend $0.00 plus $0.60 exceeds the spend cap $0.50"],
    "error_attrs": {
        "holder": "run r",
        "cap": "the spend cap ($0.50)",
        "provider_error": None,
        "kind": "run",
        "window": "lifetime",
        "spent": 0.0,
        "amount": 0.6,
        "limit": 0.5,
    },
    "owner_token": "de100d4add3e4bc6b993a80f00292d7f",
    "started_at": "2026-12-25T13:51:14.889850+00:00",
}


@pytest.mark.parametrize("where", ["block", "run-step"])
def test_a_refusal_an_earlier_version_stored_is_not_run_again(
    tmp_path: Path, backend: str, where: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"by-0-4-1-{where}")
    calls: list[str] = []

    def start() -> Any:
        if where == "run-step":
            return _step_run(store, run_id, 5.0, lambda: _nested(calls, "sync")()).status
        with _block(store, run_id, 5.0):
            return _nested(calls, "sync")()

    key = f"{run_id}:{'s:' if where == 'run-step' else ''}tool:out:0"
    kept = json.loads(json.dumps(_BY_0_4_1).replace("run r ", f"run {run_id} "))
    kept["error_attrs"]["holder"] = f"run {run_id}"
    with Store(store, policy=None) as db, db.transaction() as conn:
        put_completed(conn, key, kept, token="old", at=db.clock().isoformat())
    step = "s" if where == "run-step" else "tool:out:0"
    for _ in range(2):
        with pytest.raises(BudgetExceeded) as stopped:
            start()
        _says_it_is_kept(stopped.value, store, run_id, step)
    assert calls == []
    # A person who knows that the tool can run again says so.
    retry_from(store, run_id, step, by="ops")
    assert start() == ("done" if where == "run-step" else "paid")
    assert calls == ["out", "in"]


@pytest.mark.parametrize("mark", ["by-0-4-2", "by-a-start-now"])
@pytest.mark.parametrize("where", ["block", "run-step"])
def test_every_view_of_a_stored_refusal_says_how_the_run_goes_on(
    tmp_path: Path, backend: str, where: str, mark: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, f"views-{where}-{mark}")
    calls: list[str] = []

    def task(_call: Any) -> Any:
        if where == "run-step":
            return _step_run(store, run_id, 5.0, _nested(calls, "sync"), name=run_id)
        with _block(store, run_id, 5.0, task=run_id):
            return _nested(calls, "sync")()

    # The Postgres store is shared: runs that other tests left stopped by a cap count too.
    Store(store, policy=None).close()
    with open_readonly(store) as reader:
        others = check_health(reader).capped
    head = f"{run_id}:{'s:' if where == 'run-step' else ''}tool:"
    kept = json.loads(json.dumps(_BY_0_4_1).replace("run r ", f"run {run_id} "))
    with Store(store, policy=None) as db, db.transaction() as conn:
        now = db.clock().isoformat()
        put_completed(conn, f"{head}out:0", kept, token="old", at=now)
        # A tool inside it that the same refusal passed through.
        kept["started_at"] = "2026-12-25T13:51:14.900000+00:00"
        put_completed(conn, f"{head}mid:0", kept, token="old", at=now)
    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    if mark == "by-0-4-2":
        # The version that stored the refusal left only its words as the run's reason.
        with Store(store, policy=None) as db, db.transaction() as conn:
            key = f"{run_id}:failed"
            row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
            body = {**json.loads(row["result"]), "message": kept["error_message"]}
            conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(body), key))

    again = '"s"' if where == "run-step" else '"tool:out:0", only=["tool:mid:0"]'
    to_do = f"tart a new run id, or call retry_from(store, run_id, {again}, by=...)"
    report = run_report(store, run_id)
    with open_readonly(store) as reader:
        graph = load_graph(reader, run_id)
        assert check_health(reader).capped == others
    assert runs_cli.main(["show", run_id, "--store", store]) == 0
    shown = capsys.readouterr().out
    [ticked] = [one for one in tick({run_id: task}, store) if one.run_id == run_id]
    views = {
        "show": shown,
        "report": render_report(report),
        "page": html.unescape(render_page(RunPage(), graph, report=report)),
        "GET /runs/<id>": run_view(store, run_id)["failed"]["message"],
        "tick": ticked.detail,
    }
    for view, words in views.items():
        assert to_do in words, view
        assert "with a higher spend cap" not in words, view
        assert "while the cap is full" not in words, view
        assert "once the cap has room" not in words, view
    assert f"to go on: s{to_do}" in shown
    assert ticked.outcome == "skipped" and calls == []


def test_a_tick_the_cap_still_refuses_stores_nothing_for_the_tool_around_the_block(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "gate-in-tool")
    cap = [0.5]

    def task(call: Any) -> None:
        def out() -> Any:
            with _block(store, run_id, cap[0], task=run_id):
                return durable_tool(lambda: "paid", name="in", cost=0.6)()

        durable_tool(out, name="out", store=store, run_id=run_id, task=run_id)()

    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    assert _ticked(task, store, run_id) == ["skipped"]
    assert _stored(store, run_id) == []
    # The block that takes the cap opens inside ``out``, which tick does not run to find out.
    cap[0] = 1.0
    assert _ticked(task, store, run_id) == ["skipped"]
    assert start_run({run_id: task}, run_id, run_id, store=store).status == "done"


def test_a_loop_limit_inside_a_tool_is_still_the_outer_tools_failure(tmp_path: Path) -> None:
    store = str(tmp_path / "limit.sqlite")

    def start(most: int) -> Any:
        with _block(store, "r", 5.0, max_tool_calls=most):
            return _nested([], "sync")()

    with pytest.raises(LoopLimit):
        start(1)
    with pytest.raises(LoopLimit):
        start(9)


def _step_run(
    store: str, run_id: str, cap: float, step: Callable[[], Any], *, name: str = "job"
) -> Any:
    """One ``run()`` start of a task whose one tool step calls ``step``."""

    return run(
        name=name,
        goal="g",
        steps=[Step("s", tool="t", system="crm")],
        tools=[Tool("t", step)],
        tool_allow=["crm"],
        store=store,
        run_id=run_id,
        spend_cap=cap,
    )


def _killed(start: Callable[[], object]) -> None:
    child = os.fork()
    if not child:
        try:
            start()
        finally:
            os._exit(1)
    assert os.WEXITSTATUS(os.waitpid(child, 0)[1]) == 9


def _ticked(task: Any, store: str, run_id: str) -> list[str]:
    """What ``tick`` did with the run, whose task has the run's id for a name."""

    return [one.outcome for one in tick({run_id: task}, store) if one.run_id == run_id]


def _ended(store: str, run_id: str) -> None:
    """Every lease a killed process left has run out."""

    expire_leases(store, run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE key = ?",
            ("2020-01-01T00:00:00+00:00", f"{run_id}:open"),
        )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("dies", ["after", "inside", "reclaimed"])
@pytest.mark.parametrize("paid", ["tool", "model"])
def test_tick_goes_on_with_a_run_killed_after_it_got_past_the_cap(
    tmp_path: Path, backend: str, paid: str, dies: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"past-{paid}-{dies}")
    cap, kill = [0.000001], [False]
    ask = {"model": "claude-haiku-5-5", "max_tokens": 1000}

    class Client(FakeMessages):
        def create(self, **kwargs: Any) -> Any:
            if kill[0] and dies != "after":
                os._exit(9)
            return super().create(**kwargs)

    def pay() -> int:
        if kill[0] and dies != "after":
            os._exit(9)
        return 1

    def task(call: Any) -> None:
        fake = Client([ScriptedTurn(content="ok")])
        fake.messages = fake
        with wrap_messages(
            fake, store=call.store, run_id=call.run_id, spend_cap=cap[0], task="job"
        ) as client:
            if paid == "tool":
                durable_tool(pay, name="pay", cost=0.6)()
            else:
                client.messages.create(messages=[{"role": "user", "content": "hi"}], **ask)
            if kill[0]:
                os._exit(9)
            durable_tool(lambda: 2, name="free")()

    def start() -> object:
        return start_run({"job": task}, "job", run_id, store=store)

    with pytest.raises(BudgetExceeded):
        start()
    assert _stopped(store, run_id) == ("failed", True)
    cap[0], kill[0] = 1.0, True
    if dies == "reclaimed":
        # An earlier version left the mark beside a reservation a dead process holds.
        with Store(store, policy=None) as db:
            mark = db.fetchone(
                "SELECT token, status, result, lease_expires_at FROM idempotency WHERE key = ?",
                (f"{run_id}:failed",),
            )
            assert mark is not None
            _killed(start)
            _ended(store, run_id)
            with db.transaction() as conn:
                conn.execute(
                    "INSERT INTO idempotency(token, status, result, lease_expires_at, key) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (*(mark[k] for k in ("token", "status", "result", "lease_expires_at")),)
                    + (f"{run_id}:failed",),
                )
        assert _stopped(store, run_id) == ("failed", True)
    _killed(start)
    _ended(store, run_id)
    assert _stopped(store, run_id) == ("interrupted", False)
    kill[0] = False
    [ticked] = [one for one in tick({"job": task}, store) if one.run_id == run_id]
    assert ticked.outcome == "done"
    if paid == "tool":
        assert _paid(store, run_id) == 0.6


def test_a_refusal_beside_the_call_that_got_past_the_cap_still_shows(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "past-beside")

    def start(cap: float, *costs: float) -> None:
        with _block(store, run_id, cap):
            tools = [
                durable_tool(lambda: 1, name=f"t{at}", cost=cost) for at, cost in enumerate(costs)
            ]
            for tool in tools:
                tool()

    with pytest.raises(BudgetExceeded):
        start(0.5, 0.6)
    with pytest.raises(BudgetExceeded, match=r"\$0.70"):
        start(1.0, 0.6, 0.7)
    assert _stopped(store, run_id) == ("failed", True)
    with open_readonly(store) as reader:
        failed = view_run(reader, run_id).failed
    assert failed is not None and "$0.70" in failed["message"]


def test_a_late_call_does_not_drop_a_refusal_stored_after_its_start(
    tmp_path: Path, backend: str
) -> None:
    # A call beside the refused one that reserves only after the block stored the new refusal.
    import contextvars

    from keel.runtime import tool_step

    store, run_id = store_case(tmp_path, backend, "past-late")
    with pytest.raises(BudgetExceeded), _block(store, run_id, 0.5):
        durable_tool(lambda: 1, name="big", cost=0.6)()
    reached, go_on, done = threading.Event(), threading.Event(), []
    real = tool_step.reserve_tool

    def held_back(state: Any, key: str, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "small":
            reached.set()
            assert go_on.wait(20)
        return real(state, key, name, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tool_step, "reserve_tool", held_back)
        with pytest.raises(BudgetExceeded), _block(store, run_id, 0.55):
            small = durable_tool(lambda: done.append(1), name="small", cost=0.1)
            thread = threading.Thread(target=contextvars.copy_context().run, args=(small,))
            thread.start()
            assert reached.wait(20)
            durable_tool(lambda: 1, name="big", cost=0.6)()
        go_on.set()
        thread.join(20)
    assert done == [1]
    assert _stopped(store, run_id) == ("failed", True)


def test_a_stop_that_is_not_a_cap_stop_is_kept_until_the_run_ends(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "other-stop")
    with pytest.raises(KeyError), _block(store, run_id, 5.0):
        raise KeyError("x")
    with _block(store, run_id, 5.0):
        durable_tool(lambda: 1, name="t", cost=0.1)()
        assert _stopped(store, run_id) == ("failed", False)
    assert run_status(store, run_id).status == "done"


def test_an_approved_outer_tool_goes_on_without_another_question(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "nested-approved")

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            return _nested([], "sync", approval="review")()

    with pytest.raises(RunSuspended):
        start(0.5)
    [asked] = pending_approvals(store, run_id)
    approve(store, run_id, asked["step"], by="ops", request=asked["request"])
    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert start(1.0) == "paid"


def _outside_a_block(store: str, run_id: str, cap: float, *, dies: bool = False) -> Any:
    """``out``, which calls ``in``: $0.30 a call, paid before the wait. Both name their run."""

    def pay() -> str:
        note_tool_cost(0.3)
        if dies:
            os._exit(9)
        wait_for("go", store=store, run_id=run_id)
        return "paid"

    inner = durable_tool(pay, name="in", store=store, run_id=run_id, cost=0.3, spend_cap=cap)
    return durable_tool(lambda: inner(), name="out", store=store, run_id=run_id)()


def _stopped_outside_a_block(tmp_path: Path, backend: str, name: str) -> tuple[str, str]:
    store, run_id = store_case(tmp_path, backend, name)
    with pytest.raises(RunSuspended):
        _outside_a_block(store, run_id, 0.5)
    signal(store, run_id, "go", {})
    with pytest.raises(BudgetExceeded):
        _outside_a_block(store, run_id, 0.5)
    assert (_stored(store, run_id), _stopped(store, run_id)) == ([], ("failed", True))
    return store, run_id


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-block"])
@pytest.mark.parametrize("kind", ["sync", "async"])
def test_a_cap_stop_after_the_yes_is_on_the_run_until_a_higher_cap_takes_it_on(
    tmp_path: Path, backend: str, kind: str, beside: bool
) -> None:
    # ``beside``: the tool is called in a block of the same run id in another store.
    store, run_id = store_case(tmp_path, backend, "after-the-yes")
    other = str(tmp_path / "block.sqlite")

    async def pay_async() -> str:
        return "paid"

    def start(cap: float) -> Any:
        tool = durable_tool(
            (lambda: "paid") if kind == "sync" else pay_async,
            name="pay",
            store=store,
            run_id=run_id,
            cost=0.6,
            spend_cap=cap,
            approval="review",
        )
        with _block(other, run_id, 5.0) if beside else contextlib.nullcontext():
            return _go(tool)

    with pytest.raises(RunSuspended):
        start(0.5)
    [asked] = pending_approvals(store, run_id)
    approve(store, run_id, asked["step"], by="ops", request=asked["request"])
    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert _stopped(store, run_id) == ("failed", True)
    assert "exceeds the spend cap" in render_report(run_report(store, run_id))
    assert start(1.0) == "paid"
    assert not run_status(store, run_id).stopped_by_cap
    assert run_status(store, run_id).status != "failed"


def test_an_outer_tool_outside_a_block_goes_on_with_a_higher_cap(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _stopped_outside_a_block(tmp_path, backend, "lone-nested")
    assert _outside_a_block(store, run_id, 5.0) == "paid"
    assert not run_status(store, run_id).stopped_by_cap
    assert _paid(store, run_id) == 0.6


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_block_that_got_past_a_stop_from_outside_it_drops_that_stop(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = _stopped_outside_a_block(tmp_path, backend, "lone-then-block")

    def start(*, dies: bool) -> Any:
        with _block(store, run_id, 5.0):
            return _outside_a_block(store, run_id, 5.0, dies=dies)

    _killed(lambda: start(dies=True))
    _ended(store, run_id)
    # The wait was not taken yet, so the paid call dropped the mark and not the wait.
    assert not run_status(store, run_id).stopped_by_cap
    assert start(dies=False) == "paid"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("beside", [0.3, 0.2], ids=["as-dear", "cheaper"])
@pytest.mark.parametrize("kind", ["once", "retry", "async"])
def test_tick_goes_on_after_a_paid_call_outside_a_block_got_past_the_cap(
    tmp_path: Path, backend: str, kind: str, beside: float
) -> None:
    store, run_id = store_case(tmp_path, backend, f"past-outside-{kind}-{beside}")
    cap, dies, first = [0.5], [False], [True]
    calls: list[str] = []

    def pay(name: str, cost: float) -> None:
        def paid() -> None:
            calls.append(name)

        async def paid_async() -> None:
            paid()

        _go(
            durable_tool(
                paid_async if kind == "async" else paid,
                name=name,
                cost=cost,
                spend_cap=cap[0],
                store=store,
                run_id=run_id,
                task=run_id,
                retry=Retry(max_attempts=2) if kind == "retry" else None,
            )
        )

    def task(call: Any) -> None:
        pay("one", 0.3)
        if first[0]:
            wait_for("go", store=store, run_id=run_id)
        # Refused at $0.30. A cheaper call that fits does not say that the $0.30 one does.
        pay("two", beside if dies[0] else 0.3)
        if dies[0]:
            os._exit(9)
        with _block(store, run_id, cap[0], task=run_id):
            wait_for("go")

    def start() -> object:
        return start_run({run_id: task}, run_id, run_id, store=store)

    start()
    first[0] = False
    signal(store, run_id, "go", {})
    with pytest.raises(BudgetExceeded):
        start()
    assert _stopped(store, run_id) == ("failed", True)
    cap[0], dies[0] = 0.8, True
    _killed(start)
    dies[0] = False
    assert run_status(store, run_id).stopped_by_cap is (beside == 0.2)
    if beside == 0.3:
        assert _ticked(task, store, run_id) == ["done"]
        assert (calls, _paid(store, run_id)) == (["one"], 0.6)
