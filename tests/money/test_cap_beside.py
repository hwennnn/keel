"""A cap stop with something else in the way: a call that is still held, or a second cap.

``sent`` counts how often the outer tool ``out`` runs: one mail each time.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.money.test_cap_stops import (
    _KINDS,
    _RETRIES,
    _block,
    _go,
    _nested,
    _paid,
    _step_run,
    _stopped,
    _stored,
    _ticked,
)
from tests.money.test_cap_ticks import _grouped, _tick
from tests.support import empty_store, expire_spend, store_case

from keel import (
    Policy,
    Retry,
    ScriptedTurn,
    Step,
    durable_tool,
    render_report,
    retry_from,
    run_report,
    run_status,
)
from keel._clock import with_retry_clock
from keel.errors import BudgetExceeded, Fenced, LeaseHeld
from keel.llm.factory import live_complete
from keel.ops.tick import start_run
from keel.runtime.cap_gate import _held_again
from keel.runtime.control import view_run
from keel.runtime.model_step import current_model
from keel.runtime.run import RunConfig, Task
from keel.serve.ui.run import _audit
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.readonly import open_readonly


def _hold(store: str, run_id: str, tail: str) -> Callable[[], None]:
    """Hold the step as a call that was cancelled does, until the returned function runs."""

    with SpendLedger(store) as ledger:
        row = _reserve(ledger, run_id, tail)

    def let_go() -> None:
        with SpendLedger(store) as ledger:
            ledger.release(row, owner_token="cancelled")

    return let_go


def _reserve(ledger: SpendLedger, run_id: str, tail: str, token: str = "cancelled") -> int:
    return ledger.reserve_within(
        account_cap=100.0,
        spend_cap=100.0,
        run_id=run_id,
        provider="tool",
        model="in",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.1,
        step_key=f"{run_id}:{tail}",
        owner_token=token,
        lease_seconds=3600.0,
    )


@_KINDS
@_RETRIES
def test_a_held_call_inside_a_tool_is_no_outcome_of_it(
    tmp_path: Path, backend: str, kind: str, retry: Any
) -> None:
    store, run_id = store_case(tmp_path, backend, "held-inside")
    empty_store(store)
    let_go = _hold(store, run_id, "tool:in:0")
    calls: list[str] = []

    def start() -> Any:
        with _block(store, run_id, 5.0):
            return _go(_nested(calls, kind, retry=retry))

    with pytest.raises(LeaseHeld, match="held by another process"):
        start()
    assert _stored(store, run_id) == []
    let_go()
    assert start() == "paid"
    assert calls == ["out", "out", "in"]


async def _fine() -> str:
    return "paid"


@pytest.mark.parametrize("kind", ["group", "nested"])
def test_a_held_call_in_a_task_group_is_no_outcome_of_the_tool(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"held-{kind}")
    empty_store(store)
    let_go = _hold(store, run_id, "tool:x:0")
    both = [durable_tool(_fine, name=name, cost=0.6) for name in ("x", "y")]

    def start(cap: float) -> Any:
        with _block(store, run_id, cap):
            return _go(_grouped(*both, kind=kind))

    # The cap refuses ``y`` as well. That is what the run says, and what ``tick`` goes by.
    with pytest.raises((BudgetExceeded, LeaseHeld)):
        start(0.5)
    assert _stored(store, run_id) == []
    with pytest.raises(LeaseHeld):
        start(5.0)
    assert not [key for key in _stored(store, run_id) if key.endswith("out:0")]
    let_go()
    assert start(5.0) == ["paid", "paid"]


def test_the_refusal_is_what_a_group_of_a_refused_and_a_held_call_says(tmp_path: Path) -> None:
    store, run_id = store_case(tmp_path, "sqlite", "held-and-refused")
    empty_store(store)
    _hold(store, run_id, "tool:x:0")
    ready: list[int] = []

    def call(name: str) -> Callable[[], Any]:
        async def one() -> Any:
            # Both calls fail before the group cancels one of them.
            try:
                return await durable_tool(_fine, name=name, cost=0.6)()
            finally:
                ready.append(1)
                while len(ready) < 2:
                    try:
                        await asyncio.sleep(0.01)
                    except asyncio.CancelledError:
                        continue

        return one

    with pytest.raises(BudgetExceeded), _block(store, run_id, 0.5):
        _go(_grouped(call("x"), call("y")))
    assert _stopped(store, run_id) == ("failed", True)


def test_a_held_call_of_another_run_is_the_tools_own_failure(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "held-other")
    empty_store(store)
    other = f"{run_id}-other"
    _hold(store, other, "tool:in:0")
    inner = durable_tool(
        lambda: "paid", name="in", cost=0.1, store=store, run_id=other, spend_cap=5.0
    )

    with pytest.raises(LeaseHeld), _block(store, run_id, 5.0):
        durable_tool(lambda: _alone(inner), name="out")()
    assert _stored(store, run_id) == ["out:0"]


def _alone(call: Callable[[], Any]) -> Any:
    """``call()`` where the block of the run around it is not seen."""

    got: list[Any] = []

    def go() -> None:
        try:
            got.append(call())
        except BaseException as exc:
            got.append(exc)

    thread = threading.Thread(target=go)
    thread.start()
    thread.join()
    if isinstance(got[0], BaseException):
        raise got[0]
    return got[0]


@pytest.mark.parametrize("ledger", ["same", "second"])
def test_a_held_model_call_inside_a_tool_is_no_outcome_of_it(
    tmp_path: Path, backend: str, ledger: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "held-model")
    second = str(tmp_path / "spend.sqlite")
    empty_store(second)
    empty_store(store)
    apart = Policy(spend_cap=1.0, ledger=second, tools=["crm"])
    more: dict[str, Any] = {"policy": apart} if ledger == "second" else {}
    spend = second if ledger == "second" else store

    def start(run: str) -> Any:
        with _block(store, run, 1.0, [ScriptedTurn(content="ok")], **more) as client:

            def out() -> str:
                said = client.messages.create(
                    messages=[{"role": "user", "content": "hi"}],
                    model="claude-haiku-5-5",
                    max_tokens=1000,
                )
                return str(said.content[0].text)

            return durable_tool(out, name="out", system="crm")()

    # Another run says which step the call is.
    twin = f"{run_id}-twin"
    assert start(twin) == "ok"
    with SpendLedger(spend) as rows:
        [key] = [r.step_key for r in rows.rows(twin) if r.provider != "hold" and r.cost_usd]
    let_go = _hold(spend, run_id, str(key).split(":", 1)[1])
    with pytest.raises(LeaseHeld):
        start(run_id)
    assert _stored(store, run_id) == []
    let_go()
    assert start(run_id) == "ok"


@pytest.mark.parametrize("ledger", ["same", "second"])
def test_tick_does_not_start_a_run_while_a_call_of_it_is_held(
    tmp_path: Path, backend: str, ledger: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "held-tick")
    second = str(tmp_path / "spend.sqlite")
    empty_store(second)
    # Model calls are charged in the second database, and the refused tool in the run's store.
    apart = Policy(spend_cap=5.0, ledger=second, tools=["crm"])
    more: dict[str, Any] = {"policy": apart} if ledger == "second" else {}
    cap, sent = [0.5], [0]

    def out() -> Any:
        sent[0] += 1
        return durable_tool(lambda: "paid", name="in", cost=0.6, system="crm")()

    def task(call: Any) -> None:
        with _block(store, run_id, cap[0], task=run_id, **more):
            durable_tool(out, name="out", system="crm")()

    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    where = second if ledger == "second" else store
    # The call of another run is no reason to wait.
    _hold(where, f"{run_id}-other", "tool:beside:0")
    let_go = _hold(where, run_id, "tool:beside:0")
    cap[0] = 5.0
    one = _tick(task, store, run_id)
    assert (one.outcome, "is held by another process" in one.detail) == ("skipped", True)
    assert [_ticked(task, store, run_id) for _ in range(3)] == [["skipped"]] * 3
    assert sent == [1]
    let_go()
    assert _ticked(task, store, run_id) == ["done"]
    assert sent == [2]


@pytest.mark.parametrize("said", ["{run}-other:run", "{run}: lost the lock on the file"])
def test_the_fenced_of_another_run_is_the_tools_own_failure(
    tmp_path: Path, backend: str, said: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "fenced-other")

    def out() -> None:
        raise Fenced(said.format(run=run_id))

    with pytest.raises(Fenced), _block(store, run_id, 5.0):
        durable_tool(out, name="out")()
    assert _stored(store, run_id) == ["out:0"]


@_KINDS
def test_a_call_that_waits_for_its_retry_elsewhere_is_no_outcome_of_the_tool(
    tmp_path: Path, backend: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "held-retry")
    empty_store(store)
    asleep, go_on, tries = threading.Event(), threading.Event(), [0]
    pin: dict[str, Any] = {"store": store, "run_id": run_id}

    def flaky() -> str:
        tries[0] += 1
        if tries[0] == 1:
            raise TimeoutError("again")
        return "paid"

    async def flaky_async() -> str:
        return flaky()

    fn: Any = flaky if kind == "sync" else flaky_async
    now = [1_000_000.0]

    def sleep(seconds: float) -> None:
        asleep.set()
        assert go_on.wait(30)
        now[0] += seconds

    clock = SimpleNamespace(time=lambda: now[0], sleep=sleep)
    policy = with_retry_clock(Retry(max_attempts=3, backoff=5), clock)

    def inner() -> Any:
        return durable_tool(fn, name="in", retry=policy, **pin)()

    other = threading.Thread(target=lambda: _go(inner))
    other.start()
    assert asleep.wait(30)

    def out() -> Any:
        return inner()

    async def out_async() -> Any:
        return await inner()

    def outer() -> Any:
        return durable_tool(out if kind == "sync" else out_async, name="out", **pin)()

    with pytest.raises(LeaseHeld):
        _go(outer)
    assert not [key for key in _stored(store, run_id) if key.startswith("out:")]
    go_on.set()
    other.join(30)
    assert _go(outer) == "paid"


@pytest.mark.parametrize("call", ["current_model", "live_complete"])
@pytest.mark.parametrize("name", ["fenced-inside", "fenced inside"])
def test_a_start_that_a_later_one_finished_stores_nothing_for_the_tool(
    tmp_path: Path, backend: str, call: str, name: str
) -> None:
    store, run_id = store_case(tmp_path, backend, name)
    inside, go_on = threading.Event(), threading.Event()
    raised: list[BaseException] = []

    def out() -> str:
        inside.set()
        assert go_on.wait(30)
        if call == "current_model":
            return str(current_model().complete("hi"))
        return str(live_complete("hi", client=object()))

    def start(reply: Callable[[Any], str]) -> Any:
        llm = SimpleNamespace(complete=lambda prompt: "never asked")
        return RunConfig(
            task=Task("job", "g", (Step("s"),), spend_cap=5.0),
            tools=(),
            store=store,
            reply=reply,
            call_cost=0.01,
            llm=llm if call == "current_model" else None,
            tool_allow=frozenset({"crm"}),
        ).run(run_id)

    def older() -> None:
        tool = durable_tool(out, name="out", system="crm", store=store, run_id=run_id)
        try:
            start(lambda step: tool())
        except BaseException as exc:
            raised.append(exc)

    thread = threading.Thread(target=older)
    thread.start()
    assert inside.wait(30)
    expire_spend(store, run_id)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE key IN (?, ?)",
            ("2020-01-01T00:00:00+00:00", f"{run_id}:open", f"{run_id}:s"),
        )
    assert start(lambda step: "without it").status == "done"
    go_on.set()
    thread.join(30)
    assert [(type(exc), exc.args[0]) for exc in raised] == [(Fenced, f"{run_id}:run")]
    assert str(raised[0]).startswith(f"{run_id}:run: another worker now owns this step or run")
    assert _stored(store, run_id) == []
    assert run_status(store, run_id).status == "done"


def _start_with_caps(store: str, run_id: str, shape: str, caps: list[float], sent: list[int]):
    """A task in which the run's cap is ``caps[0]`` and a call has a cap of its own."""

    def inner() -> Any:
        own = None if "block" in shape else caps[1]
        return durable_tool(lambda: "paid", name="in", cost=0.6, spend_cap=own, system="crm")()

    def out() -> Any:
        sent[0] += 1
        if "block" not in shape:
            return inner()
        with _block(store, run_id, caps[1], task=run_id):
            return inner()

    def task(call: Any) -> Any:
        if "step" in shape:
            return _step_run(store, run_id, caps[0], out, name=run_id)
        with _block(store, run_id, caps[0], task=run_id):
            return inner() if shape == "direct" else durable_tool(out, name="out")()

    return task


@pytest.mark.parametrize(
    ("shape", "run_cap"),
    [("direct", 5.0), ("direct", 0.5), ("tool", 0.5), ("block", 0.5), ("step", 0.5)],
)
def test_a_raised_cap_of_a_tool_goes_on_at_the_first_tick(
    tmp_path: Path, backend: str, shape: str, run_cap: float
) -> None:
    # Nothing is around the call, or one constant is both caps, so tick sees the raise.
    store, run_id = store_case(tmp_path, backend, f"own-{shape}")
    caps, sent = [run_cap, 0.5], [0]
    task = _start_with_caps(store, run_id, shape, caps, sent)
    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    before = sent[0]
    caps[:] = [max(run_cap, 1.0), 1.0]
    assert _ticked(task, store, run_id) == ["done"]
    assert sent == [before * 2]
    assert _paid(store, run_id) == 0.6


@pytest.mark.parametrize("shape", ["tool", "block", "step"])
def test_a_lower_cap_inside_a_tool_is_left_to_a_person(
    tmp_path: Path, backend: str, shape: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"lower-{shape}")
    caps, sent = [5.0, 0.5], [0]
    task = _start_with_caps(store, run_id, shape, caps, sent)
    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    assert [_ticked(task, store, run_id) for _ in range(5)] == [["skipped"]] * 5
    assert sent == [1]
    assert "start the run yourself" in _tick(task, store, run_id).detail


@pytest.mark.parametrize("shape", ["tool", "block", "step", "step block"])
def test_a_tick_refused_inside_a_tool_is_the_last_one(
    tmp_path: Path, backend: str, shape: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"inside-{shape.replace(' ', '-')}")
    caps, sent = [0.5, 0.5], [0]
    task = _start_with_caps(store, run_id, shape, caps, sent)
    with pytest.raises(BudgetExceeded):
        start_run({run_id: task}, run_id, run_id, store=store)
    # Only the run's cap is raised, so the tool runs before the lower one is met again.
    caps[0] = 5.0
    first = _tick(task, store, run_id)
    assert (first.outcome, sent) == ("failed", [2])
    assert "Nothing was started" not in first.detail
    assert _stopped(store, run_id) == ("failed", True)
    with open_readonly(store) as reader:
        failed = view_run(reader, run_id).failed
    # The reason stays the refusal, with its cap: not what tick says about its own check.
    assert failed is not None and failed["error"] == "BudgetExceeded"
    assert "exceeds" in failed["message"] and "Nothing was started" not in failed["message"]
    assert [_ticked(task, store, run_id) for _ in range(5)] == [["skipped"]] * 5
    assert sent == [2]
    assert "start the run yourself" in _tick(task, store, run_id).detail
    caps[1] = 5.0
    start_run({run_id: task}, run_id, run_id, store=store)
    assert _stopped(store, run_id) == ("done", False)


def test_the_retry_event_names_every_call_that_runs_again(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "retry-only")
    sent: list[str] = []

    def start() -> None:
        with _block(store, run_id, 5.0):
            for name in ("a", "b", "c"):
                durable_tool(lambda n=name: sent.append(n), name=name)()

    start()
    retry_from(store, run_id, "tool:a:0", by="ops", only=["tool:b:0"])
    with open_readonly(store) as reader:
        row = reader.fetchone(
            "SELECT value FROM events WHERE entity = ? AND field = 'operator_action'", (run_id,)
        )
    assert row is not None
    event = json.loads(row["value"])
    assert (event["step"], event["only"]) == ("tool:a:0", ["tool:b:0"])
    report = run_report(store, run_id)
    assert "tool:a:0 and tool:b:0" in render_report(report)
    assert "tool:a:0 and tool:b:0" in _audit(report)[0][2]
    start()
    assert sent == ["a", "b", "c", "a", "b"]


@pytest.mark.parametrize("last", ["settled", "released"])
def test_the_newest_row_says_whether_a_start_holds_a_call_again(
    tmp_path: Path, backend: str, last: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "newest")
    empty_store(store)
    with SpendLedger(store) as ledger:
        for state in ("released" if last == "settled" else "settled", last):
            row = _reserve(ledger, run_id, "tool:in:0", state)
            if state == "settled":
                ledger.settle(row, input_tokens=0, output_tokens=0, cost_usd=0.1, owner_token=state)
            else:
                ledger.release(row, owner_token=state)
    with open_readonly(store) as reader:
        assert _held_again(reader, reader, f"{run_id}:tool:in:0") is (last == "released")
