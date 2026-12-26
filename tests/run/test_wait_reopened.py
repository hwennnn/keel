"""A start stores what a wait got, and another start opens the wait again before it goes on.

The other start has its own connection to the store and runs between the write and the next read,
as when the first process is held up there.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.race import before
from tests.support import request_of, store_case, store_rows

import keel.ops.approval as approvals
from keel import (
    ApprovalDenied,
    KeelError,
    RunSuspended,
    Step,
    WaitTimedOut,
    approve,
    deny,
    run,
    signal,
    wait_for,
    wait_for_approval,
)
from keel.runtime import steps as step_loop
from keel.runtime import waits
from keel.runtime.waits import signal_rows, step_wait
from keel.store.db import Store

WHO, NOTE = "ana-the-approver", "a-private-note"
_YES = {"decision": "approve", "by": WHO, "at": "2026-01-01T00:00:00+00:00", "note": NOTE}
KINDS = ("open", "approve", "deny", "approved", "denied", "timed-out")


def _approval(store: str, run_id: str, kind: str) -> None:
    """Ask for the approval ``ship``; decide it; and let the asker read the decision."""

    timeout = 0 if kind == "timed-out" else None

    def ask() -> None:
        with contextlib.suppress(RunSuspended, ApprovalDenied, WaitTimedOut):
            wait_for_approval("ship", store=store, run_id=run_id, timeout=timeout)

    ask()
    if kind in {"open", "timed-out"}:
        return
    decide = approve if kind.startswith("approve") else deny
    request = request_of(store, run_id, "ship")
    decide(store, run_id, "ship", by=WHO, note=NOTE, request=request)
    if kind in {"approved", "denied"}:
        ask()


def _drop(store: str, run_id: str, *, signals: bool = True) -> None:
    """Open the wait again, as ``retry_from`` does once the first start's lease has lapsed."""

    key = f"{run_id}:wait:ship:0"
    with Store(store) as db, db.transaction() as conn:
        for row in [key, *(signal_rows(conn, run_id, "ship") if signals else ())]:
            conn.execute("DELETE FROM idempotency WHERE key = ?", (row,))


def _rows(store: str, run_id: str, table: str) -> list[tuple[str, ...]]:
    return [row for row in store_rows(store)[table] if run_id in repr(row)]


def _of_ship(store: str, run_id: str) -> list[tuple[str, ...]]:
    """The wait, the signal and the denial of ``ship``, and each decision on record."""

    kept = [row for row in _rows(store, run_id, "idempotency") if ":ship" in row[0]]
    return kept + [row for row in _rows(store, run_id, "events") if "approval" in row]


def _start(store: str, run_id: str, step: Step) -> tuple[str, str]:
    """How one start ended, and all that it said and that the store holds but the rows of
    ``ship`` and the log of what a person did."""

    try:
        result = run(
            name="order",
            goal="Send the order.",
            steps=(step, Step("send", prompt="Send it.")),
            store=store,
            run_id=run_id,
            model=lambda step: f"sent with {step.prior.get('ship')}",
        )
        status, said = result.status, repr(result)
    except KeelError as error:
        status, said = type(error).__name__, "".join(traceback.format_exception(error))
    apart = _of_ship(store, run_id)
    tables = ("idempotency", "events", "spans", "spend")
    rows = [row for table in tables for row in _rows(store, run_id, table)]
    rows = [row for row in rows if row not in apart and "operator" not in row]
    return status, f"{said} {rows}"


def _once(monkeypatch: pytest.MonkeyPatch, outcome: str, action: Callable[[], object]) -> None:
    """Do ``action`` as another process, once: after the write of ``outcome`` is committed, and
    before the start that wrote it reads again."""

    real = waits._decide
    done: list[bool] = []

    def hooked(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        if result[0] == outcome and not done:
            done.append(True)
            contextvars.Context().run(action)
        return result

    monkeypatch.setattr(waits, "_decide", hooked)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("got", ["signal", "stop", "continue", "nothing"])
def test_a_wait_never_reads_an_approval_asked_since_as_its_outcome(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, got: str, kind: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "to-approval")
    step = Step("ship", wait=True)
    if got == "signal":
        signal(store, run_id, "ship", {"to": "bo"})
    elif got != "nothing":
        step = Step("ship", wait=True, timeout=0, on_timeout=got)
    outcome = {"signal": "return", "nothing": "suspend"}.get(got, "timeout")
    left: list[Any] = []

    def asked() -> None:
        _approval(store, run_id, kind)
        left.append(_of_ship(store, run_id))

    _once(monkeypatch, outcome, asked)
    for _ in range(2):
        status, said = _start(store, run_id, step)
        assert status == "SignalConflict" and "its decision is no signal" in said
        assert WHO not in said and NOTE not in said and "timed out" not in said
    assert left == [_of_ship(store, run_id)]

    if kind in {"approve", "approved"}:
        assert wait_for_approval("ship", store=store, run_id=run_id)["by"] == WHO
    elif kind in {"deny", "denied"}:
        with pytest.raises(ApprovalDenied):
            wait_for_approval("ship", store=store, run_id=run_id)


@pytest.mark.parametrize("since", ["dropped", "open", "signal", "decision", "timed-out"])
@pytest.mark.parametrize("got", ["approve", "deny", "timed-out"])
def test_an_approval_never_goes_on_with_a_wait_opened_since(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, got: str, since: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "to-signal")
    step = Step("ship", approval=True, timeout=0 if got == "timed-out" else None)
    if got != "timed-out":
        assert _start(store, run_id, step)[0] == "waiting"
        decide = approve if got == "approve" else deny
        request = request_of(store, run_id, "ship")
        decide(store, run_id, "ship", by=WHO, note=NOTE, request=request)
    left: list[Any] = []

    def waited() -> None:
        _drop(store, run_id)
        if since in {"signal", "decision"}:
            signal(store, run_id, "ship", _YES if since == "decision" else {"to": "bo"})
        if since != "dropped":
            timeout = 0 if since == "timed-out" else None
            with contextlib.suppress(RunSuspended, WaitTimedOut):
                wait_for("ship", store=store, run_id=run_id, timeout=timeout)
        left.append(_of_ship(store, run_id))

    _once(monkeypatch, "timeout" if got == "timed-out" else "return", waited)
    status, said = _start(store, run_id, step)

    assert status == "waiting" and "sent with" not in said
    assert WHO not in said and NOTE not in said
    assert left == [_of_ship(store, run_id)]


@pytest.mark.parametrize("since", ["dropped", "open", "signal"])
@pytest.mark.parametrize("got", ["signal", "stop", "continue"])
def test_a_wait_opened_again_since_is_neither_a_signal_nor_a_timeout(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, got: str, since: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "again")
    step = Step("ship", wait=True)
    if got == "signal":
        signal(store, run_id, "ship", {"to": "bo"})
    else:
        step = Step("ship", wait=True, timeout=0, on_timeout=got)

    def again() -> None:
        _drop(store, run_id)
        if since == "signal":
            signal(store, run_id, "ship", {"to": "cy"})
        if since != "dropped":
            with contextlib.suppress(RunSuspended):
                wait_for("ship", store=store, run_id=run_id)

    _once(monkeypatch, "return" if got == "signal" else "timeout", again)
    status, said = _start(store, run_id, step)
    assert status == "waiting" and "sent with" not in said and "timed out" not in said

    if since != "signal":
        signal(store, run_id, "ship", {"to": "cy"})
    status, said = _start(store, run_id, step)
    assert status == "done" and "cy" in said and "'bo'" not in said


def _again(store: str, run_id: str, on_timeout: str, timeout: float | None) -> None:
    """Another start of the run opens the wait step ``ship`` again and takes its outcome."""

    _drop(store, run_id, signals=False)
    with Store(store) as db, contextlib.suppress(WaitTimedOut):
        step_wait(db, run_id, "ship", timeout=timeout, on_timeout=on_timeout)


@pytest.mark.parametrize("since", ["kept", "stop", "continue"])
@pytest.mark.parametrize("got", ["stop", "continue"])
def test_a_timeout_goes_on_only_as_its_own_wait_says(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, got: str, since: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "policy")
    step = Step("ship", wait=True, timeout=0, on_timeout=got)

    def again() -> None:
        if since != "kept":
            _again(store, run_id, since, 0)

    _once(monkeypatch, "timeout", again)
    ends = {"stop": ("failed", "ship timed out"), "continue": ("done", "'timed_out': True")}
    status, said = _start(store, run_id, step)
    if since != "kept":
        assert status == "waiting" and "timed out" not in said and "timed_out" not in said
        status, said = _start(store, run_id, step)
    # The wait that is stored says how the run goes on, now and on a replay.
    for _ in range(2):
        want, why = ends[got if since == "kept" else since]
        assert status == want and why in said
        status, said = _start(store, run_id, step)


_VALUES = [
    (True, 1),
    (0, False),
    (1, 1.0),
    ({"ok": [True, {"n": 1}]}, {"ok": [1, {"n": 1}]}),
    ({"ok": [True, {"n": 1}]}, {"ok": [True, {"n": True}]}),
]


@pytest.mark.parametrize("since", ["kept", "other"])
@pytest.mark.parametrize("pair", [*_VALUES, *(pair[::-1] for pair in _VALUES)], ids=json.dumps)
def test_a_signal_that_python_calls_equal_is_another_signal(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, pair: Any, since: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "typed")
    first, second = pair
    assert first == second
    step = Step("ship", wait=True)
    signal(store, run_id, "ship", first)

    def again() -> None:
        if since == "other":
            _drop(store, run_id)
            signal(store, run_id, "ship", second)
            _again(store, run_id, "stop", None)

    def shown(value: Any) -> str:
        return f"outputs={{'ship': {value if isinstance(value, dict) else {'value': value}}"

    _once(monkeypatch, "return", again)
    status, said = _start(store, run_id, step)
    if since == "other":
        assert status == "waiting" and "'ship'" not in said.partition("outputs=")[2][:20]
        status, said = _start(store, run_id, step)
    for _ in range(2):
        assert status == "done" and shown(second if since == "other" else first) in said
        status, said = _start(store, run_id, step)


@pytest.mark.parametrize("since", ["dropped", "open", "approved", "denied"])
@pytest.mark.parametrize("got", ["approve", "deny"])
def test_a_decision_is_not_recorded_on_a_request_asked_since(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, got: str, since: str
) -> None:
    """The run took the decision, and the request was asked again before it was recorded."""

    store, run_id = store_case(tmp_path, backend, "record")
    step = Step("ship", approval=True)
    assert _start(store, run_id, step)[0] == "waiting"
    request = request_of(store, run_id, "ship")
    (approve if got == "approve" else deny)(store, run_id, "ship", by="early", request=request)
    left: list[Any] = []

    def again() -> None:
        _drop(store, run_id)
        if since != "dropped":
            _approval(store, run_id, since)
        left.append(_of_ship(store, run_id))

    before(monkeypatch, step_loop, "record_decision", lambda: contextvars.Context().run(again))
    status, said = _start(store, run_id, step)
    assert status == "waiting" and "sent with" not in said
    assert left == [_of_ship(store, run_id)] and "early" not in repr(left)

    if since in {"dropped", "open"}:
        _approval(store, run_id, "approve")
    status, _said = _start(store, run_id, step)
    assert status == ("denied" if since == "denied" else "done")
    events = _rows(store, run_id, "events")
    (recorded,) = [row for row in events if "approval" in row]
    assert WHO in repr(recorded) and "early" not in repr(recorded)


@pytest.mark.parametrize("at", ["step_wait", "ask_again"])
@pytest.mark.parametrize("decided", ["open", "approve", "approved", "denied"])
def test_a_decision_on_another_call_is_not_taken(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, decided: str, at: str
) -> None:
    """Another start asked with something else to show, after this one looked at the request."""

    store, run_id = store_case(tmp_path, backend, "call")

    def ask(to: str) -> Any:
        return wait_for_approval("ship", store=store, run_id=run_id, shows={"to": to})

    if at == "ask_again":
        with pytest.raises(RunSuspended):
            ask("al")

    def other() -> None:
        with pytest.raises(RunSuspended):
            ask("cy")
        if decided == "open":
            return
        decide = deny if decided == "denied" else approve
        request = request_of(store, run_id, "ship")
        decide(store, run_id, "ship", by=WHO, request=request)
        if decided != "approve":
            with contextlib.suppress(ApprovalDenied):
                ask("cy")

    before(monkeypatch, approvals, at, lambda: contextvars.Context().run(other))
    with pytest.raises(RunSuspended):
        ask("bo")
    # The other start's request and its decision are as they were.
    if decided in {"approve", "approved"}:
        assert ask("cy")["by"] == WHO
    else:
        with pytest.raises(RunSuspended if decided == "open" else ApprovalDenied):
            ask("cy")
    # And this call is asked for itself.
    with pytest.raises(RunSuspended):
        ask("bo")
    approve(store, run_id, "ship", by="di", request=request_of(store, run_id, "ship"))
    assert ask("bo")["by"] == "di"
