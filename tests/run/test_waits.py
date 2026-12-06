"""A run waits for a signal or a deadline."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support import request_of, store_case

from keel import (
    App,
    RunSuspended,
    SignalConflict,
    Step,
    WaitTimedOut,
    approve,
    durable_tool,
    retry_from,
    run,
    run_status,
    signal,
    wait_for,
    wait_for_async,
    wrap_messages,
)
from keel._clock import override_clock
from keel.ops.cli import main as runs_main
from keel.ops.overview import run_lines
from keel.ops.readmodel import load_graph
from keel.runtime import waits as wait_step
from keel.runtime.tool_step import ToolResultError
from keel.spend.ledger import SpendLedger
from keel.store.db import Store


def _start(store: str, run_id: str, on_timeout: str = "stop"):
    steps = (
        Step("countersigned", wait=True, timeout=3600, on_timeout=on_timeout),
        Step("file", prompt="File the contract."),
    )
    model = lambda step: f"filed {step.prior.get('countersigned')}"  # noqa: E731
    return run(
        name="renewal",
        goal="Renew the contract.",
        steps=steps,
        store=store,
        run_id=run_id,
        model=model,
    )


def _deadline(store: str, run_id: str) -> str:
    with Store(store, migrate="off") as db:
        row = db.fetchone(
            "SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:wait:countersigned:0",)
        )
    assert row is not None
    return str(json.loads(row["result"])["deadline"])


def _signal_rows(store: str, run_id: str) -> list[str]:
    with Store(store, migrate="off") as db:
        rows = db.fetchall(
            "SELECT key FROM idempotency WHERE substr(key, 1, ?) = ? ORDER BY key",
            (len(run_id) + 7, f"{run_id}:signal"),
        )
    return [str(row["key"]) for row in rows]


def test_a_signal_after_the_wait_timed_out_is_refused_and_says_what_to_do(
    tmp_path: Path, backend: str, clock, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "late")
    assert _start(store, run_id).status == "waiting"
    clock.advance(3601)
    timed_out = _start(store, run_id)
    assert timed_out.status == "failed"
    deadline = _deadline(store, run_id)

    with pytest.raises(SignalConflict) as caught:
        signal(store, run_id, "countersigned", {"by": "vendor"})
    said = str(caught.value)
    assert f"timed out at {deadline}" in said
    assert "The signal was not stored." in said
    assert f"retry_from(store, {run_id!r}, 'countersigned', by=...)" in said
    assert _signal_rows(store, run_id) == []

    argv = ["signal", run_id, "countersigned", "--payload", '{"by": "vendor"}', "--store", store]
    assert runs_main(argv) == 1
    assert f"timed out at {deadline}" in capsys.readouterr().err
    assert _signal_rows(store, run_id) == []


def test_after_retry_from_the_wait_waits_again_and_reads_a_new_signal(
    tmp_path: Path, backend: str, clock
) -> None:
    store, run_id = store_case(tmp_path, backend, "again")
    _start(store, run_id)
    clock.advance(3601)
    assert _start(store, run_id).status == "failed"

    retry_from(store, run_id, "countersigned", by="ops")
    waiting = _start(store, run_id)
    assert waiting.status == "waiting" and waiting.waiting_on is not None
    signal(store, run_id, "countersigned", {"by": "vendor"})
    done = _start(store, run_id)

    assert done.status == "done"
    assert done.outputs["countersigned"] == {"by": "vendor"}
    assert _signal_rows(store, run_id) == [f"{run_id}:signal:countersigned:0"]


def test_a_wait_that_continued_past_its_deadline_refuses_a_late_signal(
    tmp_path: Path, backend: str, clock
) -> None:
    store, run_id = store_case(tmp_path, backend, "elapsed")
    _start(store, run_id, on_timeout="continue")
    clock.advance(3601)
    assert _start(store, run_id, on_timeout="continue").status == "done"

    with pytest.raises(SignalConflict, match="timed out at"):
        signal(store, run_id, "countersigned", {"by": "vendor"})
    assert _signal_rows(store, run_id) == []


def test_a_second_signal_to_a_signalled_step_wait_is_refused(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "twice")
    _start(store, run_id)
    signal(store, run_id, "countersigned", {"by": "vendor"})
    # Not read yet: the run has not started since.
    with pytest.raises(SignalConflict, match="already has a signal the run has not read"):
        signal(store, run_id, "countersigned", {"by": "someone else"})
    assert _start(store, run_id).status == "done"

    # The same signal again is a retry of the first, and changes nothing.
    signal(store, run_id, "countersigned", {"by": "vendor"})
    with pytest.raises(SignalConflict) as caught:
        signal(store, run_id, "countersigned", {"by": "someone else"})
    assert "already took a signal at" in str(caught.value)
    assert "retry_from" in str(caught.value)
    assert _signal_rows(store, run_id) == [f"{run_id}:signal:countersigned:0"]


def test_a_signal_sent_before_the_run_reaches_the_wait_is_read(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "early")
    signal(store, run_id, "countersigned", {"by": "vendor"})

    done = _start(store, run_id)

    assert done.status == "done" and done.outputs["countersigned"] == {"by": "vendor"}


def test_a_second_different_signal_before_the_run_reaches_the_wait_is_refused(
    tmp_path: Path, backend: str
) -> None:
    """The run is parked on an approval, so it has not reached the wait or written its row."""

    store, run_id = store_case(tmp_path, backend, "early-twice")
    steps = (Step("payment_ok", approval=True), Step("countersigned", wait=True))

    def start():
        return run(name="renewal", goal="g", steps=steps, store=store, run_id=run_id)

    assert start().status == "waiting"
    signal(store, run_id, "countersigned", {"amount": 100})
    signal(store, run_id, "countersigned", {"amount": 100})
    with pytest.raises(SignalConflict, match="already has a signal the run has not read"):
        signal(store, run_id, "countersigned", {"amount": 999})
    approve(store, run_id, "payment_ok", by="cfo", request=request_of(store, run_id, "payment_ok"))

    done = start()

    assert done.status == "done" and done.outputs["countersigned"] == {"amount": 100}
    assert [key for key in _signal_rows(store, run_id) if ":countersigned:" in key] == [
        f"{run_id}:signal:countersigned:0"
    ]


_NOW = datetime(2027, 3, 1, 12, 0, 0, tzinfo=UTC)


def _app(store: str, *steps: Step) -> App:
    return App(name="onboard", goal="g", steps=steps, model=lambda step: "text", store=store)


def test_the_deadline_is_an_aware_datetime_and_matches_the_cli(
    tmp_path: Path, backend: str, capsys
) -> None:
    store, run_id = store_case(tmp_path, backend, "d1")
    app = _app(store, Step("ok", approval=True, timeout=3 * 86400), Step("send"))

    with override_clock(lambda: _NOW):
        result = app.run(run_id)
        status = run_status(store, run_id)
        capsys.readouterr()
        assert runs_main(["show", run_id, "--json", "--store", store]) == 0
    shown = json.loads(capsys.readouterr().out)["waiting_on"]["deadline"]

    assert status.wait_name == "ok"
    assert status.wait_deadline == _NOW + timedelta(days=3)
    assert status.wait_deadline.utcoffset() == timedelta(0)
    assert status.wait_deadline == datetime.fromisoformat(shown)
    assert result.waiting_on is not None and result.waiting_on.deadline == status.wait_deadline

    approve(store, run_id, "ok", by="dana", request=request_of(store, run_id, "ok"))
    assert app.run(run_id).status == "done"
    assert run_status(store, run_id).wait_deadline is None


def test_a_wait_with_no_timeout_has_no_deadline(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "d2")
    app = _app(store, Step("reply", wait=True), Step("send"))

    assert app.run(run_id).status == "waiting"
    status = run_status(store, run_id)

    assert (status.wait_name, status.wait_deadline) == ("reply", None)


def test_the_deadline_is_the_one_of_the_wait_the_run_is_on(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "d3")
    due = datetime(2027, 4, 1, 9, 30, 15, tzinfo=UTC)
    app = _app(
        store,
        Step("first", wait=True, timeout=60),
        Step("second", wait=True, until=lambda: due, on_timeout="continue"),
    )

    with override_clock(lambda: _NOW):
        assert app.run(run_id).status == "waiting"
        assert run_status(store, run_id).wait_deadline == _NOW + timedelta(seconds=60)
        signal(store, run_id, "first", {})
        assert app.run(run_id).status == "waiting"
        status = run_status(store, run_id)

    assert (status.wait_name, status.wait_deadline) == ("second", due)


def _wrapped(path: str, run_id: str = "run"):
    """A client wrapped to run ``run_id`` in ``path``; its own calls are never made."""

    client = SimpleNamespace()
    client.messages = client
    return wrap_messages(client, store=path, spend_cap=1.0, run_id=run_id)


def test_a_second_start_without_a_signal_does_not_rerun(tmp_path) -> None:
    seen: list[int] = []

    @durable_tool
    def lookup() -> str:
        seen.append(1)
        return "note"

    path = str(tmp_path / "park.sqlite")

    def go():
        with _wrapped(path):
            lookup()
            return wait_for("approve")

    with pytest.raises(RunSuspended, match="waiting on approve") as suspended:
        go()
    assert suspended.value.run_id == "run"
    assert suspended.value.name == "approve"
    assert suspended.value.step == "run:wait:approve:0"
    with pytest.raises(RunSuspended):
        go()
    assert seen == [1]
    status = run_status(path, "run", spend_cap=1.0)
    assert status.waiting is True
    assert status.wait_name == "approve"
    with Store(path, policy=None) as store:
        graph = load_graph(store, "run")
        listed = run_lines(store)
    assert graph.nodes[0].status == "waiting"
    assert "approve" in graph.nodes[0].detail
    assert listed[0].status == "waiting"
    ledger = SpendLedger(path)
    try:
        assert ledger.rows("run") == []
    finally:
        ledger.close()


def test_signal_before_the_wait_returns_without_suspending(tmp_path) -> None:
    path = str(tmp_path / "early.sqlite")
    signal(path, "run", "approve", "yes")
    signal(path, "run", "approve", "yes")
    with _wrapped(path):
        assert wait_for("approve") == "yes"
    with _wrapped(path):
        assert wait_for("approve") == "yes"
    status = run_status(path, "run", spend_cap=1.0)
    assert status.waiting is False
    assert status.wait_name == ""


def test_a_different_payload_or_one_that_is_not_json_is_refused(tmp_path) -> None:
    path = str(tmp_path / "clash.sqlite")
    signal(path, "run", "approve", {"ok": True}, signal_id="once")
    signal(path, "run", "approve", {"ok": True}, signal_id="once")
    with pytest.raises(SignalConflict, match="different outcome"):
        signal(path, "run", "approve", {"ok": False}, signal_id="once")
    with pytest.raises(SignalConflict, match="different outcome"):
        signal(path, "run", "approve", {"ok": False}, occurrence=0)
    with pytest.raises(ToolResultError, match="not JSON"):
        signal(path, "run", "approve", object())
    with _wrapped(path):
        assert wait_for("approve") == {"ok": True}


def test_a_timeout_is_stored_and_replayed(tmp_path) -> None:
    path = str(tmp_path / "late.sqlite")
    with _wrapped(path):
        with pytest.raises(RunSuspended):
            wait_for("approve", timeout=0)
    with _wrapped(path):
        with pytest.raises(WaitTimedOut, match="timed out"):
            wait_for("approve", timeout=0)
    with _wrapped(path):
        with pytest.raises(WaitTimedOut, match="timed out"):
            wait_for("approve")
    with pytest.raises(SignalConflict):
        signal(path, "run", "approve", "late", occurrence=0)
    status = run_status(path, "run", spend_cap=1.0)
    assert status.waiting is False


def test_two_runs_waiting_on_the_same_name_stay_apart(tmp_path) -> None:
    path = str(tmp_path / "both.sqlite")

    async def park(run_id: str) -> str:
        with _wrapped(path, run_id):
            try:
                return await wait_for_async("approve")
            except RunSuspended as suspended:
                return suspended.run_id

    async def both() -> list[str]:
        return list(await asyncio.gather(park("a"), park("b")))

    assert sorted(asyncio.run(both())) == ["a", "b"]
    signal(path, "a", "approve", "yes-a")
    with _wrapped(path, "a"):
        assert wait_for("approve") == "yes-a"
    with _wrapped(path, "b"):
        with pytest.raises(RunSuspended) as still:
            wait_for("approve")
    assert still.value.run_id == "b"
    assert run_status(path, "a", spend_cap=1.0).waiting is False
    assert run_status(path, "b", spend_cap=1.0).wait_name == "approve"


def test_encode_and_decode_round_trip(tmp_path) -> None:
    path = str(tmp_path / "coded.sqlite")

    def encode(value):
        return {"n": value.n}

    def decode(payload):
        return SimpleNamespace(n=payload["n"])

    signal(path, "run", "approve", SimpleNamespace(n=3), encode=encode)
    with _wrapped(path):
        assert wait_for("approve", decode=decode).n == 3


def test_two_waits_of_one_name_bind_signals_in_order(tmp_path) -> None:
    path = str(tmp_path / "queue.sqlite")
    signal(path, "run", "approve", "before-0")
    signal(path, "run", "approve", "before-1")

    def both():
        with _wrapped(path):
            first = wait_for("approve")
            second = wait_for("approve")
            return first, second

    assert both() == ("before-0", "before-1")
    assert both() == ("before-0", "before-1")

    path_after = str(tmp_path / "after.sqlite")

    def park():
        with _wrapped(path_after):
            return wait_for("approve"), wait_for("approve")

    with pytest.raises(RunSuspended) as first:
        park()
    signal(path_after, "run", "approve", "after-0", step=first.value.step)
    with pytest.raises(RunSuspended) as second:
        park()
    assert second.value.step == "run:wait:approve:1"
    signal(path_after, "run", "approve", "after-1", occurrence=1)
    assert park() == ("after-0", "after-1")
    assert park() == ("after-0", "after-1")


def test_a_timeout_on_the_first_wait_does_not_block_the_second(tmp_path) -> None:
    path = str(tmp_path / "skip.sqlite")
    with _wrapped(path):
        with pytest.raises(RunSuspended):
            wait_for("approve", timeout=0)
    with _wrapped(path):
        with pytest.raises(WaitTimedOut):
            wait_for("approve")
        with pytest.raises(RunSuspended) as parked:
            wait_for("approve")
    assert parked.value.step == "run:wait:approve:1"
    signal(path, "run", "approve", "next")
    with _wrapped(path):
        with pytest.raises(WaitTimedOut):
            wait_for("approve")
        assert wait_for("approve") == "next"


def test_a_pinned_resume_stays_on_the_first_occurrence(tmp_path) -> None:
    path = str(tmp_path / "pin.sqlite")
    with pytest.raises(RunSuspended) as first:
        wait_for("approve", store=path, run_id="run")
    with pytest.raises(RunSuspended) as second:
        wait_for("approve", store=path, run_id="run")
    assert first.value.step == "run:wait:approve:0"
    assert second.value.step == "run:wait:approve:0"
    signal(path, "run", "approve", "yes")
    assert wait_for("approve", store=path, run_id="run") == "yes"
    assert wait_for("approve", store=path, run_id="run") == "yes"


def test_a_signal_written_in_the_outcome_gap_is_kept(tmp_path) -> None:
    path = str(tmp_path / "gap.sqlite")
    with pytest.raises(RunSuspended):
        wait_for("approve", store=path, run_id="run", timeout=0)

    def hook(conn) -> None:
        at = "2020-01-01T00:00:00+00:00"
        wait_step._put_signal(
            conn, at, "run", "approve", 0, "yes", wait_step._canonical("yes"), None
        )

    wait_step.before_outcome = hook
    try:
        assert wait_for("approve", store=path, run_id="run", timeout=0) == "yes"
    finally:
        wait_step.before_outcome = None
    with pytest.raises(SignalConflict):
        signal(path, "run", "approve", "no", occurrence=0)


def test_an_unnumbered_signal_key_is_not_a_signal(tmp_path) -> None:
    path = str(tmp_path / "legacy.sqlite")
    with pytest.raises(RunSuspended):
        wait_for("approve", store=path, run_id="run")
    with Store(path, policy=None) as store, store.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'wait', 'completed', ?, ?)",
            (
                "run:signal:approve",
                '{"kind":"signal","name":"approve","payload":"yes","canonical":"\\"yes\\""}',
                "2020-01-01T00:00:00+00:00",
            ),
        )
    with pytest.raises(RunSuspended):
        wait_for("approve", store=path, run_id="run")
