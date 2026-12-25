"""durable_tool: one stored result per call, retries, prices, replay and running off the loop."""

import asyncio
import contextlib
import contextvars
import gc
import io
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import typing
import warnings
from collections.abc import Callable, Coroutine
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.byo_openai import FakeOpenAI
from tests.support import expire_spend, hold_deadline, outlive_lease, reserve_hold, store_case

from keel import (
    PermissionDenied,
    Policy,
    Retry,
    Step,
    StepMismatch,
    Tool,
    ToolCost,
    current_attempt,
    current_step_key,
    durable_tool,
    note_tool_cost,
    render_report,
    run,
    run_report,
    run_status,
    wrap_messages,
    wrap_openai,
)
from keel._aio import off_loop
from keel._clock import override_clock, with_retry_clock
from keel.errors import BudgetExceeded, LeaseHeld, RunCancelled
from keel.ops.actions import cancel_run
from keel.ops.cli import main as runs_main
from keel.ops.readmodel import load_graph
from keel.runtime import drain, tool_hold, tool_step
from keel.runtime.control import record_cap
from keel.runtime.drain import Drained
from keel.runtime.tool_step import ToolResultError
from keel.spend.ledger import HOLD_PROVIDER, HoldLost, SpendLedger
from keel.store.db import Store
from keel.store.idempotency import Idempotency
from keel.store.readonly import open_readonly

_ROOT = Path(__file__).resolve().parents[2]
_CAP, _COST = 0.30, 0.25
# Interpreter and Postgres startup on a loaded machine can pass 5s. The wait ends when the
# child exits, so a crash still fails at once.
_CHILD_LIMIT = 60
# The clock is frozen, so this lease is renewed every 0.1 s and runs out only when moved past.
_LEASE = 0.3


class _Clock:
    """A retry clock that sleeps by moving ``now``; with ``crash`` set, the first sleep exits."""

    def __init__(self, now: float = 0.0, crash: bool = False) -> None:
        self.now = now
        self.slept: list[float] = []
        self.crash = crash

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if self.crash:
            self.now += min(seconds, 4.0)
            self.crash = False
            raise SystemExit(1)
        self.now += seconds


def _retry(max_attempts: int = 3, backoff: float = 0, clock=None, **more) -> Retry:
    return with_retry_clock(
        Retry(max_attempts=max_attempts, backoff=backoff, **more), clock or _Clock()
    )


def _tool(fn, path: str, name: str = "lookup", run_id: str = "run", **more):
    return durable_tool(fn, store=path, run_id=run_id, name=name, **more)


def _open(store: str, run_id: str = "run", cap: float = 1.0) -> None:
    """Open a wrapped run with ``cap``, as the loop that calls the tools would."""

    client = SimpleNamespace()
    client.messages = client
    with wrap_messages(client, store=store, spend_cap=cap, run_id=run_id):
        pass


def _keys(path) -> list[str]:
    with Store(path, policy=None) as store:
        return [row["key"] for row in store.fetchall("SELECT key FROM idempotency ORDER BY key")]


def _result(path: str, key: str) -> str | None:
    with Store(path, policy=None) as store:
        row = store.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
    return None if row is None else str(row["result"])


def _rows(path: str, run_id: str = "run"):
    ledger = SpendLedger(path)
    try:
        return ledger.rows(run_id)
    finally:
        ledger.close()


def _settled(path: str, run_id: str = "run") -> list[float]:
    return [row.cost_usd for row in _rows(path, run_id) if row.status == "settled"]


def _total(path: str, run_id: str = "run") -> float:
    ledger = SpendLedger(path)
    try:
        return ledger.total(run_id)
    finally:
        ledger.close()


def _expire(path: str, run_id: str = "run") -> None:
    with Store(path, policy=None) as store, store.transaction() as conn:
        conn.execute("UPDATE spend SET lease_expires_at = ? WHERE run_id = ?", (1.0, run_id))


def _hold_count(path: str, run_id: str = "run") -> int:
    with Store(path) as db:
        row = db.fetchone(
            "SELECT COUNT(*) AS n FROM spend WHERE provider = ? AND run_id = ?",
            (HOLD_PROVIDER, run_id),
        )
    return 0 if row is None else int(row["n"])


def _show(path: str) -> dict:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert runs_main(["show", "run", "--store", path, "--json"]) == 0
    return json.loads(buf.getvalue())


def _spend_nodes(path: str, run_id: str = "run") -> list:
    with open_readonly(path) as reader:
        return [node for node in load_graph(reader, run_id).nodes if node.kind == "spend"]


def _secret() -> str:
    # Assembled at run time so secret scanners do not read the file as holding a key.
    return "sk" + "-" + "q7z3" * 12


def _miss_once(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    """The next read of ``key`` finds no row, as if a second worker raced the first."""

    real = tool_step._load
    pending = {"yes": True}

    def miss(store, name):
        if pending["yes"] and name == key:
            pending["yes"] = False
            return None
        return real(store, name)

    monkeypatch.setattr(tool_step, "_load", miss)


class _Seam:
    """Holds the tool's commit between storing its result and settling its spend.

    ``sent_close`` counts ``close_bill`` calls sent to the pool, so the test knows, on the
    loop and without waiting, whether the cancelled call already asked to close its ledger.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reached, self.go, self.closed = threading.Event(), threading.Event(), threading.Event()
        self.sent_close = 0
        real_close = tool_step.close_bill

        def seam() -> None:
            self.reached.set()
            assert self.go.wait(30)

        def close(bill: Any) -> None:
            real_close(bill)
            self.closed.set()

        async def spy(fn: Callable[..., Any], /, *args: Any) -> Any:
            if fn is close:
                self.sent_close += 1
            return await off_loop(fn, *args)

        monkeypatch.setattr(tool_step, "_after_tool_checkpoint", seam)
        monkeypatch.setattr(tool_step, "close_bill", close)
        monkeypatch.setattr(tool_step, "off_loop", spy)
        monkeypatch.setattr(tool_hold, "off_loop", spy)

    async def cancel_inside(self, call: Coroutine[Any, Any, object]) -> None:
        task = asyncio.create_task(call)
        assert await asyncio.to_thread(self.reached.wait, 30)
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        if self.sent_close:
            # The cancelled call asked to close its ledger mid-commit: let the close finish
            # before the commit goes on, as a free pool thread would.
            assert await asyncio.to_thread(self.closed.wait, 30)
        self.go.set()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("retry", [None, Retry(max_attempts=2)], ids=["once", "retry"])
def test_a_cancel_between_storing_and_settling_leaves_the_spend_settled(
    tmp_path: Any, backend: str, retry: Retry | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "cancel-commit")
    _open(store, run_id, _CAP)
    bodies: list[str] = []

    async def lookup(q: str) -> str:
        bodies.append(q)
        return f"answer:{q}"

    seam = _Seam(monkeypatch)
    asyncio.run(
        seam.cancel_inside(_tool(lookup, store, run_id=run_id, cost=_COST, retry=retry)("a"))
    )

    assert seam.sent_close == 1
    rows = _rows(store, run_id)
    assert [(row.status, row.cost_usd) for row in rows] == [("settled", pytest.approx(_COST))]
    # A row left reserved would drop out of the cap once its lease ran out.
    expire_spend(store, run_id)
    with pytest.raises(BudgetExceeded):
        asyncio.run(_tool(lookup, store, "other", run_id=run_id, cost=_COST)("b"))
    assert bodies == ["a"]


@pytest.fixture
def on_loop(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """``(name, ran on the loop's thread)`` for each watched store call, in order."""

    seen: list[tuple[str, bool]] = []
    loop_thread = threading.get_ident()

    def watched(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            seen.append((name, threading.get_ident() == loop_thread))
            return real(*args)

        return call

    for name in ("release_tool", "renew_bill", "_release_for_drain", "close_bill"):
        monkeypatch.setattr(tool_step, name, watched(name, getattr(tool_step, name)))
    return seen


def _all_off_loop(seen: list[tuple[str, bool]], *names: str) -> None:
    assert set(names) <= {name for name, _ in seen}
    assert [name for name, ran_on_loop in seen if ran_on_loop] == []


def _flaky_priced(path: str, lookup, **retry) -> Any:
    record_cap(path, "run", 1.0)
    return _tool(lookup, path, cost=0.1, retry=Retry(max_attempts=3, **retry))


def test_renewals_and_releases_between_attempts_run_off_the_loop(
    tmp_path: Any, on_loop: list[tuple[str, bool]]
) -> None:
    store = str(tmp_path / "between.sqlite")
    attempts: list[int] = []

    async def lookup() -> str:
        attempts.append(1)
        if len(attempts) == 2:
            cancel_run(store, "run", by="ops")
        raise TimeoutError("try again")

    with pytest.raises(RunCancelled):
        asyncio.run(_flaky_priced(store, lookup)())

    assert len(attempts) == 2
    # The renewal before the second attempt, the release once the run was cancelled, the close.
    _all_off_loop(on_loop, "renew_bill", "release_tool", "close_bill")


def test_a_drain_during_the_backoff_releases_the_hold_off_the_loop(
    tmp_path: Any, on_loop: list[tuple[str, bool]]
) -> None:
    async def lookup() -> str:
        drain.request_drain()
        raise TimeoutError("try again later")

    try:
        with pytest.raises(Drained):
            asyncio.run(_flaky_priced(str(tmp_path / "drain.sqlite"), lookup, backoff=60)())
    finally:
        drain.clear_drain()

    _all_off_loop(on_loop, "_release_for_drain")


def test_a_result_a_peer_stored_releases_the_hold_off_the_loop(
    tmp_path: Any, on_loop: list[tuple[str, bool]], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_before = tool_step._ToolBase._before_attempt_async
    checks: list[int] = []

    async def before(self: Any, *args: Any) -> object:
        checks.append(1)
        if len(checks) == 2:
            # As if a peer stored the result while this caller backed off.
            return tool_step._Hit("from a peer")
        return await real_before(self, *args)

    monkeypatch.setattr(tool_step._ToolBase, "_before_attempt_async", before)

    async def lookup() -> str:
        raise TimeoutError("try again")

    assert asyncio.run(_flaky_priced(str(tmp_path / "peer.sqlite"), lookup)()) == "from a peer"
    _all_off_loop(on_loop, "release_tool", "close_bill")


def test_a_result_stored_before_the_body_closes_the_ledger_off_the_loop(
    tmp_path: Any, on_loop: list[tuple[str, bool]], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "ready.sqlite")
    record_cap(store, "run", 1.0)
    monkeypatch.setattr(
        tool_step._ToolBase, "_replay_saved", lambda *_args: tool_step._Hit("stored")
    )
    ran: list[int] = []

    async def lookup() -> str:
        ran.append(1)
        return "fresh"

    assert asyncio.run(_tool(lookup, store, cost=0.1)()) == "stored"
    assert ran == []
    assert on_loop == [("close_bill", False)]


def test_transactional_once_commits_together_and_replays() -> None:
    def count(store: Store, table: str) -> int:
        return int(store.fetchone(f"SELECT COUNT(*) AS n FROM {table}")["n"])

    def write(conn, fail: bool):
        conn.execute("INSERT INTO run_parent(run_id, parent_run_id) VALUES ('k', 'hello')")
        if fail:
            raise RuntimeError("died before commit")
        return {"saved": True}

    with Store() as store:
        idem = Idempotency(store)
        with pytest.raises(RuntimeError, match="died before commit"):
            idem.once("k", lambda conn: write(conn, True))
        assert (count(store, "run_parent"), count(store, "idempotency")) == (0, 0)

        first = idem.once("k", lambda conn: write(conn, False))
        second = idem.once("k", lambda conn: write(conn, False))
        assert (first.replayed, second.replayed) == (False, True)
        assert second.value == {"saved": True}
        assert count(store, "run_parent") == 1


@pytest.mark.parametrize("cost", [None, 0.2])
def test_a_failed_attempt_keeps_the_step_until_the_count_is_stored(
    tmp_path, backend: str, cost: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A second worker that comes while attempt 1's failure is written finds the step held, and
    # does not run attempt 1 again.
    path, run_id = store_case(tmp_path, backend, "gap")
    record_cap(path, run_id, 1.0)
    calls: list[int] = []
    gap, resume = threading.Event(), threading.Event()
    real_remember = tool_step._remember

    def remember(*args, **kwargs):
        gap.set()
        assert resume.wait(2)
        return real_remember(*args, **kwargs)

    def fn() -> str:
        calls.append(current_attempt())
        if calls == [1]:
            raise TimeoutError("later")
        return "ok"

    def tool():
        return _tool(fn, path, "notify", run_id=run_id, cost=cost, retry=_retry())

    caught: list[str] = []

    def run_other() -> None:
        try:
            tool()()
        except LeaseHeld:
            caught.append("held")
        else:
            caught.append("ran")

    owner = threading.Thread(target=tool())
    second = threading.Thread(target=run_other)
    monkeypatch.setattr(tool_step, "_remember", remember)
    try:
        owner.start()
        assert gap.wait(2)
        second.start()
        second.join(2)
        assert not second.is_alive()
        assert caught == ["held"]
        assert calls == [1]
    finally:
        resume.set()
        owner.join(2)
    assert not owner.is_alive()
    assert calls == [1, 2]
    assert _hold_count(path, run_id) == 0


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("priced", [False, True], ids=["unpriced", "priced"])
def test_a_null_result_runs_once(
    tmp_path, priced: bool, is_async: bool, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, run_id = store_case(tmp_path, backend, "null")
    seen: list[int] = []

    def empty() -> None:
        seen.append(1)

    async def async_empty() -> None:
        empty()

    record_cap(path, run_id, 1.0)

    def call() -> object:
        fn = async_empty if is_async else empty
        tool = _tool(fn, path, "empty", run_id=run_id, cost=0.05 if priced else None)
        return asyncio.run(tool()) if is_async else tool()

    assert call() is None
    _miss_once(monkeypatch, f"{run_id}:tool:empty:0")
    assert call() is None
    # A new wrapper that finds the stored row replays it.
    assert call() is None
    assert seen == [1]
    if priced:
        assert _settled(path, run_id) == [pytest.approx(0.05)]


class NoteError(Exception):
    def __init__(self, code: int, detail: str) -> None:
        super().__init__(code, detail)
        self.code = code
        self.detail = detail


class WidgetError(Exception):
    def __init__(self, widget: object) -> None:
        if not hasattr(widget, "ready"):
            raise TypeError("widget")
        super().__init__("widget failed")


@pytest.mark.parametrize(
    ("make_error", "options"),
    [
        pytest.param(lambda: ValueError("nope"), {}, id="plain"),
        pytest.param(lambda: ValueError("nope"), {"cost": 0.2}, id="priced-releases-its-hold"),
        pytest.param(
            lambda: ValueError("nope"),
            {"retry": Retry(max_attempts=3, retry_on=(TimeoutError,))},
            id="an-error-retry-on-does-not-name",
        ),
        pytest.param(lambda: NoteError(7, "missing"), {}, id="custom-arguments"),
        # The replay makes the error with ``cls.__new__`` and the stored ``args``, so a
        # constructor that would refuse them is never called.
        pytest.param(
            lambda: WidgetError(SimpleNamespace(ready=True)), {}, id="constructor-refuses-the-args"
        ),
    ],
)
def test_a_stored_failure_is_not_run_again(
    tmp_path, backend: str, make_error: Callable[[], Exception], options: dict
) -> None:
    path, run_id = store_case(tmp_path, backend, "fail")
    record_cap(path, run_id, 1.0)
    seen: list[int] = []

    def boom() -> None:
        seen.append(1)
        raise make_error()

    def call() -> BaseException:
        with pytest.raises(type(make_error())) as caught:
            _tool(boom, path, "boom", run_id=run_id, **options)()
        return caught.value

    live, replayed = call(), call()

    assert seen == [1]
    assert (str(replayed), replayed.args, vars(replayed)) == (str(live), live.args, vars(live))
    if "cost" in options:
        assert [(row.status, row.cost_usd) for row in _rows(path, run_id)] == [("released", 0)]
        assert run_status(path, run_id, spend_cap=1.0).charged_usd == 0


def _worker(argv: list[str]) -> int:
    """The child process: run one tool once. ``mode`` is ``plain`` (unpriced, returns None),
    ``null`` (priced, returns None) or an amount (priced, returns ``ToolCost`` of it)."""

    import keel

    print(keel.__file__, flush=True)
    calls, store, run_id, mode = Path(argv[1]), argv[2], argv[3], argv[4]
    hold = os.environ.get("KEEL_HOLD_INSIDE_TOOL")
    if mode != "plain":
        record_cap(store, run_id, 1.0)

    def body() -> object:
        with calls.open("a", encoding="utf-8") as handle:
            handle.write("call\n")
            handle.flush()
            os.fsync(handle.fileno())
        if os.environ.get("KEEL_EXIT_IN_TOOL") == "1":
            os._exit(9)
        if hold:
            Path(hold).mkdir(parents=True, exist_ok=True)
            (Path(hold) / "ready").write_text("ready")
            deadline = time.monotonic() + 8
            while not (Path(hold) / "go").exists():
                if time.monotonic() >= deadline:
                    os._exit(9)
                time.sleep(0.05)
        if mode in ("plain", "null"):
            return None
        return ToolCost("ok", float(mode)) if float(mode) else "ok"

    name = os.environ.get("KEEL_TOOL_NAME") or {"plain": "notify", "null": "empty"}.get(
        mode, "charge"
    )
    tool = _tool(body, store, name, run_id=run_id, cost=None if mode == "plain" else 0.05)
    try:
        result = tool()
    except LeaseHeld as exc:
        print(f"lease held on {exc}.", file=sys.stderr, flush=True)
        return 1
    assert mode not in ("plain", "null") or result is None
    return 0


def _child(
    directory: Path,
    *,
    mode: str = "plain",
    store: str = "",
    run_id: str = "run",
    tool_name: str = "",
    exit_in_tool: bool = False,
    exit_after: bool = False,
    hold_inside: Path | None = None,
    hold_after: Path | None = None,
) -> subprocess.Popen[str]:
    """Start this file as a ``_worker`` process; ``calls.txt`` in ``directory`` counts calls."""

    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["KEEL_TOOL_WORKER"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (_ROOT / "src", _ROOT, _ROOT / "tests"))
    for name, value in (
        ("KEEL_TOOL_NAME", tool_name),
        ("KEEL_EXIT_IN_TOOL", "1" if exit_in_tool else ""),
        ("HOOK_EXIT_AFTER_CHECKPOINT", "1" if exit_after else ""),
        ("KEEL_HOLD_INSIDE_TOOL", str(hold_inside or "")),
        ("HOOK_HOLD_AFTER_CHECKPOINT", str(hold_after or "")),
    ):
        if value:
            env[name] = value
    store = store or str(directory / "run.sqlite")
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), str(directory / "calls.txt"), store]
        + [run_id, mode],
        cwd=_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _done(proc: subprocess.Popen) -> subprocess.CompletedProcess[str]:
    try:
        out, err = proc.communicate(timeout=_CHILD_LIMIT)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        raise AssertionError(f"still running after {_CHILD_LIMIT}s\n{out}\n{err}") from None
    return subprocess.CompletedProcess(proc.args, proc.returncode or 0, out, err)


def _run_child(directory: Path, **options) -> subprocess.CompletedProcess[str]:
    return _done(_child(directory, **options))


def _wait_for(path: Path, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + _CHILD_LIMIT
    while not path.exists():
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise AssertionError(f"exited {proc.returncode} before {path.name}\n{out}\n{err}")
        assert time.monotonic() < deadline, f"missing {path}"
        time.sleep(0.05)


def _call_count(directory: Path) -> int:
    path = directory / "calls.txt"
    return path.read_text(encoding="utf-8").count("call\n") if path.exists() else 0


def _spent(store: str, run_id: str) -> tuple[int, int, float, float]:
    """Reserved and settled rows, settled and charged dollars."""

    status = run_status(store, run_id, spend_cap=1.0)
    return status.reserved, status.settled, status.settled_usd, status.charged_usd


def test_two_processes_run_a_null_priced_tool_once(tmp_path) -> None:
    store = str(tmp_path / "null.sqlite")
    first, second = (_child(tmp_path, mode="null", store=store) for _ in range(2))
    done = [_done(first), _done(second)]
    assert [one.returncode for one in done].count(0) >= 1
    for one in done:
        assert one.returncode in {0, 1}, one.stderr
        if one.returncode == 1:
            assert "lease held" in one.stderr
    assert _call_count(tmp_path) == 1
    assert _spent(store, "run") == (0, 1, pytest.approx(0.05), pytest.approx(0.05))


def test_an_orphan_toolcost_settles_at_the_actual_amount(tmp_path) -> None:
    assert _run_child(tmp_path / "clean", mode="0.1").returncode == 0
    crashed = tmp_path / "crash"
    assert _run_child(crashed, mode="0.1", exit_after=True).returncode == 9
    assert _call_count(crashed) == 1
    assert _run_child(crashed, mode="0.1").returncode == 0
    assert _call_count(crashed) == 1
    _expire(str(crashed / "run.sqlite"))
    for directory in (crashed, tmp_path / "clean"):
        assert _spent(str(directory / "run.sqlite"), "run") == (
            0,
            1,
            pytest.approx(0.10),
            pytest.approx(0.10),
        )


def test_the_owner_and_the_replayer_settle_once(tmp_path, backend: str) -> None:
    trial = tmp_path / "trial"
    store, run_id = store_case(tmp_path, backend, "own")
    hold = trial / "hold"
    where = {"store": store, "run_id": run_id, "mode": "0.05"}
    owner = _child(trial, hold_after=hold, **where)
    _wait_for(hold / "ready", owner)
    replayer = _run_child(trial, **where)
    assert replayer.returncode == 0, replayer.stderr
    (hold / "go").write_text("go")
    owned = _done(owner)
    assert owned.returncode == 0, owned.stderr
    assert _spent(store, run_id) == (0, 1, pytest.approx(0.05), pytest.approx(0.05))


def test_two_threads_run_an_unpriced_tool_once(tmp_path, backend: str) -> None:
    for index in range(20):
        path, run_id = store_case(tmp_path, backend, f"thr{index}")
        calls: list[int] = []
        inside, release = threading.Event(), threading.Event()
        outcomes: list[str] = []

        def fn(calls=calls, inside=inside, release=release) -> None:
            calls.append(1)
            inside.set()
            assert release.wait(2)

        def run(path=path, outcomes=outcomes, run_id=run_id, fn=fn) -> None:
            try:
                assert _tool(fn, path, "notify", run_id=run_id)() is None
            except LeaseHeld:
                outcomes.append("held")
                return
            outcomes.append("ok")

        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads:
            thread.start()
        assert inside.wait(2)
        deadline = time.monotonic() + 2
        while not outcomes and time.monotonic() < deadline:
            time.sleep(0.01)
        assert outcomes == ["held"]
        assert calls == [1]
        assert _hold_count(path, run_id) == 1
        assert _rows(path, run_id) == []
        assert _spent(path, run_id) == (0, 0, 0, 0)
        release.set()
        for thread in threads:
            thread.join(2)
            assert not thread.is_alive()
        assert sorted(outcomes) == ["held", "ok"]
        assert _tool(fn, path, "notify", run_id=run_id)() is None
        assert calls == [1]
        assert _hold_count(path, run_id) == 0


def test_an_expired_unpriced_lease_fences_the_first_owner(tmp_path, backend: str) -> None:
    path, run_id = store_case(tmp_path, backend, "fence")
    calls: list[int] = []
    inside, release = threading.Event(), threading.Event()

    def fn() -> str:
        calls.append(1)
        if len(calls) == 1:
            inside.set()
            assert release.wait(2)
        return "ok"

    errors: list[str] = []

    def owner() -> None:
        try:
            _tool(fn, path, "notify", run_id=run_id)()
        except HoldLost:
            errors.append("lost")

    thread = threading.Thread(target=owner)
    thread.start()
    assert inside.wait(2)
    _expire(path, run_id)
    assert _tool(fn, path, "notify", run_id=run_id)() == "ok"
    release.set()
    thread.join(2)
    assert not thread.is_alive()
    assert errors == ["lost"]
    assert calls == [1, 1]
    assert _tool(fn, path, "notify", run_id=run_id)() == "ok"
    assert calls == [1, 1]
    assert _rows(path, run_id) == []
    assert _hold_count(path, run_id) == 0


def test_an_old_unpriced_step_without_a_lease_still_resumes(tmp_path) -> None:
    fresh = str(tmp_path / "fresh.sqlite")
    Store(fresh).close()
    seen: list[str] = []

    def fn() -> str:
        seen.append("ran")
        return "ok"

    assert _tool(fn, fresh, "notify")() == "ok"
    assert seen == ["ran"]
    assert _rows(fresh) == []
    assert _hold_count(fresh) == 0

    # A step stored before tools held leases: no cost field and no spend row.
    done = str(tmp_path / "done.sqlite")
    assert _tool(fn, done, "notify")() == "ok"
    payload = json.loads(_result(done, "run:tool:notify:0"))
    payload.pop("cost_usd", None)
    with Store(done) as store, store.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET result = ? WHERE key = ?",
            (json.dumps(payload), "run:tool:notify:0"),
        )
        conn.execute("DELETE FROM spend")
    assert _tool(lambda: seen.append("again") or "nope", done, "notify")() == "ok"
    assert seen == ["ran", "ran"]
    assert _rows(done) == []


def test_two_processes_run_an_unpriced_tool_once(tmp_path, backend: str) -> None:
    trial = tmp_path / "trial"
    store, run_id = store_case(tmp_path, backend, "proc")
    hold = trial / "hold"
    owner = _child(trial, hold_inside=hold, store=store, run_id=run_id)
    _wait_for(hold / "ready", owner)
    other = _run_child(trial, store=store, run_id=run_id)
    assert other.returncode == 1, other.stderr
    assert "lease held" in other.stderr
    assert str(_ROOT / "src" / "keel" / "__init__.py") in other.stdout
    assert _call_count(trial) == 1
    (hold / "go").write_text("go")
    owned = _done(owner)
    assert owned.returncode == 0, owned.stderr
    assert _call_count(trial) == 1
    assert _spent(store, run_id) == (0, 0, 0, 0)
    assert _hold_count(store, run_id) == 0


def test_a_crash_after_an_unpriced_checkpoint_drops_the_hold(tmp_path, backend: str) -> None:
    trial = tmp_path / "gap"
    store, run_id = store_case(tmp_path, backend, "gap")
    assert _run_child(trial, exit_after=True, store=store, run_id=run_id).returncode == 9
    assert _call_count(trial) == 1
    assert _hold_count(store, run_id) == 1
    assert _spent(store, run_id) == (0, 0, 0, 0)
    assert _run_child(trial, store=store, run_id=run_id).returncode == 0
    assert _call_count(trial) == 1
    assert _hold_count(store, run_id) == 0
    assert _spent(store, run_id) == (0, 0, 0, 0)


def test_an_unpriced_crash_resumes_as_priced_spend(tmp_path, backend: str, capsys) -> None:
    trial = tmp_path / "up"
    store, run_id = store_case(tmp_path, backend, "up")
    where = {"store": store, "run_id": run_id, "tool_name": "notify"}
    assert _run_child(trial, exit_in_tool=True, **where).returncode == 9
    assert _call_count(trial) == 1
    _expire(store, run_id)
    resumed = _run_child(trial, mode="0.05", **where)
    assert resumed.returncode == 0, resumed.stderr
    assert _call_count(trial) == 2
    rows = _rows(store, run_id)
    assert [(row.provider, row.status, row.cost_usd) for row in rows] == [
        ("tool", "settled", pytest.approx(0.05))
    ]
    assert _total(store, run_id) == pytest.approx(0.05)
    assert _spent(store, run_id) == (0, 1, pytest.approx(0.05), pytest.approx(0.05))
    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["settled_usd"] == pytest.approx(0.05)
    assert _spend_nodes(store, run_id)[0].cost_usd == pytest.approx(0.05)
    # The spend counts toward the cap.
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET result = ? WHERE key = ?",
            (json.dumps({"kind": "wrap_cap", "cap": 0.05}), f"{run_id}:wrap_cap"),
        )
    with pytest.raises(BudgetExceeded):
        _tool(lambda: "x", store, "extra", run_id=run_id, cost=0.05)()


@pytest.mark.parametrize(("first", "then"), [("plain", "0.05"), ("0.05", "plain")])
def test_a_live_lease_blocks_a_price_change(tmp_path, backend: str, first: str, then: str) -> None:
    trial = tmp_path / "live"
    store, run_id = store_case(tmp_path, backend, "live")
    where = {"store": store, "run_id": run_id, "tool_name": "notify"}
    assert _run_child(trial, mode=first, exit_in_tool=True, **where).returncode == 9
    changed = _run_child(trial, mode=then, **where)
    assert changed.returncode == 1
    assert "lease held" in changed.stderr
    assert _call_count(trial) == 1
    if then == "plain":
        # Once the lease runs out, the priced crash resumes unpriced and releases its row.
        _expire(store, run_id)
        resumed = _run_child(trial, **where)
        assert resumed.returncode == 0, resumed.stderr
        assert _call_count(trial) == 2
        assert _hold_count(store, run_id) == 0
        assert [(row.status, row.cost_usd) for row in _rows(store, run_id)] == [("released", 0)]
        assert _total(store, run_id) == 0
        assert _spent(store, run_id) == (0, 0, 0, 0)


def _hold(ledger: SpendLedger, name: str) -> int:
    return reserve_hold(
        ledger,
        run_id="run",
        model=name,
        step_key=f"run:tool:{name}:0",
        owner_token="owner",
        lease_seconds=30,
    )


def test_a_stale_token_cannot_delete_another_owners_hold_and_settle_makes_tool_spend(
    tmp_path,
) -> None:
    path = str(tmp_path / "token.sqlite")
    ledger = SpendLedger(path)
    try:
        row_id = _hold(ledger, "notify")
        with pytest.raises(HoldLost):
            ledger.release(row_id, owner_token="stale")
        assert _hold_count(path) == 1
        ledger.release(row_id, owner_token="owner")
        assert _hold_count(path) == 0

        row_id = _hold(ledger, "notify")
        ledger.settle(row_id, input_tokens=0, output_tokens=0, cost_usd=0.05, owner_token="owner")
        assert [(row.provider, row.status, row.cost_usd) for row in ledger.rows("run")] == [
            ("tool", "settled", pytest.approx(0.05))
        ]
        assert ledger.total("run") == pytest.approx(0.05)
        other = _hold(ledger, "other")
        assert ledger.settle_stored(other, cost_usd=0.10, owner_token=None, any_owner=True)
    finally:
        ledger.close()
    settled = [row for row in _rows(path) if row.step_key == "run:tool:other:0"]
    assert (settled[0].provider, settled[0].cost_usd) == ("tool", pytest.approx(0.10))
    assert _total(path) == pytest.approx(0.15)


_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("call_id", default=None)


def _call(tool, call_id: str | None, *args):
    token = _id.set(call_id)
    try:
        return tool(*args)
    finally:
        _id.reset(token)


def _lookup(store: str, ran: list[str], **more):
    def lookup(q: str) -> str:
        ran.append(q)
        return f"found {q} as {current_step_key()}"

    return durable_tool(lookup, store=store, run_id="r", call_id=_id.get, **more)


def test_a_call_with_an_id_replays_in_any_order_in_a_new_process(tmp_path: Path) -> None:
    store, ran = str(tmp_path / "s.sqlite"), []
    first = _lookup(store, ran)
    assert _call(first, "call_a", "a") == "found a as r:tool:lookup:id-call_a"
    assert _call(first, "call_b", "b") == "found b as r:tool:lookup:id-call_b"

    # A new process that reaches the second call first, as a resumed graph does.
    again = _lookup(store, ran)
    assert _call(again, "call_b", "b").startswith("found b")
    assert _call(again, "call_a", "a").startswith("found a")
    assert ran == ["a", "b"]

    report = run_report(store, "r")
    assert [(s["name"], s["kind"], s["tool"], s["status"]) for s in report["steps"]] == [
        ("tool:lookup:id-call_a", "tool", "lookup", "done"),
        ("tool:lookup:id-call_b", "tool", "lookup", "done"),
    ]
    assert "**tool:lookup:id-call_a** (tool lookup): done." in render_report(report)

    # One id with other arguments is refused.
    with pytest.raises(StepMismatch) as refused:
        _call(again, "call_a", "other")
    assert "tool:lookup:id-call_a" in str(refused.value)
    assert ran == ["a", "b"]

    # A call with no id keeps its place, and ids take none.
    plain = _lookup(str(tmp_path / "plain.sqlite"), [])
    assert _call(plain, None, "a").endswith("r:tool:lookup:0")
    assert _call(plain, "call_b", "b").endswith("r:tool:lookup:id-call_b")
    assert _call(plain, None, "c").endswith("r:tool:lookup:1")


def test_a_refused_call_with_an_id_is_listed_and_stops_the_run_as_denied(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = _lookup(
        store, [], system="web", access="read", policy=Policy(spend_cap=1.0, tools=frozenset())
    )
    with pytest.raises(PermissionDenied):
        _call(tool, "call_a", "a")
    steps = run_report(store, "r")["steps"]
    assert [(s["name"], s["status"]) for s in steps] == [("tool:lookup:id-call_a", "denied")]
    assert run_status(store, "r").status == "denied"


async def test_an_async_tool_reads_its_id(tmp_path: Path) -> None:
    async def lookup(q: str) -> str:
        return current_step_key()

    tool = durable_tool(lookup, store=str(tmp_path / "s.sqlite"), run_id="r", call_id=_id.get)
    token = _id.set("call_a")
    try:
        assert await tool("a") == "r:tool:lookup:id-call_a"
    finally:
        _id.reset(token)


@pytest.mark.parametrize("bad", ["", "a:b", "a b", "x" * 129, 7])
def test_an_id_that_would_not_fit_a_key_is_refused_before_the_tool_runs(
    tmp_path: Path, bad: object
) -> None:
    ran: list[str] = []
    tool = _tool(
        lambda: ran.append("x"),
        str(tmp_path / "s.sqlite"),
        "t",
        run_id="r",
        call_id=lambda: bad,  # type: ignore[arg-type, return-value]
    )
    with pytest.raises(ValueError, match="call id must be 1 to 128 characters"):
        tool()
    assert ran == []
    with pytest.raises(ValueError, match="call_id must be a function"):
        durable_tool(lambda: 1, call_id="call_a")  # type: ignore[call-overload]


async def _work(who: str) -> str:
    return who


def test_an_async_tool_waiting_for_the_write_lock_does_not_stall_the_loop(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "tools.sqlite")
    gaps: list[float] = []

    async def main() -> str:
        # The store exists first, so the timeline has no migration in it.
        await _tool(_work, path, "warm", run_id="warm")("warm")
        taken = threading.Event()

        def hold() -> None:
            conn = sqlite3.connect(path, isolation_level=None)
            conn.execute("BEGIN IMMEDIATE")
            taken.set()
            time.sleep(1.0)
            conn.execute("COMMIT")
            conn.close()

        threading.Thread(target=hold, daemon=True).start()
        taken.wait(5)
        stop = asyncio.Event()

        async def tick() -> None:
            last = time.monotonic()
            while not stop.is_set():
                await asyncio.sleep(0.01)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        ticker = asyncio.create_task(tick())
        await asyncio.sleep(0.02)
        out = await _tool(_work, path, "work", run_id="r1")("x")
        stop.set()
        await ticker
        return str(out)

    assert asyncio.run(main()) == "x"
    # The tool waited for the lock, about a second, while the loop kept turning.
    assert len(gaps) > 20
    assert max(gaps) < 0.1


def test_a_priced_tool_settles_once_and_shows_up(tmp_path, capsys) -> None:
    path = str(tmp_path / "priced.sqlite")
    seen: list[str] = []

    def lookup(q: str):
        seen.append(q)
        return ToolCost(f"found {q}", 0.4)

    _open(path)
    assert _tool(lookup, path, cost=0.25)("note") == "found note"
    assert _tool(lookup, path, cost=0.25)("note") == "found note"
    assert seen == ["note"]
    rows = _rows(path)
    assert [(r.status, r.provider, r.cost_usd, r.step_key) for r in rows] == [
        ("settled", "tool", pytest.approx(0.4), "run:tool:lookup:0")
    ]
    assert run_status(path, "run", spend_cap=1.0).settled_usd == pytest.approx(0.4)
    assert runs_main(["show", "run", "--store", path, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["settled_usd"] == pytest.approx(0.4)
    spend = _spend_nodes(path)
    assert [node.name for node in spend] == ["tool lookup"]
    assert spend[0].detail.startswith("tool spend")

    # A tool may note its cost, and the estimate may come from the arguments.
    noted = str(tmp_path / "note.sqlite")

    def lookup_noted(q: str) -> str:
        note_tool_cost(0.05)
        return q

    _open(noted)
    assert _tool(lookup_noted, noted, cost=lambda args, kwargs: 0.1 * len(args[0]))("ab") == "ab"
    assert [row.cost_usd for row in _rows(noted)] == [pytest.approx(0.05)]


def test_a_crash_after_reserve_is_reclaimed_once(tmp_path) -> None:
    path = str(tmp_path / "crash.sqlite")
    seen: list[int] = []

    def lookup(q: str) -> str:
        seen.append(1)
        if len(seen) == 1:
            raise SystemExit(1)
        return q

    _open(path)
    with pytest.raises(SystemExit):
        _tool(lookup, path, cost=0.2)("note")
    assert [row.status for row in _rows(path)] == ["reserved"]
    assert "run:tool:lookup:0" not in _keys(path)
    with pytest.raises(LeaseHeld):
        _tool(lookup, path, cost=0.2)("note")
    assert seen == [1]
    assert len(_rows(path)) == 1
    _expire(path)
    assert _tool(lookup, path, cost=0.2)("note") == "note"
    assert seen == [1, 1]
    rows = _rows(path)
    assert [(r.status, r.cost_usd, r.late_billed) for r in rows] == [
        ("settled", pytest.approx(0.2), False)
    ]


def test_a_long_priced_tool_keeps_the_lease(tmp_path, clock) -> None:
    path = str(tmp_path / "lease.sqlite")
    seen: list[int] = []
    started, release = threading.Event(), threading.Event()

    def lookup(q: str) -> str:
        seen.append(1)
        started.set()
        assert release.wait(8)
        return q

    _open(path)
    tool = _tool(lookup, path, cost=0.8)
    worker = threading.Thread(target=lambda: tool("note"))
    clock.freeze()
    with override_clock(tool_lease_seconds=_LEASE):
        worker.start()
        assert started.wait(2)
        outlive_lease(clock, _LEASE, lambda: hold_deadline(path, "run"))
    assert _total(path) == pytest.approx(0.8)
    with pytest.raises(LeaseHeld):
        _tool(lookup, path, cost=0.8)("note")
    assert seen == [1]
    release.set()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert _settled(path) == [pytest.approx(0.8)]


def test_an_async_priced_tool_keeps_the_lease(tmp_path, clock) -> None:
    path = str(tmp_path / "alease.sqlite")
    seen: list[int] = []
    _open(path)

    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def lookup(q: str) -> str:
            seen.append(1)
            started.set()
            await release.wait()
            return q

        first = asyncio.create_task(_tool(lookup, path, cost=0.8)("note"))
        await started.wait()
        first_deadline = hold_deadline(path, "run")
        clock.advance(_LEASE * 0.6)
        while hold_deadline(path, "run") <= first_deadline + _LEASE * 0.5:
            await asyncio.sleep(0.01)
        clock.advance(_LEASE * 0.6)
        assert clock.now().timestamp() > first_deadline
        assert _total(path) == pytest.approx(0.8)
        with pytest.raises(LeaseHeld):
            await _tool(lookup, path, cost=0.8)("note")
        assert seen == [1]
        release.set()
        assert await first == "note"

    clock.freeze()
    with override_clock(tool_lease_seconds=_LEASE):
        asyncio.run(asyncio.wait_for(run(), 10))
    assert _settled(path) == [pytest.approx(0.8)]


def test_nested_priced_and_unpriced_tools_keep_their_own_notes(tmp_path) -> None:
    path = str(tmp_path / "nest.sqlite")
    _open(path)

    def inner(q: str) -> str:
        note_tool_cost(0.4)
        return q

    def outer(q: str) -> str:
        note_tool_cost(0.05)
        assert inner_tool(q) == q
        assert plain_tool(q) == q
        return q

    inner_tool = _tool(inner, path, "inner", cost=0.25)
    plain_tool = _tool(lambda q: q, path, "plain")
    assert _tool(outer, path, "outer", cost=0.25)("n") == "n"
    costs = {row.model: row.cost_usd for row in _rows(path) if row.status == "settled"}
    assert costs == {"inner": pytest.approx(0.4), "outer": pytest.approx(0.05)}


def test_nested_async_tools_keep_their_own_notes(tmp_path) -> None:
    path = str(tmp_path / "anest.sqlite")
    _open(path)

    async def inner(q: str) -> str:
        return q

    async def outer(q: str) -> str:
        note_tool_cost(0.4)
        assert await inner_tool(q) == q
        assert await plain_tool(q) == q
        return q

    inner_tool = _tool(inner, path, "inner", cost=0.2)
    plain_tool = _tool(inner, path, "plain")
    assert asyncio.run(_tool(outer, path, "outer", cost=0.25)("n")) == "n"
    costs = {row.model: row.cost_usd for row in _rows(path) if row.status == "settled"}
    assert costs == {"inner": pytest.approx(0.2), "outer": pytest.approx(0.4)}


def test_an_unstorable_result_is_released_and_the_retry_is_billed(tmp_path) -> None:
    path = str(tmp_path / "pack.sqlite")
    seen: list[int] = []

    def lookup() -> object:
        seen.append(1)
        return object() if len(seen) == 1 else "ok"

    _open(path)
    with pytest.raises(ToolResultError, match="not JSON"):
        _tool(lookup, path, cost=0.2)()
    assert [(row.status, row.cost_usd) for row in _rows(path)] == [("released", 0)]
    assert _tool(lookup, path, cost=0.2)() == "ok"
    assert seen == [1, 1]
    assert _settled(path) == [pytest.approx(0.2)]
    assert run_status(path, "run", spend_cap=1.0).charged_usd == pytest.approx(0.2)


def test_a_settled_hold_does_not_hide_a_priced_tool(tmp_path) -> None:
    # A settled zero-cost hold is not a charge: the tool still runs and records its cost.
    path = str(tmp_path / "hold.sqlite")
    _open(path, cap=5.0)
    ledger = SpendLedger(path)
    try:
        row = reserve_hold(
            ledger,
            run_id="run",
            model="lookup",
            step_key="run:tool:lookup:0",
            owner_token="hold",
            lease_seconds=30,
        )
        ledger.settle(row, input_tokens=0, output_tokens=0, cost_usd=0.0, owner_token="hold")
    finally:
        ledger.close()

    assert _tool(lambda q: q, path, cost=0.4)("x") == "x"
    assert _settled(path) == [pytest.approx(0.4)]
    assert _total(path) == pytest.approx(0.4)


@pytest.mark.parametrize("why", ["over-the-cap", "cancelled", "no-cap", "run-cap-spent", "account"])
def test_a_priced_tool_that_cannot_reserve_is_not_called(tmp_path, why: str, monkeypatch) -> None:
    path = str(tmp_path / "stop.sqlite")
    seen: list[str] = []

    def lookup(q: str) -> str:
        seen.append(q)
        return q

    if why == "over-the-cap":
        _open(path, cap=0.1)
    elif why == "cancelled":
        record_cap(path, "run", 1.0)
        cancel_run(path, "run", by="ops")
    elif why == "no-cap":
        Store(path, policy=None).close()
    elif why == "run-cap-spent":
        record_cap(path, "run", 0.3)
        assert _tool(lookup, path, "first", cost=0.2)("ok") == "ok"
        seen.clear()
    else:
        # The account cap applies beside the run's own cap.
        monkeypatch.setenv("KEEL_ACCOUNT_CAP", "0.1")
        _open(path, cap=5.0)
    with pytest.raises(RunCancelled if why == "cancelled" else BudgetExceeded):
        _tool(lookup, path, cost=0.2)("no")
    assert seen == []
    assert [row for row in _rows(path) if row.model == "lookup"] == []
    assert "run:tool:lookup:0" not in _keys(path)


def test_a_restart_with_a_higher_cap_lets_a_priced_tool_reserve_against_it(tmp_path) -> None:
    path = str(tmp_path / "raised.sqlite")
    seen: list[str] = []
    client = SimpleNamespace()
    client.messages = client

    def lookup(q: str) -> str:
        seen.append(q)
        return q

    with wrap_messages(client, store=path, spend_cap=0.1, run_id="run"):
        tool = _tool(lookup, path, cost=0.5)
        with pytest.raises(BudgetExceeded):
            tool("note")
    assert seen == []
    # Raise the cap and start the run again: the tool reserves against the new cap.
    with wrap_messages(client, store=path, spend_cap=1.0, run_id="run"):
        assert tool("note") == "note"
    assert seen == ["note"]
    assert run_status(path, "run").spend_cap == pytest.approx(1.0)
    # A later start with a lower cap holds the tool to that one, as run() does.
    with wrap_messages(client, store=path, spend_cap=0.6, run_id="run"):
        with pytest.raises(BudgetExceeded):
            _tool(lookup, path, "more", cost=0.5)("again")
    assert seen == ["note"]


def _on_thread(call: Callable[[], object]) -> None:
    """Run ``call`` as another worker would: on a thread of its own, with none of this context."""

    def work() -> None:
        with contextlib.suppress(ZeroDivisionError):
            call()

    thread = threading.Thread(target=work)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("retry", [False, True], ids=["once", "retry"])
@pytest.mark.parametrize("cost", [None, 0.1], ids=["unpriced", "priced"])
@pytest.mark.parametrize("fails", [False, True], ids=["result", "failure"])
def test_a_late_worker_never_gets_the_outcome_of_a_call_with_other_arguments(
    tmp_path: Path, backend: str, fails: bool, cost: float | None, retry: bool, is_async: bool
) -> None:
    # Both workers find nothing stored. The first stores item 0 before the late one reserves.
    store, run_id = store_case(tmp_path, backend, "late")
    record_cap(store, run_id, 1.0)
    ran: list[int] = []

    def item(n: int) -> str:
        ran.append(n)
        if fails:
            raise ZeroDivisionError(f"item({n})")
        return f"item({n})"

    async def aitem(n: int) -> str:
        return item(n)

    def worker() -> Any:
        more = {"retry": _retry(1)} if retry else {}
        return _tool(aitem if is_async else item, store, "item", run_id=run_id, cost=cost, **more)

    def call(tool: Any, n: int) -> object:
        return asyncio.run(tool(n)) if is_async else tool(n)

    def raced(n: int) -> object:
        late = worker()
        reserve = late._reserve

        def reserve_late(*args: Any) -> object:
            _on_thread(lambda: call(worker(), 0))
            return reserve(*args)

        late._reserve = reserve_late
        return call(late, n)

    with pytest.raises(StepMismatch, match=f"run {run_id} step tool:item:0") as refused:
        raced(1)
    assert refused.value.billed is False
    assert ran == [0]
    # One charge, for the call that ran, and nothing left reserved.
    paid = 0.1 if cost and not fails else 0
    assert _spent(store, run_id) == (0, int(paid > 0), pytest.approx(paid), pytest.approx(paid))
    assert _hold_count(store, run_id) == 0
    # The first worker's call goes on as it was, also when a late one comes with its arguments.
    with contextlib.suppress(ZeroDivisionError):
        assert raced(0) == "item(0)"
    assert ran == [0]


@pytest.mark.parametrize("cost", [None, 0.1], ids=["unpriced", "priced"])
def test_a_call_outrun_by_one_with_other_arguments_says_that_it_ran(
    tmp_path: Path, backend: str, cost: float | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "outrun")
    record_cap(store, run_id, 1.0)
    other = {"ok": True, "args_hash": "other", "value": "item(0)", "cost_usd": cost or 0}

    def item(n: int) -> str:
        with Store(store, policy=None) as db:
            tool_step._save(db, f"{run_id}:tool:item:0", other)
        return f"item({n})"

    with pytest.raises(StepMismatch, match="step tool:item:0") as refused:
        _tool(item, store, "item", run_id=run_id, cost=cost)(1)
    assert refused.value.billed is (cost is not None)
    assert refused.value.__notes__ == ["Keel: item ran for this call. Its result is not stored."]
    # Both calls ran, so both are charged.
    assert _total(store, run_id) == pytest.approx(0.2 if cost else 0)


def test_a_tool_replays_rejects_changed_arguments_and_runs_again_when_its_row_is_gone(
    tmp_path,
) -> None:
    path = str(tmp_path / "tool.sqlite")
    seen: list[str] = []

    def lookup(q: str) -> str:
        seen.append(q)
        return f"found {q}"

    assert _tool(lookup, path)("note") == "found note"
    assert _tool(lookup, path)("note") == "found note"
    assert seen == ["note"]
    with pytest.raises(StepMismatch, match="run run step tool:lookup:0"):
        _tool(lookup, path)("other")
    assert seen == ["note"]
    assert _rows(path) == []

    with Store(path, policy=None) as store, store.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key = ?", ("run:tool:lookup:0",))
    assert _tool(lookup, path)("note") == "found note"
    assert seen == ["note", "note"]


def test_encode_and_decode_round_trip(tmp_path) -> None:
    def make(n: int):
        return SimpleNamespace(n=n)

    path = str(tmp_path / "coded.sqlite")
    coded = {"encode": lambda value: {"n": value.n}, "decode": lambda p: SimpleNamespace(n=p["n"])}
    assert _tool(make, path, "make", **coded)(3).n == 3
    assert _tool(lambda n: None, path, "make", **coded)(3).n == 3


def _client():
    client = SimpleNamespace()
    client.messages = client
    return client


def test_one_tool_across_two_wrapped_runs(tmp_path) -> None:
    seen: list[str] = []

    @durable_tool
    def lookup(q: str) -> str:
        seen.append(q)
        return q

    store_a, store_b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    with wrap_messages(_client(), store=str(store_a), spend_cap=1.0, run_id="a"):
        assert lookup("note") == "note"
    with wrap_messages(_client(), store=str(store_b), spend_cap=1.0, run_id="b"):
        assert lookup("note") == "note"
    assert seen == ["note", "note"]
    assert _keys(store_a) == ["a:done", "a:open", "a:tool:lookup:0", "a:wrap_cap"]
    assert _keys(store_b) == ["b:done", "b:open", "b:tool:lookup:0", "b:wrap_cap"]
    with wrap_messages(_client(), store=str(store_b), spend_cap=1.0, run_id="b"):
        assert lookup("note") == "note"
    assert seen == ["note", "note"]
    # After the block, the tool has no run to belong to.
    with pytest.raises(ValueError, match="wrapped run"):
        lookup("later")


def test_two_concurrent_wraps_keep_their_own_stores(tmp_path) -> None:
    seen: list[str] = []

    @durable_tool
    async def lookup(q: str) -> str:
        seen.append(q)
        await asyncio.sleep(0)
        return q

    async def use(path: str, run_id: str) -> str:
        with wrap_messages(_client(), store=path, spend_cap=1.0, run_id=run_id):
            await asyncio.sleep(0)
            return await lookup(run_id)

    async def both() -> list[str]:
        return await asyncio.gather(
            *(asyncio.create_task(use(str(tmp_path / f"{r}.sqlite"), r)) for r in "ab")
        )

    assert sorted(asyncio.run(both())) == ["a", "b"]
    assert sorted(seen) == ["a", "b"]
    for r in "ab":
        expected = [f"{r}:{key}" for key in ("done", "open", "tool:lookup:0", "wrap_cap")]
        assert _keys(tmp_path / f"{r}.sqlite") == expected


def test_a_retry_then_resume_replays_the_success(tmp_path) -> None:
    path = str(tmp_path / "retry.sqlite")
    seen: list[int] = []

    def flaky() -> str:
        seen.append(1)
        if len(seen) == 1:
            raise RuntimeError("try")
        return "ok"

    tool = _tool(flaky, path, "flaky", retry=True)
    with pytest.raises(RuntimeError, match="try"):
        tool()
    assert tool() == "ok"
    assert seen == [1, 1]
    assert _tool(flaky, path, "flaky", retry=True)() == "ok"
    assert seen == [1, 1]
    assert _keys(path) == ["run:tool:flaky:0"]


async def test_a_retried_failure_does_not_reuse_another_index(tmp_path) -> None:
    release, inside = asyncio.Event(), asyncio.Event()

    async def work(n: int):
        if n == 0:
            inside.set()
            await release.wait()
            raise RuntimeError("nope")
        return n

    tool = _tool(work, str(tmp_path / "gather.sqlite"), "work", retry=True)

    async def first() -> None:
        with pytest.raises(RuntimeError, match="nope"):
            await tool(0)

    async def second() -> None:
        await inside.wait()
        assert await tool(1) == 1
        release.set()

    await asyncio.gather(first(), second())
    assert await tool(2) == 2
    keys = _keys(tmp_path / "gather.sqlite")
    assert "run:tool:work:0" not in keys
    assert {"run:tool:work:1", "run:tool:work:2"} <= set(keys)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_durable_retry_succeeds_on_the_second_attempt(tmp_path, is_async: bool) -> None:
    path = str(tmp_path / "retry2.sqlite")
    seen: list[int] = []
    clock = _Clock()

    def lookup() -> str:
        seen.append(1)
        if len(seen) == 1:
            raise TimeoutError("later")
        return "ok"

    async def async_lookup() -> str:
        return lookup()

    record_cap(path, "run", 1.0)
    tool = _tool(
        async_lookup if is_async else lookup, path, cost=0.2, retry=_retry(backoff=5, clock=clock)
    )
    assert (asyncio.run(tool()) if is_async else tool()) == "ok"
    assert seen == [1, 1]
    assert clock.slept == [5]
    # Only the attempt that succeeded is charged.
    assert [(row.status, row.cost_usd) for row in _rows(path)] == [("settled", pytest.approx(0.2))]
    assert run_status(path, "run", spend_cap=1.0).charged_usd == pytest.approx(0.2)
    step = next(item for item in _show(path)["steps"] if item["name"] == "tool:lookup:0")
    assert [item["outcome"] for item in step["attempts"]] == ["error", "done"]
    with open_readonly(path) as reader:
        finished = [node for node in load_graph(reader, "run").nodes if node.detail == "attempt 2"]
    assert finished
    assert all(node.status == "ok" for node in finished)


def test_a_result_named_attempts_is_not_a_retry_count(tmp_path) -> None:
    path = str(tmp_path / "payload.sqlite")
    record_cap(path, "run", 1.0)
    assert _tool(lambda: {"attempts": 7}, path, "fetch:attempts")() == {"attempts": 7}
    (step,) = [item for item in _show(path)["steps"] if item["tool"] == "fetch:attempts"]
    assert step["result"] == {"attempts": 7} and len(step["attempts"]) == 1

    def once() -> str:
        raise TimeoutError("later")

    with pytest.raises(TimeoutError):
        _tool(once, path, retry=_retry(2))()
    counted = {item["tool"]: len(item["attempts"]) for item in _show(path)["steps"]}
    assert counted == {"fetch:attempts": 1, "lookup": 2}


def test_a_crash_mid_retry_resumes_the_remaining_wait(tmp_path) -> None:
    path = str(tmp_path / "mid.sqlite")
    seen: list[int] = []
    clock = _Clock(crash=True)

    def lookup() -> str:
        seen.append(1)
        if len(seen) == 1:
            raise TimeoutError("later")
        return "ok"

    def tool(with_clock: _Clock):
        return _tool(lookup, path, retry=_retry(backoff=10, clock=with_clock))

    record_cap(path, "run", 1.0)
    with pytest.raises(SystemExit):
        tool(clock)()
    assert seen == [1]
    assert clock.slept == [10]
    blocked = _Clock(clock.now)
    with pytest.raises(LeaseHeld):
        tool(blocked)()
    assert blocked.slept == []
    _expire(path)
    fresh = _Clock(clock.now)
    assert tool(fresh)() == "ok"
    assert seen == [1, 1]
    assert fresh.slept == [6]


@pytest.mark.parametrize("cost", [None, 0.2])
def test_a_lost_lease_during_a_failed_attempt_stores_nothing(
    tmp_path, backend: str, cost: float | None
) -> None:
    # Another token takes the reserved row before the retryable error leaves the function, so
    # the renew in the failure path loses: it raises and writes no attempt row.
    path, run_id = store_case(tmp_path, backend, "lost")
    record_cap(path, run_id, 1.0)
    seen: list[int] = []

    def lookup() -> str:
        seen.append(1)
        ledger = SpendLedger(path)
        try:
            taken = ledger._conn.execute(
                "UPDATE spend SET owner_token = ?, fence = COALESCE(fence, 0) + 1 "
                "WHERE run_id = ? AND status = 'reserved'",
                ("thief", run_id),
            )
            assert taken.rowcount >= 1, "no reserved row to take"
        finally:
            ledger.close()
        raise TimeoutError("later")

    with pytest.raises(HoldLost):
        _tool(lookup, path, "notify", run_id=run_id, cost=cost, retry=_retry())()
    assert seen == [1]
    assert _result(path, f"{run_id}:tool:notify:0:attempts") is None
    assert _result(path, f"{run_id}:tool:notify:0") is None


class _Gate:
    """Blocks inside ``sleep`` until ``go`` is set. ``time`` stays put until then."""

    def __init__(self) -> None:
        self.now = 0.0
        self.in_wait = threading.Event()
        self.go = threading.Event()

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.in_wait.set()
        assert self.go.wait(2)
        self.now += seconds


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_worker_asleep_in_backoff_replays_the_other_result(tmp_path, is_async: bool) -> None:
    path = str(tmp_path / "race.sqlite")
    record_cap(path, "run", 1.0)
    a_calls: list[int] = []
    b_calls: list[int] = []
    waiting = _Gate()

    def fail_once() -> str:
        a_calls.append(1)
        if len(a_calls) == 1:
            raise TimeoutError("later")
        return "ok-from-A"

    def succeed() -> str:
        b_calls.append(1)
        return "ok-from-B"

    def tool(fn, clock):
        async def async_fn() -> str:
            return fn()

        made = _tool(
            async_fn if is_async else fn, path, cost=0.2, retry=_retry(backoff=10, clock=clock)
        )
        return (lambda: asyncio.run(made())) if is_async else made

    found: dict[str, str] = {}
    worker = threading.Thread(target=lambda: found.update(value=tool(fail_once, waiting)()))
    worker.start()
    assert waiting.in_wait.wait(2)
    with pytest.raises(LeaseHeld):
        tool(succeed, _Clock(100.0))()
    assert b_calls == []
    _expire(path)
    # LeaseHeld already took an index on that wrapper: a new one starts again at this step.
    assert tool(succeed, _Clock(100.0))() == "ok-from-B"
    waiting.go.set()
    worker.join(2)
    assert not worker.is_alive()
    assert found["value"] == "ok-from-B"
    assert a_calls == [1]
    assert b_calls == [1]
    assert _settled(path) == [pytest.approx(0.2)]


def test_a_cancel_stops_the_next_attempt_and_the_backoff_of_a_resume(tmp_path) -> None:
    path = str(tmp_path / "stop-retry.sqlite")
    seen: list[int] = []

    def lookup() -> str:
        seen.append(1)
        cancel_run(path, "run", by="ops")
        raise TimeoutError("later")

    record_cap(path, "run", 1.0)
    with pytest.raises(RunCancelled):
        _tool(lookup, path, retry=_retry())()
    assert seen == [1]
    assert "run:tool:lookup:0" not in _keys(path)

    waits = str(tmp_path / "cancel-wait.sqlite")
    record_cap(waits, "run", 1.0)

    def later() -> str:
        raise TimeoutError("later")

    with pytest.raises(SystemExit):
        _tool(later, waits, retry=_retry(backoff=10, clock=_Clock(crash=True)))()
    cancel_run(waits, "run", by="ops")
    fresh = _Clock()
    with pytest.raises(RunCancelled):
        _tool(later, waits, retry=_retry(backoff=10, clock=fresh))()
    assert fresh.slept == []


@pytest.mark.parametrize(
    ("how", "calls"),
    [("plain", 1), ("retry", 1), ("retries used up", 3), ("from the count", 1)],
)
def test_a_replayed_failure_raises_its_message_with_or_without_retry(
    tmp_path, backend: str, how: str, calls: int
) -> None:
    path, run_id = store_case(tmp_path, backend, "said")
    said = f"login refused for {_secret()} after 3 tries"
    ran: list[int] = []

    def login() -> None:
        ran.append(1)
        raise TimeoutError(said)

    def call(retry: Retry | None) -> None:
        _tool(login, path, "login", run_id=run_id, retry=retry)()

    if how == "from the count":
        # The worker dies in the backoff after one try; a deploy with one try allowed finds the
        # count used up and stores the failure from it.
        with pytest.raises(SystemExit):
            call(_retry(backoff=10, clock=_Clock(crash=True)))
        with pytest.raises(TimeoutError):
            call(Retry(max_attempts=1))
    else:
        first = {"plain": None, "retry": Retry(max_attempts=1), "retries used up": _retry(3)}[how]
        with pytest.raises(TimeoutError):
            call(first)
    assert len(ran) == calls

    with pytest.raises(TimeoutError) as replayed:
        call(None if how == "plain" else Retry(max_attempts=1))

    # The same class and text whichever path stored the failure: the ones the live call raised.
    assert len(ran) == calls
    assert type(replayed.value).__name__ == "TimeoutError"
    assert str(replayed.value) == said
    assert "TimeoutError" in _result(path, f"{run_id}:tool:login:0")
    # Every way out masks the key Keel never saw.
    assert _secret() not in json.dumps(run_report(path, run_id), default=str)


def test_a_cancelled_await_waits_for_the_call_then_raises_the_cancel() -> None:
    started, finish = threading.Event(), threading.Event()
    ended: list[str] = []

    def store_call() -> str:
        started.set()
        assert finish.wait(30)
        ended.append("done")
        return "done"

    async def main() -> tuple[bool, list[str]]:
        task = asyncio.create_task(off_loop(store_call))
        assert await asyncio.to_thread(started.wait, 30)
        # Every cancel is held back until the call ends, however many arrive.
        for _ in range(3):
            task.cancel()
            for _ in range(5):
                await asyncio.sleep(0)
        waiting = not task.done()
        finish.set()
        try:
            await task
        except asyncio.CancelledError:
            return waiting, list(ended)
        raise AssertionError("the cancel was dropped")

    assert asyncio.run(main()) == (True, ["done"])

    # A call that fails still ends in the cancel.
    failing, release = threading.Event(), threading.Event()

    def refused() -> None:
        failing.set()
        assert release.wait(30)
        raise ValueError("store refused")

    async def cancel_failing() -> str:
        task = asyncio.create_task(off_loop(refused))
        assert await asyncio.to_thread(failing.wait, 30)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        try:
            await task
        except asyncio.CancelledError:
            return "cancelled"
        return "returned"

    assert asyncio.run(cancel_failing()) == "cancelled"


def _run_script(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_awaits_off_loop_on_threads_of_its_own() -> None:
    # The alarm ends a child whose call waits for a pool thread it does not have.
    done = _run_script(
        """
        import asyncio, os, signal
        from keel._aio import off_loop

        print("parent", asyncio.run(off_loop(lambda: "ok")), flush=True)
        pid = os.fork()
        if pid == 0:
            signal.signal(signal.SIGALRM, lambda *_: os._exit(3))
            signal.alarm(20)
            print("child", asyncio.run(off_loop(lambda: "ok")), flush=True)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        print("child exit", os.waitstatus_to_exitcode(status), flush=True)
        """
    )
    assert done.stdout.split("\n") == ["parent ok", "child ok", "child exit 0", ""], done.stderr


def test_off_loop_runs_its_call_after_the_main_thread_returned() -> None:
    # The main thread returns while a thread it started still awaits off_loop. Python runs
    # concurrent.futures' exit hook before it waits for that thread, and the pool refuses work
    # from then on. Exit hooks run newest first, so the one registered here, before
    # concurrent.futures registers its own, runs after it.
    done = _run_script(
        """
        import threading
        main_returned = threading.Event()
        threading._register_atexit(main_returned.set)

        import asyncio
        from keel._aio import off_loop

        def background():
            async def calls():
                print("before", await off_loop(lambda: "ok"), flush=True)
                main_returned.wait(30)
                for _ in range(2):
                    print("after", await off_loop(lambda: "ok"), flush=True)
            asyncio.run(calls())

        threading.Thread(target=background).start()
        """
    )
    assert done.stdout.split("\n") == ["before ok", "after ok", "after ok", ""], done.stderr


def test_calls_after_the_main_thread_returned_share_at_most_eight_threads() -> None:
    # 200 calls are sent before any may end, so no thread finds the queue empty and a new one
    # starts. Each call then waits at a barrier for seven others: eight run together whenever
    # eight threads take calls, and the count shows whether more ever do.
    done = _run_script(
        """
        import threading
        main_returned = threading.Event()
        threading._register_atexit(main_returned.set)

        import asyncio
        from keel._aio import off_loop

        lock = threading.Lock()
        running = [0]
        peak = [0]
        threads = set()
        barrier = threading.Barrier(8, timeout=30)
        all_sent = threading.Event()

        def call(i):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
                threads.add((threading.current_thread().name, threading.get_ident()))
            all_sent.wait(30)
            barrier.wait()
            with lock:
                running[0] -= 1
            return i

        def background():
            main_returned.wait(30)
            async def calls():
                sent = [asyncio.ensure_future(off_loop(call, i)) for i in range(200)]
                # One turn of the loop runs each task up to its first await, past the send.
                await asyncio.sleep(0)
                all_sent.set()
                return await asyncio.gather(*sent)
            results = asyncio.run(calls())
            print("results", results == list(range(200)), flush=True)
            print("most at once", peak[0], flush=True)
            print("threads", len(threads), {name for name, _ in threads}, flush=True)

        threading.Thread(target=background).start()
        """
    )
    assert done.stdout.split("\n") == [
        "results True",
        "most at once 8",
        "threads 8 {'keel-off-loop-exit'}",
        "",
    ], done.stderr


def test_a_tool_that_outlives_the_block_stores_its_result_and_closes_the_store(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    started, release = threading.Event(), threading.Event()
    results: list[str] = []

    def slow() -> str:
        started.set()
        assert release.wait(30)
        return "late"

    def run_in_thread() -> None:
        tool = durable_tool(slow, name="slow")
        with wrap_openai(FakeOpenAI(), store=store, spend_cap=1.0, run_id="r"):
            inside = contextvars.copy_context()
            thread = threading.Thread(target=lambda: results.append(inside.run(tool)))
            thread.start()
            assert started.wait(30)
        # The block is over and the tool is still inside its function.
        release.set()
        thread.join(30)
        assert not thread.is_alive()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_in_thread()
        gc.collect()

    assert results == ["late"]
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []
    steps = [(step["name"], step["status"]) for step in run_report(store, "r")["steps"]]
    assert steps == [("tool:slow:0", "done")]


if __name__ == "__main__" and os.environ.get("KEEL_TOOL_WORKER") == "1":
    import hooked

    hooked.install()
    raise SystemExit(_worker(sys.argv))


# A module with ``from __future__ import annotations`` holds its annotations as text, which
# only that module's names resolve.
@pytest.mark.parametrize("future", ["", "from __future__ import annotations"])
def test_a_tool_s_type_hints_are_the_function_s(future: str) -> None:
    source = textwrap.dedent(
        """
        class Contact: pass
        def read(contact: Contact, limit: int = 3) -> str: ...
        async def aread(contact: Contact, limit: int = 3) -> str: ...
        class Reader:
            def read(self, contact: Contact, limit: int = 3) -> str: ...
            def __call__(self, contact: Contact, limit: int = 3) -> str: ...
        """
    )
    made: dict[str, Any] = {"__name__": "crm"}
    exec(f"{future}\n{source}", made)
    hints = {"contact": made["Contact"], "limit": int, "return": str}
    reader = made["Reader"]()
    for fn in (made["read"], made["aread"], reader.read, reader, partial(made["read"], limit=1)):
        assert typing.get_type_hints(durable_tool(fn, name="read")) == hints, fn


@pytest.mark.skipif(sys.version_info < (3, 14), reason="annotations are evaluated at once")
def test_a_name_imported_for_type_checkers_only_does_not_stop_a_tool_or_a_step(
    tmp_path: Path,
) -> None:
    made: dict[str, Any] = {"__name__": "crm"}
    exec("def read(contact: Hidden) -> str:\n    return contact.upper()", made)
    exec("def look(prior: Hidden) -> dict[str, str]:\n    return {'seen': str(len(prior))}", made)
    tool = durable_tool(made["read"], store=tmp_path / "k.db", run_id="r")
    assert tool("ada") == "ADA"
    assert tool("ada") == "ADA"
    done = run(
        name="look",
        goal="look",
        steps=[Step("look", tool="look", system="crm", access="read")],
        tools=[Tool("look", made["look"])],
        tool_allow=["crm"],
        store=tmp_path / "k.db",
        run_id="s",
    )
    assert done.status == "done"
