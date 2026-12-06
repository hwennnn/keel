"""A run killed at any point finishes once when it is started again."""

import asyncio
import hashlib
import io
import json
import os
import queue
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import examples.crash_resume as crash_resume
import pytest
from examples.crash_resume import (
    CALL_COST,
    SPEND_CAP,
    TOOL_COST,
    effect_keys,
    expected_calls,
    result_line,
)
from tests.race import Worker, until
from tests.support import empty_store, expire_spend, reserve_hold, store_case

import keel.runtime.model_step as model_step
import keel.runtime.run as run_module
import keel.runtime.steps as steps_mod
from keel import App, Retry, Step, Tool, current_attempt, current_step_key, durable_tool, run_status
from keel.errors import BudgetExceeded, Fenced, LeaseHeld
from keel.ops.cli import main as runs_main
from keel.ops.overview import run_lines
from keel.runtime.control import record_cap
from keel.runtime.drain import (
    clear_drain,
    clear_stop,
    install_term_stop,
    request_stop,
    stop_requested,
)
from keel.spend.ledger import HOLD_PROVIDER, HoldLost, SpendLedger, StepHeld
from keel.store.db import Store
from keel.store.idempotency import Idempotency
from keel.store.readonly import open_readonly
from postgres_dsn import require_postgres

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE = _ROOT / "examples" / "crash_resume.py"
_HOOKED = _ROOT / "tests" / "hooked.py"
# The suite prints a line per finished run; a run takes a few seconds even on a loaded runner,
# so this long a silence means stuck. It is longer than chaos_run's park ceiling.
_STALL_SECONDS = 90.0
# Runs first in the suite's process. Its stdin is a pipe only the test process writes to, so the
# read returns once that process is gone, however it ended (pytest-timeout uses os._exit). A raw
# read, because a forked pass would deadlock on the buffered stdin lock this thread holds.
_WATCHDOG = (
    "import os, signal, threading\n"
    "def _orphaned():\n"
    "    while os.read(0, 1024):\n"
    "        pass\n"
    "    os.killpg(0, signal.SIGKILL)\n"
    "threading.Thread(target=_orphaned, daemon=True).start()\n"
)


def _spawn(code: str, args: list[str], env: dict[str, str]) -> subprocess.Popen[str]:
    """Run ``code`` in a process group of its own that is killed when this process ends."""

    return subprocess.Popen(
        [sys.executable, "-c", _WATCHDOG + code, *args],
        cwd=_ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


@pytest.mark.parametrize(
    ("mode", "drain_seconds"),
    [
        pytest.param("term=False", None, id="sigkill"),
        pytest.param("term=True", "2", id="sigterm-then-sigkill"),
        pytest.param("stale=True", None, id="a-stale-owner-wakes-after-takeover"),
    ],
)
def test_a_whole_run_survives_a_crash_anywhere(
    tmp_path: Path, backend: str, mode: str, drain_seconds: str | None
) -> None:
    # The suite's work grows with the runner's load, so no total time is right for it; a stuck
    # suite is one that prints no next line within _STALL_SECONDS.
    seeds = int(os.environ.get("KEEL_CHAOS_SEEDS", "").strip() or 12)
    assert seeds >= 1, "KEEL_CHAOS_SEEDS must be at least 1"
    # A few hundred runs on one store would trip the account cap, which is not measured here.
    env = {**os.environ, "PYTHONPATH": str(_ROOT / "src"), "KEEL_ACCOUNT_CAP": "1000000"}
    if drain_seconds is not None:
        env["KEEL_DRAIN_SECONDS"] = drain_seconds
    store = require_postgres() if backend == "postgres" else str(tmp_path / "chaos.sqlite")
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from tests.chaos_run import suite\n"
        f"suite(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), backend=sys.argv[4], {mode})\n"
    )
    proc = _spawn(code, [store, str(tmp_path), str(seeds), backend], env)
    lines: queue.Queue[str | None] = queue.Queue()

    def read(stream) -> None:
        # The only reader, so it closes the pipe once the suite's group is gone.
        with stream:
            for line in stream:
                lines.put(line)
        lines.put(None)

    reader = threading.Thread(target=read, args=(proc.stdout,), daemon=True)
    reader.start()
    seen: list[str] = []
    try:
        try:
            while (line := lines.get(timeout=_STALL_SECONDS)) is not None:
                seen.append(line)
        except queue.Empty:
            last = seen[-1].strip() if seen else "nothing"
            pytest.fail(f"no progress for {_STALL_SECONDS:.0f}s after {last!r}\n" + "".join(seen))
        reader.join()
        assert proc.wait() == 0, "".join(seen)
    finally:
        # A stall, a failure or Ctrl-C: the forked passes go with the suite.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        if proc.stdin is not None:
            proc.stdin.close()


def test_the_suite_group_dies_when_the_test_process_is_ended_without_cleanup(
    tmp_path: Path,
) -> None:
    # The parent spawns a suite stand-in that forks a pass, then ends the way pytest-timeout
    # ends a test: os._exit, with no finally and no atexit.
    suite = (
        "import os, time, warnings\n"
        'warnings.simplefilter("ignore", DeprecationWarning)\n'
        "if os.fork() == 0:\n"
        "    time.sleep(120)\n"
        "    os._exit(0)\n"
        "print(os.getpid(), flush=True)\n"
        "time.sleep(120)\n"
    )
    parent = (
        "import os, sys\n"
        "from tests.crash.test_crash_matrix import _spawn\n"
        f"proc = _spawn({suite!r}, [], dict(os.environ))\n"
        "print(proc.stdout.readline().strip(), flush=True)\n"
        "os._exit(1)\n"
    )
    path = os.pathsep.join(map(str, (_ROOT, _ROOT / "src", _ROOT / "tests")))
    done = subprocess.run(
        [sys.executable, "-c", parent],
        cwd=_ROOT,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=60,
    )
    group = int(done.stdout.strip())

    def alive() -> list[str]:
        # ``killpg(group, 0)`` cannot tell: macOS answers EPERM for a group of zombies.
        table = subprocess.run(
            ["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, check=True
        ).stdout
        rows = [line.split() for line in table.splitlines()]
        return [pid for pid, pgid, stat in rows if int(pgid) == group and not stat.startswith("Z")]

    until(lambda: not alive(), 10, step=0.05)
    left = alive()
    if left:
        os.killpg(group, signal.SIGKILL)
        pytest.fail(f"the suite's processes {left} outlived the test process")


def test_a_lost_settled_check_does_not_reserve_again(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A resume that skips the stored checkpoint reaches the model step again; its refused
    # reserve (0.25 more against a 0.25 cap) finds the stored reply and replays it.
    store, run_id = store_case(tmp_path, backend, "settled")
    app = App(
        name="plan",
        goal="note",
        steps=(Step("plan"),),
        spend_cap=0.25,
        tools=(),
        store=store,
        model=lambda step: "plan note",
        call_cost=0.25,
    )
    assert str(app.run(run_id).outputs["plan"]["text"]) == "plan note"
    seen = {"settled": 0, "completed": 0}
    real_stored = model_step._replay_stored

    def late(idem, ledger, run, key, **kwargs):
        seen["settled"] += 1
        return real_stored(idem, ledger, run, key, **kwargs)

    def skip_done(store, key, *first_try):
        seen["completed"] += 1
        return None

    monkeypatch.setattr(model_step, "_replay_stored", late)
    monkeypatch.setattr(steps_mod, "_completed", skip_done)
    assert str(app.run(run_id).outputs["plan"]["text"]) == "plan note"
    assert seen["settled"] >= 1 and seen["completed"] >= 1
    rows = [row for row in _ledger_rows(store, run_id) if row.status == "settled"]
    assert [row.cost_usd for row in rows] == [pytest.approx(0.25)]


def _ledger_rows(store: str, run_id: str) -> list:
    ledger = SpendLedger(store)
    try:
        return ledger.rows(run_id)
    finally:
        ledger.close()


def _two_step_app(store: str, reply) -> App:
    return App(
        name="crash",
        goal="Write a one-line note",
        steps=(Step("gather"), Step("draft")),
        spend_cap=1.0,
        tools=(),
        store=store,
        model=reply,
        call_cost=0.01,
    )


def test_a_stop_request_does_not_start_the_next_step(tmp_path: Path) -> None:
    calls = {"n": 0}

    def reply(step) -> str:
        calls["n"] += 1
        request_stop()
        return step.goal

    store = str(tmp_path / "stop.sqlite")
    try:
        result = _two_step_app(store, reply).run("run-stop")
    finally:
        clear_stop()
    assert (calls["n"], tuple(result.outputs), result.status) == (1, ("gather",), "interrupted")
    with Store(store) as opened:
        spans = opened.fetchall("SELECT status FROM spans WHERE span_id = ?", ("run-stop:run",))
    assert spans[0]["status"] == "stopped"


def test_a_stop_does_not_stick_to_the_next_run(tmp_path: Path) -> None:
    calls = {"n": 0}

    def reply(step) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            request_stop()
        return step.goal

    app = _two_step_app(str(tmp_path / "again.sqlite"), reply)
    first = app.run("run-again")
    assert (first.status, tuple(first.outputs)) == ("interrupted", ("gather",))
    request_stop()
    second = app.run("run-again")
    assert (second.status, calls["n"]) == ("done", 2)
    assert second.outputs["draft"]["text"] == "Write a one-line note"


def test_uninstall_restores_the_previous_sigterm_handler() -> None:
    seen: list[int] = []

    def previous(signum: int, frame: object) -> None:
        seen.append(signum)

    signal.signal(signal.SIGTERM, previous)
    try:
        uninstall = install_term_stop()
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)
        assert seen == [signal.SIGTERM]
        assert stop_requested()
        uninstall()
        assert signal.getsignal(signal.SIGTERM) is previous
    finally:
        clear_drain()
        clear_stop()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)


class _Paths:
    """A crash_resume run: its store and id, its effect and call logs, and its hold folder."""

    def __init__(self, tmp_path: Path, name: str, backend: str) -> None:
        root = tmp_path / name
        root.mkdir()
        self.store, self.run_id = store_case(tmp_path, backend, name)
        self.effects = str(root / "run.effects")
        self.calls = str(root / "run.calls")
        self.hold = root / "hold"


def _example(
    paths: _Paths, *, crash_after: int = 0, expire_lease: bool = False, env: dict | None = None
) -> subprocess.CompletedProcess[str]:
    """One pass of the example under tests/hooked.py, which reads the HOOK_ variables."""

    command = [sys.executable, str(_HOOKED), str(_EXAMPLE), *_example_args(paths)]
    command += ["--crash-after", str(crash_after)]
    command += ["--expire-lease"] if expire_lease else []
    child = {**os.environ, **(env or {}), "PYTHONPATH": str(_ROOT / "src")}
    return subprocess.run(
        command, cwd=_ROOT, check=False, capture_output=True, text=True, timeout=8, env=child
    )


def _example_args(paths: _Paths) -> list[str]:
    return ["--store", paths.store, "--run-id", paths.run_id] + [
        "--effects",
        paths.effects,
        "--calls",
        paths.calls,
    ]


def _counts(path: str | Path) -> dict[str, int]:
    file = Path(path)
    counts: dict[str, int] = {}
    for line in file.read_text(encoding="utf-8").splitlines() if file.exists() else []:
        key = line.split("\t", 1)[0]
        counts[key] = counts.get(key, 0) + 1
    return counts


def _results(stdout: str) -> list[str]:
    return [
        line.removeprefix("result: ") for line in stdout.splitlines() if line.startswith("result: ")
    ]


def _shown(store: str, run_id: str) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    return str(json.loads(buf.getvalue())["status"])


def _listed(store: str, run_id: str) -> str:
    reader = open_readonly(store)
    try:
        (row,) = [row for row in run_lines(reader, [run_id]) if row.run_id == run_id]
    finally:
        reader.close()
    return row.status


def _assert_finished_once(
    paths: _Paths, *, late_billed: int | None = 0, calls: int | None = 0
) -> None:
    """Each effect once; three model calls and one tool run settled, plus each late row.

    ``late_billed=None`` leaves out the late-row count, for a row a resume settles late.
    """

    if calls is not None:
        assert _counts(paths.calls) == expected_calls(calls)
    assert _counts(paths.effects) == {key: 1 for key in effect_keys(paths.run_id)}
    status = run_status(paths.store, paths.run_id, spend_cap=SPEND_CAP)
    late = late_billed or 0
    assert (status.reserved, status.settled) == (0, 4 + late)
    assert status.settled_usd == pytest.approx(3 * CALL_COST + (1 + late) * TOOL_COST)
    if late_billed is not None:
        assert status.late_billed == late_billed
    assert _shown(paths.store, paths.run_id) == _listed(paths.store, paths.run_id) == "done"


_RESUMED_LINES = {
    1: (
        ["step charge done", "step notify attempt 1", "step notify attempt 2"],
        ["charge", "draft"],
    ),
    2: (["step charge done", "step notify attempt 1"], ["charge", "draft"]),
    3: (["step charge replayed", "step draft replayed", "step notify attempt 2"], ["notify"]),
}


@pytest.mark.parametrize("crash_after", [1, 2, 3])
def test_a_killed_process_finishes_without_redoing_work(
    tmp_path: Path, crash_after: int, backend: str
) -> None:
    crashed = _Paths(tmp_path, f"crash-{crash_after}", backend)
    killed = _example(crashed, crash_after=crash_after)
    assert killed.returncode == crash_after
    assert "result:" not in killed.stdout
    if crash_after == 2:
        held = _example(crashed)
        assert held.returncode == 1
        for line in ("lease held", "Retry after", "--expire-lease"):
            assert line in held.stderr
        resumed = _example(crashed, expire_lease=True)
    else:
        expire_spend(crashed.store, crashed.run_id)
        resumed = _example(crashed)

    assert resumed.returncode == 0
    assert _results(resumed.stdout) == [result_line()]
    assert "step plan replayed" in resumed.stdout
    shown, not_replayed = _RESUMED_LINES[crash_after]
    for line in shown:
        assert line in resumed.stdout
    for step in not_replayed:
        assert f"step {step} replayed" not in resumed.stdout
    if crash_after == 3:
        assert "attempt 1" not in resumed.stdout
    _assert_finished_once(crashed, calls=crash_after)
    clean = _Paths(tmp_path, "clean", backend)
    assert _results(_example(clean).stdout) == [result_line()]
    _assert_finished_once(clean)


def test_a_replayed_model_step_that_runs_again_fails_the_call_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    # The call check is what catches a skipped model step that still calls reply on resume.
    exits: list[int] = []

    def stop(code: int) -> None:
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(crash_resume.os, "_exit", stop)
    paths = _Paths(tmp_path, "mutated", backend)
    with pytest.raises(SystemExit):
        crash_resume.run(paths.store, paths.run_id, Path(paths.effects), 1, Path(paths.calls))
    assert exits == [1]
    real_model = crash_resume._model

    def noisy(store: str, run_id: str, effects: Path, calls: Path, name: str, opts) -> str:
        before = _counts(calls).get(name, 0)
        value = real_model(store, run_id, effects, calls, name, opts)
        if _counts(calls).get(name, 0) == before:
            crash_resume._log_call(calls, name)
        return value

    monkeypatch.setattr(crash_resume, "_model", noisy)
    crash_resume.run(paths.store, paths.run_id, Path(paths.effects), 0, Path(paths.calls))
    assert _counts(paths.calls)["plan"] == 2
    assert _counts(paths.calls) != expected_calls(1)


@pytest.mark.parametrize("lease", ["live", "expired"])
def test_a_crash_after_the_checkpoint_still_settles(
    tmp_path: Path, backend: str, lease: str
) -> None:
    # The tool's result is stored and the process dies before its spend settles. A resume,
    # inside the dead worker's lease or after it, settles the row without running it again.
    crashed = _Paths(tmp_path, f"gap-{lease}", backend)
    killed = _example(crashed, env={"HOOK_EXIT_AFTER_CHECKPOINT": "1"})
    assert killed.returncode == 9
    assert _counts(crashed.calls).get("charge") == 1
    if lease == "expired":
        expire_spend(crashed.store, crashed.run_id)

    resumed = _example(crashed)

    assert resumed.returncode == 0
    assert _results(resumed.stdout) == [result_line()]
    _assert_finished_once(crashed, late_billed=None)
    assert _example(crashed).returncode == 0
    _assert_finished_once(crashed, late_billed=None)


def test_the_step_key_is_the_same_after_a_crash(tmp_path: Path) -> None:
    # A crash before the tool's row is stored leaves the key to the next call, even one with
    # different arguments: the function finds what it did under that key.
    path = str(tmp_path / "crash-key.sqlite")
    receipts: dict[str, str] = {}
    seen: list[tuple[str, str, int]] = []

    def pay(card: str) -> str:
        key = current_step_key()
        seen.append((card, key, current_attempt()))
        if card == "4242":
            receipts[key] = f"charged:{card}"
            raise SystemExit(1)
        return receipts.get(key, f"charged:{card}")

    record_cap(path, "run", 1.0)
    with pytest.raises(SystemExit):
        durable_tool(pay, store=path, run_id="run", name="pay")("4242")
    with pytest.raises(LeaseHeld):
        durable_tool(pay, store=path, run_id="run", name="pay")("5555")
    expire_spend(path, "run")

    assert durable_tool(pay, store=path, run_id="run", name="pay")("5555") == "charged:4242"
    assert seen == [("4242", "run:tool:pay:0", 1), ("5555", "run:tool:pay:0", 1)]
    with pytest.raises(RuntimeError, match="current_step_key"):
        current_step_key()
    with pytest.raises(RuntimeError, match="current_attempt"):
        current_attempt()


def test_the_step_key_stays_put_across_retry_attempts(tmp_path: Path) -> None:
    path = str(tmp_path / "retry-key.sqlite")
    seen: list[tuple[str, int]] = []

    def pay() -> str:
        seen.append((current_step_key(), current_attempt()))
        if len(seen) == 1:
            raise TimeoutError("later")
        return "ok"

    record_cap(path, "run", 1.0)
    retry = Retry(max_attempts=3, backoff=0)
    assert durable_tool(pay, store=path, run_id="run", name="pay", retry=retry)() == "ok"
    assert seen == [("run:tool:pay:0", 1), ("run:tool:pay:0", 2)]


def test_step_keys_differ_by_step_index_and_run_and_take_no_key_argument(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "diff-key.sqlite")
    seen: list[tuple[str, int]] = []

    def remember(label: str) -> str:
        seen.append((current_step_key(), current_attempt()))
        return label

    record_cap(path, "run", 1.0)
    record_cap(path, "other", 1.0)
    lookup = durable_tool(remember, store=path, run_id="run", name="lookup")
    assert lookup("a") == "a"
    assert lookup("b") == "b"
    assert durable_tool(remember, store=path, run_id="run", name="other")("c") == "c"
    assert durable_tool(remember, store=path, run_id="other", name="lookup")("d") == "d"
    with pytest.raises(TypeError):
        lookup("e", idempotency_key="nope")
    assert seen == [
        ("run:tool:lookup:0", 1),
        ("run:tool:lookup:1", 1),
        ("run:tool:other:0", 1),
        ("other:tool:lookup:0", 1),
    ]


def test_a_nested_tool_restores_the_outer_key(tmp_path: Path) -> None:
    path = str(tmp_path / "nest-key.sqlite")
    inner_seen: list[str] = []
    outer_seen: list[str] = []

    def inner() -> str:
        inner_seen.append(current_step_key())
        raise TimeoutError("inner")

    inner_tool = durable_tool(inner, store=path, run_id="run", name="inner")

    def outer() -> str:
        outer_seen.append(current_step_key())
        with pytest.raises(TimeoutError):
            inner_tool()
        outer_seen.append(current_step_key())
        return "outer"

    record_cap(path, "run", 1.0)
    assert durable_tool(outer, store=path, run_id="run", name="outer")() == "outer"
    assert outer_seen == ["run:tool:outer:0", "run:tool:outer:0"]
    assert inner_seen == ["run:tool:inner:0"]
    with pytest.raises(RuntimeError, match="current_step_key"):
        current_step_key()


def test_async_tasks_do_not_share_a_step_key(tmp_path: Path) -> None:
    path = str(tmp_path / "async-key.sqlite")
    seen: dict[str, list[str]] = {"left": [], "right": []}

    async def work(label: str) -> str:
        seen[label].append(current_step_key())
        await asyncio.sleep(0)
        seen[label].append(current_step_key())
        return label

    record_cap(path, "run", 1.0)
    left = durable_tool(work, store=path, run_id="run", name="left")
    right = durable_tool(work, store=path, run_id="run", name="right")

    async def go() -> None:
        await asyncio.gather(left("left"), right("right"))

    asyncio.run(go())
    assert seen == {
        "left": ["run:tool:left:0", "run:tool:left:0"],
        "right": ["run:tool:right:0", "run:tool:right:0"],
    }


@pytest.mark.parametrize(
    "run_id", ["acme/west\nsecret-run", "r" * 300], ids=["unsafe-characters", "too-long"]
)
def test_an_unsafe_run_id_is_a_header_safe_hash(tmp_path: Path, run_id: str) -> None:
    path = str(tmp_path / "hash-key.sqlite")
    seen: list[str] = []

    def pay(card: str) -> str:
        seen.append(current_step_key())
        return card

    record_cap(path, run_id, 1.0)
    assert durable_tool(pay, store=path, run_id=run_id, name="pay")("4111111111111111") == (
        "4111111111111111"
    )
    raw = f"{run_id}:tool:pay:0"
    assert seen == ["keel_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()]
    assert re.fullmatch(r"[A-Za-z0-9._:-]{1,255}", seen[0])
    for secret in ("4111", "secret-run", "\n"):
        assert secret not in seen[0]


def _pg_rounds(model: str, *, hold: bool = True, token: str = "owner", expired: bool = False):
    """Twenty fresh Postgres runs: each run id, step key, and the row id of a zero-cost hold."""

    require_postgres()
    for _ in range(20):
        run_id = f"pg-{uuid.uuid4().hex}"
        key = f"{run_id}:tool:{model}:0"
        row_id = None
        if hold:
            with _pg_ledger() as ledger:
                row_id = _take(ledger, run_id, key, token)
                if expired:
                    ledger._conn.execute(
                        "UPDATE spend SET lease_expires_at = ? WHERE id = ?", (1.0, row_id)
                    )
        yield run_id, key, row_id


@contextmanager
def _pg_ledger():
    ledger = SpendLedger(require_postgres(), policy=None)
    try:
        yield ledger
    finally:
        ledger.close()


def _take(ledger: SpendLedger, run_id: str, key: str, token: str = "") -> int:
    token = token or uuid.uuid4().hex
    model = key.split(":")[2]
    return reserve_hold(
        ledger, run_id=run_id, model=model, step_key=key, owner_token=token, lease_seconds=30
    )


def _release_hold(ledger: SpendLedger, row_id: int, token: str) -> str:
    ledger.release(row_id, owner_token=token)
    return token


def _claim(ledger: SpendLedger, row_id: int, key: str, run_id: str) -> bool:
    token = uuid.uuid4().hex
    claimed = ledger.claim(
        row_id, key, token, 30, tool_cost=0.05, account_cap=1e9, spend_cap=1e9, run_id=run_id
    )
    return bool(claimed)


def _settle_stored(ledger: SpendLedger, row_id: int) -> bool:
    return ledger.settle_stored(row_id, cost_usd=0.05, owner_token=None, any_owner=True)


def _settle(ledger: SpendLedger, row_id: int) -> bool:
    ledger.settle(row_id, input_tokens=0, output_tokens=0, cost_usd=0.05, owner_token="owner")
    return True


def _on_two_ledgers(*calls: tuple) -> list:
    """Run each ``(fn, *args)`` as ``fn(ledger, *args)`` at once, each on its own thread and
    ledger; return what each returned, or the StepHeld or HoldLost it raised."""

    def one(fn, *args):
        with _pg_ledger() as ledger:
            try:
                return fn(ledger, *args)
            except (StepHeld, HoldLost) as exc:
                return exc

    workers = [Worker(one, *call) for call in calls]
    return [worker.result(8) for worker in workers]


def test_reserve_hold_lets_one_owner_win() -> None:
    for run_id, key, _row in _pg_rounds("notify", hold=False):
        done = _on_two_ledgers((_take, run_id, key), (_take, run_id, key))
        assert sorted(type(item).__name__ for item in done) == ["StepHeld", "int"]


def test_release_hold_rejects_a_stale_token() -> None:
    for run_id, key, row_id in _pg_rounds("notify"):
        done = _on_two_ledgers((_release_hold, row_id, "stale"), (_release_hold, row_id, "owner"))

        assert isinstance(done[0], HoldLost) and done[1] == "owner"
        with _pg_ledger() as ledger:
            assert ledger.reserved(run_id, key) is None


def test_claim_tool_converts_one_expired_hold() -> None:
    for run_id, key, row_id in _pg_rounds("notify", token="dead", expired=True):
        claim = (_claim, row_id, key, run_id)

        assert sorted(_on_two_ledgers(claim, claim)) == [False, True]
        with _pg_ledger() as ledger:
            row = ledger.reserved(run_id, key)
            assert row is not None and row[1] == "tool" and row[2] == pytest.approx(0.05)
            assert ledger.total(run_id) == pytest.approx(0.05)


@pytest.mark.parametrize("settle", [_settle_stored, _settle], ids=["settle-stored", "settle"])
def test_two_settles_of_one_row_settle_it_once(settle) -> None:
    for run_id, key, row_id in _pg_rounds("charge"):
        done = _on_two_ledgers((settle, row_id), (settle, row_id))

        assert sorted(item is True for item in done) == [False, True]
        if settle is _settle:
            assert [type(item) for item in done if item is not True] == [HoldLost]
        with _pg_ledger() as ledger:
            rows, total = ledger.rows(run_id), ledger.total(run_id)
        assert [(row.step_key, row.provider, row.status) for row in rows] == [
            (key, "tool", "settled")
        ]
        assert rows[0].cost_usd == pytest.approx(0.05)
        assert total == pytest.approx(0.05)


def test_claim_tool_refuses_a_hold_that_does_not_fit() -> None:
    run_id, key, row_id = next(_pg_rounds("notify", token="dead", expired=True))
    with _pg_ledger() as ledger:
        with pytest.raises(BudgetExceeded):
            ledger.claim(
                row_id,
                key,
                "next",
                30,
                tool_cost=0.05,
                account_cap=ledger.total(),
                spend_cap=1e9,
                run_id=run_id,
            )
        row = ledger.reserved(run_id, key)
        assert row is not None and (row[1], row[2]) == (HOLD_PROVIDER, 0)


_NOTE_SCRIPT = textwrap.dedent(
    """
    import os
    import time
    from pathlib import Path

    from keel import App, Step, Tool, current_step_key
    from keel.errors import LeaseHeld

    ready = os.environ.get("READY", "")
    calls = Path(os.environ["CALLS"])

    def lookup(q: str) -> str:
        key = current_step_key()
        with calls.open("a", encoding="utf-8") as handle:
            handle.write(key + "\\n")
        if ready:
            Path(ready).write_text(key)
            while Path(ready).exists():
                time.sleep(0.02)
        return q

    app = App(
        name="note",
        goal="Write a one-line note",
        steps=(
            Step("lookup", tool="lookup", args={"q": "note"}, system="notes"),
            Step("answer"),
        ),
        spend_cap=0.50,
        tools=(Tool("lookup", lookup),),
        store=os.environ["STORE"],
        model=lambda step: f"Draft: {step.goal}",
        call_cost=0.01,
        lease_seconds=30,
        tool_allow=frozenset({"notes"}),
    )
    try:
        result = app.run("note-1")
    except LeaseHeld:
        raise SystemExit(1)
    print(result.outputs["lookup"]["value"])
    print(result.outputs["answer"]["text"])
    print("replayed=" + ",".join(result.replayed))
    """
)


def test_a_killed_tool_waits_out_the_lease(tmp_path: Path) -> None:
    store, calls, ready = tmp_path / "run.sqlite", tmp_path / "calls.txt", tmp_path / "ready"
    script = tmp_path / "note_task.py"
    script.write_text(_NOTE_SCRIPT)
    (tmp_path / "home").mkdir()
    left_out = {"KEEL_LIVE", "KEEL_ALLOW_NETWORK", "READY"}
    env = {name: value for name, value in os.environ.items() if name not in left_out}
    env |= {
        "HOME": str(tmp_path / "home"),
        "PYTHONPATH": str(_ROOT / "src"),
        "KEEL_LEDGER_PATH": str(tmp_path / "spend.sqlite"),
        "STORE": str(store),
        "CALLS": str(calls),
    }

    def start() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={**env, "READY": str(ready)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        if not until(lambda: ready.is_file() or proc.poll() is not None, 5, step=0.02):
            raise AssertionError("the tool never published its step key")
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise AssertionError(f"child exited before the tool\n{out}\n{err}")
        key = ready.read_text()
        assert key == "note-1:lookup"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=5)

    held = start()
    assert held.returncode == 1, held.stdout + held.stderr
    assert calls.read_text().splitlines() == [key]

    with Store(store) as db, db.transaction() as conn:
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE status = 'in_progress'",
            ("1970-01-01T00:00:00+00:00",),
        )
    resumed = start()
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert resumed.stdout.splitlines() == ["note", "Draft: Write a one-line note", "replayed="]
    assert calls.read_text().splitlines() == [key, key]

    replayed = start()
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr
    assert replayed.stdout.splitlines()[2] == "replayed=lookup,answer"
    assert calls.read_text().splitlines() == [key, key]


_LONG_LEASE = 2.0


def _tool_app(store: str, fn, *, lease_seconds: float = 1.0) -> App:
    return App(
        name="note",
        goal="Write a one-line note",
        steps=(Step("lookup", tool="lookup", args={"q": "note"}, system="notes"),),
        spend_cap=1.0,
        tools=(Tool("lookup", fn),),
        store=store,
        lease_seconds=lease_seconds,
        tool_allow=frozenset({"notes"}),
    )


def _lease_expiry(db: Store, key: str) -> datetime:
    row = db.fetchone("SELECT lease_expires_at FROM idempotency WHERE key = ?", (key,))
    assert row is not None
    return datetime.fromisoformat(row["lease_expires_at"])


def test_a_long_tool_keeps_the_lease_until_it_returns(tmp_path: Path, backend: str) -> None:
    # The second run starts once the stored lease was renewed past the first deadline, and the
    # tool returns only after that run was refused: it stays the only caller.
    store, run_id = store_case(tmp_path, backend, "long")
    calls: list[str] = []
    started, refused = threading.Event(), threading.Event()

    def lookup(q: str) -> str:
        calls.append(q)
        if not started.is_set():
            started.set()
            assert refused.wait(30)
        return q

    app = _tool_app(store, lookup, lease_seconds=_LONG_LEASE)

    def start() -> str:
        try:
            app.run(run_id)
        except (Fenced, LeaseHeld) as exc:
            return type(exc).__name__
        return "completed"

    first = Worker(start)
    try:
        assert started.wait(10)
        # Wait until the first lease ran out and the stored one has over half left: the margin
        # a caller has to claim in before the lease could lapse with no renewal at all.
        with Store(store) as db:
            key = f"{run_id}:lookup"
            deadline = _lease_expiry(db, key)

            def renewed() -> bool:
                now = db.clock()
                left = (_lease_expiry(db, key) - now).total_seconds()
                return now > deadline and left > _LONG_LEASE / 2

            assert until(renewed, 30, step=0.02), "the lease was not renewed past its deadline"
        second = start()
    finally:
        refused.set()
    assert (first.result(30), second) == ("completed", "LeaseHeld")
    assert calls == ["note"]


def test_renew_keeps_the_owner_and_refuses_a_lost_token(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "renew")
    key = f"{run_id}:lookup"
    with Store(store) as db:
        idem = Idempotency(db)
        claim = idem.claim(key, timedelta(seconds=1))
        assert claim.owner is True
        assert idem.renew(key, claim.token, timedelta(seconds=5)) is True
        assert idem.renew(key, "other", timedelta(seconds=5)) is False
        idem.finish(key, claim.token, {"value": "note"})
        assert idem.renew(key, claim.token, timedelta(seconds=5)) is False


def test_the_tool_step_lease_heartbeat_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The heartbeat thread is joined on success, on an exception, and on Fenced.
    threads: list[threading.Thread] = []
    real = threading.Thread

    def track(*args, **kwargs):
        thread = real(*args, **kwargs)
        if kwargs.get("name") == "keel-tool-lease":
            threads.append(thread)
        return thread

    monkeypatch.setattr(run_module.threading, "Thread", track)
    store = str(tmp_path / "beat.sqlite")

    def run_and_check(run_id: str, fn, raises: type[BaseException] | None = None):
        threads.clear()
        if raises is None:
            _tool_app(store, fn, lease_seconds=0.3).run(run_id)
        else:
            with pytest.raises(raises):
                _tool_app(store, fn, lease_seconds=0.3).run(run_id)
        assert threads and all(not thread.is_alive() for thread in threads)
        with Store(store) as db:
            return db.fetchone(
                "SELECT status, result FROM idempotency WHERE key = ?", (f"{run_id}:lookup",)
            )

    def boom(q: str) -> str:
        raise RuntimeError(q)

    run_and_check("ok", lambda q: q)
    assert run_and_check("boom", boom, RuntimeError) is None

    refused = threading.Event()

    def renew(self, key: str, token: str, lease: timedelta) -> bool:
        refused.set()
        return False

    monkeypatch.setattr(Idempotency, "renew", renew)

    def slow(q: str) -> str:
        # Returns only after the heartbeat was told the lease is gone.
        assert refused.wait(30)
        return q

    row = run_and_check("lost", slow, Fenced)
    assert row is not None and (row["status"], row["result"]) == ("in_progress", None)


_CAPS_SCRIPT = textwrap.dedent(
    """
    import json, os, sys, time
    from keel import BudgetExceeded, Cap, LoopLimit
    from keel.runtime.loop_limits import admit_tool, loop_limits
    from keel.spend.ledger import SpendLedger
    from keel.store.db import Store

    store, go, me = sys.argv[1], sys.argv[2], sys.argv[3]
    while not os.path.exists(go):
        time.sleep(0.005)
    took, refused, admitted, limited = 0, 0, [], 0
    ledger = SpendLedger(store)
    for n in range(5):
        try:
            ledger.reserve_within(
                account_cap=Cap(1.0, per="day"), spend_cap=100.0, run_id=f"r{me}",
                provider="anthropic", model="m", input_tokens=1, output_tokens=1,
                cost_usd=0.1, step_key=f"r{me}:s{n}", owner_token="t", lease_seconds=60,
            )
            took += 1
        except BudgetExceeded:
            refused += 1
    ledger.close()
    limits = loop_limits(max_tool_calls=7, max_repeats=3)
    with Store(store) as db:
        for n in range(5):
            key = f"w:tool:fetch:{me}-{n}"
            digest = "same" if n < 2 else f"own-{me}-{n}"
            try:
                if admit_tool(db, "w", key, "fetch", (digest,), limits):
                    admitted.append(key)
            except LoopLimit:
                limited += 1
    print(json.dumps({"took": took, "refused": refused, "admitted": admitted,
                      "limited": limited}))
    """
)


def test_caps_and_loop_limits_hold_across_processes(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    go = tmp_path / "go"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _CAPS_SCRIPT, store, str(go), str(me)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for me in range(4)
    ]
    time.sleep(0.3)  # let every process import Keel and wait at the start line
    go.touch()
    found = []
    for worker in workers:
        out, err = worker.communicate(timeout=120)
        assert worker.returncode == 0, err
        found.append(json.loads(out.strip().splitlines()[-1]))

    # Twenty reservations of $0.10 against a $1 daily cap: exactly ten fit.
    assert sum(one["took"] for one in found) == 10
    assert sum(one["refused"] for one in found) == 10
    # Twenty tool calls against max_tool_calls=7, eight of them the same call against
    # max_repeats=3: exactly seven are admitted, at most three of the same call.
    admitted = [key for one in found for key in one["admitted"]]
    assert len(admitted) == 7
    assert sum(1 for key in admitted if key.rsplit("-", 1)[1] in {"0", "1"}) <= 3
    assert sum(one["limited"] for one in found) == 13


def _worker(
    paths: _Paths, name: str, *, hold: str | None = None, expire_lease: bool = False
) -> subprocess.Popen[str]:
    """The example as worker ``name``; ``hold`` parks it in that step until it is released."""

    command = [sys.executable, str(_EXAMPLE), *_example_args(paths), "--worker", name]
    command += ["--hold-dir", str(paths.hold)]
    command += ["--hold-in", hold, "6"] if hold else []
    command += ["--expire-lease"] if expire_lease else []
    env = {**os.environ, "PYTHONPATH": str(_ROOT / "src")}
    return subprocess.Popen(
        command, cwd=_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def _wait(proc: subprocess.Popen[str]) -> subprocess.CompletedProcess[str]:
    try:
        stdout, stderr = proc.communicate(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate(timeout=8)
        raise AssertionError(f"timed out\n{stdout}\n{stderr}") from None
    return subprocess.CompletedProcess(proc.args, proc.returncode or 0, stdout, stderr)


def _hold(paths: _Paths, step: str) -> None:
    assert until(lambda: (paths.hold / f"{step}.ready").exists(), 5, step=0.05), (
        f"{step} never reached the hold"
    )


def _release(paths: _Paths, step: str) -> None:
    paths.hold.mkdir(parents=True, exist_ok=True)
    (paths.hold / f"{step}.go").write_text("go")


@pytest.mark.parametrize("trial", range(10))
def test_two_workers_do_not_double_charge(tmp_path: Path, trial: int, backend: str) -> None:
    paths = _Paths(tmp_path, f"race-{trial}", backend)
    first, second = _worker(paths, "a"), _worker(paths, "b")
    done = [_wait(first), _wait(second)]
    results = [line for item in done for line in _results(item.stdout)]
    assert results and set(results) == {result_line()}
    for item in done:
        # The loser finds a step the winner holds, or wakes after the winner finished the run
        # and is fenced: an outcome it stored then would make the done run read otherwise.
        assert (
            item.returncode == 0
            or (item.returncode, "lease held" in item.stderr) == (1, True)
            or (item.returncode, "fenced" in item.stderr) == (2, True)
        )
    _assert_finished_once(paths)


def test_two_threads_do_not_both_run_the_model_reply(tmp_path: Path, backend: str) -> None:
    calls: list[int] = []
    store, run_id = store_case(tmp_path, backend, "threads")
    app = App(
        name="race",
        goal="goal",
        steps=(Step("plan"),),
        spend_cap=1.0,
        tools=(),
        store=store,
        model=lambda step: calls.append(1) or "once",
        call_cost=0.01,
    )

    def once() -> None:
        try:
            app.run(run_id)
        except (LeaseHeld, Fenced):
            pass  # the step's lease, or the run, went to the other thread

    for worker in [Worker(once), Worker(once)]:
        worker.result(8)
    assert calls == [1]


@pytest.mark.parametrize(
    ("step", "call", "marker"),
    [
        pytest.param("charge", "charge", "worker b: step charge\n", id="charge"),
        pytest.param("notify", "notify:1", "worker b: step notify attempt", id="notify"),
    ],
)
def test_a_live_lease_keeps_the_other_worker_out(
    tmp_path: Path, backend: str, step: str, call: str, marker: str
) -> None:
    paths = _Paths(tmp_path, f"live-{step}", backend)
    holder = _worker(paths, "a", hold=step)
    _hold(paths, step)
    assert _counts(paths.calls).get(call) == 1

    other = _wait(_worker(paths, "b"))

    assert other.returncode == 1
    assert "lease held" in other.stderr
    assert marker not in other.stdout
    assert _counts(paths.calls).get(call) == 1
    assert _counts(paths.calls).get("notify:2", 0) == 0
    _release(paths, step)
    finished = _wait(holder)
    assert finished.returncode == 0
    assert _results(finished.stdout) == [result_line()]
    _assert_finished_once(paths)


def test_an_expired_lease_fences_the_worker_that_wakes_late(tmp_path: Path, backend: str) -> None:
    paths = _Paths(tmp_path, "fence", backend)
    holder = _worker(paths, "a", hold="charge")
    _hold(paths, "charge")
    taker = _wait(_worker(paths, "b", expire_lease=True))
    assert taker.returncode == 0
    assert _results(taker.stdout) == [result_line()]
    _release(paths, "charge")

    late = _wait(holder)

    assert late.returncode == 2
    assert "fenced" in late.stderr
    assert "result:" not in late.stdout
    counts = _counts(paths.calls)
    assert (counts["charge"], counts["plan"], counts["notify:1"], counts["notify:2"]) == (
        2,
        1,
        1,
        1,
    )
    # charge ran in both workers, so both runs are billed: the taker's on the row, the late
    # worker's on a late row of its own.
    _assert_finished_once(paths, late_billed=1, calls=None)
