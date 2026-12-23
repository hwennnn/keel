"""One run, killed at a named point in a forked pass, then resumed until it finishes.

Model steps ``plan``/``child``/``close``, priced tool ``charge``, retried ``notify``, wait
``approve``. Exits: 9 crash, 75 parked on the wait, 1 live lease, 2 lost hold, 76 handed off.
"""

from __future__ import annotations

import os
import random
import signal as os_signal
import sys
import threading
import time
from pathlib import Path

from keel import (
    App,
    Retry,
    RunSuspended,
    Step,
    Tool,
    current_attempt,
    current_step_key,
    durable_tool,
    signal,
    wait_for,
)
from keel._clock import with_retry_clock
from keel.errors import Fenced, LeaseHeld
from keel.runtime import tool_step
from keel.runtime.control import mark_done, record_cap
from keel.runtime.drain import Drained, drain_seconds, draining, grace_expired, install_term_stop
from keel.runtime.model_step import RunCrash, _crash_at
from keel.runtime.run import RunConfig, Task
from keel.spend.ledger import HOLD_PROVIDER, HoldLost
from keel.store.db import Store

GOAL = "note"
# The main run's step list. The run waits at OUTSIDE while the tools run outside it.
OUTSIDE = "outside"
MAIN_STEPS = (Step("plan"), Step(OUTSIDE, wait=True), Step("close"))
CALL_COST = 0.25
TOOL_COST = 0.25
# plan, charge, the child, and close. notify does not spend.
CLEAN_USD = 3 * CALL_COST + TOOL_COST
# A paused owner of ``charge`` or of a model call that wakes after another worker took the row
# over has made the call a second time, and that call is billed on a late row; the cap has room
# for it.
SPEND_CAP = CLEAN_USD + TOOL_COST
BACKOFF_SECONDS = 30.0
# The calls log line for a run of ``charge`` that returned. A run killed inside the call never
# returned, so it is not owed a bill and its reservation is released.
RETURNED_CHARGE = "charge returned"
_CHARGE_ROW = ("tool", "charge")
_MODEL_ROW = ("fake", "scripted")
# The dev-server startup ceiling. A child that has not printed park by then
# is stuck. Stopping the wait sooner deadlocks: the child reaches ``_park``
# after the parent has given up, then both sides wait for each other.
_PARK_LIMIT = 60.0

POINTS = (
    "plan_before_reply",
    "plan_before_settle",
    "plan_after_settle",
    "charge_in_call",
    "charge_after_checkpoint",
    "notify_attempt",
    "notify_backoff",
    "notify_attempt2",
    "wait_parked",
    "child_before_settle",
    "child_after_settle",
    "close_before_settle",
    "close_after_settle",
)


def result_line() -> str:
    return " | ".join(
        (
            f"plan {GOAL}",
            f"charged {GOAL}",
            f"notified {GOAL}",
            "approved",
            f"child {GOAL}",
            f"close {GOAL}",
        )
    )


def effect_texts() -> tuple[str, ...]:
    return (
        f"plan {GOAL}",
        f"charged {GOAL}",
        f"notified {GOAL}",
        f"child {GOAL}",
        f"close {GOAL}",
    )


def child_id(run_id: str) -> str:
    return f"{run_id}-child"


class _Clock:
    """``Retry`` time. ``sleep`` does not block. A named crash exits here."""

    def __init__(self, crash: str) -> None:
        self.now = 0.0
        self.crash = crash

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if self.crash == "notify_backoff":
            _die("notify_backoff")
        if draining():
            return
        self.now += seconds


class _Handoff(BaseException):
    """The worker drained at a step boundary. The process exits 76."""


def _signal_mode() -> bool:
    return os.environ.get("KEEL_CHAOS_SIGNAL", "") in {"term", "stale"}


def _stale_mode() -> bool:
    return os.environ.get("KEEL_CHAOS_SIGNAL", "") == "stale"


def _handoff_if_draining() -> None:
    if not draining():
        return
    if grace_expired():
        os._exit(137)
    raise _Handoff()


def _install_signal_mode() -> None:
    """Park on a crash point until SIGTERM, then finish the step if grace remains."""

    import keel.runtime.model_step as model_step

    install_term_stop()
    real = model_step._dying

    def wrapped(step, point, reused) -> bool:
        if not real(step, point, reused):
            return False
        if _park(point):
            return False
        raise RunCrash(point)

    model_step._dying = wrapped


def run(store: str, run_id: str, effects: Path, calls: Path, crash: str) -> str:
    """One pass. Stored steps are replayed. ``crash`` may ``os._exit``."""

    if _signal_mode():
        _install_signal_mode()
    _prepare(store, run_id)
    plan = _model(store, run_id, effects, calls, "plan", crash)
    _handoff_if_draining()
    charged = _charge(store, run_id, effects, calls, crash)
    _handoff_if_draining()
    notified = _notify(store, run_id, effects, calls, crash)
    _handoff_if_draining()
    approved = _approve(store, run_id, crash)
    _handoff_if_draining()
    child = _model(
        store,
        child_id(run_id),
        effects,
        calls,
        "child",
        crash,
        parent=run_id,
    )
    _handoff_if_draining()
    # The run waits at "outside" while the tools above run; the same payload may be sent twice.
    signal(store, run_id, OUTSIDE, {"done": True})
    close = _model(store, run_id, effects, calls, "close", crash)
    mark_done(store, run_id)
    return " | ".join((plan, charged, notified, approved, child, close))


def _model(
    store: str,
    run_id: str,
    effects: Path,
    calls: Path,
    name: str,
    crash: str,
    *,
    parent: str | None = None,
) -> str:
    point, step = _model_crash(name, crash)

    def reply(step) -> str:
        # A start may reach close once "outside" has its signal, whichever name it was for.
        ran = step.step
        _log_call(calls, ran)
        return _remember(effects, f"{run_id}:{ran}", f"{ran} {step.goal}")

    # Every start of the main run passes its whole step list; the child run has one step.
    steps = (Step("child"),) if parent else MAIN_STEPS
    app = RunConfig(
        task=Task(name, GOAL, steps, spend_cap=SPEND_CAP),
        tools=(),
        store=store,
        reply=reply,
        call_cost=CALL_COST,
        parent_run_id=parent,
    )
    with _crash_at(point, step):
        result = app.run(run_id)
    return str(result.outputs[name]["text"])


def _charge(store: str, run_id: str, effects: Path, calls: Path, crash: str) -> str:
    def fn(note: str) -> str:
        _log_call(calls, "charge")
        text = _remember(effects, current_step_key(), f"charged {note}")
        if crash == "charge_in_call":
            _die("charge_in_call")
        if crash == "charge_after_checkpoint":
            tool_step._after_tool_checkpoint = lambda: os._exit(9)
        # The run returns now, so Keel owes a bill for it: the provider's count of paid calls.
        _log_call(calls, RETURNED_CHARGE)
        return text

    tool = durable_tool(fn, store=store, run_id=run_id, name="charge", cost=TOOL_COST)
    return str(tool(GOAL))


def _notify(store: str, run_id: str, effects: Path, calls: Path, crash: str) -> str:
    clock = _Clock(crash)

    def fn(note: str) -> str:
        attempt = current_attempt()
        _log_call(calls, f"notify:{attempt}")
        if crash == "notify_attempt" and attempt == 1:
            _die("notify_attempt")
        if attempt == 1:
            raise TimeoutError("later")
        text = _remember(effects, current_step_key(), f"notified {note}")
        if crash == "notify_attempt2":
            _die("notify_attempt2")
        return text

    tool = durable_tool(
        fn,
        store=store,
        run_id=run_id,
        name="notify",
        retry=with_retry_clock(Retry(max_attempts=3, backoff=BACKOFF_SECONDS), clock),
    )
    return str(tool(GOAL))


def _approve(store: str, run_id: str, crash: str) -> str:
    try:
        payload = wait_for("approve", store=store, run_id=run_id)
    except RunSuspended:
        if crash == "wait_parked":
            _die("wait_parked")
            if _signal_mode():
                raise _Handoff() from None
        raise
    return str(payload)


def _model_crash(name: str, crash: str) -> tuple[str | None, str | None]:
    prefix = f"{name}_"
    if not crash.startswith(prefix):
        return None, None
    point = crash[len(prefix) :]
    if point not in {"before_reply", "before_settle", "after_settle"}:
        return None, None
    return point, name


def _prepare(store: str, run_id: str) -> None:
    record_cap(store, run_id, SPEND_CAP)


def _park(point: str) -> bool:
    """Block until the parent resumes this process. True means try the write."""

    print(f"park {point}", file=sys.stderr, flush=True)
    if _stale_mode():
        wake = Path(os.environ["KEEL_CHAOS_WAKE"])
        while not wake.exists():
            time.sleep(0.02)
        return True
    while not draining():
        time.sleep(0.02)
    return not grace_expired()


def _die(point: str) -> None:
    if _signal_mode():
        if _park(point):
            return
        os._exit(137)
    print(f"crash {point}", file=sys.stderr, flush=True)
    os._exit(9)


def _remember(path: Path, key: str, text: str) -> str:
    """One external effect per key. A second call returns the first line."""

    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        for line in handle.read().splitlines():
            found, _, saved = line.partition("\t")
            if found == key:
                return saved
        handle.write(f"{key}\t{text}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return text


def _log_call(path: Path, name: str) -> None:
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(f"{name}\n")
        handle.flush()
        os.fsync(handle.fileno())


def effect_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.split("\t", 1)[-1] for line in path.read_text(encoding="utf-8").splitlines()]


def hold_count(store: str, run_id: str) -> int:
    db = Store(store, policy=None)
    try:
        row = db.fetchone(
            "SELECT COUNT(*) AS n FROM spend WHERE run_id IN (?, ?) "
            "AND (status = 'reserved' OR provider = ?)",
            (run_id, child_id(run_id), HOLD_PROVIDER),
        )
    finally:
        db.close()
    return 0 if row is None else int(row["n"])


def expire_leases(store: str, run_id: str) -> None:
    db = Store(store, policy=None)
    try:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE spend SET lease_expires_at = ? WHERE run_id IN (?, ?) "
                "AND status = 'reserved'",
                (1.0, run_id, child_id(run_id)),
            )
            conn.execute(
                "UPDATE idempotency SET lease_expires_at = ? "
                "WHERE status = 'in_progress' AND (key LIKE ? OR key LIKE ?)",
                ("1970-01-01T00:00:00+00:00", f"{run_id}:%", f"{child_id(run_id)}:%"),
            )
    finally:
        db.close()


def approve(store: str, run_id: str) -> None:
    signal(store, run_id, "approve", "approved")


def execute(
    store: str, run_id: str, effects: Path, calls: Path, crash: str
) -> tuple[int, str, str]:
    """Run one pass in a forked child so ``os._exit`` does not kill the harness."""

    return _wait_child(_start_child(store, run_id, effects, calls, crash))


def execute_stale(
    store: str, run_id: str, effects: Path, calls: Path, crash: str
) -> tuple[int, str, str]:
    """Pause the owner, let another worker take the step, then wake the owner."""

    wake = effects.parent / "wake"
    wake.unlink(missing_ok=True)
    os.environ["KEEL_CHAOS_SIGNAL"] = "stale"
    os.environ["KEEL_CHAOS_WAKE"] = str(wake)
    started = _start_child(store, run_id, effects, calls, crash)
    os.environ.pop("KEEL_CHAOS_SIGNAL", None)
    os.environ.pop("KEEL_CHAOS_WAKE", None)
    return _wake_after_takeover(started, store, run_id, effects, calls, wake)


def _watch(started: tuple[int, int, int], then) -> tuple[int, str, str]:
    """Read the child's output; once it parks, call ``then(pid)``, which may return a status."""

    pid, out_read, err_read = started
    errors: list[bytes] = []
    outs: list[str] = []
    parked = threading.Event()

    def _err() -> None:
        chunks: list[bytes] = []
        while data := os.read(err_read, 65536):
            chunks.append(data)
            if b"park " in b"".join(chunks):
                parked.set()
        errors.append(b"".join(chunks))

    threads = [
        threading.Thread(target=_err),
        threading.Thread(target=lambda: outs.append(_read_fd(out_read))),
    ]
    for thread in threads:
        thread.start()

    def output() -> tuple[str, str]:
        return (outs[0] if outs else ""), (errors[0].decode() if errors else "")

    # A short cutoff once deadlocked a slow start, so a child still running after the
    # ceiling is killed and the failure carries its output.
    deadline = time.monotonic() + _PARK_LIMIT
    status = None
    while status is None and not parked.is_set() and time.monotonic() < deadline:
        done, st = os.waitpid(pid, os.WNOHANG)
        status = st if done else None
        parked.wait(0.05)
    if status is None and not parked.is_set():
        _kill(pid, os_signal.SIGKILL)
        _pid, status = os.waitpid(pid, 0)
        for thread in threads:
            thread.join(timeout=5)
        stdout, stderr = output()
        raise AssertionError(
            f"child did not park within {_PARK_LIMIT:.0f}s "
            f"(exit {os.waitstatus_to_exitcode(status)})\n{stdout}\n{stderr}"
        )
    if status is None:
        status = then(pid)
    if status is None:
        _pid, status = os.waitpid(pid, 0)
    for thread in threads:
        thread.join()
    return os.waitstatus_to_exitcode(status), *output()


def _kill(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass


def _wake_after_takeover(started, store, run_id, effects, calls, wake: Path):
    """Expire the lease, run a takeover, then let the paused owner continue."""

    def take_over(pid: int) -> None:
        expire_leases(store, run_id)
        execute(store, run_id, effects, calls, "")
        wake.write_text("go\n")

    return _watch(started, take_over)


def execute_term(
    store: str, run_id: str, effects: Path, calls: Path, crash: str
) -> tuple[int, str, str]:
    """SIGTERM, then SIGKILL if the child is still in the call after the grace."""

    os.environ["KEEL_CHAOS_SIGNAL"] = "term"
    started = _start_child(store, run_id, effects, calls, crash)
    os.environ.pop("KEEL_CHAOS_SIGNAL", None)
    return _signal_child(started)


def execute_pair(
    store: str, run_id: str, effects: Path, calls: Path, crash: str
) -> list[tuple[int, str, str]]:
    """Two passes at once. The second starts before the first is waited on."""

    first = _start_child(store, run_id, effects, calls, crash)
    second = _start_child(store, run_id, effects, calls, crash)
    return [_wait_child(first), _wait_child(second)]


def _start_child(store: str, run_id: str, effects: Path, calls: Path, crash: str):
    out_read, out_write = os.pipe()
    err_read, err_write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(out_read)
        os.close(err_read)
        sys.stdout = os.fdopen(out_write, "w", buffering=1)
        sys.stderr = os.fdopen(err_write, "w", buffering=1)
        os._exit(_child(store, run_id, effects, calls, crash))
    os.close(out_write)
    os.close(err_write)
    return pid, out_read, err_read


def _child(store: str, run_id: str, effects: Path, calls: Path, crash: str) -> int:
    try:
        scenario = step_run if os.environ.get("KEEL_CHAOS_SCENARIO") == "steps" else run
        text = scenario(store, run_id, effects, calls, crash)
    except RunCrash as exc:
        if _signal_mode():
            return 137
        print(f"crash {exc}", file=sys.stderr, flush=True)
        return 9
    except Drained as exc:
        return 137 if exc.abandon else 76
    except _Handoff:
        return 76
    except LeaseHeld as exc:
        print(f"lease held {exc}", file=sys.stderr, flush=True)
        return 1
    except (Fenced, HoldLost) as exc:
        print(f"fenced {exc}", file=sys.stderr, flush=True)
        return 2
    except RunSuspended:
        print("suspended", flush=True)
        return 75
    except BaseException as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 3
    print(f"result: {text}", flush=True)
    return 0


def _signal_child(started: tuple[int, int, int]) -> tuple[int, str, str]:
    """SIGTERM once the child parks, then SIGKILL if it outlives the grace."""

    def term(pid: int) -> int | None:
        _kill(pid, os_signal.SIGTERM)
        deadline = time.monotonic() + drain_seconds() + 1.0
        while time.monotonic() < deadline:
            done, st = os.waitpid(pid, os.WNOHANG)
            if done:
                return st
            time.sleep(0.02)
        _kill(pid, os_signal.SIGKILL)
        return None

    return _watch(started, term)


def _wait_child(started: tuple[int, int, int]) -> tuple[int, str, str]:
    pid, out_read, err_read = started
    errors: list[str] = []

    def _err() -> None:
        errors.append(_read_fd(err_read))

    thread = threading.Thread(target=_err)
    thread.start()
    stdout = _read_fd(out_read)
    thread.join()
    _pid, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status), stdout, errors[0] if errors else ""


def _read_fd(fd: int) -> str:
    chunks: list[bytes] = []
    while data := os.read(fd, 65536):
        chunks.append(data)
    os.close(fd)
    return b"".join(chunks).decode()


def point_for(seed: int) -> str | None:
    """The crash for this seed. The first seeds cover every point once."""

    if seed < len(POINTS):
        return POINTS[seed]
    rng = random.Random(seed)
    if rng.randrange(5) == 0:
        return None
    return rng.choice(POINTS)


def race_for(seed: int, point: str | None) -> bool:
    if point is None:
        return False
    return random.Random(seed + 1).randrange(2) == 0


def drive(
    root: Path,
    store: str,
    run_id: str,
    *,
    seed: int,
    point: str | None,
    race: bool,
    term: bool = False,
    stale: bool = False,
) -> str:
    """Kill at ``point`` once, then resume until the result line is printed.

    ``term`` sends SIGTERM and then SIGKILL if the grace expires. A clean
    drain (exit 76) is resumed at once. A kill that leaves the lease
    (exit 137) waits it out. Exit 143 is a SIGTERM the worker ignored.
    """

    directory = root / run_id
    directory.mkdir(parents=True)
    effects = directory / "effects"
    calls = directory / "calls"
    fired = point is None
    raced = not race
    for _ in range(16):
        crash = "" if fired else str(point)
        if stale and not fired:
            code, stdout, stderr = execute_stale(store, run_id, effects, calls, crash)
            # The takeover already resumed past this point. A fenced owner
            # (exit 2) must not be asked to crash here again.
            if "park " in stderr or code in {1, 2, 76, 137, 143}:
                fired = True
        elif term and not fired:
            code, stdout, stderr = execute_term(store, run_id, effects, calls, crash)
        else:
            code, stdout, stderr = execute(store, run_id, effects, calls, crash)
        parked = "park " in stderr
        if code == 9:
            if fired:
                raise AssertionError(f"seed {seed} exited 9 without a crash\n{stderr}")
            fired = True
            if not raced:
                raced = True
                _race(store, run_id, effects, calls, seed)
            continue
        if code == 137:
            fired = True
            expire_leases(store, run_id)
            continue
        if code == 76:
            fired = True
            continue
        if code == 143:
            # SIGTERM with no drain handler. Resume now, and the live lease fails the run.
            fired = True
            continue
        if code == 75:
            approve(store, run_id)
            continue
        if code in {1, 2}:
            expire_leases(store, run_id)
            continue
        if code == 0:
            if not fired and not parked:
                raise AssertionError(
                    f"seed {seed} finished before crash {point}\n{stdout}\n{stderr}"
                )
            return _result_line(stdout)
        raise AssertionError(f"seed {seed} exit {code}\n{stdout}\n{stderr}")
    raise AssertionError(f"seed {seed} did not finish")


def _race(store: str, run_id: str, effects: Path, calls: Path, seed: int) -> None:
    expire_leases(store, run_id)
    for code, stdout, stderr in execute_pair(store, run_id, effects, calls, ""):
        if code == 75:
            approve(store, run_id)
        elif code == 1:
            expire_leases(store, run_id)
        elif code not in {0, 2}:
            raise AssertionError(f"seed {seed} race exit {code}\n{stdout}\n{stderr}")


def _result_line(stdout: str) -> str:
    for line in stdout.splitlines():
        if line.startswith("result: "):
            return line.removeprefix("result: ")
    raise AssertionError(stdout)


def check_finished(
    store: str,
    run_id: str,
    effects: Path,
    text: str,
    *,
    no_crash_usd: float,
    late_row: tuple[str, str] | None = None,
) -> float:
    """The end state a finished run has to match, crash or not.

    ``no_crash_usd`` is the settled total of the run that was never killed.
    Each run of ``charge`` that returned is billed once at ``TOOL_COST``: the
    first on the step's row, which ``no_crash_usd`` holds, and each other on a
    late row. ``late_row`` is the provider and model of the one late row a
    paused owner has to leave; a model call it made is there too, at
    ``CALL_COST``. Returns this run's settled dollars less the late rows.
    """

    from keel import run_status
    from keel.ops.cli import main as runs_main
    from keel.ops.readmodel import load_graph
    from keel.runtime.control import operator_status
    from keel.store.readonly import open_readonly

    if text != result_line():
        raise AssertionError(text)
    if effect_lines(effects) != list(effect_texts()):
        raise AssertionError(repr(effect_lines(effects)))
    status = run_status(store, run_id, spend_cap=SPEND_CAP)
    late_rows = _late_rows(store, run_id)
    late, late_replies = len(late_rows), late_rows.count(_MODEL_ROW)
    calls = _calls(effects.parent / "calls")
    extra = calls.count("charge") - 1
    returned = calls.count(RETURNED_CHARGE)
    if late_row is not None and late_rows != [late_row]:
        raise AssertionError(f"late rows {late_rows}, expected {late_row}")
    if late_replies and late_row != _MODEL_ROW:
        raise AssertionError(f"late rows {late_rows}")
    late_charges = late_rows.count(_CHARGE_ROW)
    if late_charges != returned - 1 or late_charges > extra or late_charges + late_replies != late:
        raise AssertionError(
            f"late rows {late_rows}, charge returned {returned} times and ran {extra} extra"
        )
    if status.reserved != 0 or status.settled != 4 + late or status.late_billed != late:
        raise AssertionError(
            f"reserved {status.reserved} settled {status.settled} late {status.late_billed}"
        )
    late_usd = (returned - 1) * TOOL_COST + late_replies * CALL_COST
    billed = no_crash_usd + late_usd
    if abs(status.settled_usd - billed) > 1e-9 or abs(status.charged_usd - billed) > 1e-9:
        raise AssertionError(
            f"settled {status.settled_usd} charged {status.charged_usd} expected {billed}"
        )
    if status.over_cap:
        raise AssertionError("over the cap")
    if hold_count(store, run_id) != 0:
        raise AssertionError("a reserved row or a hold is still there")
    reader = open_readonly(store)
    try:
        word = operator_status(reader, run_id)
        graph = load_graph(reader, run_id)
    finally:
        reader.close()
    drawn = graph.nodes[0].status if graph.nodes else ""
    if word != "done" or drawn != word:
        raise AssertionError(f"dashboard {drawn} operator {word}")
    shown = _cli_status(["show", run_id, "--store", store, "--json"], run_id, runs_main)
    if shown != word:
        raise AssertionError(f"status show {shown} dashboard {word}")
    return status.settled_usd - late_usd


def _calls(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _late_rows(store: str, run_id: str) -> list[tuple[str, str]]:
    """The provider and model of each late row the run and its child have."""

    db = Store(store, policy=None)
    try:
        rows = db.fetchall(
            "SELECT provider, model FROM spend WHERE run_id IN (?, ?) AND late_billed = 1",
            (run_id, child_id(run_id)),
        )
    finally:
        db.close()
    return [(str(row["provider"]), str(row["model"])) for row in rows]


def _stale_row(point: str | None) -> tuple[str, str] | None:
    """The call an owner parked at ``point`` made that the takeover made again."""

    if point == "charge_in_call":
        return _CHARGE_ROW
    return _MODEL_ROW if point is not None and point.endswith("_before_settle") else None


def _cli_status(argv: list[str], run_id: str, runs_main) -> str:
    import io
    import json
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = runs_main(argv)
    if code != 0:
        raise AssertionError(buf.getvalue())
    body = json.loads(buf.getvalue())
    if "runs" in body:
        rows = [row for row in body["runs"] if row["run_id"] == run_id]
        if len(rows) != 1:
            raise AssertionError(body)
        return str(rows[0]["status"])
    return str(body["status"])


STEP_RUN_COST = 0.01
STEP_RUN_CAP = 0.50


def step_run_result_line() -> str:
    return f"found {GOAL} | Draft: {GOAL}"


def step_run(store: str, run_id: str, effects: Path, calls: Path, crash: str) -> str:
    """A two-step run: one tool step, then the scripted model.

    ``tool_step_in_call`` dies after the tool's effect and before its result
    is stored. The lease stays. The resume waits it out, runs the tool
    again under the same ``current_step_key()``, then settles the model
    step once.
    """

    if _signal_mode():
        _install_signal_mode()

    def lookup(q: str) -> str:
        key = current_step_key()
        _log_call(calls, "lookup")
        text = _remember(effects, key, f"found {q}")
        if crash == "tool_step_in_call":
            _die("tool_step_in_call")
        return text

    def reply(step) -> str:
        _log_call(calls, "answer")
        return f"Draft: {step.goal}"

    app = App(
        name="note",
        goal=GOAL,
        steps=(
            Step("lookup", tool="lookup", args={"q": GOAL}, system="notes"),
            Step("answer"),
        ),
        spend_cap=STEP_RUN_CAP,
        tools=(Tool("lookup", lookup),),
        store=store,
        model=reply,
        call_cost=STEP_RUN_COST,
        lease_seconds=30,
        tool_allow=frozenset({"notes"}),
    )
    result = app.run(run_id)
    if "lookup" not in result.outputs or "answer" not in result.outputs:
        # The drain finished the tool and stopped before the model step.
        # The next process replays the tool and runs the model step.
        raise _Handoff()
    mark_done(store, run_id)
    found = str(result.outputs["lookup"]["value"])
    answer = str(result.outputs["answer"]["text"])
    return f"{found} | {answer}"


def check_step_run(store: str, run_id: str, effects: Path, text: str) -> None:
    """The two-step run matches one that was never killed."""

    from keel import run_status

    if text != step_run_result_line():
        raise AssertionError(text)
    if effect_lines(effects) != [f"found {GOAL}"]:
        raise AssertionError(repr(effect_lines(effects)))
    status = run_status(store, run_id, spend_cap=STEP_RUN_CAP)
    if status.reserved != 0 or status.settled != 1 or status.late_billed != 0:
        raise AssertionError(
            f"reserved {status.reserved} settled {status.settled} late {status.late_billed}"
        )
    if (
        abs(status.settled_usd - STEP_RUN_COST) > 1e-9
        or abs(status.charged_usd - STEP_RUN_COST) > 1e-9
    ):
        raise AssertionError(f"settled {status.settled_usd} charged {status.charged_usd}")
    if hold_count(store, run_id) != 0:
        raise AssertionError("a reserved row or a hold is still there")


def _step_run_pass(
    root: Path,
    store: str,
    run_id: str,
    *,
    point: str | None,
    term: bool,
    stale: bool,
) -> str:
    os.environ["KEEL_CHAOS_SCENARIO"] = "steps"
    try:
        return drive(
            root,
            store,
            run_id,
            seed=0,
            point=point,
            race=False,
            term=term,
            stale=stale,
        )
    finally:
        os.environ.pop("KEEL_CHAOS_SCENARIO", None)


def suite(
    store: str, root: Path, seeds: int, *, backend: str, term: bool = False, stale: bool = False
) -> None:
    """Run a clean pass, then ``seeds`` crash plans. The message names the seed.

    ``term`` is SIGTERM, then SIGKILL if the worker is still in the call
    when the grace ends.
    """

    if term:
        os.environ["KEEL_DRAIN_SECONDS"] = os.environ.get("KEEL_DRAIN_SECONDS", "2")

    import uuid

    def run_id(name: str) -> str:
        if backend == "postgres":
            return f"{name}-{uuid.uuid4().hex[:8]}"
        return name

    clean_id = run_id("clean")
    text = drive(root, store, clean_id, seed=0, point=None, race=False)
    clean_usd = check_finished(
        store, clean_id, root / clean_id / "effects", text, no_crash_usd=CLEAN_USD
    )
    _progress(clean_id)
    for seed in range(seeds):
        point = point_for(seed)
        race = race_for(seed, point)
        one = run_id(f"s{seed}")
        try:
            done = drive(
                root, store, one, seed=seed, point=point, race=race, term=term, stale=stale
            )
            check_finished(
                store,
                one,
                root / one / "effects",
                done,
                no_crash_usd=clean_usd,
                late_row=_stale_row(point) if stale else None,
            )
        except Exception as exc:
            raise AssertionError(f"seed {seed} point {point} race {race}: {exc}") from exc
        _progress(f"seed {seed} point {point}")
    clean_steps = run_id("steps-clean")
    clean_text = _step_run_pass(root, store, clean_steps, point=None, term=False, stale=False)
    check_step_run(store, clean_steps, root / clean_steps / "effects", clean_text)
    _progress(clean_steps)
    crashed_steps = run_id("steps-crash")
    try:
        crashed_text = _step_run_pass(
            root, store, crashed_steps, point="tool_step_in_call", term=term, stale=stale
        )
        check_step_run(store, crashed_steps, root / crashed_steps / "effects", crashed_text)
    except Exception as exc:
        raise AssertionError(f"tool step crash: {exc}") from exc
    print(f"{backend} seeds {seeds} passed", flush=True)


def _progress(finished: str) -> None:
    """One line per finished run, so the test can tell a slow suite from a stuck one."""

    print(f"finished {finished}", flush=True)
