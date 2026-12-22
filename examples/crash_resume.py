"""Kill this process partway through, then run the same id again.

The model is ``FakeLLM``, so the example needs no provider key. ``plan``,
``draft``, and ``close`` are run steps. Every start passes the run's whole step
list, with a wait after ``plan`` and after ``draft``: the run stops ``waiting``
there while the process runs a tool outside it, then the process signals the
wait and starts the run again. ``charge`` is a priced
``durable_tool`` that appends one line to a local file, deduped on
``current_step_key()``. ``notify`` is a flaky tool with ``Retry`` and
no ``cost=``. It still holds a lease, and that hold is not a spend row.
The clock advances its own time and does not call ``time.sleep``.

``--crash-after 1`` exits after ``plan`` is checkpointed.
``--crash-after 2`` exits after ``charge`` has appended its line and
before that tool's row is stored.
``--crash-after 3`` exits during ``notify``'s backoff, after the failed
attempt is stored.

Run it from a checkout. This file is not in the installed wheel or sdist.

    python -m examples.crash_resume --store crash.sqlite --crash-after 2
    python -m examples.crash_resume --store crash.sqlite --expire-lease

``--worker NAME`` prefixes each progress line. ``--hold-in STEP SECONDS``
pauses inside that step until ``STEP.go`` appears in ``--hold-dir``,
polling every 50ms, so a second process can arrive while the lease is
held. ``SECONDS`` is the longest that wait lasts.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from keel import (
    App,
    FakeLLM,
    Fenced,
    HoldLost,
    LeaseHeld,
    Retry,
    ScriptedTurn,
    Step,
    current_attempt,
    current_step_key,
    durable_tool,
    signal,
)
from keel.api import with_retry_clock
from keel.llm.types import CompletionRequest, Message
from keel.store.db import Store

DATA = Path(__file__).resolve().parent / ".data"


def _kept(name: str) -> str:
    """A path in ``examples/.data/`` (ignored by git), the same from any process."""

    DATA.mkdir(exist_ok=True)
    return str(DATA / name)


GOAL = "Write a one-line note"
MODEL_STEPS = ("plan", "draft", "close")
# The run's whole step list. Each wait holds the run while a tool runs outside it.
STEPS = (
    Step("plan"),
    Step("charged", wait=True),
    Step("draft"),
    Step("notified", wait=True),
    Step("close"),
)
TEXTS = {name: f"{name.capitalize()}: {GOAL}" for name in MODEL_STEPS}
SPEND_CAP = 1.0
CALL_COST = 0.01
TOOL_COST = 0.05
BACKOFF_SECONDS = 30.0
RUN_ID = "crash-demo"
_HOLD_POLL_SECONDS = 0.05


@dataclass
class _Opts:
    worker: str = ""
    hold_step: str = ""
    hold_seconds: float = 8.0
    hold_dir: Path | None = None


def _say(opts: _Opts, text: str, *, error: bool = False) -> None:
    line = f"worker {opts.worker}: {text}" if opts.worker else text
    print(line, file=sys.stderr if error else sys.stdout, flush=True)


class InstantClock:
    """A clock ``Retry`` can hold. ``sleep`` does not block the process."""

    def __init__(self, crash_after: int) -> None:
        self.now = 0.0
        self.crash_after = crash_after

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if self.crash_after == 3:
            os._exit(3)
        self.now += seconds


def effect_keys(run_id: str) -> tuple[str, ...]:
    """The side-effect lines a finished run writes, in order."""

    return (
        f"{run_id}:plan",
        f"{run_id}:tool:charge:0",
        f"{run_id}:draft",
        f"{run_id}:tool:notify:0",
        f"{run_id}:close",
    )


def expected_calls(crash_after: int) -> dict[str, int]:
    """Raw function calls for the killed process plus the resume.

    ``charge`` runs twice when ``crash_after`` is 2. That call appended
    its line and exited before the tool row, so the resume runs the
    function again and the effects file dedupes the key. Every other
    function runs once. ``notify:1`` is the failed attempt. A resume
    after ``--crash-after 3`` starts at ``notify:2``.
    """

    return {
        "plan": 1,
        "charge": 2 if crash_after == 2 else 1,
        "draft": 1,
        "notify:1": 1,
        "notify:2": 1,
        "close": 1,
    }


def result_line(goal: str = GOAL) -> str:
    return " | ".join(
        (
            f"Plan: {goal}",
            f"charged {goal}",
            f"Draft: {goal}",
            f"notified {goal}",
            f"Close: {goal}",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kill a run, then resume it.")
    parser.add_argument("--store", default=None)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--effects", default="")
    parser.add_argument("--calls", default="")
    parser.add_argument("--crash-after", type=int, default=0, choices=(0, 1, 2, 3))
    parser.add_argument(
        "--expire-lease",
        action="store_true",
        help="Clear a live tool lease, then continue this run.",
    )
    parser.add_argument("--worker", default="")
    parser.add_argument("--hold-in", nargs=2, metavar=("STEP", "SECONDS"))
    parser.add_argument("--hold-dir", default="")
    args = parser.parse_args(argv)
    args.store = args.store or _kept("crash-resume.sqlite")
    effects = Path(args.effects or _default_effects(args.store))
    calls = Path(args.calls or str(effects) + ".calls")
    hold_step = ""
    hold_seconds = 8.0
    if args.hold_in is not None:
        hold_step = str(args.hold_in[0])
        hold_seconds = float(args.hold_in[1])
    hold_dir = Path(args.hold_dir) if args.hold_dir else effects.parent / "hold"
    opts = _Opts(args.worker, hold_step, hold_seconds, hold_dir)
    if args.expire_lease:
        _expire_leases(args.store, args.run_id)
    try:
        text = run(args.store, args.run_id, effects, args.crash_after, calls, opts)
    except LeaseHeld as exc:
        seconds = _lease_wait(args.store, args.run_id)
        _say(
            opts,
            f"lease held on {exc.key or exc}. "
            f"Retry after {seconds}s, or rerun with --expire-lease.",
            error=True,
        )
        return 1
    except (Fenced, HoldLost) as exc:
        _say(opts, f"fenced: lost the hold and did not settle. {exc}", error=True)
        return 2
    print(f"result: {text}", flush=True)
    return 0


def run(
    store: str,
    run_id: str,
    effects: Path,
    crash_after: int,
    calls: Path,
    opts: _Opts | None = None,
) -> str:
    """One pass. A stored step is replayed. A missing tool row runs again."""

    opts = opts or _Opts()
    plan = _model(store, run_id, effects, calls, "plan", opts)
    if crash_after == 1:
        os._exit(1)
    charged = _charge(store, run_id, effects, calls, crash_after, opts)
    # The same payload is accepted again on a later pass: a resume may send twice.
    signal(store, run_id, "charged", {"done": True})
    draft = _model(store, run_id, effects, calls, "draft", opts)
    notified = _notify(store, run_id, effects, calls, crash_after, opts)
    signal(store, run_id, "notified", {"done": True})
    close = _model(store, run_id, effects, calls, "close", opts)
    return " | ".join((plan, charged, draft, notified, close))


def _model(
    store: str, run_id: str, effects: Path, calls: Path, name: str, opts: _Opts
) -> str:
    def reply(step) -> str:
        # Once its wait has a signal, a start may reach a model step after ``name``.
        ran = step.step
        text = TEXTS[ran]
        _say(opts, f"step {ran}")
        _log_call(calls, ran)
        _wait_hold(opts, ran)
        _remember(effects, f"{run_id}:{ran}", text)
        model = FakeLLM([ScriptedTurn(content=text)])
        request = CompletionRequest(
            messages=[Message(role="user", content=step.goal)]
        )
        return asyncio.run(model.complete(request)).content

    app = App(
        name="crash",
        goal=GOAL,
        steps=STEPS,
        spend_cap=SPEND_CAP,
        tools=(),
        store=store,
        model=reply,
        call_cost=CALL_COST,
    )
    result = app.run(run_id)
    if name in result.replayed:
        _say(opts, f"step {name} replayed")
    else:
        _say(opts, f"step {name} done")
    return str(result.outputs[name]["text"])


def _charge(
    store: str,
    run_id: str,
    effects: Path,
    calls: Path,
    crash_after: int,
    opts: _Opts,
) -> str:
    ran = {"yes": False}

    def fn(note: str) -> str:
        ran["yes"] = True
        _say(opts, "step charge")
        _log_call(calls, "charge")
        _wait_hold(opts, "charge")
        text = _remember(effects, current_step_key(), f"charged {note}")
        if crash_after == 2:
            os._exit(2)
        return text

    tool = durable_tool(
        fn,
        store=store,
        run_id=run_id,
        name="charge",
        cost=TOOL_COST,
        # The cap this tool's price is reserved against, with the run's other spend.
        spend_cap=SPEND_CAP,
    )
    value = str(tool(GOAL))
    if ran["yes"]:
        _say(opts, "step charge done")
    else:
        _say(opts, "step charge replayed")
    return value


def _notify(
    store: str,
    run_id: str,
    effects: Path,
    calls: Path,
    crash_after: int,
    opts: _Opts,
) -> str:
    ran = {"yes": False}
    clock = InstantClock(crash_after)

    def fn(note: str) -> str:
        ran["yes"] = True
        attempt = current_attempt()
        _say(opts, f"step notify attempt {attempt}")
        _log_call(calls, f"notify:{attempt}")
        _wait_hold(opts, "notify")
        if attempt == 1:
            raise TimeoutError("later")
        return _remember(effects, current_step_key(), f"notified {note}")

    tool = durable_tool(
        fn,
        store=store,
        run_id=run_id,
        name="notify",
        retry=with_retry_clock(
            Retry(max_attempts=3, backoff=BACKOFF_SECONDS), clock
        ),
    )
    value = str(tool(GOAL))
    if ran["yes"]:
        _say(opts, "step notify done")
    else:
        _say(opts, "step notify replayed")
    return value


def _wait_hold(opts: _Opts, step: str) -> None:
    """Poll until ``STEP.go`` appears. This is the race point, not a sleep."""

    if opts.hold_step != step or opts.hold_dir is None:
        return
    opts.hold_dir.mkdir(parents=True, exist_ok=True)
    (opts.hold_dir / f"{step}.ready").write_text(step)
    go = opts.hold_dir / f"{step}.go"
    deadline = time.monotonic() + opts.hold_seconds
    while not go.exists():
        if time.monotonic() >= deadline:
            _say(opts, f"hold on {step} expired", error=True)
            os._exit(4)
        time.sleep(_HOLD_POLL_SECONDS)


def _default_effects(store: str) -> str:
    return str(Path(store).with_suffix(".effects"))


def _log_call(path: Path, name: str) -> None:
    """Append one line per function entry. This file does not dedupe."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{name}\n")
        handle.flush()
        os.fsync(handle.fileno())


def _expire_leases(store: str, run_id: str) -> None:
    db = Store(store, policy=None)
    try:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE spend SET lease_expires_at = ? "
                "WHERE run_id = ? AND status = 'reserved'",
                (1.0, run_id),
            )
    finally:
        db.close()


def _lease_wait(store: str, run_id: str) -> int:
    db = Store(store, policy=None)
    try:
        rows = db.fetchall(
            "SELECT lease_expires_at FROM spend "
            "WHERE run_id = ? AND status = 'reserved'",
            (run_id,),
        )
    finally:
        db.close()
    now = time.time()
    remaining = 0.0
    for row in rows:
        raw = row["lease_expires_at"]
        if raw is None:
            continue
        remaining = max(remaining, float(raw) - now)
    if remaining <= 0:
        return 0
    return int(math.ceil(remaining))


def _remember(path: Path, key: str, text: str) -> str:
    """Append ``key`` once. A repeat returns the first line for that key."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            found, saved = line.split("\t", 1)
            if found == key:
                return saved
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{key}\t{text}\n")
        handle.flush()
        os.fsync(handle.fileno())
    return text


if __name__ == "__main__":
    raise SystemExit(main())
