"""Read, steer and start runs: ``list``, ``show``, ``report`` and ``due`` only read.

``approve``, ``deny``, ``retry`` and ``cancel`` each append an ``operator_action``
event, a repeated ``cancel`` included; ``label`` appends a ``label`` event and ``signal``
appends none.
``start`` runs one task from ``--app``, and ``tick`` starts every run that is ready to continue.

Exit 0 is success, an idempotent repeat included; 1 is a refusal or bad payload; 2 is usage.
``--store`` falls back to ``KEEL_STORE``.

Each command returns a ``Reply``; ``main`` prints it, as JSON under ``--json``, and turns
every refusal (a ``KeelError`` or a ``ValueError``) into its message on stderr and exit 1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from keel._cli import STORE_ENV, add_store, cap_arg, need_store
from keel._clock import utcnow
from keel._money import usd
from keel._printed import one_line, printable
from keel.api import RunStatus
from keel.errors import (
    KeelError,
    MissingExtra,
    RetryRefused,
    StoreUnavailable,
    UnknownRun,
    UnknownStore,
)
from keel.ops.actions import ask_retry, cancel_run
from keel.ops.approval import (
    PendingApproval,
    approve,
    cut_note,
    deny,
    hidden_note,
    pending_approvals,
    waiting_requests_masked,
)
from keel.ops.approval_view import masked_note
from keel.ops.health import check_health
from keel.ops.holds import release_stuck_hold, void_billed_charge
from keel.ops.learning import label, latest_labels
from keel.ops.overview import RunLine, brief_lines, detail, run_lines
from keel.ops.pause import pause_run, resume_run
from keel.ops.prune import PRUNABLE, parse_duration, prune_runs
from keel.ops.report import RunView, render_report, run_report, run_view
from keel.ops.tick import start_run, tick
from keel.runtime.control import (
    HOST_TEMPORAL,
    OPERATOR_STATUSES,
    recorded_tenant,
    run_known,
    stored_task,
    unknown_run,
)
from keel.runtime.credentials import known_secrets, public_message, scrub_result
from keel.runtime.held import moment
from keel.runtime.keys import check_run_id
from keel.runtime.pause_marks import pause_words
from keel.runtime.secret_names import mask_secrets
from keel.runtime.status import child_runs_words, run_status
from keel.runtime.stored_refusal import to_go_on
from keel.runtime.tasks import check_app_stores, check_tasks, load_tasks, result_body
from keel.runtime.waits import due_waits, signal
from keel.store.dialect import (
    KEY_STARTS,
    has_file,
    is_postgres,
    missing_relation,
    prefix_range,
    shown_store,
    store_failure,
)
from keel.store.readonly import open_readonly


@dataclass
class Reply:
    """What a command prints: ``lines``, or ``body`` as JSON under ``--json`` (one object per
    item of ``body`` when ``each``), and the exit code."""

    lines: list[str] = field(default_factory=list)
    body: object = None
    code: int = 0
    each: bool = False


class _Fail(Exception):
    """A refusal a command words itself: ``message`` on stderr, exit ``code``. ``error`` is
    the error's name for ``--json``, ``Refused`` when the refusal has no class of its own."""

    def __init__(
        self,
        message: str,
        code: int = 1,
        error: str = "Refused",
        detail: str | None = None,
        more: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.error = error
        # The words for ``--json``, when ``message`` starts with the error's name.
        self.detail = message if detail is None else detail
        # What else the ``--json`` body says.
        self.more = dict(more or {})


def _no_run(args: argparse.Namespace, err: UnknownRun) -> _Fail:
    """The store has no such run; for a pruned one, that it was pruned and when."""

    if err.pruned_at is None:
        return _Fail(f"no such run: {args.run_id}")
    return _Fail(str(err), more={"pruned_at": err.pruned_at.isoformat()})


def _failed(
    args: argparse.Namespace,
    error: str,
    message: str,
    code: int = 1,
    detail: str | None = None,
    more: Mapping[str, str] | None = None,
) -> int:
    """Say why a command did nothing: ``message`` on stderr, and under ``--json`` one object
    ``{"error", "detail"}`` on stdout, so a script reads the reason where it reads a result."""

    # The message can hold text a run stored (a run id, a refusal that quotes one): it is
    # printed with its control characters written out. ``json.dumps`` escapes them itself.
    print(printable(message), file=sys.stderr)
    if getattr(args, "json", False):
        said = {"error": error, "detail": message if detail is None else detail}
        print(json.dumps({**said, **(more or {})}))
    return code


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.cmd not in ("start", "tick"):
        need_store(parser, args)
    try:
        # ``start`` checks its run id itself, so a refusal there is scrubbed as its others are.
        if args.cmd != "start" and getattr(args, "run_id", None) is not None:
            args.run_id = check_run_id(args.run_id)
        if args.cmd in _NEED_CATALOG:
            _need_catalog(args)
        reply: Reply = args.handler(args)
    except _Fail as exc:
        return _failed(args, exc.error, exc.message, exc.code, exc.detail, exc.more)
    except FileNotFoundError:
        # A keyword DSN given as the store is no SQLite file: its password is not printed.
        return _failed(args, "UnknownStore", f"no such store: {shown_store(str(args.store))}")
    except (MissingExtra, StoreUnavailable):
        raise  # ``keel`` prints the install line, or the store's as for any failure of it
    except (KeelError, ValueError) as exc:
        # A refusal (``ApprovalRefused``, ``CancelRefused``, ``SchemaMismatch`` ...) or a bad
        # value: its message, which says what was not done.
        return _failed(args, type(exc).__name__, str(exc))
    if getattr(args, "json", False):
        bodies = reply.body if isinstance(reply.body, list) and reply.each else [reply.body]
        for body in bodies:
            print(json.dumps(body, default=str))
    else:
        # Each item is one line. Text a run stored (a model's reply, a tool's arguments, an
        # error's message, a note) is printed with its control characters written out, so it
        # cannot start a line of its own or drive the terminal (``keel._printed``).
        sys.stdout.write("".join(f"{one_line(line)}\n" for line in reply.lines))
    return reply.code


# The commands that would otherwise say "nothing here" about a store nobody made: a
# mistyped --schema or path then reads as an empty, healthy store, from cron for ever.
# ``tick`` is one too, and makes the check itself.
_NEED_CATALOG = ("list", "due", "health", "approve", "deny")


def _need_catalog(args: argparse.Namespace) -> None:
    """Refuse a store that is named and has no Keel tables. Only ``keel migrate`` and a
    run's first start create them."""

    store = os.fspath(args.store)
    made = "Check the name, or create the store first: keel migrate --store"
    if not is_postgres(store):
        if not has_file(store):
            return  # ``open_readonly`` says "no such store"
    with open_readonly(store, schema=args.schema) as reader:
        try:
            reader.fetchone("SELECT 1 FROM schema_migrations LIMIT 1")
            return
        except Exception as err:
            if not missing_relation(err):
                raise
    where = (
        f"schema {args.schema or 'keel'} of {shown_store(store)}" if is_postgres(store) else store
    )
    raise _Fail(
        f"no Keel tables in {where}: nothing was read or changed. {made} (and --schema).",
        error="UnknownStore",
    )


Handler = Callable[[argparse.Namespace], Reply]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="keel runs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def command(
        name: str,
        handler: Handler,
        help: str,
        *,
        description: str | None = None,
        run: str | None = None,
        store: bool = True,
        json: str | None = None,
        actor: tuple[str, str] | None = None,
    ) -> argparse.ArgumentParser:
        """One subcommand, with the arguments most of them share: ``RUN_ID``, ``--store``
        and ``--schema``, ``--by`` and ``--note`` (their help), and ``--json``."""

        one = sub.add_parser(name, help=help, description=description)
        one.set_defaults(handler=handler)
        if run is not None:
            one.add_argument("run_id", metavar="RUN_ID", help=run)
        if store:
            _store_arguments(one)
        if actor is not None:
            one.add_argument("--by", required=True, help=actor[0])
            one.add_argument("--note", help=actor[1])
        if json is not None:
            one.add_argument("--json", action="store_true", help=json)
        return one

    listing = command("list", _list, "List runs. Read only.")
    listing.add_argument(
        "--status",
        choices=(*OPERATOR_STATUSES, "paused"),
        help="Only runs with this status. paused: the runs a pause holds, whatever their status.",
    )
    listing.add_argument("--tenant", metavar="TENANT", help="Only runs for this tenant id.")
    listing.add_argument("--task", metavar="NAME", help="Only runs of this task name.")
    listing.add_argument(
        "--label",
        choices=("hit", "miss"),
        help="Only runs with this label on the run or on any step.",
    )
    listing.add_argument(
        "--stopped-by-cap",
        action="store_true",
        help="Only failed runs that a spend cap stopped. tick starts them once the cap has room.",
    )
    listing.add_argument("--limit", type=int, metavar="N", help="Print at most N runs.")
    listing.add_argument("--json", action="store_true", help="Print one JSON object.")

    command(
        "show", _show, "One run. Read only.", run="The run to show.", json="Print one JSON object."
    )

    sig = command("signal", _signal, "Store a wait payload.", run="The run the signal is for.")
    sig.add_argument("name", metavar="NAME", help="The wait step's name.")
    sig.add_argument("--payload", required=True, help="JSON value.")
    sig.add_argument(
        "--occurrence",
        type=int,
        metavar="N",
        help="Which wait of that name in a wrapped loop, counted from 0.",
    )
    sig.add_argument("--step", help="The wait's step key, in place of --occurrence.")
    sig.add_argument(
        "--signal-id",
        metavar="ID",
        help="Your id for this delivery. The same id sent twice is stored once.",
    )

    command(
        "report",
        _report,
        "One run's evidence as a readable page. Read only.",
        run="The run to report on.",
        json="Print the report as JSON.",
    )

    for verb, words in (("approve", "Approve"), ("deny", "Deny")):
        decide = command(
            verb,
            _decide,
            f"{words} a run waiting on an approval step.",
            run="The waiting run.",
            actor=("Who decided. Stored with the time.", "Why. Stored with the decision."),
        )
        decide.add_argument("step", metavar="STEP", help="The approval step's name.")
        decide.add_argument(
            "--request",
            metavar="ID",
            help="Required: the id of the request you saw, which `keel runs show` prints with "
            "its arguments. The decision is refused without it, and when the approval was asked "
            "again since.",
        )

    retry = command(
        "retry",
        _retry,
        "Run a stopped run again from a step.",
        run="The stopped run.",
        actor=("Who asked. Stored with the time.", "Why. Stored with the retry."),
    )
    retry.add_argument("step", metavar="STEP", help="The step to run again from.")
    retry.add_argument(
        "--only",
        action="extend",
        nargs="*",
        metavar="STEP",
        help="Run again only STEP given first, these steps, and the checks and approval steps "
        "after them. "
        "Other steps keep their results. With no names: only the first STEP.",
    )

    lab = command(
        "label",
        _label,
        "Mark a run, or one step, a hit or a miss.",
        run="The run to label.",
        actor=("Who judged it. Stored with the time.", "Why. Stored with the label."),
    )
    lab.add_argument("verdict", choices=("hit", "miss"), help="Your verdict.")
    lab.add_argument("--step", help="Label this step, not the whole run.")

    command("due", _due, "Waiting runs whose signal or deadline has come. Read only.")

    for verb, said in (
        ("pause", "Pause a run, or every run of a tenant, at the next step. Not final."),
        ("resume", "Lift a pause, so the next start goes on from where the run stopped."),
    ):
        one = command(
            verb,
            _pause,
            said,
            actor=(
                f"Who asked to {verb}. Stored with the time.",
                "Why. Stored and shown in the report.",
            ),
        )
        one.add_argument(
            "run_id", metavar="RUN_ID", nargs="?", help=f"The run to {verb}. Or give --tenant."
        )
        one.add_argument("--tenant", help=f"{verb.capitalize()} every run of this tenant.")

    cancel = command(
        "cancel",
        _cancel,
        "Cancel a run at the next step.",
        run="The run to cancel.",
        actor=(
            "Who cancelled. Stored with the time.",
            "Why. Stored with the cancel and shown in the report.",
        ),
    )
    cancel.add_argument(
        "--allow-unknown",
        action="store_true",
        help="Record a cancel for a run id that is not in the store.",
    )

    prune = command(
        "prune",
        _prune,
        "Delete every row of finished runs older than a cutoff.",
        description="Delete every row of the runs that finished longer ago than --older-than: "
        "checkpoints, events, spans, spend, child links and marks. A run goes with every run "
        "below it. A run that is running, waiting, queued or holds a live lease stays. Spend "
        "caps read the same afterwards. On Postgres, run it as the migrator role.",
    )
    prune.add_argument(
        "--older-than",
        required=True,
        metavar="DURATION",
        help="How long ago a run must have finished: 30d, 12h, 45m, 90s or 2w.",
    )
    prune.add_argument(
        "--status",
        default=",".join(PRUNABLE),
        help=f"Comma-separated statuses to prune. Default: {','.join(PRUNABLE)}.",
    )
    prune.add_argument(
        "--dry-run", action="store_true", help="Print what would go. Delete nothing."
    )
    prune.add_argument("--limit", type=int, default=None, help="Delete at most this many runs.")
    prune.add_argument("--by", default="keel runs prune", help="Who pruned. Stored in the event.")

    start = command(
        "start",
        _start,
        "Start or continue one run with a task from --app.",
        description=(
            "Start run RUN_ID with the task named TASK, or continue it where it stopped. "
            "Exit 0 when the run is done or waiting, 1 otherwise."
        ),
        store=False,
    )
    start.add_argument("task", metavar="TASK", help="A key of the --app task table.")
    start.add_argument("run_id", metavar="RUN_ID", help="The run to start or continue.")
    start.add_argument(
        "--input",
        help="The run's input, a JSON object. Leave it out to continue a run that has one.",
    )
    start.add_argument("--json", action="store_true", help="Print the result as one JSON object.")
    _app_arguments(start)

    ticking = command(
        "tick",
        _tick,
        "Start every run that is ready to continue, once. Safe to call from cron.",
        description=(
            "Start each ready run once: a waiting run whose signal or approval decision is "
            "stored or whose deadline has passed, a run queued by retry, and an interrupted "
            "run. A run a spend cap stopped is started too, once the cap has room; until "
            "then it is skipped and nothing is charged. A run another process holds or has "
            "finished is skipped. Exit 0 unless a start raised an error."
        ),
        store=False,
        json="Print one JSON object per run.",
    )
    _app_arguments(ticking)

    health = command(
        "health",
        _health,
        "Exit 1 when tick has stalled or a run lost its worker long ago. Read only.",
        description=(
            "Say when keel runs tick last read the store. Exit 1 when that is longer ago than "
            "--stale-minutes (KEEL_TICK_STALE_MINUTES, default 10), or tick never ran, while "
            "a run is ready. Exit 1 too when a run's lease ran out longer ago than that and "
            "nothing started it again, when a reservation with no lease was left by a crash "
            "over an hour ago (release it with keel runs release-hold), or when a run keel "
            "serve --queue accepted has had no queue server for over a minute. Exit 0 "
            "otherwise. A run a spend cap stopped is counted and does not make it exit 1. "
            "For a cron check or an alert."
        ),
        json="Print the check as one object.",
    )
    health.add_argument(
        "--stale-minutes",
        type=float,
        default=None,
        metavar="N",
        help="How old a tick, or a lost lease, may be. Default KEEL_TICK_STALE_MINUTES or 10.",
    )

    release = command(
        "release-hold",
        _release_hold,
        "Release a reservation a crash left with no lease over an hour ago.",
        description=(
            "Release a stuck hold: a spend reservation with no lease (a loose call's, or "
            "SpendGuard.authorize's) that no process has marked live for over an hour, which "
            "keel runs health lists. It then counts toward no cap. If its call was in fact "
            "still running and answers later, the charge is still recorded, marked late, and "
            "counts again. The release is recorded with who, when and why."
        ),
        actor=("Who released it. Stored with the time.", "Why. Stored with the release."),
    )
    release.add_argument("hold_id", type=int, metavar="ID", help="The hold's spend row id.")

    void = command(
        "void-charge",
        _void_charge,
        "Take back an estimated charge for a failed call the provider did not bill.",
        description=(
            "Void Keel's estimate for a failed call that may have been billed (sent, then "
            "timed out or lost its connection). The run's trace (GET /runs/<id>/trace) lists "
            "it as spend:<id>, its key ending in #est#billed. Use it when the provider's usage "
            "shows the call was not billed. The row then counts toward no cap and no total. "
            "A bill the provider reported (#billed) or a call's own charge is refused. The "
            "void is recorded with who, when and why."
        ),
    )
    void.add_argument("row_id", type=int, metavar="ID", help="The charge's spend row id.")
    void.add_argument("--by", required=True, help="Who voided it. Stored with the time.")
    void.add_argument(
        "--note", required=True, help="What shows the call was not billed. Stored with it."
    )
    return parser


def _lease_arg(text: str) -> float:
    """``--lease-seconds``: a finite number of seconds above 0."""

    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"lease must be a finite number > 0, not {text!r}")
    return value


def _app_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--app",
        required=True,
        metavar="MODULE:ATTR",
        help="A dict of task name to App or task function, as keel serve takes.",
    )
    command.add_argument(
        "--spend-cap",
        type=cap_arg,
        default=1.0,
        metavar="USD",
        help="The spend cap a task function gets in its Call. An App keeps its own. Default 1.",
    )
    command.add_argument(
        "--lease-seconds",
        type=_lease_arg,
        default=30.0,
        metavar="N",
        help="The step lease a task function gets in its Call. Default 30.",
    )
    _store_arguments(command, "Needed for a task function. An App names its own store.")


def _store_arguments(command: argparse.ArgumentParser, note: str = "") -> None:
    """``--store`` and ``--schema``, the same on every subcommand."""

    add_store(command, note)
    command.add_argument("--schema", default=None, help="Postgres schema the runs were stored in.")


def _list(args: argparse.Namespace) -> Reply:
    if args.limit is not None and args.limit < 0:
        raise _Fail("limit must be zero or more", 2)
    with open_readonly(args.store, schema=args.schema) as reader:
        marked = latest_labels(reader) if args.label is not None else {}

        def asked_for(line: RunLine) -> bool:
            if not line.status:
                return False
            if args.status == "paused":
                if not line.paused:
                    return False
            elif args.status and line.status != args.status:
                return False
            if args.tenant is not None and line.tenant != args.tenant:
                return False
            if args.task is not None and line.task != args.task:
                return False
            given = marked.get(line.run_id, {}).values()
            if args.label is not None and all(item["verdict"] != args.label for item in given):
                return False
            return line.stopped_by_cap or not args.stopped_by_cap

        # Every run is read in a few statements, and in full only the ones to print. A run that
        # moved on in between is asked again. With nothing to leave out, all are read in full.
        picks = (args.status, args.tenant, args.task, args.label, args.limit)
        some = args.stopped_by_cap or any(pick is not None for pick in picks)
        lines = [line for line in (brief_lines if some else run_lines)(reader) if asked_for(line)]
        shown = lines if args.limit is None else lines[: args.limit]
        matched = [_listed(line) for line in detail(reader, shown) if asked_for(line)]
    total, omitted = len(lines), len(lines) - len(shown)
    # Masked broadly (``mask_secrets``): a pause reason is free text.
    matched = mask_secrets(matched)
    out = []
    now = utcnow()
    for row in matched:
        on = row["waiting_on"]
        out.append(
            f"{row['run_id']}  {row['status']}{' (ready)' if row['ready'] else ''}"
            f"{' (' + row['paused'] + ')' if row['paused'] else ''}"
            f"{' (stopped by a spend cap)' if row['stopped_by_cap'] else ''}"
            f"{' (stopped at a loop limit)' if row['stopped_by_limit'] else ''}  "
            + (f"waiting on {on['step']} ({on['kind']}{_request_text(on)})  " if on else "")
            + f"reserved {usd(row['reserved_usd'])}  "
            f"settled {usd(row['settled_usd'])}  "
            f"{_cap_text(row['spend_cap'])}"
            + _total_text(row, "  ")
            + (f"  last {_ago(row['last'], now)}" if row["last"] else "")
        )
    if omitted:
        out.append(f"omitted {omitted}")
    return Reply(out, {"runs": matched, "total": total, "omitted": omitted})


def _listed(line: RunLine) -> dict[str, Any]:
    """One run as ``keel runs list --json`` gives it."""

    totals = line.totals
    return {
        "run_id": line.run_id,
        "task": line.task,
        "tenant": line.tenant,
        "status": line.status,
        "ready": line.ready,
        "stopped_by_cap": line.stopped_by_cap,
        "stopped_by_limit": line.stopped_by_limit,
        "reserved_usd": line.reserved_usd,
        "settled_usd": line.settled_usd,
        "own": asdict(totals.own),
        "with_children": asdict(totals.with_children),
        "child_runs": totals.child_runs,
        "spend_cap": line.spend_cap,
        # What a waiting run waits on, masked as a list masks it; ``show`` is the approver's.
        "waiting_on": dict(line.waiting_on) if line.waiting_on is not None else None,
        "paused": line.paused,
        # When the run last did anything: its newest step, signal, decision or charge.
        "last": line.last.isoformat() if line.last is not None else None,
    }


def _ago(stamp: str, now: datetime) -> str:
    """How long ago ``stamp`` was, to the minute at best: ``3 h ago``."""

    minutes = max(0.0, (now - datetime.fromisoformat(stamp)).total_seconds() / 60)
    if minutes < 1:
        return "under a minute ago"
    if minutes < 120:
        return f"{int(minutes)} min ago"
    if minutes < 48 * 60:
        return f"{minutes / 60:.0f} h ago"
    return f"{minutes / 1440:.0f} d ago"


def _show(args: argparse.Namespace) -> Reply:
    try:
        body = run_view(args.store, args.run_id, schema=args.schema)
    except UnknownRun as err:
        raise _no_run(args, err) from None
    out = [
        f"run {body['run_id']}",
        f"status {body['status']}"
        + (" (ready to continue)" if body["ready"] else "")
        + (" (stopped by a spend cap)" if body["stopped_by_cap"] else "")
        + (" (stopped at a loop limit)" if body["stopped_by_limit"] else "")
        + (f" ({body['paused']})" if body["paused"] else ""),
    ]
    if body["status"] == "running":
        out += _held_lines(args, body["run_id"])
    out += [f"reopened by {one['step']} at {one['at']}" for one in body["reopened"]]
    refusal = body["last_refusal"]
    if refusal is not None:
        out.append(f"start refused at {refusal['at']}: {refusal['error']}: {refusal['message']}")
    out.append(
        f"spend reserved {usd(body['reserved_usd'])} "
        f"settled {usd(body['settled_usd'])} "
        f"{_cap_text(body['spend_cap'])}"
    )
    if body["child_runs"]:
        out.append(_total_text(body, ""))
    if body["input"]:
        out.append(f"input {json.dumps(body['input'], ensure_ascii=False)}")
    failed = body["failed"]
    if failed is not None:
        said = f": {failed['message']}" if failed["message"] else ""
        out.append(f"failed {failed['step'] or 'run'}: {failed['error']}{said}")
    if body["stopped_by_cap"]:
        stored = to_go_on(failed["message"]) if failed is not None else ""
        out.append(f"to go on: {stored}" if stored else _CAP_HINT)
    wait = body["wait"]
    if wait is None:
        out.append("wait none")
    elif wait["kind"] == "approval":
        out.append(f"approval {wait['name']} step {wait['step']} request {wait.get('request')}")
        # Each request that waits for a decision, with what it runs with and its command. A
        # stored decision waits only for the next start, and is not listed.
        out += _approver_lines(args, body["run_id"])
    else:
        out.append(f"wait {wait['name']} occurrence {wait['occurrence']} step {wait['step']}")
    out.append("steps")
    for step in body["steps"]:
        extra = f" {step['status']}" if step.get("status") else ""
        # As in the report page, a function passed as the model has no name to print.
        extra += f" model={step['model']}" if step.get("model", "scripted") != "scripted" else ""
        out.append(f"  {step['kind']} {step['name']}{extra}")
    if body["other_calls"]:
        out.append("model calls beside the steps")
        out += [
            f"  {call['model']} {usd(call['charge_usd'])} at {call['at']}"
            for call in body["other_calls"]
        ]
    return Reply(out, body)


# A spend cap's refusal is not the end of the run: what it finished is stored.
_CAP_HINT = (
    "to go on: start the run again with a higher spend cap, or once the cap has room. It "
    "continues from what is stored, and nothing finished is run or charged again."
)


def _held_lines(args: argparse.Namespace, run_id: str) -> list[str]:
    """Who holds a run that reads ``running``, and until when: one line, or none.

    The store keeps no name for a process, so the holder is the step whose lease is live, or
    the open ``with`` block of a wrapped loop. A holder that still works renews its lease;
    one that died holds the run until the time shown, and a start before then raises
    ``LeaseHeld``. A store that cannot be read gives no line.
    """

    head = f"{run_id}:"
    now = datetime.now(UTC)
    held: dict[str, datetime] = {}
    try:
        with open_readonly(args.store, schema=args.schema) as reader:
            rows = [
                (row["key"], row["lease_expires_at"])
                for row in reader.fetchall(
                    "SELECT key, lease_expires_at FROM idempotency "
                    "WHERE key = ? OR (status = 'in_progress' AND "
                    f"{KEY_STARTS})",
                    (f"{head}open", *prefix_range(head)),
                )
            ]
            rows += [
                (row["step_key"], row["lease_expires_at"])
                for row in reader.fetchall(
                    "SELECT step_key, lease_expires_at FROM spend WHERE run_id = ? "
                    "AND status = 'reserved' AND step_key IS NOT NULL",
                    (run_id,),
                )
            ]
    except Exception:
        return []
    for key, raw in rows:
        expires = moment(raw)
        name = str(key)[len(head) :] if str(key).startswith(head) else str(key)
        if expires is not None and expires > now and name:
            name = "the open block" if name == "open" else name
            held[name] = max(expires, held.get(name, expires))
    if not held:
        return []
    until = max(held.values()).strftime("%Y-%m-%d %H:%M:%S UTC")
    return [
        f"held by {', '.join(sorted(held))} until {until}, unless the holder is still "
        "working and renews it. If its process died, start the run again after that."
    ]


def _signal(args: argparse.Namespace) -> Reply:
    if args.occurrence is not None and args.step:
        raise _Fail("pass occurrence or step, not both", 2)
    try:
        payload = json.loads(args.payload)
    except json.JSONDecodeError as exc:
        raise _Fail(f"payload is not JSON: {exc}") from None
    # A ValueError here is a name with a control character, or an occurrence the run lacks.
    signal(
        args.store,
        args.run_id,
        args.name,
        payload,
        occurrence=args.occurrence,
        step=args.step,
        signal_id=args.signal_id,
        schema=args.schema,
    )
    out = [f"signaled {args.run_id} {args.name}"]
    status = run_status(args.store, args.run_id, schema=args.schema)
    if status.ready:
        out.append(_ready_hint(args))
    elif status.wait_name != args.name:
        out.append(_early_signal(status, args.name))
    return Reply(out)


def _early_signal(status: RunStatus, name: str) -> str:
    """What to know of a signal nothing waits for now: it may be early, or a mistyped name."""

    if status.status == "done":
        return "The run is done, so no wait will read this signal."
    if status.status is None:
        return f"The store has no run {status.run_id} yet. The signal is kept for it."
    waits = f"waits for {status.wait_name}, not" if status.wait_name else "is not waiting for"
    return f"The run {waits} {name}. The signal is kept for a later wait of that name."


def _report(args: argparse.Namespace) -> Reply:
    try:
        body = run_report(args.store, args.run_id, schema=args.schema)
    except UnknownRun as err:
        raise _no_run(args, err) from None
    return Reply(render_report(body).splitlines(), body)


def _decide(args: argparse.Namespace) -> Reply:
    fn = approve if args.cmd == "approve" else deny
    with open_readonly(args.store, schema=args.schema) as reader:
        if not run_known(reader, args.run_id.strip()):
            raise _no_run(args, unknown_run(reader, args.run_id.strip()))
    stored = fn(
        args.store,
        args.run_id,
        args.step,
        by=args.by,
        note=args.note,
        request=args.request,
        schema=args.schema,
    )
    return Reply(
        [
            f"{stored['decision']} {args.run_id} {args.step} by {stored['by']}",
            _ready_hint(args, denied=args.cmd == "deny"),
        ]
    )


# Storing a decision or a signal starts nothing, which a first-time operator cannot guess.
# The store does not say which host runs a run, so the hint names both: a tick of a run a
# Temporal workflow is parked on finishes it outside the workflow, which then never closes.
_READY_HINT = (
    "The run is ready and continues the next time it is started: "
    "run `keel runs tick --app MODULE:ATTR`, or start it again from your code. "
    "If a Temporal workflow runs it, send the workflow its `resume` signal instead."
)
# A run with no task name: a wrapped loop or an agent SDK drives it, and tick cannot start it.
_READY_HINT_OWN_CODE = (
    "The run is ready and continues the next time it is started: start it again from your "
    "code, with the same store and run_id. It has no task name, so `keel runs tick` cannot "
    "start it."
)
# After a deny the run does not go on: its next start records the denial and stops.
_DENIED_HINT = (
    "The run stops as denied the next time it is started: run "
    "`keel runs tick --app MODULE:ATTR`, or start it again from your code. "
    "If a Temporal workflow runs it, send the workflow its `resume` signal instead."
)
_DENIED_HINT_OWN_CODE = (
    "The run stops as denied the next time it is started: start it again from your code, "
    "with the same store and run_id, and the call that asked for this approval raises "
    "ApprovalDenied there. It has no task name, so `keel runs tick` cannot start it."
)


# A run whose attempts a Temporal worker starts (``TaskView.host``): only the workflow's
# ``resume`` signal continues it, and ``tick`` skips it.
_TEMPORAL_HINT = (
    "A Temporal workflow runs this run. Send the workflow its `resume` signal and its worker "
    "{does}: `temporal workflow signal --workflow-id {run} --name resume`. `keel runs tick` "
    "does not start it."
)


def _ready_hint(args: argparse.Namespace, *, denied: bool = False) -> str:
    """How to continue the run: its workflow's ``resume`` signal when Temporal runs it, else
    ``tick`` when it has a task name, else its own code.

    ``denied`` is for ``keel runs deny``: the next start stops the run instead.
    """

    hints = (_DENIED_HINT, _DENIED_HINT_OWN_CODE) if denied else (_READY_HINT, _READY_HINT_OWN_CODE)
    try:
        with open_readonly(args.store, schema=args.schema) as reader:
            task = stored_task(reader, args.run_id)
    except Exception:
        return hints[0]
    if task.get("host") == HOST_TEMPORAL:
        does = "stops the run as denied" if denied else "continues the run"
        return _TEMPORAL_HINT.format(does=does, run=args.run_id)
    return hints[0] if task["name"] else hints[1]


def _temporal_hint(args: argparse.Namespace, does: str) -> list[str]:
    """The ``resume`` line for a run a Temporal workflow drives, after an action stored
    outside Temporal; no line for any other run, or when the store cannot be read."""

    try:
        with open_readonly(args.store, schema=args.schema) as reader:
            host = stored_task(reader, args.run_id).get("host")
    except Exception:
        return []
    if host != HOST_TEMPORAL:
        return []
    return [_TEMPORAL_HINT.format(does=does, run=args.run_id)]


def _retry(args: argparse.Namespace) -> Reply:
    where = _where(args)
    flags = ""
    if where is not None:
        schema = f" --schema {shlex.quote(str(where.schema))}" if where.schema else ""
        flags = f"--store {where.given}{schema}"
    try:
        ask_retry(
            args.store,
            args.run_id,
            args.step,
            by=args.by,
            note=args.note,
            only=args.only,
            schema=args.schema,
            where=flags,
        )
    except RetryRefused as refused:
        if not refused.only or where is None or not where.note:
            raise
        raise RetryRefused(f"{refused}\n{where.note}") from None
    return Reply(
        [
            f"queued {args.run_id} from {args.step} by {args.by.strip()}",
            *_temporal_hint(args, "runs the run again from that step"),
        ]
    )


def _label(args: argparse.Namespace) -> Reply:
    stored = label(
        args.store,
        args.run_id,
        args.verdict,
        by=args.by,
        step=args.step,
        note=args.note,
        schema=args.schema,
    )
    where = f" step {stored['step']}" if stored["step"] else ""
    return Reply([f"{stored['verdict']} {args.run_id}{where} by {stored['by']}"])


def _cancel(args: argparse.Namespace) -> Reply:
    cancel_run(
        args.store,
        args.run_id,
        by=args.by,
        note=args.note,
        allow_unknown=args.allow_unknown,
        schema=args.schema,
    )
    hint = _temporal_hint(args, "ends the workflow as cancelled")
    return Reply([f"cancelled {args.run_id}", *hint])


def _pause(args: argparse.Namespace) -> Reply:
    act = pause_run if args.cmd == "pause" else resume_run
    if (args.run_id is None) == (args.tenant is None):
        raise _Fail(f"{args.cmd} needs a RUN_ID or --tenant, not both")
    stored = act(
        args.store, args.run_id, by=args.by, note=args.note, tenant=args.tenant, schema=args.schema
    )
    what = f"tenant {args.tenant}" if args.tenant is not None else args.run_id
    if args.cmd == "pause":
        return Reply([f"{what}: {pause_words(stored)}"])
    hint = _temporal_hint(args, "continues the run") if args.run_id is not None else []
    return Reply([f"{what}: resumed by {args.by}", *hint])


def _prune(args: argparse.Namespace) -> Reply:
    try:
        result = prune_runs(
            args.store,
            older_than=parse_duration(args.older_than),
            statuses=[word for word in args.status.split(",") if word.strip()],
            dry_run=args.dry_run,
            limit=args.limit,
            by=args.by,
            schema=args.schema,
        )
    except ValueError as exc:
        raise _Fail(str(exc), 2) from None
    return Reply(list(result.lines()))


def _start(args: argparse.Namespace) -> Reply:
    given = None
    if args.input is not None:
        try:
            given = json.loads(args.input)
        except json.JSONDecodeError as exc:
            raise _Fail(f"input is not JSON: {exc}") from None
        if not isinstance(given, dict):
            raise _Fail("input must be a JSON object")
    tasks: dict[str, Any] = {}
    try:
        tasks = load_tasks(args.app)
        result = start_run(
            tasks,
            args.task,
            check_run_id(args.run_id),
            store=args.store,
            input=given,
            spend_cap=args.spend_cap,
            lease_seconds=args.lease_seconds,
            schema=args.schema,
        )
    except (ValueError, KeelError) as exc:
        tenant = recorded_tenant(args.store, args.run_id.strip(), schema=args.schema)
        name = type(exc).__name__
        said = public_message(f"{name}: {exc}", tenant, echoed=(args.run_id,)).splitlines()[0]
        raise _Fail(said, error=name, detail=said.removeprefix(f"{name}: ")) from None
    except Exception as exc:
        if store_failure(args.store, exc) is not None:
            raise  # ``keel``'s own handler prints one line for a store that fails
        # The task's own code raised. Its traceback is printed scrubbed, as a server's log is,
        # so an error that quotes a secret does not print it.
        from keel.serve.options import log_store_error

        tenant = recorded_tenant(args.store, args.run_id.strip(), schema=args.schema)
        headline = f"keel runs start: {type(exc).__name__}: {exc}"
        log_store_error(exc, args.store or "", headline, tenant)
        # Under --json a script still gets an object: the error's name, and where its words
        # are. The words are the task's own and are printed scrubbed above, on stderr.
        failed = {
            "error": scrub_result(type(exc).__name__, known_secrets(tenant) if tenant else []),
            "run_id": args.run_id.strip(),
            "detail": "The task raised this error; its message and traceback are on stderr. "
            "keel runs show prints what the run stored.",
        }
        return Reply(body=failed, code=1)
    code = 0 if result.status in ("done", "waiting") else 1
    waiting = result.waiting_on
    on = f" on {waiting.step}" if waiting is not None else ""
    if waiting is not None and waiting.request is not None:
        on += f" (request {waiting.request})"
    why = f": {mask_secrets(result.reason)}" if result.reason else ""
    out = [f"{result.run_id} {result.status}{on}{why}"]
    if waiting is not None and waiting.request is not None:
        # Without --store the run is in the task's own store.
        out += _started_lines(args, result.run_id, tasks.get(args.task))
    return Reply(out, result_body(result), code)


def _tick(args: argparse.Namespace) -> Reply:
    tasks = load_tasks(args.app)
    if args.store is not None:
        # A table that does not fit the store is said first; then a store nobody made.
        check_app_stores(check_tasks(tasks, "the task table"), args.store, args.schema)
        store = os.fspath(args.store)
        if not is_postgres(store) and store != ":memory:" and not has_file(store):
            # A cron that starts before the first run: no store file yet is nothing to do,
            # not a failure. The file is not created; a run's first start does that.
            there = f"no store at {shown_store(store)} yet"
            return Reply(
                [f"{there}: nothing to tick. A run's first start creates it."], [], each=True
            )
        _need_catalog(args)
    ticked = tick(
        tasks,
        args.store,
        spend_cap=args.spend_cap,
        lease_seconds=args.lease_seconds,
        schema=args.schema,
    )
    out = []
    for one in ticked:
        why = f": {mask_secrets(one.detail)}" if one.detail else ""
        out.append(f"{one.run_id} {one.task} {one.outcome}{why}")
    code = 1 if any(one.outcome == "error" for one in ticked) else 0
    return Reply(out, [mask_secrets(asdict(one)) for one in ticked], code, each=True)


def _health(args: argparse.Namespace) -> Reply:
    try:
        with open_readonly(args.store, schema=args.schema) as reader:
            found = check_health(reader, stale_after=args.stale_minutes)
    except ValueError as exc:
        raise _Fail(str(exc), 2) from None
    words = str(mask_secrets(found.words())).split("\n")
    return Reply(words, mask_secrets(found.body()), 0 if found.ok else 1)


def _release_hold(args: argparse.Namespace) -> Reply:
    hold = release_stuck_hold(
        args.store, args.hold_id, by=args.by, note=args.note, schema=args.schema
    )
    return Reply(
        [
            f"released hold {hold.id} of run {hold.run_id}: {usd(hold.cost_usd)}",
            "It no longer counts toward any cap. If its call is still running and answers, "
            "the charge is recorded and counts again.",
        ]
    )


def _void_charge(args: argparse.Namespace) -> Reply:
    charge = void_billed_charge(
        args.store, args.row_id, by=args.by, note=args.note, schema=args.schema
    )
    return Reply(
        [
            f"voided charge {charge.id} of run {charge.run_id}: {usd(charge.cost_usd)}",
            "It no longer counts toward any cap or total.",
        ]
    )


def _due(args: argparse.Namespace) -> Reply:
    return Reply(list(due_waits(args.store, schema=args.schema)))


def _total_text(body: dict[str, Any] | RunView, gap: str) -> str:
    """``total $X own, $Y with N child runs``, or nothing for a run with no child runs."""

    if not body["child_runs"]:
        return ""
    words = child_runs_words(
        body["own"]["charged_usd"], body["with_children"]["charged_usd"], body["child_runs"]
    )
    return f"{gap}total {words}"


def _where(args: argparse.Namespace, app: object = None) -> argparse.Namespace | None:
    """The store and schema a run is read from: the command's flags, or else those of
    ``app``, the task started. None with no store. ``given`` is the store as a printed command
    names it (``_given_store``)."""

    where = argparse.Namespace(
        store=args.store or getattr(app, "store", None),
        schema=getattr(args, "schema", None) or getattr(app, "schema", None),
    )
    if where.store is None:
        return None
    where.given, where.note = _given_store(args.store, where.store)
    return where


# Said under a printed command whose ``--store`` lost its password (``_given_store``).
_PASSWORD_LEFT_OUT = (
    "  the store's password is left out: set PGPASSWORD (or use ~/.pgpass) before you run it"
)


def _given_store(flag: object, store: object) -> tuple[str, str]:
    """The store as a printed command names it, shell-quoted and ready to copy, never with a
    password, since a scheduler's or a CI job's log keeps this output; and a line to print
    under the command, or ``""``. ``"$KEEL_STORE"`` when the store came from that variable;
    the ``--store`` value as typed when it holds no password; a Postgres URL typed with one
    as the URL without it, which Postgres completes from ``PGPASSWORD`` or ``~/.pgpass``, and
    a line that says so; else ``STORE``, for the reader to fill in as ``NAME`` is."""

    text = str(store)
    if flag is not None and text == os.environ.get(STORE_ENV):
        return f'"${STORE_ENV}"', ""
    hidden = shown_store(text)
    if hidden == text:
        return shlex.quote(text), ""
    if flag is not None and "***" not in text and hidden.count("***") == 1 and ":***@" in hidden:
        return shlex.quote(hidden.replace(":***@", "@")), _PASSWORD_LEFT_OUT
    return "STORE", ""


def _approver_lines(args: argparse.Namespace, run_id: str) -> list[str]:
    """``keel runs show``: each request ``run_id`` waits on as its approver sees it
    (``pending_approvals``, the approval view), and the command that decides it."""

    where = _where(args)
    if where is None:
        return []
    try:
        asked = pending_approvals(where.store, run_id, schema=where.schema)
    except UnknownStore:
        return []
    return _noted(where, _approval_lines(where, run_id, asked))


def _started_lines(args: argparse.Namespace, run_id: str, app: object) -> list[str]:
    """``keel runs start``: each request the run waits on, masked broadly, since a scheduler's
    log keeps this output (``keel.ops.approval_view``), and where the approver's view is."""

    where = _where(args, app)
    if where is None:
        return []
    try:
        asked = waiting_requests_masked(where.store, run_id, schema=where.schema)
    except UnknownStore:
        return []
    lines = _approval_lines(where, run_id, asked)
    # A request with a tool call has arguments the approver reads unmasked by name.
    if any(one["tool"] is not None or one["reads"] or one.get("shows") for one in asked):
        lines.append(f"  the approver's view: {_show_command(where, run_id)}")
    return _noted(where, lines)


def _show_command(args: argparse.Namespace, run_id: str) -> str:
    """``keel runs show RUN`` with this command's store."""

    words = ["keel", "runs", "show", run_id]
    if getattr(args, "schema", None):
        words += ["--schema", str(args.schema)]
    return " ".join([*(shlex.quote(word) for word in words), "--store", args.given])


def _as_written(value: object, *, sort_keys: bool = False) -> str:
    """``value`` as JSON with its text as written: a name or a sentence in another script is
    printed in that script, not as ``\\u`` codes."""

    return json.dumps(value, default=str, sort_keys=sort_keys, ensure_ascii=False)


def _approval_lines(
    args: argparse.Namespace, run_id: str, asked: list[PendingApproval]
) -> list[str]:
    """For each request in ``asked``: its tool, arguments and reads as the caller masked them,
    and the command that decides it, ready to copy."""

    lines: list[str] = []
    for one in asked:
        if len(asked) > 1:
            lines.append(f"approval {one['step']} request {one['request']}")
        for note in (cut_note(one), hidden_note(one), masked_note(one)):
            if note is not None:
                lines.append(f"  {note}")
        if one["tool"] is not None:
            shown = _as_written(one["arguments"] or {}, sort_keys=True)
            lines.append(f"  tool {one['tool']} arguments {_clipped(shown)}")
        if one["reads"]:
            lines.append(f"  reads {_clipped(_as_written(one['reads']))}")
        if one.get("shows"):
            shown = _as_written(one.get("shows"), sort_keys=True)
            lines.append(f"  shows {_clipped(shown)}")
        lines.append(f"  decide with: {_decide_command(args, run_id, one['step'], one['request'])}")
    return lines


def _noted(where: argparse.Namespace, lines: list[str]) -> list[str]:
    """``lines``, and under them the line about the printed store (``_given_store``)."""

    return [*lines, where.note] if lines and where.note else lines


def _clipped(text: str, limit: int = 2000) -> str:
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text) - limit} more)"


def _decide_command(args: argparse.Namespace, run_id: str, step: str, request: str) -> str:
    """``keel runs approve RUN STEP --request ID --by NAME`` with this command's store."""

    words = ["keel", "runs", "approve", run_id, step, "--request", request, "--by"]
    shown = [*(shlex.quote(word) for word in words), "NAME", "--store", args.given]
    if getattr(args, "schema", None):
        shown += ["--schema", shlex.quote(str(args.schema))]
    return " ".join(shown)


def _request_text(on: dict[str, object]) -> str:
    """`` request ID`` for an approval's ``waiting_on``, else ``""``."""

    asked = on.get("request")
    return f" request {asked}" if isinstance(asked, str) else ""


def _cap_text(cap: float | None) -> str:
    return "no cap" if cap is None else f"cap {usd(cap)}"
