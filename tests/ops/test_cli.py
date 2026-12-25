"""The keel command line: runs, tick, prune and their flags and errors."""

import argparse
import builtins
import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.review_tables_tasks import TASKS
from tests.serve_support import _call, _get, _post
from tests.serve_support import _start as _start_service
from tests.support import request_of

import keel
from keel import (
    App,
    FakeLLM,
    PermissionDenied,
    Policy,
    RunCancelled,
    RunSuspended,
    ScriptedTurn,
    SignalConflict,
    Step,
    Ticked,
    Tool,
    approve,
    cancel_run,
    cli,
    deny,
    durable_tool,
    list_runs,
    retry_from,
    run,
    run_report,
    run_status,
    signal,
    tick,
    wait_for,
    wrap_messages,
    wrap_model,
    wrap_openai,
)
from keel._clock import override_clock, utcnow
from keel.cli import main as keel_main
from keel.cli import temporal_parser
from keel.errors import BudgetExceeded, RunPruned
from keel.ops import prune as prune_module
from keel.ops.cli import main as runs_main
from keel.ops.health import check_health
from keel.ops.overview import run_lines, scan
from keel.ops.prune import PRUNABLE, PruneResult, parse_duration, prune_runs
from keel.ops.readmodel import load_graph
from keel.ops.tick import start_run
from keel.runtime.control import operator_status, record_cap
from keel.runtime.drain import clear_drain, request_drain
from keel.runtime.keys import check_run_id
from keel.runtime.tasks import load_tasks
from keel.serve.app import Service
from keel.serve.page import render_overview
from keel.serve.ui.run import RunPage, render_page
from keel.spend.ledger import LateBill, SpendLedger, bill_late
from keel.store.db import Store
from keel.store.dialect import connect_failure, store_failure
from keel.store.readonly import open_readonly
from keel.testing import fake_clock

psycopg = pytest.importorskip("psycopg")

_ROOT = Path(__file__).resolve().parents[2]
PASSWORD = "s3cret-" + "pw"
STORE = f"postgresql://keel:{PASSWORD}@127.0.0.1:1/app"


# --- flags, help and the store ------------------------------------------------------------


def _parsers() -> list[argparse.ArgumentParser]:
    from keel.cli import _parser as top
    from keel.ops.cli import _parser as runs
    from keel.serve.cli import _parser as serve
    from keel.store.migrate import _parser as migrate
    from keel.store.traces import _parser as traces

    found: list[argparse.ArgumentParser] = []
    todo = [top(), runs(), serve(), migrate(), traces(), temporal_parser()]
    while todo:
        parser = todo.pop()
        found.append(parser)
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                todo.extend(action.choices.values())
    return found


def test_every_flag_and_argument_has_help_text() -> None:
    missing = [
        f"{parser.prog}: {action.dest}"
        for parser in _parsers()
        for action in parser._actions
        if not isinstance(action, argparse._SubParsersAction) and not action.help
    ]
    assert missing == []


# The ``runs`` subcommands, in help order.
RUNS_COMMANDS = (
    "list show signal report approve deny retry label due pause resume cancel prune start tick "
    "health release-hold void-charge"
).split()


def test_keel_prints_its_version_help_and_usage(capsys: pytest.CaptureFixture[str]) -> None:
    def exits(*argv: str) -> tuple[int, str, str]:
        with pytest.raises(SystemExit) as stop:
            keel_main(list(argv))
        out, err = capsys.readouterr()
        return int(stop.value.code or 0), out, err

    assert exits("--version")[:2] == (0, f"keel {keel.__version__}\n")

    code, out, _ = exits("--help")
    assert code == 0
    for name, (_, summary) in cli.COMMANDS.items():
        assert f" {name} {summary}" in " ".join(out.split()), name
    assert {"runs", "serve", "migrate", "grants", "temporal"} <= set(cli.COMMANDS)

    code, out, _ = exits("runs", "--help")
    usage = "usage: keel runs [-h] {" + ",".join(RUNS_COMMANDS) + "} ..."
    assert code == 0 and " ".join(out.split()).startswith(usage)
    assert {"report", "approve", "deny", "retry", "label", "due"} <= set(RUNS_COMMANDS)

    # Without --app, keel serve serves the dashboard and the read and decision routes.
    code, out, _ = exits("serve", "--help")
    assert code == 0 and "[--app MODULE:ATTR]" in " ".join(out.split("\n\n", 1)[0].split())

    code, _, err = exits()
    assert code == 2 and "usage: keel" in err


def test_signatures_show_no_object_address() -> None:
    assert str(inspect.signature(wrap_model).parameters["spend_cap"].default) == "REQUIRED"
    assert "object at" not in str(inspect.signature(wrap_model))


def test_keel_store_names_the_store_for_traces_and_migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "runs.sqlite"
    run(
        name="t",
        goal="g",
        steps=(Step("draft"), Step("send", tool="send", system="mail", access="write")),
        tools=(Tool("send", lambda: "sent"),),
        model=FakeLLM([ScriptedTurn("hello")]),
        store=store,
        run_id="r-1",
        tool_allow={"mail"},
    )
    # A model step in the report has no tool key.
    steps = {step["name"]: step for step in run_report(store, "r-1")["steps"]}
    assert "tool" not in steps["draft"] and steps["send"]["tool"] == "send"

    monkeypatch.setenv("KEEL_STORE", str(store))
    assert keel_main(["traces", "r-1"]) == 0
    assert "model draft [ok]" in capsys.readouterr().out
    assert keel_main(["migrate", "--mode", "verify"]) == 0
    assert keel_main(["runs", "show", "r-1"]) == 0


@pytest.mark.parametrize(
    "argv",
    [["traces", "r-1"], ["migrate"], ["serve", "--app", "m:tasks"], ["runs", "list"]],
)
def test_a_command_with_no_store_says_how_to_name_one(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("KEEL_STORE", raising=False)
    with pytest.raises(SystemExit) as stop:
        keel_main(argv)
    assert stop.value.code == 2
    assert "pass --store PATH or set KEEL_STORE" in capsys.readouterr().err


def test_keel_traces_on_a_missing_store_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope.sqlite"
    assert keel_main(["traces", "r-1", "--store", str(missing)]) == 1
    assert "no such store" in capsys.readouterr().err
    assert not missing.exists()


def test_keel_traces_reads_a_run_in_a_named_schema(
    layout, capsys: pytest.CaptureFixture[str]
) -> None:
    store, schema = layout
    run(
        name="t",
        goal="g",
        steps=(Step("draft"),),
        model=lambda step: "x",
        store=store,
        run_id="r-1",
        schema=schema,
    )
    named = [] if schema is None else ["--schema", schema]
    assert keel_main(["traces", "r-1", "--store", store, *named]) == 0
    assert "model draft [ok]" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name", ["KEEL_DRAIN_SECONDS", "KEEL_ACCOUNT_CAP", "KEEL_STORE_WAIT_SECONDS"]
)
def test_keel_serve_refuses_a_setting_it_cannot_read_before_it_listens(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Read only when it was needed, a bad value failed every run, or the drain on SIGTERM.
    def no_bind(*args: object) -> None:
        raise OSError("the server was about to listen")

    monkeypatch.setattr("keel.serve.handler.bind", no_bind)
    monkeypatch.setattr("keel.serve.cli._install_signals", lambda: None)
    monkeypatch.setenv(name, "abc")
    assert keel_main(["serve", "--store", str(tmp_path / "s.sqlite")]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"keel serve: {name} must be ") and err.count("\n") == 1


def test_keel_serve_names_the_quoted_install_line_for_postgres(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "keel.store.pgconn", None)
    assert keel_main(["serve", "--store", STORE]) == 1
    assert 'pip install "keel-runtime[postgres]"' in capsys.readouterr().err


def test_keel_temporal_prints_its_help_without_the_extra_and_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def without_the_extra(*argv: str) -> subprocess.CompletedProcess[str]:
        code = "import sys\nsys.modules['temporalio'] = None\nfrom keel.cli import main\n"
        code += "sys.exit(main(sys.argv[1:]))\n"
        return subprocess.run(
            [sys.executable, "-c", code, *argv], capture_output=True, text=True, timeout=60
        )

    shown = without_the_extra("temporal", "worker", "--help")
    assert shown.returncode == 0, shown.stderr
    assert "--task-queue" in shown.stdout and "--app" in shown.stdout
    refused = without_the_extra("temporal", "worker", "--app", "m:tasks")
    assert refused.returncode == 1
    assert 'pip install ".[temporal]"' in refused.stderr
    assert 'pip install "keel-runtime[temporal]"' in refused.stderr

    # The same in this process, where the worker's module is what fails to import.
    real_import = builtins.__import__

    def no_temporal(name, *args, **kwargs):
        if name == "keel.temporal.cli":
            raise ImportError("No module named 'temporalio'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_temporal)
    assert cli.main(["temporal", "worker", "--app", "m:tasks"]) == 1
    err = capsys.readouterr().err
    assert 'pip install ".[temporal]"' in err and 'pip install "keel-runtime[temporal]"' in err


# --- an error inside a command ------------------------------------------------------------


def _failing(exc: BaseException):
    def command(argv: list[str]) -> int:
        raise exc

    return command


@pytest.mark.parametrize(
    "error",
    [
        psycopg.errors.DeadlockDetected,
        psycopg.errors.SerializationFailure,
        psycopg.errors.LockNotAvailable,
        psycopg.errors.QueryCanceled,
        psycopg.errors.DiskFull,
    ],
    ids=lambda error: error.__name__,
)
def test_an_error_inside_a_command_names_its_class_and_message(
    error: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exc = error(f"the driver says {PASSWORD} at line 3")
    monkeypatch.setitem(cli.COMMANDS, "runs", (_failing(exc), "x"))
    monkeypatch.delenv("KEEL_DEBUG", raising=False)

    assert cli.main(["runs", "list", "--store", STORE]) == 1

    err = capsys.readouterr().err
    assert "stopped the command: " + error.__name__ in err
    assert "the driver says *** at line 3" in err
    assert "cannot connect" not in err
    assert "Traceback" not in err
    assert PASSWORD not in err
    assert not connect_failure(exc)


def test_keel_debug_adds_the_traceback_with_the_password_hidden(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exc = psycopg.errors.DeadlockDetected(f"deadlock on {STORE}")
    monkeypatch.setitem(cli.COMMANDS, "runs", (_failing(exc), "x"))
    monkeypatch.setenv("KEEL_DEBUG", "1")

    assert cli.main(["runs", "list", "--store", STORE]) == 1

    err = capsys.readouterr().err
    assert "Traceback" in err and "DeadlockDetected" in err
    assert PASSWORD not in err


def test_a_lost_connection_says_so_and_a_refused_one_is_one_line_with_no_driver_text() -> None:
    lost = store_failure(STORE, psycopg.OperationalError("server closed the connection"))
    assert lost is not None
    assert lost.startswith("lost the connection to the store ")
    assert "server closed the connection" in lost
    assert PASSWORD not in lost

    refused = psycopg.OperationalError(f"connection failed: password {PASSWORD} refused")
    assert connect_failure(refused)
    assert store_failure(STORE, refused) == (
        "cannot connect to the store postgresql://keel:***@127.0.0.1:1/app: OperationalError"
    )


# --- the named tables: --schema -----------------------------------------------------------


class _Tables:
    """Where the runs live: a store, and on Postgres a schema of its own."""

    def __init__(self, layout: tuple[str, str | None]) -> None:
        self.store, self.schema = layout
        self.run_id = f"onboard-{uuid.uuid4().hex[:8]}"
        self.names = {"schema": self.schema}
        self.flags = ["--store", self.store]
        if self.schema is not None:
            self.flags += ["--schema", self.schema]

    def start(self, run_id: str = ""):
        return run(
            name="onboard",
            goal="Onboard Sam Lee",
            steps=(
                Step("open_ticket", tool="open", system="tickets"),
                Step("laptop_shipped", wait=True, timeout=3600),
                Step("sign_off", approval=True),
            ),
            tools=(Tool("open", lambda: {"ticket": "T-1"}),),
            store=self.store,
            run_id=run_id or self.run_id,
            tool_allow={"tickets"},
            **self.names,
        )

    def status(self) -> str:
        return run_status(self.store, self.run_id, **self.names).status

    def asked(self, run_id: str = "") -> str:
        return request_of(self.store, run_id or self.run_id, "sign_off", **self.names)


@pytest.fixture
def tables(layout) -> _Tables:
    return _Tables(layout)


def _json(capsys: pytest.CaptureFixture[str]) -> dict:
    return json.loads(capsys.readouterr().out)


def test_every_runs_command_reaches_the_named_tables(
    tables: _Tables, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id, flags = tables.run_id, tables.flags
    assert tables.start().status == "waiting"

    assert runs_main(["list", *flags, "--json"]) == 0
    assert run_id in [row["run_id"] for row in _json(capsys)["runs"]]
    assert runs_main(["show", run_id, *flags, "--json"]) == 0
    assert _json(capsys)["status"] == "waiting"

    assert runs_main(["signal", run_id, "laptop_shipped", "--payload", '{"box": 1}', *flags]) == 0
    assert runs_main(["due", *flags]) == 0
    assert run_id in capsys.readouterr().out.split()
    assert tables.start().waiting_on.step == "sign_off"

    decision = ["sign_off", "--by", "lee", "--request", tables.asked(), *flags]
    assert runs_main(["approve", run_id, *decision]) == 0
    assert tables.start().status == "done"
    assert runs_main(["label", run_id, "hit", "--by", "ops", *flags]) == 0
    capsys.readouterr()
    assert runs_main(["report", run_id, *flags, "--json"]) == 0
    report = _json(capsys)
    assert (report["status"], report["labels"][0]["verdict"]) == ("done", "hit")

    assert runs_main(["retry", run_id, "sign_off", "--by", "ops", *flags]) == 0
    assert tables.status() == "queued"
    assert runs_main(["cancel", run_id, "--by", "ops", "--note", "duplicate", *flags]) == 0
    assert tables.status() == "cancelled"
    actions = run_report(tables.store, run_id, **tables.names)["events"]
    assert [e["value"]["action"] for e in actions if e["field"] == "operator_action"] == [
        "approve",
        "retry",
        "cancel",
    ]

    denied = f"{run_id}-deny"
    tables.start(denied)
    assert runs_main(["signal", denied, "laptop_shipped", "--payload", "1", *flags]) == 0
    tables.start(denied)
    decision = ["sign_off", "--by", "lee", "--request", tables.asked(denied), *flags]
    assert runs_main(["deny", denied, *decision]) == 0
    assert tables.start(denied).status == "denied"

    if tables.schema is not None:
        # A command without the schema reads the default one, which does not hold the run.
        Store(tables.store, policy=None).close()
        assert runs_main(["show", run_id, "--store", tables.store]) == 1
        assert "no such run" in capsys.readouterr().err


def _http(base: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    status, raw = _call(base + path, data, timeout=10)
    return status, json.loads(raw)


def _serves_the_run(base: str, tables: _Tables) -> None:
    """Start, read, approve and report one run over HTTP, then find it in the named tables."""

    run_id = tables.run_id
    posted = _http(base, "/runs", {"task": "onboard", "run_id": run_id, "input": {"hire": "h-1"}})
    assert posted[0] in (200, 202)
    deadline = time.monotonic() + 60
    while _http(base, f"/runs/{run_id}")[1].get("status") != "waiting":
        assert time.monotonic() < deadline, _http(base, f"/runs/{run_id}")
        time.sleep(0.05)
    asked = _http(base, f"/runs/{run_id}")[1]["waiting_on"]["request"]
    decision = {"step": "sign_off", "by": "lee", "request": asked}
    assert _http(base, f"/runs/{run_id}/approve", decision)[0] == 200
    assert _http(base, f"/runs/{run_id}/report")[1]["input"] == {"hire": "h-1"}

    stored = run_report(tables.store, run_id, **tables.names)
    assert stored["input"] == {"hire": "h-1"}
    assert [e["value"]["action"] for e in stored["events"]] == ["approve"]


@pytest.mark.parametrize("queue", [False, True])
def test_the_service_serves_runs_in_the_named_tables(tables: _Tables, queue: bool) -> None:
    service = Service(tables.store, tasks=TASKS, queue=queue, **tables.names)
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        _serves_the_run(base, tables)
        assert _http(base, f"/runs/{tables.run_id}/cancel", {"by": "ops"})[0] == 200
        assert tables.status() == "cancelled"
    finally:
        service.stop()
        clear_drain()


def test_keel_serve_takes_the_schema_on_the_command_line(tables: _Tables) -> None:
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost,::1"}
    env.pop("KEEL_SERVE_TOKEN", None)
    command = [sys.executable, "-m", "keel", "serve", "--app", "tests.review_tables_tasks:TASKS"]
    proc = subprocess.Popen(
        [*command, "--port", "0", "--queue", *tables.flags],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        # The server picked a free port and printed it: no port is chosen here to race for.
        banner = re.search(rb"keel serve (http://127\.0\.0\.1:\d+)/", line)
        assert banner, (line, proc.stderr.read() if proc.poll() else b"")
        _serves_the_run(banner.group(1).decode(), tables)
    finally:
        proc.terminate()
        proc.communicate(timeout=15)


# --- prune --------------------------------------------------------------------------------

_ALL = ("idempotency", "events", "spans", "spend", "run_parent", "run_fence")
_MONTH = timedelta(days=30)
_WAITS = (Step("draft"), Step("ok", approval=True), Step("send"))
_PLAIN = (Step("draft"), Step("send"))
_SPEND = (
    "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, cost_usd, "
    "status, step_key, lease_expires_at) VALUES ('t', ?, ?, 'm', 0, 0, 0.05, 'reserved', ?, ?)"
)
_MARK = (
    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) VALUES (?, ?, ?, ?, ?)"
)


def _start(layout, run_id: str, steps=_PLAIN, **more):
    store, schema = layout
    more.setdefault("spend_cap", 0.5)
    more.setdefault("call_cost", 0.01)
    return run(
        name="note",
        goal="Follow up",
        steps=steps,
        store=store,
        schema=schema,
        model=lambda step: f"reply for {step.step}",
        run_id=run_id,
        **more,
    )


def _rows(layout) -> dict[str, list[tuple[str, ...]]]:
    store, schema = layout
    with open_readonly(store, schema=schema) as reader:
        return {
            table: sorted(
                tuple(str(row[name]) for name in row.keys())
                for row in reader.fetchall(f"SELECT * FROM {table}")
            )
            for table in _ALL
        }


def _mentions(rows: dict[str, list[tuple[str, ...]]], run_id: str) -> list[tuple[str, ...]]:
    """Rows that belong to ``run_id``, in any table. The audit event is not one of them."""

    found = []
    for table, lines in rows.items():
        for line in lines:
            if table == "events" and "keel|prune" in line:
                continue
            # Kept on purpose: the tombstone, and the tenant mark a late bill counts by.
            if table == "idempotency" and line[0].startswith(("keel|gone|", "keel|tenant|")):
                continue
            if any(
                cell == run_id or cell.startswith(f"{run_id}:") or cell.endswith(f"|{run_id}")
                for cell in line
            ):
                found.append((table, *line))
    return found


def _sums(layout, tenant: str = "tenant-a") -> dict[str, float]:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger, open_readonly(store, schema=schema) as rd:
        providers = [
            str(row["p"]) for row in rd.fetchall("SELECT DISTINCT provider AS p FROM spend")
        ]
        sums = {"account": ledger.total(), "tenant": ledger._sum_tenant(tenant)}
        sums.update({f"provider {name}": ledger.total(provider=name) for name in providers})
    return {name: round(value, 9) for name, value in sums.items()}


def _prune(layout, **more):
    """Prune with a 30-day cutoff counted back from forty days on, so every finished run is old."""

    store, schema = layout
    more.setdefault("older_than", _MONTH)
    more.setdefault("now", datetime.now(UTC) + timedelta(days=40))
    return prune_runs(store, schema=schema, **more)


def _audit(layout) -> list[dict]:
    store, schema = layout
    with open_readonly(store, schema=schema) as reader:
        rows = reader.fetchall(
            "SELECT value FROM events WHERE entity = ? ORDER BY seq", ("keel|prune",)
        )
    return [json.loads(row["value"]) for row in rows]


def _write(layout, sql: str, params: tuple) -> None:
    store, schema = layout
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        conn.execute(sql, params)


def _link(layout, *pairs: tuple[str, str]) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        for child, parent in pairs:
            ledger.link_parent(child, parent)


@pytest.fixture
def mixed(layout):
    """Done runs alone, in a family and under a tenant, next to a waiting and a cancelled one."""

    store, schema = layout
    for run_id in ("old-done", "fam", "kid"):
        assert _start(layout, run_id).status == "done"
    _link(layout, ("kid", "fam"))
    rented = Policy(spend_cap=1, tenant_caps={"tenant-a": 0.5})
    assert _start(layout, "rented", tenant_id="tenant-a", policy=rented).status == "done"
    assert _start(layout, "waiting-1", steps=_WAITS).status == "waiting"
    assert _start(layout, "halted-1", steps=_WAITS).status == "waiting"
    cancel_run(store, "halted-1", by="me", schema=schema)
    return layout


def test_prune_deletes_every_row_of_old_finished_runs_and_nothing_else(mixed) -> None:
    store, schema = mixed
    before, sums = _rows(mixed), _sums(mixed)
    gone = ["fam", "halted-1", "kid", "old-done", "rented"]
    for run_id in (*gone, "waiting-1"):
        assert _mentions(before, run_id), run_id

    # A run that finished after the cutoff stays.
    young = prune_runs(store, schema=schema, older_than=_MONTH)
    assert young.runs == [] and _rows(mixed) == before
    assert young.skipped["finished after the cutoff"] == 3
    assert young.skipped["finished after the cutoff, in a run of its tree"] == 2

    # A dry run changes nothing and counts what the real one removes.
    planned = _prune(mixed, dry_run=True)
    assert _rows(mixed) == before and _audit(mixed) == []
    assert planned.dry_run and planned.lines()[-1] == "dry run: nothing was deleted"
    assert planned.lines()[0].startswith("would prune 5 runs in 4 trees that finished before ")
    # It names the runs, so they can be looked at before they go.
    assert f"  runs: {', '.join(planned.runs)}" in planned.lines()
    many = PruneResult(planned.cutoff, planned.statuses, True, [f"r{n}" for n in range(60)])
    assert f"  runs: {', '.join(many.runs[:50])} and 10 more" in many.lines()

    result = _prune(mixed, by="ops")
    assert not any(line.startswith("  runs: ") for line in result.lines())

    assert sorted(result.runs) == gone == sorted(planned.runs)
    assert result.trees == 4 and not result.dry_run
    assert result.rows == planned.rows
    assert result.rolled_up_usd == pytest.approx(planned.rolled_up_usd)
    assert result.lines()[0].startswith("pruned 5 runs in 4 trees")
    after = _rows(mixed)
    for run_id in gone:
        assert _mentions(after, run_id) == [], run_id
        assert run_status(store, run_id, schema=schema).status is None
    assert _mentions(after, "waiting-1") == _mentions(before, "waiting-1")
    assert result.skipped == {"status is waiting": 1}
    assert [found["run_id"] for found in list_runs(store, schema=schema)] == ["waiting-1"]
    for table in _ALL:
        removed = len(before[table]) - len(after[table])
        # One tombstone per pruned run, and the roll-up row's tenant mark.
        added = {"spend": 2, "idempotency": 1 + len(gone), "events": 1}.get(table, 0)
        assert result.rows[table] == removed + added, table
    # Every cap that sums the ledger reads what it read before.
    assert _sums(mixed) == sums
    assert sums["account"] > 0 and sums["tenant"] > 0
    assert result.rolled_up_usd == pytest.approx(sums["account"] - 0.01)

    # One audit event; a prune that removes nothing writes none, and no prune removes it.
    (event,) = _audit(mixed)
    assert event["action"] == "prune" and event["by"] == "ops"
    assert event["runs"] == 5 and event["trees"] == 4
    assert sorted(event["run_ids"]) == gone and event["run_ids_complete"]
    assert event["rows"] == result.rows
    assert event["cutoff"] == result.cutoff.isoformat()
    assert event["rolled_up_usd"] == pytest.approx(result.rolled_up_usd)
    assert _prune(mixed).runs == []
    assert len(_audit(mixed)) == 1

    # The waiting run goes on as if nothing happened.
    asked = request_of(store, "waiting-1", "ok", schema=schema)
    approve(store, "waiting-1", "ok", by="lead", schema=schema, request=asked)
    assert _start(mixed, "waiting-1", steps=_WAITS).status == "done"


def test_only_the_chosen_statuses_are_pruned(mixed) -> None:
    result = _prune(mixed, statuses=["cancelled"])

    assert result.runs == ["halted-1"]
    assert result.skipped["status is done"] == 2
    assert _prune(mixed, statuses=("done",)).trees == 3
    with pytest.raises(ValueError, match="'waiting' cannot be pruned"):
        _prune(mixed, statuses=["done", "waiting"])
    with pytest.raises(ValueError, match="cannot be pruned"):
        _prune(mixed, statuses=[])
    with pytest.raises(ValueError, match="older_than must be a positive"):
        _prune(mixed, older_than=timedelta(0))
    assert "interrupted" not in PRUNABLE and "running" not in PRUNABLE


def test_the_command_prints_what_it_removed(mixed, clock, capsys) -> None:
    store, schema = mixed
    tables = ["--store", store] + (["--schema", schema] if schema else [])
    assert runs_main(["prune", "--older-than", "30d", *tables]) == 0
    assert capsys.readouterr().out.startswith("pruned 0 runs in 0 trees")
    clock.advance(2)

    assert runs_main(["prune", "--older-than", "1s", "--dry-run", *tables]) == 0
    planned = capsys.readouterr().out.splitlines()
    assert planned[0].startswith("would prune 5 runs in 4 trees that finished before ")
    assert planned[0].endswith("(done, failed, cancelled, denied)")
    assert planned[-1] == "dry run: nothing was deleted"
    assert "left 1 runs: status is waiting" in planned

    done = ["prune", "--older-than", "1s", "--status", "done,cancelled", "--limit", "2"]
    assert runs_main([*done, "--by", "me", *tables]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("pruned 2 runs in 1 trees")
    assert [line.split()[0] for line in printed[1:7]] == [
        "events",
        "spans",
        "spend",
        "run_parent",
        "run_fence",
        "idempotency",
    ]
    assert printed[7].endswith("of spend kept in the pruned-runs totals")
    assert _audit(mixed)[0]["by"] == "me"

    for bad in (["--older-than", "soon"], ["--older-than", "1d", "--status", "running"]):
        assert runs_main(["prune", *bad, *tables]) == 2
        assert capsys.readouterr().err.count("\n") == 1
    assert runs_main(["prune", "--older-than", "1d", "--store", "/nonexistent/x.sqlite"]) == 1


def test_a_tree_with_one_unfinished_run_stays_whole(layout) -> None:
    store, schema = layout
    assert _start(layout, "fam").status == "done"
    assert _start(layout, "kid", steps=_WAITS).status == "waiting"
    assert _start(layout, "grandkid").status == "done"
    _link(layout, ("kid", "fam"), ("grandkid", "kid"))
    before = _rows(layout)

    result = _prune(layout)

    assert result.runs == [] and _rows(layout) == before
    assert result.skipped == {"status is waiting, in a run of its tree": 3}
    cancel_run(store, "kid", by="lead", schema=schema)
    assert run_status(store, "kid", schema=schema).status == "cancelled"
    result = _prune(layout)
    assert sorted(result.runs) == ["fam", "grandkid", "kid"] and result.trees == 1
    after = _rows(layout)
    assert after["run_parent"] == []
    for run_id in ("fam", "kid", "grandkid"):
        assert _mentions(after, run_id) == []


@pytest.mark.parametrize(
    ("live", "reason"),
    [
        ("lease", "a lease or a deadline has time left"),
        ("hold", "a spend hold has time left"),
        ("queued", "a keel serve job is queued"),
    ],
)
def test_a_finished_run_with_something_live_stays(layout, live: str, reason: str) -> None:
    assert _start(layout, "busy").status == "done"
    soon = datetime.now(UTC) + timedelta(minutes=5)
    if live == "lease":
        _write(layout, _MARK, ("busy:extra", "w1", "in_progress", None, soon.isoformat()))
    elif live == "hold":
        _write(layout, _SPEND, ("busy", "hold", "busy:hold", str(soon.timestamp())))
    else:
        _write(layout, _MARK, ("keel|serve|busy", "", "waiting", "{}", soon.isoformat()))
    before = _rows(layout)

    # The wall clock judges what is live, whatever time the cutoff counts back from.
    result = _prune(layout, now=datetime.now(UTC) + timedelta(days=400))

    assert result.runs == [] and _rows(layout) == before
    assert list(result.skipped) in ([reason], ["status is running"])
    assert list(result.skipped) == [reason] or live in ("lease", "hold")


def test_a_run_that_starts_again_between_the_plan_and_the_delete_is_skipped(
    layout, monkeypatch
) -> None:
    assert _start(layout, "one").status == "done"
    assert _start(layout, "two").status == "done"
    remove = prune_module._remove

    def reopened_first(db, batch, result):
        soon = datetime.now(UTC) + timedelta(minutes=5)
        _write(layout, _MARK, ("two:extra", "w1", "in_progress", None, soon.isoformat()))
        remove(db, batch, result)

    monkeypatch.setattr(prune_module, "_remove", reopened_first)

    result = _prune(layout)

    assert result.runs == ["one"]
    assert _mentions(_rows(layout), "two")
    assert sum(result.skipped.values()) == 1


def test_limit_bounds_one_call_and_never_splits_a_tree(layout, monkeypatch) -> None:
    for run_id in ("a", "b", "c", "fam", "kid"):
        assert _start(layout, run_id).status == "done"
    _link(layout, ("kid", "fam"))
    sums = _sums(layout)
    monkeypatch.setattr(prune_module, "BATCH_RUNS", 2)

    assert _prune(layout, limit=3).runs == ["a", "b", "c"]
    assert _mentions(_rows(layout), "fam") and _mentions(_rows(layout), "kid")
    second = _prune(layout, limit=1)
    assert second.runs == []
    assert second.skipped == {"the run tree is larger than what is left of --limit": 2}
    assert _prune(layout).runs == ["fam", "kid"]
    assert _prune(layout, limit=0).runs == []
    with pytest.raises(ValueError, match="limit must be zero or more"):
        _prune(layout, limit=-1)
    # Three prunes added to one kept row, and the account reads the same.
    assert _sums(layout) == sums
    kept = [row for row in _rows(layout)["spend"] if "keel|pruned" in row]
    assert len(kept) == 1 and "settled" in kept[0] and "pruned runs" in kept[0]
    assert len(_audit(layout)) == 2


def test_caps_still_refuse_after_a_prune_what_they_refused_before(layout) -> None:
    store, schema = layout
    Store(store, policy=None, schema=schema).close()
    rented = Policy(spend_cap=1, tenant_caps={"tenant-a": 0.02})
    assert _start(layout, "t1", tenant_id="tenant-a", policy=rented).status == "done"
    assert _start(layout, "free").status == "done"
    charge = dict(provider="fake", model="m", input_tokens=1, output_tokens=1, cost_usd=0.02)

    def refusals(run_id: str) -> tuple[str, str]:
        with SpendLedger(store, schema=schema) as ledger:
            with pytest.raises(BudgetExceeded) as account:
                ledger.reserve_within(account_cap=0.05, spend_cap=1.0, run_id="new", **charge)
        with pytest.raises(BudgetExceeded) as tenant:
            _start(layout, run_id, tenant_id="tenant-a", policy=rented)
        return str(account.value), str(tenant.value).splitlines()[0]

    before = refusals("t2")
    assert "account spend $0.04" in before[0]
    assert "tenant tenant-a spend $0.02 plus $0.01 exceeds the tenant cap" in before[1]
    sums = _sums(layout)
    assert _prune(layout, statuses=["done"]).runs == ["free", "t1"]
    assert run_status(store, "t1", schema=schema).status is None

    assert refusals("t3") == before
    assert _sums(layout) == sums
    assert sums["tenant"] == pytest.approx(0.02) and sums["account"] == pytest.approx(0.04)
    # The kept totals are not runs: no listing shows them.
    listed = [found["run_id"] for found in list_runs(store, schema=schema)]
    assert not [run_id for run_id in listed if run_id.startswith("keel|")]
    assert "t1" not in listed and "free" not in listed


def test_durations_and_reserved_run_ids() -> None:
    assert parse_duration("30d") == timedelta(days=30)
    assert parse_duration(" 12H ") == timedelta(hours=12)
    assert parse_duration("45m") == timedelta(minutes=45)
    assert parse_duration("90s") == timedelta(seconds=90)
    assert parse_duration("2w") == timedelta(weeks=2)
    assert parse_duration("1.5h") == timedelta(minutes=90)
    for bad in ("", "30", "d", "0d", "-1d", "3 months", "1d2h"):
        with pytest.raises(ValueError, match="is not a duration"):
            parse_duration(bad)
    with pytest.raises(ValueError, match="must not start with 'keel|'"):
        check_run_id("keel|pruned")
    assert check_run_id("keel-pruned") == "keel-pruned"


def _tenant_run(layout, run_id: str):
    """A run of tenant ``t`` that spends $0.05."""

    policy = Policy(spend_cap=1, tenant_caps={"t": 0.5})
    return _start(layout, run_id, (Step("a"),), call_cost=0.05, tenant_id="t", policy=policy)


def _pruned(layout, run_id: str) -> None:
    store, schema = layout
    Store(store, policy=None, schema=schema).close()
    assert _tenant_run(layout, run_id).status == "done"
    later = datetime.now(UTC) + timedelta(days=1)
    pruned = prune_runs(store, older_than=timedelta(seconds=1), now=later, schema=schema)
    assert pruned.runs == [run_id]


def test_a_late_bill_for_a_pruned_run_counts_toward_its_tenant(layout) -> None:
    store, schema = layout
    _pruned(layout, "r1")
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger._sum_tenant("t") == pytest.approx(0.05)
        bill = LateBill(run_id="r1", provider="fake", model="m", step_key="r1:a#late", cost_usd=0.2)
        bill_late(ledger, bill, None)
        assert ledger.total() == pytest.approx(0.25)
        assert ledger._sum_tenant("t") == pytest.approx(0.25)


def test_a_pruned_run_id_cannot_be_started_again(layout) -> None:
    _pruned(layout, "r2")
    today = datetime.now(UTC).date().isoformat()
    with pytest.raises(RunPruned, match=f"run r2 was pruned on {today}; use a new run id"):
        _tenant_run(layout, "r2")


# --- wrapped runs: cancel, list and show --------------------------------------------------


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    """``keel runs ARGS``. tests/serve/test_serve_api.py runs it in a process of its own."""

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = runs_main(list(args))
    return subprocess.CompletedProcess(args, code, out.getvalue(), err.getvalue())


def _shown(path: str, run_id: str = "run") -> dict:
    shown = _cli("show", run_id, "--store", path, "--json")
    assert shown.returncode == 0, shown.stderr
    return json.loads(shown.stdout)


def _script(tmp_path: Path, text: str, *args: str, wait: bool = True):
    """Run ``text`` as a script in a child process with a home of its own."""

    script = tmp_path / "child.py"
    script.write_text(textwrap.dedent(text), encoding="utf-8")
    (tmp_path / "home").mkdir(exist_ok=True)
    env = {**os.environ, "HOME": str(tmp_path / "home"), "PYTHONPATH": str(_ROOT)}
    env.pop("KEEL_LEDGER_PATH", None)
    command = [sys.executable, str(script), *args]
    options = dict(cwd=str(tmp_path), env=env, text=True)
    if wait:
        return subprocess.run(command, capture_output=True, check=False, **options)
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)


def _key(path: str, key: str) -> str | None:
    """The stored result of idempotency row ``key``, or None when there is no such row."""

    with Store(path, policy=None) as store:
        row = store.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
    return None if row is None else str(row["result"])


def _dash_status(path: str, run_id: str) -> str:
    with open_readonly(path) as reader:
        found = [row for row in run_lines(reader) if row.run_id == run_id]
    assert len(found) == 1
    return found[0].status


def _messages():
    client = SimpleNamespace()
    client.messages = client
    return client


def _openai():
    client = SimpleNamespace(create=lambda **kwargs: None)
    client.chat = SimpleNamespace(completions=client)
    return client


def _catch_suspend(wrap, client, path: str) -> None:
    with wrap(client, store=path, spend_cap=1.0, run_id="run"):
        try:
            wait_for("approve")
        except RunSuspended:
            pass


def _suspended(path: str, run_id: str = "run") -> None:
    with pytest.raises(RunSuspended):
        wait_for("approve", store=path, run_id=run_id)


def test_list_and_show_read_every_suspended_run_and_do_not_change_the_file(tmp_path: Path) -> None:
    path = tmp_path / "read.sqlite"
    for index in range(101):
        _suspended(str(path), f"r{index:03d}")

    def stamp() -> tuple[str, int]:
        return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns

    before = stamp()
    listed = _cli("list", "--store", str(path), "--status", "waiting", "--json")
    assert listed.returncode == 0, listed.stderr
    body = json.loads(listed.stdout)
    assert (body["total"], body["omitted"], len(body["runs"])) == (101, 0, 101)
    limited = _cli("list", "--store", str(path), "--limit", "100")
    assert limited.returncode == 0, limited.stderr
    assert "omitted 1" in limited.stdout
    shown = _shown(str(path), "r100")
    assert stamp() == before
    assert shown["status"] == "waiting"
    assert shown["wait"]["name"] == "approve"
    assert shown["wait"]["occurrence"] == 0
    assert shown["wait"]["step"] == "r100:wait:approve:0"
    assert shown["spend_cap"] is None


def test_a_recorded_wrap_cap_is_the_cap_on_every_surface(tmp_path: Path, backend: str) -> None:
    """CLI, dashboard, and run_status read the wrap_cap row, not only the job."""

    if backend == "postgres":
        from postgres_dsn import require_postgres

        path, run_id = require_postgres(), f"cap-{os.urandom(4).hex()}"
    else:
        path, run_id = str(tmp_path / "cap.sqlite"), "run"
    record_cap(path, run_id, 1.0)

    assert durable_tool(lambda: "ok", store=path, run_id=run_id, name="charge", cost=0.2)() == "ok"

    status = run_status(path, run_id)
    assert status.spend_cap == pytest.approx(1.0)
    assert status.settled_usd == pytest.approx(0.2)
    assert status.over_cap is False
    body = _shown(path, run_id)
    assert body["spend_cap"] == pytest.approx(1.0)
    listed = _cli("list", "--store", path, "--json")
    assert listed.returncode == 0, listed.stderr
    rows = [row for row in json.loads(listed.stdout)["runs"] if row["run_id"] == run_id]
    assert len(rows) == 1
    assert rows[0]["spend_cap"] == pytest.approx(1.0)
    with open_readonly(path) as reader:
        page = [row for row in run_lines(reader, [run_id]) if row.run_id == run_id]
        graph = load_graph(reader, run_id)
    assert len(page) == 1
    assert page[0].spend_cap == pytest.approx(1.0)
    # No mark says how the run ended, so every surface rolls it up from its finished call.
    assert operator_status(path, run_id) is None
    assert body["status"] == rows[0]["status"] == page[0].status == "done"
    html = render_page(RunPage((page[0],)), graph)
    assert "cap $1.00" in html and "$1.000000" not in html
    assert "no cap" not in html


def test_cancel_while_suspended_stays_cancelled_and_a_second_cancel_keeps_the_first_reason(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "park.sqlite")
    _suspended(path)

    for by in ("ann", "bob"):
        assert runs_main(["cancel", "run", "--store", path, "--note", by, "--by", by]) == 0
    again = _cli("cancel", "run", "--by", "cy", "--store", path, "--note", "again")
    assert again.returncode == 0, again.stderr

    refused = _cli("signal", "run", "approve", "--payload", '"yes"', "--store", path)
    assert refused.returncode == 1
    assert "cancelled" in refused.stderr
    for _ in range(2):
        with pytest.raises(RunCancelled):
            wait_for("approve", store=path, run_id="run")
    assert run_status(path, "run", spend_cap=1.0).cancelled is True
    with Store(path, policy=None) as store:
        assert load_graph(store, "run").nodes[0].status == "cancelled"
        events = store.fetchall(
            "SELECT value FROM events WHERE entity = 'run' AND field = 'operator_action' "
            "ORDER BY seq"
        )
    mark = json.loads(_key(path, "run:cancel") or "{}")
    assert (mark["note"], mark["by"]) == ("ann", "ann")
    assert [json.loads(row["value"])["by"] for row in events] == ["ann", "bob", "cy"]


def test_cancel_refuses_a_finished_run_an_unknown_one_and_a_missing_store(tmp_path: Path) -> None:
    done = str(tmp_path / "done.sqlite")
    with wrap_messages(_messages(), store=done, spend_cap=1.0, run_id="run"):
        pass
    refused = _cli("cancel", "run", "--by", "ops", "--store", done)
    assert refused.returncode == 1
    assert "finished" in refused.stderr
    listed = _cli("list", "--store", done, "--status", "done")
    assert listed.returncode == 0
    assert "run" in listed.stdout
    assert _shown(done)["spend_cap"] == 1.0

    missing = tmp_path / "missing.sqlite"
    assert _cli("cancel", "run", "--by", "ops", "--store", str(missing)).returncode == 1
    assert not missing.exists()

    path = str(tmp_path / "known.sqlite")
    _suspended(path)
    unknown = _cli("cancel", "other", "--by", "ops", "--store", path)
    assert unknown.returncode == 1
    assert "not in this store" in unknown.stderr
    assert _key(path, "other:cancel") is None
    # A run id with spaces around it names the same run.
    shown = _shown(path, " run ")
    assert (shown["run_id"], shown["status"]) == ("run", "waiting")
    same = _cli("cancel", " run ", "--by", "ops", "--store", path)
    assert same.returncode == 0, same.stderr
    assert _shown(path)["status"] == "cancelled"


_LOOP = """
import os, sys, time
from types import SimpleNamespace
from keel import RunCancelled, wrap_messages
from keel.spend.pricing import HAIKU

READY, GO, STORE = sys.argv[1:4]

class Fake:
    def __init__(self):
        self.messages = self
        self.n = 0

    def create(self, **kwargs):
        self.n += 1
        if self.n == 1:
            open(READY, "w", encoding="utf-8").write("1")
            while not os.path.exists(GO):
                time.sleep(0.02)
        return SimpleNamespace(
            stop_reason="end_turn", model=HAIKU,
            usage=SimpleNamespace(input_tokens=10, output_tokens=10),
            content=(SimpleNamespace(type="text", text="ok"),),
        )

with wrap_messages(Fake(), store=STORE, spend_cap=1, run_id="mid") as client:
    messages = [{"role": "user", "content": "hi"}]
    client.messages.create(model=HAIKU, max_tokens=16, messages=messages)
    messages.append({"role": "assistant", "content": "ok"})
    try:
        client.messages.create(model=HAIKU, max_tokens=16, messages=messages)
    except RunCancelled:
        print("cancelled")
    else:
        print("ran")
"""


def test_cancel_from_another_process_stops_before_the_next_call(tmp_path: Path) -> None:
    path, ready, go = tmp_path / "mid.sqlite", tmp_path / "ready", tmp_path / "go"
    proc = _script(tmp_path, _LOOP, str(ready), str(go), str(path), wait=False)
    deadline = time.time() + 15
    while not ready.exists():
        if proc.poll() is not None or time.time() > deadline:
            out, err = proc.communicate(timeout=5)
            raise AssertionError(f"loop exited early\n{out}\n{err}")
        time.sleep(0.02)

    cancelled = _cli("cancel", "mid", "--by", "ops", "--store", str(path), "--note", "stop")
    assert cancelled.returncode == 0, cancelled.stderr
    go.write_text("1", encoding="utf-8")

    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 0, err
    assert "cancelled" in out and "ran" not in out
    with SpendLedger(path) as ledger:
        rows = ledger.rows("mid")
    assert rows
    assert all(row.status != "reserved" for row in rows)
    assert sum(row.status == "settled" for row in rows) == 1


def test_a_caught_suspend_can_still_be_cancelled(tmp_path: Path) -> None:
    path = str(tmp_path / "caught.sqlite")
    _catch_suspend(wrap_messages, _messages(), path)
    assert _key(path, "run:done") is None
    with Store(path, policy=None) as store, store.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'control', 'completed', ?, '2020-01-01T00:00:00+00:00')",
            ("run:done", '{"kind": "done"}'),
        )
    cancel_run(path, "run", by="ops")
    with pytest.raises(SignalConflict, match="cancelled"):
        signal(path, "run", "approve", "yes")
    with pytest.raises(RunCancelled):
        _catch_suspend(wrap_messages, _messages(), path)

    other = str(tmp_path / "openai.sqlite")
    _catch_suspend(wrap_openai, _openai(), other)
    cancel_run(other, "run", by="ops")
    with pytest.raises(RunCancelled):
        _catch_suspend(wrap_openai, _openai(), other)


def test_a_raised_block_is_failed_until_the_run_is_opened_again(tmp_path: Path) -> None:
    path = str(tmp_path / "boom.sqlite")
    secret = "sk-live-secret-should-not-be-stored"
    with pytest.raises(ValueError):
        with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="run"):
            raise ValueError(secret)
    raw = _key(path, "run:failed")
    assert raw is not None and "ValueError" in raw and secret not in raw
    assert run_status(path, "run", spend_cap=1.0).failed is True
    with open_readonly(path) as reader:
        assert load_graph(reader, "run").nodes[0].status == "failed"
    assert _shown(path)["status"] == "failed"

    with pytest.raises(TypeError):
        with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="run"):
            raise TypeError(secret)
    replaced = _key(path, "run:failed") or ""
    assert "TypeError" in replaced and "ValueError" not in replaced and secret not in replaced
    with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="run"):
        assert _key(path, "run:failed") is not None
    assert _key(path, "run:failed") is None
    assert _shown(path)["status"] == "done"

    other = str(tmp_path / "openai-boom.sqlite")
    with pytest.raises(RuntimeError):
        with wrap_openai(_openai(), store=other, spend_cap=1.0, run_id="run"):
            raise RuntimeError(secret)
    assert "RuntimeError" in (_key(other, "run:failed") or "")
    assert secret not in (_key(other, "run:failed") or "")
    with wrap_openai(_openai(), store=other, spend_cap=1.0, run_id="run"):
        pass
    assert _key(other, "run:failed") is None


def test_cli_and_dashboard_agree_on_status(tmp_path: Path) -> None:
    path = str(tmp_path / "agree.sqlite")

    def raises(run_id: str) -> None:
        with pytest.raises(ValueError):
            with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id=run_id):
                raise ValueError("x")

    raises("failed")
    raises("parked")
    with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="parked"):
        try:
            wait_for("approve")
        except RunSuspended:
            pass
    raises("finished")
    with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="finished"):
        pass
    with pytest.raises(RunSuspended):
        with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="stopped"):
            wait_for("approve")
    stopped = _cli("cancel", "stopped", "--by", "ops", "--store", path)
    assert stopped.returncode == 0, stopped.stderr

    expect = {"failed": "failed", "parked": "waiting", "finished": "done", "stopped": "cancelled"}
    for run_id, status in expect.items():
        listed = json.loads(_cli("list", "--store", path, "--status", status, "--json").stdout)
        assert _shown(path, run_id)["status"] == status
        assert run_id in [row["run_id"] for row in listed["runs"]]
        assert _dash_status(path, run_id) == status
    missed = json.loads(_cli("list", "--store", path, "--status", "failed", "--json").stdout)
    assert "parked" not in [row["run_id"] for row in missed["runs"]]
    parked = _cli("cancel", "parked", "--by", "ops", "--store", path)
    assert parked.returncode == 0, parked.stderr
    assert _shown(path, "parked")["status"] == "cancelled"
    assert _dash_status(path, "parked") == "cancelled"


_ENTER_AND_DIE = """
import os, sys
from types import SimpleNamespace
from keel import wrap_messages

client = SimpleNamespace()
client.messages = client
wrap_messages(client, store=sys.argv[1], spend_cap=1.0, run_id="run").__enter__()
os._exit(1)
"""


def test_a_killed_retry_keeps_the_failed_row(tmp_path: Path) -> None:
    path = str(tmp_path / "killed.sqlite")
    with pytest.raises(ValueError):
        with wrap_messages(_messages(), store=path, spend_cap=1.0, run_id="run"):
            raise ValueError("boom")

    died = _script(tmp_path, _ENTER_AND_DIE, path)

    assert died.returncode != 0, died.stderr
    assert "ValueError" in (_key(path, "run:failed") or "")
    assert _shown(path)["status"] == "failed"


def test_a_store_error_does_not_hide_the_callers_exception(tmp_path: Path, monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr("keel.runtime.tool_run.mark_failed", boom)
    with pytest.raises(ValueError, match="user-secret") as caught:
        with wrap_messages(_messages(), store=str(tmp_path / "s"), spend_cap=1.0, run_id="run"):
            raise ValueError("user-secret")
    notes = " ".join(getattr(caught.value, "__notes__", []))
    assert "RuntimeError" in notes
    assert "user-secret" not in notes
    assert "database is locked" not in notes


def test_show_lists_a_refused_tool_step_and_a_denied_approval_under_their_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "refused.sqlite")
    refused = App(
        name="off",
        goal="Offboard",
        steps=(Step("draft"), Step("revoke", tool="revoke", system="repos", access="write")),
        tools=(Tool("revoke", lambda: {"revoked": True}),),
        model=lambda step: "ok",
        store=store,
        tool_allow={"crm"},
    )
    with pytest.raises(PermissionDenied):
        refused.run("off-1")
    steps = (Step("ok", approval=True), Step("draft"))
    asked = App(name="ask", goal="Ask", steps=steps, model=lambda step: "ok", store=store)
    assert asked.run("ask-1").status == "waiting"
    deny(store, "ask-1", "ok", by="sam", request=request_of(store, "ask-1", "ok"))
    assert asked.run("ask-1").status == "denied"

    capsys.readouterr()
    assert runs_main(["show", "off-1", "--store", store]) == 0
    shown = capsys.readouterr().out
    assert "  tool revoke denied\n" in shown and "model revoke" not in shown
    assert runs_main(["show", "ask-1", "--store", store]) == 0
    shown = capsys.readouterr().out
    assert "  approval ok denied\n" in shown and "model ok" not in shown


# --- start and tick -----------------------------------------------------------------------

# What `keel runs start` prints for a run that waits on ``ok``: the request, then the command
# that decides it.
_WAITING = (
    r"h-1 waiting on ok \(request ([0-9a-f]{12})\)\n"
    r"  decide with: keel runs approve h-1 ok --request \1 --by NAME --store \S+\n"
)

_TASKS = """
from pathlib import Path

from keel import App, Step, Tool, run

HERE = Path(__file__).resolve().parent
STORE = str(HERE / "runs.sqlite")


def send(input):
    with (HERE / "sent.log").open("a") as log:
        log.write(input["who"] + "\\n")
    return {"sent": input["who"]}


onboard = App(
    name="onboard",
    goal="Onboard a hire",
    steps=(Step("draft"), Step("ok", approval=True), Step("send", tool="send", system="mail")),
    tools=(Tool("send", send),),
    model=lambda step: "text",
    store=STORE,
    tool_allow=frozenset({"mail"}),
)


def greet(call):
    return run(
        name="greet",
        goal="Greet",
        steps=(Step("hello"), Step("reply", wait=True), Step("bye")),
        model=lambda step: f"{step.step} {step.input.get('who', '')}".strip(),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        spend_cap=call.spend_cap,
        schema=call.schema,
        lease_seconds=call.lease_seconds,
    )


plan = App(
    name="plan",
    goal="Plan the first week",
    steps=(Step("ok", approval=True), Step("plan")),
    model=lambda step: "text",
    store=str(HERE / "plan.sqlite"),
    call_cost=0.01,
)


APPS = {"onboard": onboard}
PLANS = {"plan": plan}
TASKS = {"onboard": onboard, "greet": greet}
FUNCTIONS = {"greet": greet}
WRONG_KEY = {"hire": onboard}
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "tick_tasks.py").write_text(_TASKS, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "tick_tasks", raising=False)
    monkeypatch.delenv("KEEL_STORE", raising=False)
    return tmp_path


def _sent(project: Path) -> list[str]:
    log = project / "sent.log"
    return log.read_text().split() if log.exists() else []


def _approve(store, run_id: str, step: str = "ok") -> None:
    approve(store, run_id, step, by="ada", request=request_of(store, run_id, step))


def test_start_approve_tick_finishes_a_run_from_the_shell(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(project / "runs.sqlite")
    # KEEL_STORE names the store for every runs command that takes --store.
    monkeypatch.setenv("KEEL_STORE", store)
    started = ["start", "onboard", "h-1", "--app", "tick_tasks:APPS", "--input", '{"who": "dana"}']
    assert runs_main(started) == 0
    printed = re.fullmatch(_WAITING, capsys.readouterr().out)
    assert printed is not None and printed[1] == request_of(store, "h-1", "ok")
    assert runs_main(["list"]) == 0
    assert capsys.readouterr().out.startswith("h-1  waiting")

    assert runs_main(["tick", "--app", "tick_tasks:APPS"]) == 0
    assert capsys.readouterr().out == ""

    assert runs_main(["approve", "h-1", "ok", "--by", "ada", "--request", printed[1]]) == 0
    capsys.readouterr()
    assert runs_main(["due"]) == 0
    assert capsys.readouterr().out == "h-1\n"
    assert runs_main(["tick", "--app", "tick_tasks:APPS"]) == 0
    assert capsys.readouterr().out == "h-1 onboard done\n"
    assert _sent(project) == ["dana"]
    assert run_status(store, "h-1").status == "done"

    assert runs_main(["tick", "--app", "tick_tasks:APPS"]) == 0
    assert capsys.readouterr().out == ""
    assert _sent(project) == ["dana"]


def test_start_prints_the_result_as_json_and_continues_without_input(project: Path, capsys) -> None:
    store = str(project / "greet.sqlite")
    flags = ["--app", "tick_tasks:TASKS", "--store", store, "--json"]
    assert runs_main(["start", "greet", "g-1", "--input", '{"who": "sam"}', *flags]) == 0
    body = json.loads(capsys.readouterr().out)
    assert (body["status"], body["waiting_on"]["step"]) == ("waiting", "reply")
    signal(store, "g-1", "reply", {"text": "hi"})
    assert runs_main(["start", "greet", "g-1", *flags]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["status"] == "done"
    assert body["outputs"]["bye"] == {"text": "bye sam"}


def test_start_run_is_public_and_starts_a_run_as_the_cli_does(project: Path, capsys) -> None:
    assert keel.start_run is start_run
    store = str(project / "runs.sqlite")
    tasks = load_tasks("tick_tasks:APPS")

    started = start_run(tasks, "onboard", "py-1", input={"who": "dana"})
    assert (started.status, started.waiting_on.step) == ("waiting", "ok")
    # The shell continues what Python started, and Python what the shell started.
    asked = request_of(store, "py-1", "ok")
    approving = ["approve", "py-1", "ok", "--by", "ada", "--request", asked, "--store", store]
    assert runs_main(approving) == 0
    assert runs_main(["start", "onboard", "py-1", "--app", "tick_tasks:APPS"]) == 0
    assert _sent(project) == ["dana"]
    by_shell = ["start", "onboard", "sh-1", "--app", "tick_tasks:APPS", "--input", '{"who": "lee"}']
    assert runs_main(by_shell) == 0
    _approve(store, "sh-1")
    assert start_run(tasks, "onboard", "sh-1").status == "done"
    assert _sent(project) == ["dana", "lee"]
    capsys.readouterr()

    with pytest.raises(ValueError, match="no task named 'offboard'. The table has: onboard"):
        start_run(tasks, "offboard", "py-2")
    functions = load_tasks("tick_tasks:FUNCTIONS")
    greeted = start_run(
        functions, "greet", "py-3", store=str(project / "greet.sqlite"), input={"who": "sam"}
    )
    assert greeted.outputs["hello"] == {"text": "hello sam"}


def test_tick_continues_an_interrupted_run(tmp_path: Path) -> None:
    seen: list[str] = []

    def reply(step) -> str:
        seen.append(step.step)
        if seen == ["one"]:
            request_drain()
        return "text"

    steps = (Step("one"), Step("two"))
    app = App(name="pair", goal="g", steps=steps, model=reply, store=tmp_path / "s")
    try:
        assert app.run("i-1").status == "interrupted"
    finally:
        clear_drain()
    assert run_status(tmp_path / "s", "i-1").ready is True
    assert tick({"pair": app}) == [Ticked("i-1", "pair", "done")]
    assert seen == ["one", "two"]


def test_tick_starts_signalled_and_retried_runs(project: Path) -> None:
    store = str(project / "greet.sqlite")
    tasks = load_tasks("tick_tasks:FUNCTIONS")
    for run_id in ("a", "b", "c"):
        assert start_run(tasks, "greet", run_id, store=store).status == "waiting"
    assert tick(tasks, store) == []

    signal(store, "a", "reply", {"text": "hi"})
    assert tick(tasks, store) == [Ticked("a", "greet", "done")]

    retry_from(store, "a", "bye", by="ada")
    assert run_status(store, "a").status == "queued"
    assert tick(tasks, store) == [Ticked("a", "greet", "done")]
    assert tick(tasks, store) == []


def test_tick_starts_a_run_whose_deadline_passed(tmp_path: Path) -> None:
    steps = (Step("pause", wait=True, timeout=60, on_timeout="continue"), Step("nudge"))
    store = tmp_path / "timer.sqlite"
    app = App(name="remind", goal="Remind", steps=steps, model=lambda step: "text", store=store)
    assert app.run("t-1").status == "waiting"
    assert tick({"remind": app}) == []
    later = utcnow() + timedelta(seconds=61)
    with override_clock(lambda: later):
        assert tick({"remind": app}) == [Ticked("t-1", "remind", "done")]


def _approved_app(store: Path, name: str, fn, run_id: str) -> App:
    """An App whose tool ``fn`` runs on system ``crm`` once its approval came in."""

    app = App(
        name=name,
        goal="g",
        steps=(Step("ok", approval=True), Step("call", tool="call", system="crm")),
        tools=(Tool("call", fn),),
        store=store,
        tool_allow=frozenset({"crm"}),
    )
    assert app.run(run_id).status == "waiting"
    _approve(store, run_id)
    return app


def test_tick_skips_a_run_it_has_no_task_for_and_reports_one_that_raises(tmp_path: Path) -> None:
    store = tmp_path / "runs.sqlite"

    def boom() -> dict:
        raise RuntimeError("crm is down")

    known = _approved_app(store, "known", boom, "known-1")
    _approved_app(store, "gone", boom, "gone-1")

    assert tick({"known": known}) == [
        Ticked("gone-1", "gone", "skipped", "the task table has no task named 'gone'"),
        Ticked("known-1", "known", "error", "RuntimeError: crm is down"),
    ]


def test_two_ticks_at_once_run_a_step_once(tmp_path: Path) -> None:
    store = tmp_path / "runs.sqlite"
    inside, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def slow() -> dict:
        calls.append(1)
        inside.set()
        assert release.wait(20)
        return {"ok": True}

    app = _approved_app(store, "slow", slow, "s-1")
    first: list[list[Ticked]] = []
    worker = threading.Thread(target=lambda: first.append(tick({"slow": app})))
    worker.start()
    assert inside.wait(20)
    assert run_status(store, "s-1").ready is False
    assert tick({"slow": app}) == []
    release.set()
    worker.join(20)
    assert first == [[Ticked("s-1", "slow", "done")]]
    assert calls == [1]


def _lose_every_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail each hold renewal, as when another process took the step over: the start is fenced."""

    monkeypatch.setattr(SpendLedger, "renew_hold", lambda self, row_id, token, seconds: False)


def test_tick_skips_a_run_another_process_took_over(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(project / "plan.sqlite")
    assert runs_main(["start", "plan", "p-1", "--app", "tick_tasks:PLANS"]) == 0
    _approve(store, "p-1")
    capsys.readouterr()
    _lose_every_hold(monkeypatch)

    assert runs_main(["tick", "--app", "tick_tasks:PLANS", "--json"]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "run_id": "p-1",
        "task": "plan",
        "outcome": "skipped",
        "detail": "another process owns or has finished this run",
    }


def test_a_post_another_process_took_over_is_a_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "plan.sqlite")
    steps = (Step("plan"),)
    app = App(
        name="plan", goal="g", steps=steps, model=lambda s: "text", store=store, call_cost=0.01
    )
    _lose_every_hold(monkeypatch)
    service = Service(store, tasks={"plan": app})
    _host, port = service.start()
    try:
        status, body = _post(f"http://127.0.0.1:{port}", {"task": "plan", "run_id": "p-2"})
    finally:
        service.stop()

    assert (status, body["error"]) == (409, "Fenced")


def test_the_same_table_serves_over_http_and_refuses_another_store(project: Path) -> None:
    store = project / "runs.sqlite"
    tasks = load_tasks("tick_tasks:TASKS")
    with pytest.raises(ValueError, match="stores its runs in"):
        Service(str(project / "other.sqlite"), tasks=tasks)
    service = Service(str(store), tasks=tasks)
    _host, port = service.start()
    try:
        body = {"task": "onboard", "run_id": "h-2", "input": {"who": "kim"}}
        assert _post(f"http://127.0.0.1:{port}", body, timeout=20)[1]["status"] == "waiting"
    finally:
        service.stop()
    _approve(store, "h-2")
    assert tick(tasks, store) == [Ticked("h-2", "onboard", "done")]
    assert _sent(project) == ["kim"]


def test_a_bad_table_or_task_is_one_clear_line(project: Path, capsys) -> None:
    for argv, said in (
        (["start", "nope", "x", "--app", "tick_tasks:APPS"], "no task named 'nope'. The table has"),
        (["start", "greet", "x", "--app", "tick_tasks:FUNCTIONS"], "is a function, so the store"),
        (["tick", "--app", "tick_tasks:FUNCTIONS"], "Pass store="),
        (["tick", "--app", "tick_tasks:WRONG_KEY"], "Use the App's name as its key"),
        (["tick", "--app", "tick_tasks:APPS", "--store", "elsewhere.sqlite"], "stores its runs in"),
    ):
        assert runs_main(argv) == 1
        assert said in capsys.readouterr().err
    with pytest.raises(ValueError, match="needs an App"):
        load_tasks("tick_tasks:TASKS", apps_only="keel temporal worker")


# --- health -------------------------------------------------------------------------------


@pytest.fixture
def _defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_TICK_STALE_MINUTES", raising=False)


def _note(store: str, run_id: str) -> object:
    return run(
        name="note",
        goal="Write a note",
        steps=[Step("check", approval=True), Step("draft", prompt="Write it.")],
        model=lambda step: "text",
        store=store,
        run_id=run_id,
    )


def _ready_run(store: str, run_id: str = "n1") -> None:
    """A run waiting on an approval that came in: ``tick`` would start it."""

    assert _note(store, run_id).status == "waiting"  # type: ignore[attr-defined]
    _approve(store, run_id, "check")


def _tick_notes(store: str) -> None:
    tick({"note": lambda call: _note(call.store, call.run_id)}, store)


def _health(store: str, *extra: str) -> int:
    return runs_main(["health", "--store", store, *extra])


@pytest.mark.usefixtures("_defaults")
def test_tick_stamps_the_store_and_a_late_tick_with_work_waiting_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "keel.sqlite")
    with fake_clock() as clock:
        _note(store, "n0")
        # Never ticked, but with nothing to do: healthy.
        clock.advance(hours=5)
        with open_readonly(store) as reader:
            idle = check_health(reader)
        assert idle.ok and idle.last_tick is None and idle.ready == 0

        _tick_notes(store)
        assert _health(store) == 0
        assert "last tick: 0 s ago" in capsys.readouterr().out

        _ready_run(store)
        clock.advance(minutes=9)
        assert _health(store) == 0
        clock.advance(minutes=2)
        assert _health(store) == 1
        said = capsys.readouterr().out
        assert "tick is stale" in said and "not ok" in said
        assert _health(store, "--stale-minutes", "30") == 0
        assert _health(store, "--json") == 1
        body = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert body["tick_stale"] is True and body["ready_runs"] == 1


def test_list_says_when_each_run_last_did_something(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "keel.sqlite")
    with fake_clock() as clock:
        began = clock.now()
        _note(store, "old")
        made = clock.now()
        clock.advance(hours=3)
        _note(store, "new")
        assert runs_main(["list", "--store", store]) == 0
        old, new = sorted(capsys.readouterr().out.splitlines(), key=lambda line: "new" in line)
        assert old.endswith("  last 3 h ago") and new.endswith("  last under a minute ago")
        assert runs_main(["list", "--store", store, "--json"]) == 0
        listed = {run["run_id"]: run["last"] for run in json.loads(capsys.readouterr().out)["runs"]}
        # The clock ticks, so the run's last moment is between the two and not at either.
        assert began <= datetime.fromisoformat(listed["old"]) <= made
        assert listed["new"] > listed["old"]


@pytest.mark.usefixtures("_defaults")
def test_the_threshold_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "keel.sqlite")
    monkeypatch.setenv("KEEL_TICK_STALE_MINUTES", "2")
    with fake_clock() as clock:
        _ready_run(store)
        _tick_notes(store)
        _ready_run(store, "n2")
        clock.advance(minutes=3)
        assert _health(store) == 1
    monkeypatch.setenv("KEEL_TICK_STALE_MINUTES", "soon")
    assert _health(store) == 2


_DIES = """
import os, sys
from keel import durable_tool, wrap_messages
from keel.llm.fake import FakeMessages

def write():
    os._exit(9)

with wrap_messages(FakeMessages([]), store=sys.argv[1], run_id="k1", spend_cap=1.0):
    durable_tool(write, system="crm")()
"""


@pytest.mark.usefixtures("_defaults")
def test_a_run_whose_worker_died_long_ago_is_stuck(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    died = _script(tmp_path, _DIES, store)
    assert died.returncode == 9, died.stderr
    with fake_clock() as clock:
        clock.advance(minutes=5)
        with open_readonly(store) as reader:
            assert check_health(reader).stuck == ()
        clock.advance(minutes=10)
        with open_readonly(store) as reader:
            found = check_health(reader)
    assert found.stuck == ("k1",)
    assert not found.ok


@pytest.mark.usefixtures("_defaults")
def test_the_dashboard_warns_of_a_stale_tick(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    with fake_clock() as clock:
        _ready_run(store)
        _tick_notes(store)
        _ready_run(store, "n2")
        clock.advance(minutes=4)
        with open_readonly(store) as reader:
            found = scan(reader)
        calm = render_overview(found, [])
        clock.advance(minutes=20)
        late = render_overview(found, [])
    assert "Last tick 4 min ago." in calm and "stale" not in calm
    assert "Last tick 24 min ago." in late and "tick stale" in late


@pytest.mark.usefixtures("_defaults")
def test_health_does_not_time_a_tick_that_never_ran(tmp_path: Path, capsys) -> None:
    store = str(tmp_path / "s.sqlite")
    steps = (Step("ship", wait=True),)
    run(name="t", goal="g", steps=steps, store=store, run_id="w")
    signal(store, "w", "ship", {"ok": True})
    assert _health(store) == 1
    said = capsys.readouterr().out
    assert "tick is stale: it never ran on this store, and 1 run(s) are ready" in said
    assert "over 10 min" not in said


@pytest.mark.usefixtures("_defaults")
def test_serve_answers_health_as_json(tmp_path: Path) -> None:
    service, base = _start_service(tmp_path)
    try:
        status, body = _get(base + "/health")
        assert (status, body["ok"]) == (200, True)
        with fake_clock() as clock:
            _ready_run(service.store)
            clock.advance(minutes=11)
            status, body = _get(base + "/health")
    finally:
        service.stop()
    assert status == 503
    assert body["tick_stale"] is True and body["last_tick"] is None


@pytest.mark.parametrize("lease", ["0", "-5", "nan", "inf", "soon"])
@pytest.mark.parametrize("command", [["start", "greet", "r1"], ["tick"]])
def test_a_lease_that_is_no_length_of_time_is_refused(
    command: list[str], lease: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        runs_main([*command, "--app", "nowhere:TASKS", f"--lease-seconds={lease}"])
    assert refused.value.code == 2
    assert f"lease must be a finite number > 0, not {lease!r}" in capsys.readouterr().err


def test_a_signal_nothing_waits_for_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "s.sqlite")

    def said(run_id: str, name: str) -> list[str]:
        argv = ["signal", run_id, name, "--payload", "1", "--store", store]
        assert runs_main(argv) == 0
        return capsys.readouterr().out.splitlines()

    def start() -> str:
        steps = [Step("shipped", wait=True)]
        return keel.run(name="t", goal="g", steps=steps, store=store, run_id="r1").status

    assert said("r2", "shipped") == [
        "signaled r2 shipped",
        "The store has no run r2 yet. The signal is kept for it.",
    ]
    assert start() == "waiting"
    assert said("r1", "shiped") == [
        "signaled r1 shiped",
        "The run waits for shipped, not shiped. The signal is kept for a later wait of that name.",
    ]
    found = said("r1", "shipped")
    assert found[0] == "signaled r1 shipped" and "kept" not in found[1]
    assert start() == "done"
    assert said("r1", "later")[1] == "The run is done, so no wait will read this signal."
