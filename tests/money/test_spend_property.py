"""Every view of a run's spend agrees, for one run and for a parent with child runs, over
randomized histories of tries and spend rows (step, late, retry, billed, live and tool rows;
reserved, released and expired ones; try events that list only some rows)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tests.race import Killed
from tests.serve_support import _get
from tests.serve_tasks import DemoService
from tests.support import store_case

import keel.ops.report as report_module
import keel.runtime.steps as steps_module
from keel import Step, Tool, cancel_run, run, run_report, run_status
from keel._money import usd
from keel.ops.cli import main as runs_main
from keel.ops.overview import run_lines
from keel.ops.readmodel import load_graph
from keel.ops.report import render_report
from keel.runtime.run import RunConfig, Task
from keel.runtime.task_steps import spend_owner
from keel.serve.ui.run import RunPage, render_page
from keel.store.db import Store
from keel.store.readonly import open_readonly

_COSTS = (0.0, 0.003, 0.01, 0.25)
_TAILS = ("", "#late", "#2", "#billed", ":live:{n}")
_CENT = 1e-6


def _die_before_recording(monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    """Kill the worker where it would record the try of ``step``, after its checkpoint."""

    real = steps_module._Tries._append

    def append(self: Any, tried: Step, *args: Any, **kwargs: Any) -> str:
        if tried.name == step:
            raise Killed
        return real(self, tried, *args, **kwargs)

    monkeypatch.setattr(steps_module._Tries, "_append", append)


def _start(store: str, run_id: str, model_step: str, **extra: Any) -> str:
    return run(
        name="onboard",
        goal="Onboard Sam Lee",
        steps=(Step("open_ticket", tool="open", system="tickets"), Step(model_step)),
        tools=(Tool("open", lambda: {"ticket": "T-1"}),),
        store=store,
        run_id=run_id,
        tool_allow={"tickets"},
        model=lambda step: "Welcome, Sam.",
        call_cost=0.01,
        **extra,
    ).status


_INSERT = (
    "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, cost_usd, "
    "status, step_key, owner_token, lease_expires_at, late_billed) "
    "VALUES (?, ?, 'fake', 'fake-model', 0, 0, ?, ?, ?, ?, ?, ?)"
)


def _insert(
    store: str, run_id: str, cost: float, status: str, key: str, lease: str | None = None
) -> None:
    with Store(store, policy=None) as db, db.transaction() as conn:
        token = None if lease is None else uuid.uuid4().hex
        at = datetime.now(UTC).isoformat()
        conn.execute(_INSERT, (at, run_id, cost, status, key, token, lease, 0))


def _add_history(store: str, run_id: str, rng: random.Random) -> None:
    """Add the seeded spend rows, and try events that list some of the settled ones."""

    steps = ("open_ticket", "draft_welcome")
    now = datetime.now(UTC).isoformat()
    db = Store(store, policy=None)
    try:
        with db.transaction() as conn:
            settled: list[tuple[int, str, float]] = []
            held: set[str] = set()
            for n in range(rng.randint(0, 7)):
                if rng.random() < 0.2:
                    key = f"{run_id}:tool:lookup:{n}"
                else:
                    tail = rng.choice(_TAILS).format(n=n)
                    key = f"{run_id}:{rng.choice(steps)}{tail}"
                status = rng.choice(("settled", "settled", "settled", "reserved", "released"))
                if status == "reserved" and key in held:
                    # A key holds one reservation at a time.
                    status = "settled"
                held.update([key] if status == "reserved" else [])
                cost = 0.0 if status == "released" else rng.choice(_COSTS)
                conn.execute(
                    _INSERT,
                    (
                        now,
                        run_id,
                        cost,
                        status,
                        key,
                        uuid.uuid4().hex,
                        str(time.time() + 3600),
                        int(key.endswith("#late")),
                    ),
                )
                row_id = int(conn.execute("SELECT max(id) AS id FROM spend").fetchone()["id"])
                if status == "settled":
                    settled.append((row_id, key, cost))
            rng.shuffle(settled)
            while settled:
                size = rng.randint(1, 3)
                taken, settled = settled[:size], settled[size:]
                if rng.random() < 0.4:
                    continue
                owner = spend_owner(taken[0][1][len(run_id) + 1 :], frozenset(steps))
                step = owner if owner in steps else rng.choice(steps)
                # A try lists only its own step's rows and those of no step.
                mine = [
                    item
                    for item in taken
                    if spend_owner(item[1][len(run_id) + 1 :], frozenset(steps)) in (step, "tool")
                ]
                body = {
                    "step": step,
                    "cause": "run_again",
                    "outcome": rng.choice(("done", "error")),
                    "charge_usd": round(sum(cost for _id, _key, cost in mine), 8),
                    "spend_rows": [row_id for row_id, _key, _cost in mine],
                }
                conn.execute(
                    "INSERT INTO events(event_id, entity, field, value, effective_at, "
                    "recorded_at, source) VALUES (?, ?, 'step_attempt', ?, ?, ?, 'test')",
                    (
                        f"{run_id}:{step}:attempt:{uuid.uuid4().hex}",
                        run_id,
                        json.dumps(body),
                        now,
                        now,
                    ),
                )
    finally:
        db.close()


_VIEWS = (
    "run_status",
    "report",
    "runs show",
    "runs list",
    "run page",
    "run list page",
    "run list page cost",
)


def _reserved_views(
    store: str, run_id: str, report: Any, capsys: pytest.CaptureFixture[str]
) -> dict[str, float]:
    """``reserved_usd`` as each view without a server gives it for ``run_id``'s own rows.

    ``run list page cost`` is the run list's cost column less the settled spend.
    """

    capsys.readouterr()
    assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert runs_main(["list", "--store", store, "--json"]) == 0
    (listed,) = [
        row for row in json.loads(capsys.readouterr().out)["runs"] if row["run_id"] == run_id
    ]
    with open_readonly(store) as reader:
        page = load_graph(reader, run_id).spend
        (summary,) = [one for one in run_lines(reader, [run_id]) if one.run_id == run_id]
    found = {
        "run_status": run_status(store, run_id).reserved_usd,
        "report": report["spend"]["reserved_usd"],
        "runs show": shown["reserved_usd"],
        "runs list": listed["reserved_usd"],
        "run page": page.reserved_usd,
        "run list page": summary.reserved_usd,
        "run list page cost": summary.charged_usd - summary.settled_usd,
    }
    return {name: round(value, 6) for name, value in found.items()}


def _cli_settled(args: list[str], capsys: pytest.CaptureFixture[str], run_id: str) -> float:
    body = json.loads(_text(args, capsys))
    if "runs" in body:
        (body,) = [item for item in body["runs"] if item["run_id"] == run_id]
    return float(body["settled_usd"])


@pytest.mark.parametrize("seed", range(40))
def test_every_view_of_a_runs_spend_agrees_and_its_tries_add_up_to_it(
    tmp_path: Path,
    backend: str,
    seed: int,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(seed)
    store, run_id = store_case(tmp_path, backend, f"totals-{seed}")
    killed = rng.random() < 0.5
    with monkeypatch.context() as patch:
        if killed:
            _die_before_recording(patch, "draft_welcome")
            with pytest.raises(Killed):
                _start(store, run_id, "draft_welcome")
        else:
            assert _start(store, run_id, "draft_welcome") == "done"
    _add_history(store, run_id, rng)
    if rng.random() < 0.5:
        _expired_hold(store, run_id)
    cancelled = killed and rng.random() < 0.6
    if cancelled:
        cancel_run(store, run_id, by="ops")
    if killed and not cancelled:
        assert _start(store, run_id, "draft_welcome") == "done"

    db = Store(store, policy=None)
    try:
        rows = db.fetchall(
            "SELECT id, cost_usd, step_key FROM spend WHERE run_id = ? AND status = 'settled' "
            "AND provider <> 'hold'",
            (run_id,),
        )
        events = [
            json.loads(row["value"])
            for row in db.fetchall(
                "SELECT value FROM events WHERE entity = ? AND field = 'step_attempt'", (run_id,)
            )
        ]
    finally:
        db.close()
    cost = {int(row["id"]): float(row["cost_usd"]) for row in rows}
    settled = sum(cost.values())
    report = run_report(store, run_id)
    tries = [attempt for step in report["steps"] for attempt in step["attempts"]]
    shown = {
        "run_status": run_status(store, run_id).settled_usd,
        "report": report["spend"]["settled_usd"],
        "report_tries": sum(float(attempt["charge_usd"]) for attempt in tries),
        "runs_show": _cli_settled(["show", run_id, "--store", store, "--json"], capsys, run_id),
        "runs_list": _cli_settled(["list", "--store", store, "--json"], capsys, run_id),
    }
    assert {name: round(value, 6) for name, value in shown.items()} == dict.fromkeys(
        shown, round(settled, 6)
    )
    mine, charged = _own(store, run_id)
    assert _reserved_views(store, run_id, report, capsys) == dict.fromkeys(
        _VIEWS, round(charged - mine, 6)
    )
    # A tool called outside the steps has its rows on its own line, whatever try lists them.
    calls = {int(row["id"]) for row in rows if row["step_key"].startswith(f"{run_id}:tool:")}
    on_calls = [
        float(attempt["charge_usd"])
        for step in report["steps"]
        if step["name"].startswith("tool:")
        for attempt in step["attempts"]
    ]
    assert round(sum(on_calls), 6) == round(sum(cost[row_id] for row_id in calls), 6)
    # The tries the report adds for rows no try lists charge only those rows.
    listed = {int(row_id) for event in events for row_id in event["spend_rows"]}
    placed = sum(
        float(attempt["charge_usd"])
        for step in report["steps"]
        if not step["name"].startswith("tool:")
        for attempt in step["attempts"]
        if attempt["cause"] in ("unrecorded", "lost_call")
    )
    unlisted = sum(c for row_id, c in cost.items() if row_id not in listed | calls)
    assert placed <= unlisted + _CENT
    assert {step["name"] for step in report["steps"]} >= {"draft_welcome"}


class _Meanwhile:
    """Run ``write`` on a second thread, as another worker would, while the report reads.

    ``start`` waits up to two seconds for the write, and ``finish`` says whether it was done
    by then: a report must not hold a writer up.
    """

    def __init__(self, write: Callable[[], object]) -> None:
        self.failed: list[BaseException] = []
        self._thread = threading.Thread(target=self._run, args=(write,))

    def _run(self, write: Callable[[], object]) -> None:
        try:
            write()
        except BaseException as err:
            self.failed.append(err)

    def start(self) -> None:
        self._thread.start()
        self._thread.join(timeout=2.0)
        self.waited = self._thread.is_alive()

    def finish(self) -> bool:
        """Whether the write had to wait for the report."""

        self._thread.join()
        assert not self.failed
        return self.waited


def _between_reads(
    monkeypatch: pytest.MonkeyPatch, table: str, write: Callable[[], object]
) -> _Meanwhile:
    """Start ``write`` right after the report's first read of ``table``."""

    real = report_module._rows
    meanwhile = _Meanwhile(write)
    started: list[bool] = []

    def read_then_write(reader: Any, sql: str, params: Any) -> Any:
        found = real(reader, sql, params)
        if f"FROM {table}" in sql and not started:
            started.append(True)
            meanwhile.start()
        return found

    monkeypatch.setattr(report_module, "_rows", read_then_write)
    return meanwhile


def _bill(store: str, run_id: str) -> None:
    """Another worker settles a $0.25 bill on the run."""

    _insert(store, run_id, 0.25, "settled", f"{run_id}:tool:lookup:{uuid.uuid4().hex}")


def _tries_usd(report: Any) -> float:
    return round(sum(float(t["charge_usd"]) for s in report["steps"] for t in s["attempts"]), 6)


def test_a_bill_settled_while_the_report_reads_is_in_its_total_and_tries_alike(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "reading")
    assert _start(store, run_id, "draft_welcome") == "done"

    # Another worker's bill lands after the report read the try events. Postgres reads one
    # snapshot from before it; SQLite sees the commit and reads the run again.
    meanwhile = _between_reads(monkeypatch, "events", lambda: _bill(store, run_id))
    report = run_report(store, run_id)
    assert not meanwhile.finish()

    seen = 0.26 if backend == "sqlite" else 0.01
    assert _tries_usd(report) == round(report["spend"]["settled_usd"], 6) == seen
    monkeypatch.undo()
    later = run_report(store, run_id)
    assert _tries_usd(later) == round(later["spend"]["settled_usd"], 6) == 0.26


_WRITER = """
import sys, time
from tests.money.test_spend_property import _bill

start = time.monotonic()
_bill(sys.argv[1], sys.argv[2])
print(time.monotonic() - start)
"""


def test_a_writer_in_another_process_commits_while_the_report_reads(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report stops between two reads until a writer process has committed.

    A report that held SQLite's shared lock across its reads would keep that writer from
    committing until the report ended, or past its busy timeout.
    """

    store, run_id = store_case(tmp_path, backend, "other-process")
    assert _start(store, run_id, "draft_welcome") == "done"
    real = report_module._rows
    took: list[float] = []

    def read_then_wait(reader: Any, sql: str, params: Any) -> Any:
        found = real(reader, sql, params)
        if "FROM events" in sql and not took:
            done = subprocess.run(
                [sys.executable, "-c", _WRITER, store, run_id],
                cwd=Path(__file__).parents[2],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            took.append(float(done.stdout))
        return found

    monkeypatch.setattr(report_module, "_rows", read_then_wait)
    report = run_report(store, run_id)

    assert took[0] < 1.0
    seen = 0.26 if backend == "sqlite" else 0.01
    assert _tries_usd(report) == round(report["spend"]["settled_usd"], 6) == seen


def test_a_report_on_a_store_that_keeps_changing_holds_a_lock_for_its_last_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bill lands during every read. The report reads four times, and the fourth holds the
    lock, so that bill waits for it and the report still shows the run at one moment."""

    store, run_id = store_case(tmp_path, "sqlite", "busy")
    assert _start(store, run_id, "draft_welcome") == "done"
    real = report_module._rows
    writes: list[_Meanwhile] = []

    def read_then_write(reader: Any, sql: str, params: Any) -> Any:
        found = real(reader, sql, params)
        if "FROM events" in sql:
            meanwhile = _Meanwhile(lambda: _bill(store, run_id))
            writes.append(meanwhile)
            meanwhile.start()
        return found

    monkeypatch.setattr(report_module, "_rows", read_then_write)
    report = run_report(store, run_id)

    assert [meanwhile.finish() for meanwhile in writes] == [False, False, False, True]
    assert _tries_usd(report) == round(report["spend"]["settled_usd"], 6) == 0.76
    monkeypatch.undo()
    assert round(run_report(store, run_id)["spend"]["settled_usd"], 6) == 1.01


def _child(store: str, run_id: str, parent: str) -> None:
    result = RunConfig(
        task=Task("note", "Write a note", (Step("note"),), spend_cap=1.0),
        tools=(),
        store=store,
        reply=lambda step: "a note",
        call_cost=0.01,
        parent_run_id=parent,
    ).run(run_id)
    assert result.status == "done"


def _expired_hold(store: str, run_id: str) -> None:
    """A reservation whose lease ran out: settled spend leaves it out, and so does a charge."""

    _insert(store, run_id, 0.25, "reserved", f"{run_id}:tool:lookup:expired", lease="1.0")


def _own(store: str, run_id: str) -> tuple[float, float]:
    """``(settled, charged)`` of ``run_id``'s own rows, read straight from the ledger."""

    db = Store(store, policy=None)
    try:
        rows = db.fetchall(
            "SELECT status, cost_usd, lease_expires_at FROM spend "
            "WHERE run_id = ? AND provider <> 'hold'",
            (run_id,),
        )
    finally:
        db.close()
    settled = sum(float(row["cost_usd"]) for row in rows if row["status"] == "settled")
    live = sum(
        float(row["cost_usd"])
        for row in rows
        if row["status"] == "reserved" and float(row["lease_expires_at"]) > time.time()
    )
    return settled, settled + live


def _pair(total: Any) -> tuple[float, float]:
    if isinstance(total, dict):
        return round(total["settled_usd"], 6), round(total["charged_usd"], 6)
    return round(total.settled_usd, 6), round(total.charged_usd, 6)


@pytest.mark.parametrize("seed", range(20))
def test_every_view_gives_a_parent_and_its_child_runs_the_same_totals(
    tmp_path: Path, backend: str, seed: int, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = random.Random(seed)
    store, parent = store_case(tmp_path, backend, f"family-{seed}")
    assert _start(store, parent, "draft_welcome") == "done"
    below: dict[str, list[str]] = {parent: []}
    for n in range(rng.randint(1, 3)):
        child = f"{parent}-c{n}"
        _child(store, child, parent)
        below[parent].append(child)
        below[child] = []
    if rng.random() < 0.5:
        grandchild = f"{parent}-c0-g"
        _child(store, grandchild, f"{parent}-c0")
        below[f"{parent}-c0"].append(grandchild)
        below[grandchild] = []
    expired: set[str] = set()
    for run_id in below:
        _add_history(store, run_id, rng)
        if rng.random() < 0.3:
            _expired_hold(store, run_id)
            expired.add(run_id)

    def under(run_id: str) -> list[str]:
        return [one for child in below[run_id] for one in (child, *under(child))]

    own = {run_id: _own(store, run_id) for run_id in below}
    service = DemoService(store)
    _host, port = service.start()
    try:
        for run_id in below:
            runs = [run_id, *under(run_id)]
            expected = {
                "own": tuple(round(v, 6) for v in own[run_id]),
                "with_children": (
                    round(sum(own[one][0] for one in runs), 6),
                    round(sum(own[one][1] for one in runs), 6),
                ),
                "child_runs": len(runs) - 1,
            }
            status = run_status(store, run_id)
            report = run_report(store, run_id)
            capsys.readouterr()
            assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
            shown = json.loads(capsys.readouterr().out)
            assert runs_main(["list", "--store", store, "--json"]) == 0
            (listed,) = [
                row
                for row in json.loads(capsys.readouterr().out)["runs"]
                if row["run_id"] == run_id
            ]
            code, served = _get(f"http://127.0.0.1:{port}/runs/{run_id}")
            assert code == 200
            code, served_report = _get(f"http://127.0.0.1:{port}/runs/{run_id}/report")
            assert code == 200
            with open_readonly(store) as reader:
                nodes = load_graph(reader, run_id).nodes
                graph = load_graph(reader, run_id).spend
                (summary,) = [one for one in run_lines(reader, [run_id]) if one.run_id == run_id]
            views = {
                "run_status": (status.own, status.with_children, status.child_runs),
                "runs show": (shown["own"], shown["with_children"], shown["child_runs"]),
                "runs list": (listed["own"], listed["with_children"], listed["child_runs"]),
                "report": (
                    report["spend"]["own"],
                    report["spend"]["with_children"],
                    report["spend"]["child_runs"],
                ),
                "GET /runs/<id>": (served["own"], served["with_children"], served["child_runs"]),
                "GET /runs/<id>/report": (
                    served_report["spend"]["own"],
                    served_report["spend"]["with_children"],
                    served_report["spend"]["child_runs"],
                ),
                "run page": (graph.own, graph.with_children, graph.child_runs),
                "run list page": (
                    summary.totals.own,
                    summary.totals.with_children,
                    summary.totals.child_runs,
                ),
            }
            for name, (mine, everyone, count) in views.items():
                assert {
                    "own": _pair(mine),
                    "with_children": _pair(everyone),
                    "child_runs": count,
                } == expected, name

            # The older fields keep their meaning: the ledger's view for run_status and
            # GET /runs/<id> (a root counts its child runs, a child only itself), the run's
            # own rows everywhere else.
            counted = expected["with_children"] if run_id == parent else expected["own"]
            assert round(status.settled_usd, 6) == counted[0]
            # Reserved spend counts a reservation while its lease is live, in every view;
            # run_status counts a root's child runs, the others the run's own rows. GET
            # /runs/<id> has no reserved field; its charged_usd is checked below.
            held = round(counted[1] - counted[0], 6)
            mine = round(expected["own"][1] - expected["own"][0], 6)
            reserved = {
                "run_status": status.reserved_usd,
                "runs show": shown["reserved_usd"],
                "runs list": listed["reserved_usd"],
                "report": report["spend"]["reserved_usd"],
                "GET /runs/<id>/report": served_report["spend"]["reserved_usd"],
                "run page": graph.reserved_usd,
                "run list page": summary.reserved_usd,
            }
            assert {name: round(value, 6) for name, value in reserved.items()} == {
                name: held if name == "run_status" else mine for name in reserved
            }
            assert round(status.charged_usd, 6) == round(served["charged_usd"], 6) == counted[1]
            assert round(shown["settled_usd"], 6) == round(listed["settled_usd"], 6)
            assert round(report["spend"]["settled_usd"], 6) == expected["own"][0]
            assert round(shown["settled_usd"], 6) == expected["own"][0]

            # Every text view labels the two totals alike, only for a run with child runs.
            texts = {
                "runs show": _text(["show", run_id, "--store", store], capsys),
                "runs list": _text(["list", "--store", store], capsys),
                "report": render_report(report),
                "run page": render_page(RunPage(), _graph(store, run_id)),
            }
            n = expected["child_runs"]
            label = f"with {n} child run{'' if n == 1 else 's'}"
            # Every view prints dollars as the dashboard does (``keel._money.usd``).
            words = f"{usd(expected['own'][1])} own, {usd(expected['with_children'][1])} {label}"
            for name, text in texts.items():
                if name == "runs list":
                    (text,) = [line for line in text.splitlines() if line.startswith(run_id + "  ")]
                assert (words in text) == bool(n), name
                assert (" own, $" in text) == bool(n), name
            held_words = {
                "runs show": f"spend reserved {usd(mine)} ",
                "report": f"{usd(mine)} reserved",
                "run page": f"held for calls in flight {usd(mine)}",
            }
            for name, words in held_words.items():
                assert words in texts[name], name
            # The run page lists the expired reservation apart, and its total leaves it out.
            gone = [node for node in nodes if node.kind == "spend" and node.status == "expired"]
            assert [node.detail.endswith(", expired, not counted") for node in gone] == (
                [True] if run_id in expired else []
            )
            assert round(nodes[0].cost_usd or 0.0, 6) == expected["own"][1]
    finally:
        service.stop()


def _text(args: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    capsys.readouterr()
    assert runs_main(args) == 0
    return capsys.readouterr().out


def _graph(store: str, run_id: str) -> Any:
    with open_readonly(store) as reader:
        return load_graph(reader, run_id)
