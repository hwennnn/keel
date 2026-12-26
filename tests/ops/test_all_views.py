"""``all_views`` reads every run at once and gives each the view ``view_run`` gives it."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from keel import RunSuspended, Step, list_runs, run
from keel import signal as send_signal
from keel.ops.actions import cancel_run
from keel.ops.all_views import all_views, views_of
from keel.ops.overview import brief_lines, run_lines
from keel.ops.pause import pause_run
from keel.ops.readmodel import all_run_ids, run_money, run_outcome, waiting_on_listed
from keel.ops.tick import ready_runs
from keel.runtime.control import stored_task, view_run
from keel.runtime.status import run_spend
from keel.store.db import Store
from keel.store.readonly import open_readonly
from keel.store.types import Conn
from keel.testing import fake_clock

NOON = datetime(2026, 3, 2, 12, tzinfo=UTC)
SOON = (NOON + timedelta(minutes=5)).isoformat()
PAST = (NOON - timedelta(minutes=5)).isoformat()


def _broken(step: object) -> str:
    raise RuntimeError("the model is down")


def _seed(store: str, schema: str | None) -> None:
    """One run of each shape: made by ``run()`` where it can be, else by its rows."""

    def start(run_id: str, *steps: Step, model: object = lambda step: "ok", **more: object) -> None:
        try:
            run(
                name="follow_up",
                goal=f"Write to {run_id}",
                steps=steps or (Step("draft"),),
                model=model,  # type: ignore[arg-type]
                call_cost=0.01,
                store=store,
                schema=schema,
                run_id=run_id,
                input={"customer": run_id},
                **{"tenant_id": "acme", **more},  # type: ignore[arg-type]
            )
        except (RunSuspended, RuntimeError):
            pass

    asks = (Step("draft"), Step("review", approval=True))
    start("Upper")
    start("done-1")
    start("done_2", tenant_id="")
    start("asks", *asks)
    start("answered", Step("draft"), Step("reply", wait=True))
    send_signal(store, "answered", "reply", "yes", schema=schema)
    start("fails", model=_broken)
    start("paused", *asks)
    pause_run(store, "paused", by="ops", schema=schema)
    start("tenant-paused", *asks, tenant_id="bolt")
    pause_run(store, tenant="bolt", by="ops", schema=schema)
    start("cancelled", *asks)
    cancel_run(store, "cancelled", by="ops", schema=schema)
    # Stored ahead of its run, so there is no run yet.
    send_signal(store, "early", "reply", "yes", schema=schema)

    marks: list[tuple[str, str, str | None, str]] = [
        ("works:step:0", "in_progress", None, SOON),
        ("died:step:0", "in_progress", None, PAST),
        # Only looks like a run's own mark: the body is a step's result.
        ("nested:step:0:failed", "completed", json.dumps({"error": "x", "resume": True}), PAST),
        ("no colon", "completed", None, PAST),
        ("keel|other:thing", "completed", None, PAST),
    ]
    spans = [("only-span:run", "only-span", "ok"), ("open-span:run", "open-span", "")]
    spend: list[tuple[str, str, str, str | None]] = [
        ("only-spend", "fake", "settled", None),
        ("holds", "fake", "reserved", str((NOON + timedelta(minutes=5)).timestamp())),
        ("held-once", "fake", "reserved", str((NOON - timedelta(minutes=5)).timestamp())),
    ]
    with closing(Store(store, schema=schema)) as opened, opened.transaction() as conn:
        for key, status, result, lease in marks:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, 't', ?, ?, ?)",
                (key, status, result, lease),
            )
        for span, trace, status in spans:
            conn.execute(
                "INSERT INTO spans(span_id, trace_id, parent_id, kind, name, status, detail, "
                "ordinal, started_ns, ended_ns) VALUES (?, ?, '', 'run', 'goal', ?, '', 0, 1, 2)",
                (span, trace, status),
            )
        for run_id, provider, status, until in spend:
            conn.execute(
                "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
                "cost_usd, status, lease_expires_at) VALUES (?, ?, ?, 'm', 1, 1, 0.01, ?, ?)",
                (PAST, run_id, provider, status, until),
            )


@pytest.fixture
def shapes(layout: tuple[str, str | None]) -> Iterator[tuple[str, str | None]]:
    store, schema = layout
    with fake_clock(NOON):
        _seed(store, schema)
        yield store, schema


def test_every_run_has_the_view_it_has_when_read_alone(shapes: tuple[str, str | None]) -> None:
    store, schema = shapes
    with open_readonly(store, schema=schema) as reader:
        found = all_views(reader)
        ids = all_run_ids(reader)
        alone = {run_id: (view_run(reader, run_id), stored_task(reader, run_id)) for run_id in ids}
    assert {run_id: (one.view, one.task) for run_id, one in found.items()} == alone
    assert {"works", "died", "only-span", "only-spend", "holds", "nested"} <= set(found)
    assert not {"early", "no colon", "keel|other"} & set(found)
    # Enough shapes to tell the rules apart.
    assert {one.view.status for one in found.values()} >= {
        "done",
        "waiting",
        "failed",
        "running",
        "cancelled",
        None,
    }
    assert found["asks"].waits["asks:wait:review:0"]["approval"]
    assert found["tenant-paused"].view.paused and found["paused"].view.paused


def _mark(conn: Conn, key: str, body: dict[str, object]) -> None:
    conn.execute(
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES (?, 't', 'completed', ?, ?)",
        (key, json.dumps(body), PAST),
    )


def test_a_line_read_with_others_is_the_line_read_alone(
    shapes: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_lines`` reads a hundred runs together, and says of each what the readers of one
    run say, a run with child runs too."""

    store, schema = shapes
    with closing(Store(store, schema=schema)) as opened, opened.transaction() as conn:
        for child, parent in (("done_2", "done-1"), ("holds", "done_2")):
            conn.execute(
                "INSERT INTO run_parent(run_id, parent_run_id) VALUES (?, ?)", (child, parent)
            )
        # ``run()`` gave "nested" no cap, which stands over that of a plain wrapper.
        for key, cap in (("nested:spend_cap", {}), ("nested:wrapped_cap", {"cap": 2.0})):
            _mark(conn, key, cap)
        _mark(conn, "died:wrapped_cap", {"cap": 3.0})
        # Its step's lease ran out, and a call it reserved money for is still under way.
        conn.execute(
            "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
            "cost_usd, status, lease_expires_at) "
            "VALUES (?, 'died', 'fake', 'm', 1, 1, 0.01, 'reserved', ?)",
            (PAST, str((NOON + timedelta(minutes=5)).timestamp())),
        )
    with open_readonly(store, schema=schema) as reader:
        ids = all_run_ids(reader)
        everything = all_views(reader)
        for some in (ids[::2], ids[1::2]):
            assert views_of(reader, some) == {run: everything[run] for run in some}
        assert everything["died"].view.status == "running"
        assert views_of(reader, []) == {} and views_of(reader, ["gone"])["gone"].view.status is None
        lines = run_lines(reader, [*ids, "gone"])
        for run_id, line in zip([*ids, "gone"], lines, strict=True):
            money, status = run_money(reader, run_id), run_outcome(reader, run_id)
            task = stored_task(reader, run_id)
            assert (line.run_id, line.status) == (run_id, status.status or "")
            assert (line.task, line.tenant, line.input) == (
                task["name"],
                task["tenant"],
                task["input"],
            )
            assert (line.reserved_usd, line.settled_usd, line.spend_cap) == money
            assert line.totals == run_spend(reader, run_id)[1]
            assert line.waiting_on == waiting_on_listed(reader, run_id)
            assert line.paused == view_run(reader, run_id).paused
        found = {line.run_id: line for line in lines}
        assert (found["nested"].spend_cap, found["died"].spend_cap) == (None, 3.0)
        assert found["done-1"].totals.child_runs == 2 and found["asks"].waiting_on is not None
        monkeypatch.setattr("keel.ops.overview._TOGETHER", 1)
        assert run_lines(reader, [*ids, "gone"]) == lines
        # One asked for twice is there twice.
        assert run_lines(reader, ["asks", "asks"]) == [found["asks"]] * 2


def test_runs_come_in_id_order_whatever_the_database_sorts_by(
    shapes: tuple[str, str | None],
) -> None:
    store, schema = shapes
    listed = [row["run_id"] for row in list_runs(store, schema=schema)]
    assert listed == sorted(listed) and listed[0] == "Upper"


def test_a_brief_line_says_of_each_run_what_a_full_one_says(
    shapes: tuple[str, str | None],
) -> None:
    store, schema = shapes
    with open_readonly(store, schema=schema) as reader:
        brief, full = brief_lines(reader), run_lines(reader)
    for name in ("run_id", "status", "task", "tenant", "paused", "ready", "stopped_by_cap"):
        assert [getattr(line, name) for line in brief] == [getattr(line, name) for line in full]


def test_the_runs_tick_would_start_are_the_ready_ones(shapes: tuple[str, str | None]) -> None:
    store, schema = shapes
    with open_readonly(store, schema=schema) as reader:
        ready = [run_id for run_id in all_run_ids(reader) if view_run(reader, run_id).ready]
    assert sorted(ready) == [run_id for run_id, _name in ready_runs(store, schema=schema)]
    assert "answered" in ready


def test_a_store_with_no_tables_has_no_runs(tmp_path: Path) -> None:
    path = str(tmp_path / "empty.sqlite")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE other (x)")
    with open_readonly(path) as reader:
        assert all_views(reader) == {}
