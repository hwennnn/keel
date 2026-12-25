"""Every way to look at a pruned run says that it was pruned, and when."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.serve_support import _exchange, _get, _served
from tests.support import store_case

from keel import Step, UnknownRun, label, run, run_report, run_status, signal
from keel.ops.cli import main as keel_main
from keel.ops.prune import prune_runs
from keel.runtime.keys import pruned_key
from keel.store.db import Store


def _pruned(tmp_path: Path, backend: str) -> tuple[str, str, datetime]:
    store, run_id = store_case(tmp_path, backend, "gone")
    run(
        name="t",
        goal="g",
        steps=[Step("one")],
        model=lambda _: "x",
        call_cost=0,
        store=store,
        run_id=run_id,
    )
    began = datetime.now(UTC)
    later = began + timedelta(seconds=5)
    assert run_id in prune_runs(store, older_than=timedelta(seconds=1), now=later).runs
    now = run_status(store, run_id).pruned_at
    assert now is not None
    assert now.utcoffset() == timedelta(0)
    # The store's clock says when, and Postgres has its own.
    assert abs(now - began) < timedelta(minutes=1)
    return store, run_id, now


def test_run_status_says_when_a_run_was_pruned(tmp_path: Path, backend: str) -> None:
    store, run_id, now = _pruned(tmp_path, backend)
    status = run_status(store, run_id)
    assert (status.status, status.pruned_at) == (None, now)
    never = run_status(store, "never-ran")
    assert (never.status, never.pruned_at) == (None, None)
    # A signal that comes late changes nothing.
    signal(store, run_id, "late", {})
    assert run_status(store, run_id).pruned_at == now


def test_a_run_in_the_store_has_no_pruned_at(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "kept")
    run(
        name="t",
        goal="g",
        steps=[Step("one")],
        model=lambda _: "x",
        call_cost=0,
        store=store,
        run_id=run_id,
    )
    assert run_status(store, run_id).pruned_at is None


def test_a_tombstone_nobody_can_read_is_no_date(tmp_path: Path) -> None:
    store, run_id, _now = _pruned(tmp_path, "sqlite")
    for body in ("not json", "[]", '{"pruned_at": 5}', '{"pruned_at": "soon"}'):
        with Store(store, policy=None) as db, db.transaction() as conn:
            conn.execute(
                "UPDATE idempotency SET result = ? WHERE key = ?", (body, pruned_key(run_id))
            )
        assert run_status(store, run_id).pruned_at is None
        with pytest.raises(UnknownRun, match="was pruned; its steps"):
            run_report(store, run_id)


def test_the_report_and_a_label_name_the_date(tmp_path: Path, backend: str) -> None:
    store, run_id, now = _pruned(tmp_path, backend)
    said = f"run {run_id} was pruned on {now.date()}"
    for call in (
        lambda: run_report(store, run_id),
        lambda: label(store, run_id, "hit", by="ana"),
        lambda: label(store, run_id, "hit", by="ana", step="one"),
    ):
        with pytest.raises(UnknownRun, match=said) as caught:
            call()
        assert caught.value.pruned_at == now
    with pytest.raises(UnknownRun, match="is not in this store") as caught:
        run_report(store, "never-ran")
    assert caught.value.pruned_at is None


@pytest.mark.parametrize("command", ["show", "report", "approve"])
def test_the_command_line_says_it(
    tmp_path: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id, now = _pruned(tmp_path, "sqlite")
    more = ["one", "--by", "ana"] if command == "approve" else []
    assert keel_main([command, run_id, *more, "--store", store]) == 1
    assert f"run {run_id} was pruned on {now.date()}" in capsys.readouterr().err
    assert keel_main([command, "never-ran", *more, "--store", store]) == 1
    assert "no such run: never-ran" in capsys.readouterr().err
    if command == "show":
        assert keel_main([command, run_id, "--json", "--store", store]) == 1
        body = json.loads(capsys.readouterr().out)
        assert body["pruned_at"] == now.isoformat()
        assert "was pruned on" in body["detail"]


def test_serve_and_the_run_page_say_it(tmp_path: Path, backend: str) -> None:
    store, run_id, now = _pruned(tmp_path, backend)
    with _served(store) as (_service, base):
        for path in ("", "/report", "/trace", "/cursor"):
            code, body = _get(f"{base}/runs/{run_id}{path}")
            assert (code, body["error"]) == (404, "not found"), path
            assert body["pruned_at"] == now.isoformat(), path
            assert f"was pruned on {now.date()}" in body["detail"], path
            assert _get(f"{base}/runs/never-ran{path}") == (404, {"error": "not found"})
        page = _page(f"{base}/ui/runs/{run_id}")
        assert "This run was pruned" in page
        assert now.strftime("%Y-%m-%d") in page
        assert "No such run." not in page
        assert "No such run." in _page(f"{base}/ui/runs/never-ran")


def _page(url: str) -> str:
    code, body, _headers = _exchange(url)
    assert code == 404
    return body.decode()
