"""A store with no Keel tables holds no run, and neither a read nor a decision makes any.

That is a wrong ``schema=`` on Postgres, and an empty file on SQLite.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.support import store_case

from keel import (
    Step,
    UnknownRun,
    UnknownStore,
    approve,
    cancel_run,
    deny,
    label,
    pause_run,
    resume_run,
    retry_from,
    run,
    run_report,
    signal,
)
from keel.ops.cli import main as keel_main
from keel.runtime.run import check_store


def _tables(store: str, schema: str | None) -> list:
    if schema is None:
        with contextlib.closing(sqlite3.connect(store)) as db:
            return db.execute("SELECT name FROM sqlite_master").fetchall()
    import psycopg

    with psycopg.connect(store) as conn:
        found = "SELECT nspname FROM pg_namespace WHERE nspname = %s"
        return conn.execute(found, (schema,)).fetchall()


def test_a_store_with_no_keel_tables_holds_no_run_and_gets_none(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "bare")
    schema = None
    if backend == "postgres":
        # The run is there, in the default schema.
        run(
            name="t",
            goal="g",
            steps=[Step("review", approval=True)],
            store=store,
            run_id=run_id,
        )
        schema = "nope_" + run_id.rsplit("-", 1)[1]
    else:
        Path(store).touch()
    with pytest.raises(UnknownRun, match="is not in this store"):
        run_report(store, run_id, schema=schema)
    named = ["--store", store, *(["--schema", schema] if schema else [])]
    for command in ("show", "report"):
        assert keel_main([command, run_id, *named]) == 1
        assert "no such run" in capsys.readouterr().err
    for decide in (approve, deny):
        with pytest.raises(UnknownStore, match=schema or "bare"):
            decide(store, run_id, "review", by="ana", request="x", note="n", schema=schema)
    for command in ("approve", "deny"):
        asked = [run_id, "review", "--by", "ana", "--request", "x", "--note", "n"]
        assert keel_main([command, *asked, *named]) == 1
        assert "no Keel tables in" in capsys.readouterr().err
    assert _tables(store, schema) == []


def _signal(store: str, run_id: str, *, by: str, schema: str | None) -> None:
    signal(store, run_id, "shipped", {}, schema=schema)


def _retry(store: str, run_id: str, *, by: str, schema: str | None) -> None:
    retry_from(store, run_id, "review", by=by, schema=schema)


def _label(store: str, run_id: str, *, by: str, schema: str | None) -> None:
    label(store, run_id, "hit", by=by, schema=schema)


@pytest.mark.parametrize("act", [cancel_run, _retry, pause_run, resume_run, _label, _signal])
def test_an_action_on_a_store_with_no_keel_tables_makes_none(
    tmp_path: Path, backend: str, act: Callable[..., Any]
) -> None:
    store, run_id = store_case(tmp_path, backend, "bare")
    schema = "nope_" + run_id.rsplit("-", 1)[1] if backend == "postgres" else None
    Path(store).touch() if schema is None else None
    if act is _signal and schema is None:
        # A signal may come before the first run, so it creates the store, as a run does.
        act(store, run_id, by="ana", schema=schema)
        assert _tables(store, schema)
        return
    with pytest.raises(UnknownStore, match=schema or "bare"):
        act(store, run_id, by="ana", schema=schema)
    assert _tables(store, schema) == []


@pytest.mark.parametrize("act", [cancel_run, _retry, _label])
def test_an_action_on_a_store_whose_list_of_versions_is_empty_makes_no_tables(
    tmp_path: Path, act: Callable[..., Any]
) -> None:
    store = str(tmp_path / "bare.sqlite")
    with contextlib.closing(sqlite3.connect(store)) as db:
        db.execute("CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, applied_at TEXT)")
    with pytest.raises(UnknownStore, match="bare"):
        act(store, "r", by="ana", schema=None)
    assert [row[0] for row in _tables(store, None)] == ["schema_migrations"]


def test_a_store_that_another_start_makes_at_this_moment_is_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file comes between any two looks at it."""

    store = tmp_path / "new.sqlite"
    real = os.stat

    def then_made(path: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return real(path, *args, **kwargs)
        finally:
            if str(path) == str(store):
                store.touch()

    monkeypatch.setattr(os, "stat", then_made)
    assert check_store(str(store)) == str(store)
    assert store.exists()
