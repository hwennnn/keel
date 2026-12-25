"""A store with no Keel tables holds no run, and neither a read nor a decision makes any.

That is a wrong ``schema=`` on Postgres, and an empty file on SQLite.
"""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import pytest
from tests.support import store_case

from keel import Step, UnknownRun, UnknownStore, approve, deny, run, run_report
from keel.ops.cli import main as keel_main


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
