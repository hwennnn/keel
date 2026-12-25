"""A statement that fails in a Postgres transaction is undone alone, back to a savepoint that is set
together with the message before it."""

import os
import random
import signal
import threading

import pytest
from tests.store.test_catalog_migrate import _pg, pg_db  # noqa: F401

from keel.store.db import Store
from keel.store.pgconn import PgWriteLost
from keel.store.types import Conn

psycopg = pytest.importorskip("psycopg")

_ADD = "INSERT INTO run_parent(run_id, parent_run_id) VALUES (?, ?)"


def _runs(store: Store) -> list[str]:
    with store.transaction() as conn:
        return _runs_in(conn)


def _runs_in(conn: Conn) -> list[str]:
    rows = conn.execute("SELECT run_id FROM run_parent ORDER BY run_id").fetchall()
    return [str(row["run_id"]) for row in rows]


@pytest.mark.parametrize("before", range(9))
def test_a_refused_statement_leaves_the_transaction_as_it_was(
    pg_db: str,  # noqa: F811
    before: int,
) -> None:
    """Also past the fifth time, when the driver starts to send a prepared statement."""

    with Store(pg_db) as store:
        with store.transaction() as conn:
            for n in range(before):
                conn.execute(_ADD, (f"a{n}", "p"))
            for bad, error in (
                (("a", None), psycopg.errors.NotNullViolation),
                (("a", "p\0"), psycopg.DataError),
            ):
                with pytest.raises(error):
                    conn.execute(_ADD, bad)
            conn.execute(_ADD, ("b", "p"))
            with pytest.raises(psycopg.errors.UniqueViolation):
                conn.execute(_ADD, ("b", "p"))
            with pytest.raises(psycopg.errors.UndefinedTable):
                conn.execute("SELECT * FROM nowhere")
            changed = conn.execute("UPDATE run_parent SET parent_run_id = ?", ("q",))
            assert changed.rowcount == before + 1
            assert (
                conn.execute("SELECT COUNT(*) AS n FROM run_parent").fetchone()["n"] == before + 1
            )
        assert _runs(store) == [*(f"a{n}" for n in range(before)), "b"]


def test_a_serialization_error_reaches_the_caller_and_the_rest_is_stored(
    pg_db: str,  # noqa: F811
) -> None:
    """Keel asks for READ COMMITTED, where Postgres gives none for a row, so a block raises it."""

    with Store(pg_db) as store:
        with store.transaction() as conn:
            conn.execute(_ADD, ("a", "p"))
            with pytest.raises(psycopg.errors.SerializationFailure) as raised:
                conn.execute(
                    "DO $$ BEGIN DELETE FROM keel.run_parent; "
                    "RAISE EXCEPTION USING ERRCODE = '40001'; END $$"
                )
            assert raised.value.sqlstate == "40001"
            conn.execute(_ADD, ("b", "p"))
        assert _runs(store) == ["a", "b"]


def test_a_session_that_ends_in_the_middle_stores_nothing_and_says_so(
    pg_db: str,  # noqa: F811
) -> None:
    with Store(pg_db) as store:
        with pytest.raises(PgWriteLost), store.transaction() as conn:
            conn.execute(_ADD, ("a", "p"))
            conn.execute("SELECT pg_terminate_backend(pg_backend_pid())")
        with pytest.raises(PgWriteLost), store.transaction() as conn:
            conn.execute(_ADD, ("b", "p"))
            pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            with psycopg.connect(pg_db, autocommit=True) as admin:
                admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))
            conn.execute(_ADD, ("c", "p"))
        with store.transaction() as conn:
            conn.execute(_ADD, ("d", "p"))
        assert _runs(store) == ["d"]


def test_a_transaction_that_already_failed_says_that_and_not_that_a_savepoint_is_missing(
    pg_db: str,  # noqa: F811
) -> None:
    with Store(pg_db) as store:
        with pytest.raises(psycopg.errors.InFailedSqlTransaction), store.transaction() as conn:
            with pytest.raises(psycopg.errors.DivisionByZero):
                store._conn._conn.execute("SELECT 1 / 0")  # type: ignore[attr-defined]
            conn.execute(_ADD, ("a", "p"))
        with store.transaction() as conn:
            conn.execute(_ADD, ("b", "p"))
        assert _runs(store) == ["b"]


def test_a_statement_that_is_stopped_leaves_the_store_usable(
    pg_db: str,  # noqa: F811
) -> None:
    """Ctrl-C while the server works, and a statement the server gives up on."""

    # A shell starts a job in the background with Ctrl-C ignored.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    with Store(pg_db) as store:
        timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
        with pytest.raises(KeyboardInterrupt), store.transaction() as conn:
            conn.execute(_ADD, ("a", "p"))
            timer.start()
            conn.execute("SELECT pg_sleep(5)")
        signal.signal(signal.SIGINT, before)
        with store.transaction() as conn:
            conn.execute("SET LOCAL statement_timeout = 100")
            with pytest.raises(psycopg.errors.QueryCanceled):
                conn.execute("SELECT pg_sleep(5)")
            conn.execute(_ADD, ("b", "p"))
        assert _runs(store) == ["b"]


def test_two_commands_in_one_statement_and_a_callers_own_session(
    pg_db: str,  # noqa: F811
) -> None:
    Store(pg_db).close()
    with psycopg.connect(pg_db, autocommit=True) as mine, Store(pg_db, connection=mine) as store:
        with store.transaction() as conn:
            conn.execute(_ADD, ("a", "p"))
            conn.execute("SELECT 1; SELECT 2")
            with pytest.raises(psycopg.errors.DivisionByZero):
                conn.execute("DELETE FROM run_parent; SELECT 1 / 0")
        assert _runs(store) == ["a"]


@pytest.mark.parametrize("seed", range(4))
def test_only_the_statements_that_failed_are_undone(
    pg_db: str,  # noqa: F811
    seed: int,
) -> None:
    """Writes, reads and three kinds of failure in any order, against a plain set."""

    pick = random.Random(seed)
    kept: set[str] = set()
    with Store(pg_db) as store:
        with store.transaction() as conn:
            for _ in range(60):
                run = f"r{pick.randrange(12):02d}"
                kind = pick.choice(("add", "add", "remove", "read", "null", "lock"))
                if kind == "read":
                    assert _runs_in(conn) == sorted(kept)
                elif kind == "remove":
                    gone = conn.execute("DELETE FROM run_parent WHERE run_id = ?", (run,))
                    assert gone.rowcount == (run in kept)
                    kept.discard(run)
                elif kind == "add" and run not in kept:
                    conn.execute(_ADD, (run, "p"))
                    kept.add(run)
                else:
                    with pytest.raises(psycopg.Error):
                        if kind == "lock":
                            conn.execute("LOCK TABLE nowhere")
                        else:
                            conn.execute(_ADD, (run, "p" if kind == "add" else None))
        assert _runs(store) == sorted(kept)


def test_a_transaction_sends_one_savepoint_message_for_each_statement_after_the_first(
    pg_db: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counted, since each message is a round trip that the store's other writers wait for."""

    with Store(pg_db) as store:
        with store.transaction() as conn:
            conn.execute(_ADD, ("first", "p"))
        sent: list[str] = []
        real = psycopg.Connection.execute

        def execute(self, query, *args, **more):  # type: ignore[no-untyped-def]
            sent.append(str(query))
            return real(self, query, *args, **more)

        monkeypatch.setattr(psycopg.Connection, "execute", execute)
        with store.transaction() as conn:
            for n in range(5):
                conn.execute(_ADD, (f"a{n}", "p"))
    # BEGIN and COMMIT, the five statements, and four messages between them.
    assert len(sent) == 11, sent
