"""A Postgres connection the caller hands to Keel: their transactions stay theirs."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from keel import Step, Tool, run
from keel.spend.ledger import SpendLedger
from keel.store.db import Store

THEIRS = "in a transaction of yours"


def _reserve(ledger: SpendLedger, step: str | None = None) -> int:
    return ledger.reserve_within(
        account_cap=9.0,
        spend_cap=9.0,
        run_id="r",
        provider="p",
        model="m",
        input_tokens=1,
        output_tokens=1,
        cost_usd=1.0,
        step_key=step or f"r:{uuid.uuid4().hex}",
        owner_token="t",
        lease_seconds=60.0,
    )


def _write(store: Store) -> None:
    with store.transaction() as conn:
        conn.execute("UPDATE spend SET status = status WHERE 1 = 0")


CALLS: dict[str, tuple[Callable[..., Any], Callable[[Any], Any]]] = {
    "ledger": (SpendLedger, _reserve),
    "store": (Store, _write),
}


@pytest.fixture
def pg_db() -> Iterator[str]:
    """A database of its own, dropped afterwards."""

    psycopg = pytest.importorskip("psycopg")
    from postgres_dsn import require_postgres

    admin_dsn = require_postgres()
    name = f"keel_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
        yield f"{admin_dsn.rpartition('/')[0]}/{name}"
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(params=["read committed", "repeatable read"])
def mine(pg_db: str, request: pytest.FixtureRequest) -> Iterator[Any]:
    """The caller's connection, with a table of their own, under each isolation default."""

    import psycopg

    conn = psycopg.connect(pg_db, autocommit=True, connect_timeout=2)
    conn.execute(f"SET default_transaction_isolation = '{request.param}'")
    conn.execute("CREATE TABLE public.mine (n int)")
    yield conn
    conn.close()


def _stored(dsn: str) -> list[int]:
    import psycopg

    with psycopg.connect(dsn, connect_timeout=2) as other:
        return [row[0] for row in other.execute("SELECT n FROM public.mine ORDER BY n")]


@pytest.mark.parametrize("which", list(CALLS))
def test_a_keel_write_inside_the_callers_transaction_is_refused(
    pg_db: str, mine: Any, which: str
) -> None:
    opens, call = CALLS[which]
    with opens(pg_db, connection=mine) as keel:
        call(keel)
        for end, kept in (("ROLLBACK", []), ("COMMIT", [2])):
            mine.execute("BEGIN")
            mine.execute("INSERT INTO public.mine VALUES (2)")
            with pytest.raises(RuntimeError, match=THEIRS):
                call(keel)
            # Neither stored nor undone by Keel: the caller still decides.
            assert mine.info.transaction_status.name == "INTRANS"
            assert _stored(pg_db) == []
            mine.execute(end)
            assert _stored(pg_db) == kept
            call(keel)


def test_a_callers_failed_transaction_is_left_to_them(pg_db: str, mine: Any) -> None:
    with Store(pg_db, connection=mine) as store:
        mine.execute("BEGIN")
        with pytest.raises(Exception, match="nothing_here"):
            mine.execute("SELECT * FROM nothing_here")
        with pytest.raises(RuntimeError, match=THEIRS):
            _write(store)
        assert mine.info.transaction_status.name == "INERROR"
        mine.execute("ROLLBACK")
        _write(store)


def test_close_leaves_the_callers_transaction_open(
    pg_db: str, mine: Any, caplog: pytest.LogCaptureFixture
) -> None:
    store = Store(pg_db, connection=mine)
    mine.execute("BEGIN")
    mine.execute("INSERT INTO public.mine VALUES (3)")
    with caplog.at_level(logging.WARNING):
        store.close()
    assert "could not restore" in caplog.text
    mine.execute("COMMIT")
    assert _stored(pg_db) == [3]


def test_a_renewal_waits_for_keels_other_write_on_the_connection(pg_db: str, mine: Any) -> None:
    # As in a run given ``connection=``: a store and a ledger on one session, and a beat.
    renewed: list[Any] = []
    with Store(pg_db, connection=mine) as store, SpendLedger(pg_db, connection=mine) as ledger:
        row = _reserve(ledger, "r:s")
        inside = threading.Event()

        def beat() -> None:
            assert inside.wait(10)
            renewed.append(ledger.renew_holds([(row, "t")], 60.0))

        thread = threading.Thread(target=beat)
        thread.start()
        with pytest.raises(KeyError), store.transaction() as conn:
            conn.execute("INSERT INTO public.mine VALUES (4)")
            inside.set()
            thread.join(0.5)
            assert renewed == []
            conn.execute("INSERT INTO public.mine VALUES (5)")
            raise KeyError("undo both")
        thread.join(10)
    assert renewed == [{(row, "t")}]
    assert _stored(pg_db) == []


def test_a_renewal_does_not_store_what_a_tool_then_undoes(pg_db: str, mine: Any) -> None:
    def send() -> dict[str, bool]:
        with pytest.raises(KeyError), mine.transaction():
            mine.execute("INSERT INTO public.mine VALUES (6)")
            # Longer than the lease, so it is renewed meanwhile.
            time.sleep(1.6)
            raise KeyError("undo")
        return {"sent": False}

    done = run(
        name="notify",
        goal="g",
        steps=(Step("send", tool="send", system="crm"),),
        tools=(Tool("send", send),),
        store=pg_db,
        connection=mine,
        run_id="r-tool",
        model=lambda step: "unused",
        tool_allow={"crm"},
        lease_seconds=1.0,
    )
    assert done.status == "done"
    assert _stored(pg_db) == []
