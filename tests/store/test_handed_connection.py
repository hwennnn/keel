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
from keel.store.readonly import open_readonly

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


def test_a_transaction_of_another_thread_is_seen_while_its_statements_run(
    pg_db: str, mine: Any
) -> None:
    began, stop = threading.Event(), threading.Event()

    def busy() -> None:
        mine.execute("BEGIN")
        mine.execute("INSERT INTO public.mine VALUES (14)")
        began.set()
        while not stop.is_set():
            mine.execute("SELECT pg_sleep(0.05)")
        mine.execute("ROLLBACK")

    with Store(pg_db, connection=mine) as store:
        thread = threading.Thread(target=busy)
        thread.start()
        try:
            assert began.wait(10)
            for _ in range(10):
                with pytest.raises(RuntimeError, match=THEIRS):
                    _write(store)
                # So that the next one meets a statement of theirs.
                time.sleep(0.01)
        finally:
            stop.set()
            thread.join(10)
        assert _stored(pg_db) == []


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


def _job(dsn: str, conn: Any, send: Callable[[], Any], **options: Any) -> Any:
    """A run of one tool step on ``conn``, or of one model step with ``model=``."""

    tool = "model" not in options
    given: dict[str, Any] = {
        "steps": (Step("send", tool="send", system="crm"),) if tool else (Step("send"),),
        "tools": (Tool("send", send),) if tool else (),
        "model": lambda step: "unused",
        "tool_allow": {"crm"},
        "run_id": "r-tool",
        "store": dsn,
    }
    return run(name="notify", goal="g", connection=conn, **(given | options))


def _sleeps(mine: Any) -> list[int]:
    with pytest.raises(KeyError), mine.transaction():
        mine.execute("INSERT INTO public.mine VALUES (6)")
        time.sleep(1.2)
        raise KeyError("undo")
    return []


def _sends_statements(mine: Any) -> list[int]:
    with pytest.raises(KeyError), mine.transaction():
        mine.execute("INSERT INTO public.mine VALUES (6)")
        until = time.monotonic() + 1.2
        while time.monotonic() < until:
            mine.execute("SELECT pg_sleep(0.02)")
        raise KeyError("undo")
    return []


def _many_transactions(mine: Any) -> list[int]:
    kept, number, until = [], 0, time.monotonic() + 1.2
    while time.monotonic() < until:
        number += 1
        try:
            with mine.transaction():
                mine.execute("INSERT INTO public.mine VALUES (%s)", (number,))
                if number % 2:
                    raise KeyError("undo")
                kept.append(number)
        except KeyError:
            pass
    return kept


@pytest.mark.parametrize("kind", ["tool", "model"])
@pytest.mark.parametrize("work", [_sleeps, _sends_statements, _many_transactions])
def test_a_renewal_leaves_the_transactions_of_a_step_alone(
    pg_db: str, mine: Any, work: Callable[[Any], list[int]], kind: str
) -> None:
    # Each lasts four leases, so the step's lease or the call's hold is renewed a dozen times.
    kept: list[int] = []
    held: list[int] = []

    def body(*_: Any) -> str:
        kept.extend(work(mine))
        held.extend(row[0] for row in mine.execute(HELD))
        return "sent"

    options = {"model": body} if kind == "model" else {}
    assert _job(pg_db, mine, body, lease_seconds=0.3, **options).status == "done"
    assert _stored(pg_db) == kept
    # And it was renewed: the lease still had time left at the end.
    assert held == [1]


# How many leases of a running step have time left.
HELD = (
    "SELECT (SELECT count(*) FROM keel.idempotency WHERE status = 'in_progress' "
    "AND key LIKE '%:send' AND lease_expires_at::timestamptz > clock_timestamp()) + "
    "(SELECT count(*) FROM keel.spend WHERE status = 'reserved' "
    "AND lease_expires_at::float8 > extract(epoch FROM clock_timestamp()))"
)


def _elsewhere(dsn: str, name: str) -> str:
    """``dsn`` for another database: one that is not there, or one with a store of its own."""

    url = f"{dsn.rpartition('/')[0]}/{name}"
    if name == "postgres":
        Store(url, schema=THERE).close()
    return url


THERE = f"keel_{uuid.uuid4().hex[:12]}"


@pytest.fixture
def there() -> Iterator[None]:
    yield
    import psycopg

    from postgres_dsn import require_postgres

    with psycopg.connect(require_postgres(), autocommit=True) as admin:
        admin.execute(f'DROP SCHEMA IF EXISTS "{THERE}" CASCADE')


@pytest.mark.parametrize(
    "name, said", [("not_there", "does not exist"), ("postgres", "another database")]
)
@pytest.mark.usefixtures("there")
def test_a_renewal_that_cannot_open_its_own_connection_leaves_yours_alone(
    pg_db: str, mine: Any, name: str, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    url = _elsewhere(pg_db, name)
    with (
        Store(url, connection=mine, schema=THERE) as store,
        SpendLedger(url, connection=mine, schema=THERE) as ledger,
    ):
        row = _reserve(ledger, "r:s")
        before = mine.execute(f'SELECT lease_expires_at FROM "{THERE}".spend').fetchone()
        for renew in (store.beside, lambda: ledger.renew_holds([(row, "t")], 600.0)):
            caplog.clear()
            for _ in range(2):
                # An error, not "the row is no longer yours", which would drop a paid reply.
                with pytest.raises(Exception, match=said):
                    renew()
            (told,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
            assert "never over the connection you gave it" in told
        after = mine.execute(f'SELECT lease_expires_at FROM "{THERE}".spend').fetchone()
        assert after == before


def test_a_run_whose_url_does_not_open_calls_no_tool(pg_db: str, mine: Any) -> None:
    called: list[int] = []
    with pytest.raises(Exception, match="does not exist"):
        _job(_elsewhere(pg_db, "not_there"), mine, lambda: called.append(1))
    assert called == []


def test_an_open_on_the_connection_does_not_store_half_of_another_threads_write(
    pg_db: str, mine: Any
) -> None:
    said: list[str] = []
    stop = threading.Event()
    with Store(pg_db, connection=mine) as store:

        def undo() -> None:
            while not stop.is_set():
                try:
                    with store.transaction() as conn:
                        conn.execute("INSERT INTO public.mine VALUES (7)")
                        conn.execute("INSERT INTO public.mine VALUES (8)")
                        raise KeyError("undo both")
                except KeyError:
                    pass
                except Exception as err:
                    said.append(str(err))

        thread = threading.Thread(target=undo)
        thread.start()
        try:
            until = time.monotonic() + 2
            while time.monotonic() < until:
                Store(pg_db, connection=mine).close()
        finally:
            stop.set()
            thread.join(10)
    assert said == []
    assert _stored(pg_db) == []


@pytest.mark.parametrize("which", list(CALLS))
def test_a_write_inside_another_stores_transaction_is_refused(
    pg_db: str, mine: Any, which: str
) -> None:
    opens, call = CALLS[which]
    with Store(pg_db, connection=mine) as store, opens(pg_db, connection=mine) as other:
        with pytest.raises(RuntimeError, match="half of that one"), store.transaction() as conn:
            conn.execute("INSERT INTO public.mine VALUES (9)")
            call(other)
        assert _stored(pg_db) == []
        # Caught inside, the outer one goes on whole.
        with store.transaction() as conn:
            conn.execute("INSERT INTO public.mine VALUES (10)")
            with pytest.raises(RuntimeError, match="half of that one"):
                call(other)
            assert _stored(pg_db) == []
            conn.execute("INSERT INTO public.mine VALUES (11)")
        assert _stored(pg_db) == [10, 11]
        call(other)


@pytest.mark.parametrize("ends", ["returns", "raises", "interrupted"])
def test_a_tool_that_leaves_its_transaction_open(pg_db: str, mine: Any, ends: str) -> None:
    calls: list[int] = []

    def send() -> dict[str, bool]:
        calls.append(1)
        if len(calls) == 1:
            mine.execute("BEGIN")
            mine.execute("INSERT INTO public.mine VALUES (12)")
            if ends == "raises":
                raise ValueError("the mail server said no")
            if ends == "interrupted":
                raise KeyboardInterrupt
        return {"sent": True}

    if ends == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            _job(pg_db, mine, send)
    else:
        with pytest.raises(RuntimeError, match="tool of step 'send' ran and left a tr") as caught:
            _job(pg_db, mine, send)
        assert isinstance(caught.value.__cause__, ValueError) == (ends == "raises")
        with open_readonly(pg_db) as store:
            spans = store.fetchall("SELECT status FROM spans ORDER BY status")
        assert [row["status"] for row in spans] == ["error", "error"]
    # Still theirs to end, and the step is not held for the rest of its 30 seconds.
    assert _stored(pg_db) == []
    mine.execute("ROLLBACK")
    assert _job(pg_db, mine, send).status == "done"
    assert calls == [1, 1]


class _Slots:
    """A proxy, as a tracing library makes, that nothing can hold weakly."""

    __slots__ = ("raw",)

    def __init__(self, raw: Any) -> None:
        object.__setattr__(self, "raw", raw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.raw, name, value)

    def __eq__(self, other: object) -> bool:
        return self is other


def test_a_connection_that_has_no_hash_and_no_weak_reference(pg_db: str, mine: Any) -> None:
    given = _Slots(mine)
    with pytest.raises(TypeError):
        hash(given)
    # Two proxies of one connection share its turn.
    with Store(pg_db, connection=given) as store, Store(pg_db, connection=mine) as other:
        _write(store)
        with pytest.raises(RuntimeError, match="half of that one"), store.transaction():
            _write(other)


@pytest.mark.parametrize("command", ["COMMIT", "ROLLBACK"])
def test_ctrl_c_at_the_end_of_a_write_frees_the_connection(
    pg_db: str, mine: Any, command: str
) -> None:
    class Interrupted(_Slots):
        __slots__ = ()

        def execute(self, sql: Any, *args: Any, **options: Any) -> Any:
            if sql == command and armed:
                armed.clear()
                raise KeyboardInterrupt
            return self.raw.execute(sql, *args, **options)

    armed: list[int] = []
    given = Interrupted(mine)
    with Store(pg_db, connection=given) as store, SpendLedger(pg_db, connection=mine) as ledger:
        armed.append(1)
        with pytest.raises((KeyboardInterrupt, KeyError)), store.transaction() as conn:
            conn.execute("INSERT INTO public.mine VALUES (13)")
            if command == "ROLLBACK":
                raise KeyError("undo")
        assert armed == []
        assert mine.info.transaction_status.name == "IDLE"
        free: list[int] = []
        thread = threading.Thread(target=lambda: free.append(_reserve(ledger)))
        thread.start()
        thread.join(5)
        assert free
        _write(store)
    assert _stored(pg_db) == []
