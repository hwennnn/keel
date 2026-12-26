"""A Postgres connection the caller hands to Keel: their transactions stay theirs."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import timedelta
from typing import Any

import pytest

from keel import Step, Tool, run
from keel.errors import StoreUnavailable
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.idempotency import Idempotency
from keel.store.readonly import open_readonly
from keel.store.renewal import lock_wait_until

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


# Longer than a lease of a second, which leaves a busy machine time to open the connection beside.
WORK = 1.5


def _sleeps(mine: Any) -> list[int]:
    with pytest.raises(KeyError), mine.transaction():
        mine.execute("INSERT INTO public.mine VALUES (6)")
        time.sleep(WORK)
        raise KeyError("undo")
    return []


def _sends_statements(mine: Any) -> list[int]:
    with pytest.raises(KeyError), mine.transaction():
        mine.execute("INSERT INTO public.mine VALUES (6)")
        until = time.monotonic() + WORK
        while time.monotonic() < until:
            mine.execute("SELECT pg_sleep(0.02)")
        raise KeyError("undo")
    return []


def _many_transactions(mine: Any) -> list[int]:
    kept, number, until = [], 0, time.monotonic() + WORK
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
    # Each outlasts its lease, so the step's lease or the call's hold is renewed four times.
    kept: list[int] = []
    renewed: list[bool] = []

    def body(*_: Any) -> str:
        first = _deadline(mine)
        kept.extend(work(mine))
        renewed.append(_comes(lambda: _deadline(mine) > first))
        return "sent"

    options = {"model": body} if kind == "model" else {}
    assert _job(pg_db, mine, body, lease_seconds=1.0, **options).status == "done"
    assert _stored(pg_db) == kept
    # And it was renewed: its stored end moved on.
    assert renewed == [True]


def _comes(what: Callable[[], bool]) -> bool:
    until = time.monotonic() + 10
    while not what() and time.monotonic() < until:
        time.sleep(0.01)
    return what()


def _deadline(mine: Any) -> float:
    """When the lease of the running step ends, as epoch seconds: the step's or the call's."""

    ((at,),) = mine.execute(
        "SELECT greatest((SELECT max(extract(epoch FROM lease_expires_at::timestamptz)) "
        "FROM keel.idempotency WHERE status = 'in_progress' AND key LIKE '%:send'), "
        "(SELECT max(lease_expires_at::float8) FROM keel.spend WHERE status = 'reserved'))"
    )
    return float(at)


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
        store.lending(),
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


def _commits(mine: Any) -> None:
    mine.autocommit = False
    mine.execute("INSERT INTO public.mine VALUES (15)")
    mine.commit()


def _rolls_back(mine: Any) -> None:
    mine.autocommit = False
    mine.execute("INSERT INTO public.mine VALUES (15)")
    mine.rollback()


def _puts_back(mine: Any) -> None:
    _commits(mine)
    mine.autocommit = True


FIRST = Step("first", tool="first", system="crm")
SECOND = Step("second", tool="second", system="crm")


@pytest.mark.parametrize(
    "work, steps",
    [
        (_puts_back, (FIRST, SECOND)),
        (_commits, (FIRST, SECOND)),
        (_commits, (FIRST, Step("think"), SECOND)),
        (_rolls_back, (FIRST, SECOND)),
        (_commits, (FIRST,)),
    ],
    ids=["put back", "then a tool", "then a model step", "rolled back", "alone"],
)
def test_a_tool_that_turns_autocommit_off_and_ends_its_own_work(
    pg_db: str, mine: Any, work: Callable[[Any], None], steps: tuple[Step, ...]
) -> None:
    calls: list[str] = []

    def first() -> str:
        calls.append("first")
        work(mine)
        return "ok"

    def second() -> str:
        # As the first one left it: this one may count on it to undo.
        calls.append("second")
        assert mine.autocommit == (work is _puts_back)
        mine.execute("INSERT INTO public.mine VALUES (16)")
        mine.rollback()
        return "ok"

    tools = (Tool("first", first), Tool("second", second))
    for _ in range(3):
        assert _job(pg_db, mine, first, steps=steps, tools=tools).status == "done"
        assert mine.info.transaction_status.name == "IDLE" and mine.autocommit
    assert calls == ["first", "second"][: 1 + (SECOND in steps)]
    kept = [] if work is _rolls_back else [15]
    assert _stored(pg_db) == kept + ([16] if work is _puts_back else [])


def test_the_first_write_of_a_store_after_autocommit_was_turned_off(pg_db: str, mine: Any) -> None:
    # It asks the server which one it is before it begins, and that opens no transaction.
    with Store(pg_db, connection=mine) as store:
        mine.autocommit = False
        _write(store)
        assert mine.info.transaction_status.name == "IDLE" and not mine.autocommit


# The server's own workers, such as autovacuum, are listed with the database too.
SESSIONS = (
    "SELECT count(*) FROM pg_stat_activity "
    "WHERE datname = current_database() AND backend_type = 'client backend'"
)


def _sessions(conn: Any) -> int:
    return int(conn.execute(SESSIONS).fetchone()[0])


def _settles(conn: Any, count: int) -> bool:
    """Whether the database comes to ``count`` sessions: the server ends one a moment late."""

    until = time.monotonic() + 5
    while _sessions(conn) != count and time.monotonic() < until:
        time.sleep(0.01)
    return _sessions(conn) == count


def test_a_run_opens_one_session_beside_yours_and_only_while_a_step_is_long(
    pg_db: str, mine: Any
) -> None:
    seen: list[tuple[bool, bool]] = []

    def long(*_: Any) -> str:
        # None is left of the step before, and none is opened before a renewal is due.
        early = _settles(mine, 1)
        seen.append((early, _settles(mine, 2)))
        return "ok"

    steps = (FIRST, Step("think"), SECOND)
    tools = (Tool("first", long), Tool("second", long))
    done = _job(pg_db, mine, long, steps=steps, tools=tools, model=long, lease_seconds=5.0)
    assert done.status == "done"
    assert seen == [(True, True)] * 3
    assert _settles(mine, 1)


def test_steps_at_once_share_the_connection_beside_yours(pg_db: str, mine: Any) -> None:
    with Store(pg_db, connection=mine) as store:
        with store.lending():
            with store.lending():
                shared = store.beside()
            assert store.beside() is shared
            _write(shared)
            assert _settles(mine, 2)
        assert _settles(mine, 1)
        # A renewal that comes after its step opens nothing, by the store or by what it held.
        with pytest.raises(RuntimeError, match="is over"):
            store.beside()
        with pytest.raises(Exception, match="closed"):
            _write(shared)
        assert _settles(mine, 1)


def test_a_step_does_not_wait_long_for_a_renewal_that_hangs(pg_db: str, mine: Any) -> None:
    held, free = threading.Event(), threading.Event()
    with Store(pg_db, connection=mine) as store:
        with store.lending():
            beside = store.beside()

            def hangs() -> None:
                with beside._lock:
                    held.set()
                    free.wait(10)

            thread = threading.Thread(target=hangs)
            thread.start()
            assert held.wait(10)
            ended = time.monotonic()
        assert time.monotonic() - ended < 5
        free.set()
        thread.join(10)
        # The next step takes it over, and closes it.
        with store.lending():
            assert store.beside() is beside
        assert _settles(mine, 1)


class _Away:
    """A server that refuses the next ``away`` new connections."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import psycopg

        self.away, self.refused = 0, 0
        real = psycopg.connect

        def connect(dsn: str, **options: Any) -> Any:
            if self.away > 0:
                self.away -= 1
                self.refused += 1
                raise psycopg.OperationalError("connection refused")
            return real(dsn, **options)

        monkeypatch.setattr(psycopg, "connect", connect)


def _by_keel(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """What Keel logged. A telemetry exporter another test left in this process can log too."""

    return [record for record in caplog.records if record.name.split(".")[0] == "keel"]


def test_a_renewal_waits_for_a_server_that_is_away_within_its_lease(
    pg_db: str, mine: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    server = _Away(monkeypatch)
    held: list[int] = []

    def long() -> str:
        # Back at the fourth time the first renewal asks, long before the lease runs out.
        server.away = 3
        time.sleep(3.3)
        held.extend(row[0] for row in mine.execute(HELD))
        return "ok"

    assert _job(pg_db, mine, long, lease_seconds=3.0).status == "done"
    # The first renewal asked again until it was let in: the lease is live after 3.3 seconds.
    assert held == [1] and server.refused == 3 and _by_keel(caplog) == []


def test_a_renewal_does_not_wait_past_its_lease_nor_keep_a_step_or_a_store(
    pg_db: str, mine: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    Store(pg_db).close()
    server = _Away(monkeypatch)
    raised: list[tuple[BaseException, float]] = []

    def renew(seconds: float) -> None:
        began = time.monotonic()
        try:
            with lock_wait_until(began + seconds):
                store.beside()
        except Exception as err:
            raised.append((err, time.monotonic() - began))

    store = Store(pg_db, connection=mine)
    server.away = 10**6
    with store.lending():
        renew(0.5)
        ((err, waited),) = raised
        assert isinstance(err, StoreUnavailable) and waited < 2
        assert "could not open a connection of its own" in caplog.text
        raised.clear()
        thread = threading.Thread(target=renew, args=(30,))
        thread.start()
        time.sleep(0.1)
        ended = time.monotonic()
    store.close()
    assert time.monotonic() - ended < 5
    # The server comes back once nobody asks any more: nothing is left open.
    server.away = 0
    thread.join(10)
    ((err, _),) = raised
    assert "is over" in str(err)
    assert _settles(mine, 1)


def test_a_server_that_does_not_say_which_database_it_is_gets_one_warning(
    pg_db: str, mine: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from keel.store import pgconn

    # As for a role that may not call pg_control_system().
    monkeypatch.setattr(pgconn, "_HOME", "SELECT not_allowed()")

    def long(*_: Any) -> str:
        # Until a renewal has asked which database it is.
        assert _comes(lambda: any(r.levelname == "WARNING" for r in caplog.records))
        return "ok"

    steps, tools = (FIRST, Step("think")), (Tool("first", long),)
    with caplog.at_level(logging.WARNING):
        done = _job(pg_db, mine, long, steps=steps, tools=tools, model=long, lease_seconds=1.5)
    assert done.status == "done"
    (told,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "could not check that this is the database" in told


@pytest.mark.parametrize("kind", ["tool", "model"])
@pytest.mark.usefixtures("there")
def test_a_copy_of_the_database_that_has_no_such_lease_gets_one_warning(
    pg_db: str,
    mine: Any,
    kind: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from keel.store import pgconn

    # A copy restored from a snapshot says that it is the same database.
    monkeypatch.setattr(pgconn, "_HOME", "SELECT 'the same', 'one'")
    copy = _elsewhere(pg_db, "postgres")
    lease = timedelta(seconds=60)
    with (
        Store(copy, connection=mine, schema=THERE) as store,
        SpendLedger(copy, connection=mine, schema=THERE) as ledger,
        store.lending(),
    ):
        ledger.renew_over(store)
        idem = Idempotency(store)
        token = idem.claim("r:s", lease).token
        row = _reserve(ledger, "r:s")
        for _ in range(2):
            # An error, not False: that store does not know who holds the lease.
            with pytest.raises(StoreUnavailable, match="no lease of"):
                if kind == "tool":
                    idem.renew_beside("r:s", token, lease)
                else:
                    ledger.renew_holds([(row, "t")], 60.0)
    (told,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "perhaps a copy of it" in told


def test_a_lease_another_start_took_is_lost_without_a_warning(
    pg_db: str, mine: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        Store(pg_db, connection=mine) as store,
        SpendLedger(pg_db, connection=mine) as ledger,
        store.lending(),
    ):
        ledger.renew_over(store)
        idem = Idempotency(store)
        idem.claim("r:s", timedelta(seconds=60))
        row = _reserve(ledger, "r:s")
        assert idem.renew_beside("r:s", "another", timedelta(seconds=60)) is False
        assert ledger.renew_holds([(row, "another"), (row, "t")], 60.0) == {(row, "t")}
    assert _by_keel(caplog) == []


class _FailsBeforeCommit(_Slots):
    """A connection on which a read of someone else fails just before the first COMMIT."""

    __slots__ = ("armed",)

    def execute(self, sql: Any, *args: Any, **options: Any) -> Any:
        if sql == "COMMIT" and self.armed:
            self.armed.pop()
            with pytest.raises(Exception, match="nothing_here"):
                self.raw.execute("SELECT * FROM nothing_here")
        return self.raw.execute(sql, *args, **options)


def test_a_commit_that_postgres_answers_with_rollback_is_no_commit(pg_db: str, mine: Any) -> None:
    given = _FailsBeforeCommit(mine)
    armed: list[int] = []
    object.__setattr__(given, "armed", armed)
    with Store(pg_db, connection=given) as store:
        armed.append(1)
        with (
            pytest.raises(StoreUnavailable, match="COMMIT with ROLLBACK, and nothing"),
            store.transaction() as conn,
        ):
            conn.execute("INSERT INTO public.mine VALUES (17)")
        assert _stored(pg_db) == []
        # A write of Keel's own is made again, as after a lost connection.
        armed.append(1)
        assert Idempotency(store).claim("r:s", timedelta(seconds=60)).owner
        assert armed == []
        assert mine.execute("SELECT key FROM keel.idempotency").fetchall() == [("r:s",)]
        with store.transaction() as conn:
            conn.execute("INSERT INTO public.mine VALUES (18)")
        assert _stored(pg_db) == [18]
