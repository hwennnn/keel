"""A store that is briefly away: a locked SQLite file, a Postgres server that restarts.

A step that has run its tool waits for the store and stores the result. Past the wait it
raises ``StoreUnavailable``, and the next start asks the tool's ``reconcile`` first.
"""

import os
import sqlite3
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.chaos_run import expire_leases

from keel import (
    KeelError,
    NoCatalog,
    Policy,
    Retry,
    Step,
    StoreUnavailable,
    Tool,
    cancel_run,
    durable_tool,
    run,
    run_report,
    run_status,
    wrap,
)
from keel.cli import main as keel_main
from keel.llm.fake import FakeLLM, ScriptedTurn
from keel.runtime.queue import queued
from keel.spend.guard import SpendGuard
from keel.spend.ledger import SpendLedger
from keel.store.db import Store, open_store
from keel.store.migrate import main as migrate_main
from keel.store.names import SqliteConnection, _reads_uris, reopen_sqlite, sqlite_file
from keel.store.patience import STORE_WAIT_ENV, Patience, store_wait

_INSERT = (
    "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, cost_usd, "
    "status) VALUES ('t', 'r', 'p', 'm', 0, 0, 0, 'settled')"
)


class _OutsideReader:
    """Another connection that holds a read transaction on the file, as a ``sqlite3`` shell or
    a database browser does: no writer can commit until it ends."""

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._conn.execute("BEGIN")
        self._conn.execute("SELECT count(*) FROM events").fetchone()

    def release(self) -> None:
        self._conn.execute("ROLLBACK")
        self._conn.close()

    def release_after(self, seconds: float) -> threading.Timer:
        timer = threading.Timer(seconds, self.release)
        timer.start()
        return timer


@pytest.fixture
def quick_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """SQLite's own busy wait is 50 ms, not five seconds (thirty when a store is opened), so
    a lock of half a second is past it and the test does not sleep through the real one."""

    real = SqliteConnection.execute

    def execute(self: SqliteConnection, sql: str, params: Any = ()) -> Any:
        for slow in ("busy_timeout = 5000", "busy_timeout = 30000", "busy_timeout = 1000"):
            sql = sql.replace(slow, "busy_timeout = 50")
        return real(self, sql, params)

    monkeypatch.setattr(SqliteConnection, "execute", execute)


def test_a_write_waits_out_a_lock_longer_than_sqlites_busy_wait(
    tmp_path: Path, quick_busy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STORE_WAIT_ENV, "60")
    path = str(tmp_path / "store.sqlite")
    with Store(path, policy=None) as store:
        reader = _OutsideReader(path)
        began = time.monotonic()
        timer = reader.release_after(0.6)
        try:
            with store.transaction() as conn:
                conn.execute(_INSERT)
            assert time.monotonic() - began >= 0.6
        finally:
            timer.join()
        assert store.fetchone("SELECT COUNT(*) AS n FROM spend")["n"] == 1


def test_a_lock_past_the_wait_raises_one_keel_error_and_leaves_no_transaction_open(
    tmp_path: Path, quick_busy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STORE_WAIT_ENV, "0.3")
    path = str(tmp_path / "store.sqlite")
    with Store(path, policy=None) as store:
        reader = _OutsideReader(path)
        try:
            with pytest.raises(StoreUnavailable) as caught, store.transaction() as conn:
                conn.execute(_INSERT)
        finally:
            reader.release()
        error = caught.value
        # A Keel error, and still the driver's for code that caught that.
        assert isinstance(error, KeelError) and isinstance(error, sqlite3.OperationalError)
        assert type(error).__name__ == "StoreUnavailable"
        assert error.store == path and error.waited >= 0.2
        said = str(error)
        assert path in said and "stayed locked" in said and "database is locked" in said
        assert "start the run again" in said and STORE_WAIT_ENV in said
        # The failed write holds no lock: the next one goes through.
        with store.transaction() as conn:
            conn.execute(_INSERT)
        assert store.fetchone("SELECT COUNT(*) AS n FROM spend")["n"] == 1


def test_the_writes_after_a_wait_ran_out_are_tried_once_each() -> None:
    """The code that handles the failure writes too; it does not wait as long again."""

    patience = Patience()
    calls: list[float] = []
    pauses: list[float] = []

    def away() -> None:
        calls.append(time.monotonic())
        raise sqlite3.OperationalError("database is locked")

    def gave_up(err: BaseException, waited: float) -> BaseException:
        return RuntimeError(f"gave up after {len(calls)}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(STORE_WAIT_ENV, "0.2")
        with pytest.raises(RuntimeError, match="gave up"):
            patience.retry(away, lambda err: True, gave_up, pauses.append)
        first = len(calls)
        with pytest.raises(RuntimeError, match="gave up"):
            patience.retry(away, lambda err: True, gave_up, pauses.append)
        assert len(calls) == first + 1
        # A call that works ends that: the next failure is waited out again.
        assert patience.retry(lambda: 7, lambda err: True, gave_up) == 7
        with pytest.raises(ValueError, match="other"):
            patience.retry(_raises(ValueError("other")), lambda err: False, gave_up)
    assert pauses and pauses == sorted(pauses)


def _raises(error: BaseException) -> Any:
    def call() -> None:
        raise error

    return call


@pytest.mark.parametrize("when", ["before it opens the store", "inside its model step"])
def test_a_run_gives_up_on_a_locked_file_within_a_short_store_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """Each open of a store waited 30 seconds and each write 5, whatever the setting said, so
    a run took over a minute to say that the file was locked."""

    monkeypatch.setenv(STORE_WAIT_ENV, "0")
    path = str(tmp_path / "store.sqlite")
    Store(path, policy=None).close()
    asked: list[int] = []
    # Every wait SQLite is told to make, and none of them made.
    real = SqliteConnection.execute

    def execute(self: SqliteConnection, sql: str, params: Any = ()) -> Any:
        head, sep, wait = sql.partition("PRAGMA busy_timeout = ")
        if sep:
            asked.append(int(wait))
            sql = f"{head}{sep}0"
        return real(self, sql, params)

    monkeypatch.setattr(SqliteConnection, "execute", execute)
    other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)

    def reply(step: Step) -> str:
        other.execute("BEGIN IMMEDIATE")
        return "x"

    if when == "before it opens the store":
        other.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(StoreUnavailable, match="stayed locked"):
            # A paid reply is waited for as long as the step's lease, so that is short here.
            run(
                name="t",
                goal="g",
                steps=(Step("a"),),
                model=reply,
                store=path,
                run_id="r",
                lease_seconds=1.0,
            )
    finally:
        other.close()
    assert asked and max(asked) <= 1000


def _full_disk(monkeypatch: pytest.MonkeyPatch, full: list[bool]) -> None:
    """While ``full`` holds an item, no store file can grow by a page."""

    real = SqliteConnection.execute

    def execute(self: SqliteConnection, sql: str, params: Any = ()) -> Any:
        pages = self._raw.execute("PRAGMA page_count").fetchone()[0] if full else 2**31 - 2
        self._raw.execute(f"PRAGMA max_page_count = {pages}")
        return real(self, sql, params)

    monkeypatch.setattr(SqliteConnection, "execute", execute)


def test_a_full_disk_is_a_store_error_and_the_tool_is_not_called_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLite's own error came out, and a step with a retry called its tool once more for each
    try: no try could store the result."""

    path = str(tmp_path / "store.sqlite")
    full: list[bool] = []
    calls: list[str] = []
    _full_disk(monkeypatch, full)

    def fetch() -> str:
        calls.append("fetch")
        if len(calls) == 1:
            full.append(True)
        return "x" * 100_000

    def start() -> Any:
        return run(
            name="t",
            goal="g",
            steps=(Step("fetch", tool="fetch", system="web", access="read", retry=Retry(3)),),
            tools=(Tool("fetch", fetch),),
            tool_allow={"web"},
            store=path,
            run_id="r",
        )

    with pytest.raises(StoreUnavailable) as raised:
        start()
    assert calls == ["fetch"]
    said = str(raised.value)
    assert f"store {path} cannot be written: the disk is full" in said and "Free some" in said
    # Code that caught the driver's error, or read its code, still does.
    assert isinstance(raised.value, sqlite3.OperationalError)
    assert raised.value.sqlite_errorcode == sqlite3.SQLITE_FULL
    full.clear()
    assert start().status == "done"


def test_a_paid_reply_a_full_disk_refuses_is_charged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = str(tmp_path / "store.sqlite")
    full: list[bool] = []
    _full_disk(monkeypatch, full)

    def reply(step: Step) -> str:
        full.append(True)
        return "x" * 100_000

    with pytest.raises(StoreUnavailable, match="the disk is full"):
        run(
            name="t",
            goal="g",
            steps=(Step("a"),),
            model=reply,
            store=path,
            run_id="r",
            call_cost=0.05,
            spend_cap=1.0,
        )
    assert run_status(path, "r").settled_usd == pytest.approx(0.05)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file")
def test_a_store_that_cannot_be_written_is_a_store_error_that_names_it(tmp_path: Path) -> None:
    folder = tmp_path / "kept"
    folder.mkdir()
    path = folder / "store.sqlite"
    Store(str(path), policy=None).close()

    def start(store: Path) -> None:
        given = {"steps": (Step("a"),), "model": lambda step: "x", "run_id": "r"}
        run(name="t", goal="g", store=str(store), **given)

    path.chmod(0o400)
    folder.chmod(0o500)
    try:
        with pytest.raises(StoreUnavailable, match="read-only for this user") as raised:
            start(path)
        assert str(path) in str(raised.value) and "Give this user write access" in str(raised.value)
        with pytest.raises(StoreUnavailable, match="cannot be opened") as raised:
            start(folder / "new.sqlite")
        assert "new.sqlite" in str(raised.value)
    finally:
        folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
@pytest.mark.parametrize("read", [run_status, run_report])
def test_a_store_that_may_not_be_read_is_a_store_error_that_names_it(
    tmp_path: Path, read: Any
) -> None:
    path = tmp_path / "store.sqlite"
    Store(str(path), policy=None).close()
    path.chmod(0)
    with pytest.raises(StoreUnavailable, match="cannot be opened") as raised:
        read(str(path), "r")
    assert str(path) in str(raised.value)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_a_store_in_a_folder_that_may_not_be_read_is_a_store_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It is neither the bare ``PermissionError`` nor a store that is not there yet."""

    folder = tmp_path / "locked"
    folder.mkdir()
    path = str(folder / "store.sqlite")
    Store(path, policy=None).close()

    def start() -> None:
        run(name="t", goal="g", store=path, run_id="r", steps=(Step("a"),), model=lambda _: "x")

    calls: list[Callable[[], object]] = [
        start,
        lambda: run_status(path, "r"),
        lambda: run_report(path, "r"),
        lambda: cancel_run(path, "r", by="ana"),
        lambda: queued(path),
        lambda: open_store(path, policy=Policy(role="writer", spend_cap=1.0)),
    ]
    folder.chmod(0)
    try:
        for call in calls:
            with pytest.raises(StoreUnavailable, match="cannot be opened") as raised:
                call()
            assert path in str(raised.value) and "this user may read" in str(raised.value)
        for argv in (["runs", "list"], ["runs", "tick", "--app", "app:tasks"], ["migrate"]):
            assert "cannot be opened" in _refused_by_cli([*argv, "--store", path], capsys)
    finally:
        folder.chmod(0o700)


def _refused_by_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "app", SimpleNamespace(tasks={"t": lambda call: None}))
        assert keel_main(argv) == 1
    return capsys.readouterr().err


@pytest.mark.parametrize("raw", ["-1", "nan", "soon"])
def test_a_bad_store_wait_is_refused(raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(STORE_WAIT_ENV, raw)
    with pytest.raises(ValueError, match=STORE_WAIT_ENV):
        store_wait()


def _write_step(calls: list[str], found: list[str], lock: Any) -> tuple[Step, Tool]:
    def send(to: str) -> dict[str, str]:
        calls.append(to)
        lock()
        return {"sent": to}

    def find_sent(to: str) -> dict[str, str] | None:
        found.append(to)
        return {"sent": to} if calls else None

    step = Step(
        "send",
        tool="send",
        args={"to": "ana"},
        system="mail",
        access="write",
        retry=Retry(max_attempts=3),
    )
    return step, Tool("send", send, reconcile=find_sent)


def _start(store: str, step: Step, tool: Tool, lease: float = 30.0) -> Any:
    return run(
        name="mail",
        goal="Send it",
        steps=(step, Step("note")),
        tools=(tool,),
        tool_allow=frozenset({"mail"}),
        model=lambda step: "noted",
        store=store,
        run_id="mail-1",
        lease_seconds=lease,
    )


def test_a_finished_tools_result_is_stored_once_a_locked_store_is_free_again(
    tmp_path: Path, quick_busy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool ran, and another connection holds the file past SQLite's busy wait. The step
    waits, stores the result and the run goes on: the tool is not called a second time."""

    monkeypatch.setenv(STORE_WAIT_ENV, "60")
    store = str(tmp_path / "store.sqlite")
    Store(store, policy=None).close()
    calls: list[str] = []
    found: list[str] = []
    timers: list[threading.Timer] = []

    def lock() -> None:
        timers.append(_OutsideReader(store).release_after(0.7))

    step, tool = _write_step(calls, found, lock)
    try:
        result = _start(store, step, tool)
    finally:
        for timer in timers:
            timer.join()
    assert result.status == "done"
    assert calls == ["ana"]
    assert run_status(store, "mail-1").status == "done"


def test_a_store_locked_past_the_wait_fails_the_step_and_the_next_start_reconciles(
    tmp_path: Path, quick_busy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the wait the step raises ``StoreUnavailable``. ``Retry`` does not call the tool
    again in that start, and the next start asks ``reconcile``, which finds the write."""

    monkeypatch.setenv(STORE_WAIT_ENV, "0.3")
    store = str(tmp_path / "store.sqlite")
    Store(store, policy=None).close()
    calls: list[str] = []
    found: list[str] = []
    readers: list[_OutsideReader] = []
    step, tool = _write_step(calls, found, lambda: readers.append(_OutsideReader(store)))
    try:
        with pytest.raises(StoreUnavailable, match="stayed locked"):
            _start(store, step, tool, lease=1.0)
    finally:
        for reader in readers:
            reader.release()
    assert calls == ["ana"]
    asked = len(found)
    # The step has no outcome on record, as after a crash at that point.
    assert run_status(store, "mail-1").status != "done"

    # The step's lease is its worker's until it runs out, as after a crash.
    expire_leases(store, "mail-1")
    step, tool = _write_step(calls, found, lambda: None)
    result = _start(store, step, tool, lease=1.0)
    assert result.status == "done"
    # The write was found, so the function did not run a second time.
    assert calls == ["ana"] and len(found) == asked + 1


def test_a_durable_tools_result_is_stored_once_a_locked_store_is_free_again(
    tmp_path: Path, quick_busy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same for a ``durable_tool`` in a loop of your own: one call of the function, and
    the second call of the tool replays the stored result."""

    monkeypatch.setenv(STORE_WAIT_ENV, "60")
    store = str(tmp_path / "store.sqlite")
    Store(store, policy=None).close()
    calls: list[str] = []
    timers: list[threading.Timer] = []

    def send(to: str) -> dict[str, str]:
        calls.append(to)
        timers.append(_OutsideReader(store).release_after(0.7))
        return {"sent": to}

    try:
        first = durable_tool(send, store=store, run_id="loop-1", retry=Retry(max_attempts=3))
        assert first("ana") == {"sent": "ana"}
    finally:
        for timer in timers:
            timer.join()
    again = durable_tool(send, store=store, run_id="loop-1")
    assert again("ana") == {"sent": "ana"}
    assert calls == ["ana"]


class _Session:
    """A Postgres session double: every statement works until ``dead`` is set."""

    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.dead = False
        self.autocommit = True

    def execute(self, statement: Any, params: Any = None, **kwargs: Any) -> Any:
        if self.dead:
            raise _psycopg().OperationalError("server closed the connection unexpectedly")
        self.log.append(str(statement).split()[0])
        return self

    def nextset(self) -> bool:
        return False

    def fetchone(self) -> tuple[str]:
        """The id of the transaction a ``BEGIN`` opened."""

        return ("1",)

    def close(self) -> None:
        return None


def _psycopg() -> Any:
    """The driver, or a skip without the ``postgres`` extra. No server is needed."""

    return pytest.importorskip("psycopg")


def _pg_connection(url: str, connect: Any) -> Any:
    _psycopg()
    from keel.store.pgconn import PgConnection

    return PgConnection(url, connect=connect, retry_sleep=0)


def _flaky_postgres(refusals: int) -> tuple[Any, list[_Session], list[str]]:
    """A ``connect`` whose first session works, and whose next ``refusals`` calls are refused
    as by a server that is restarting."""

    sessions: list[_Session] = []
    log: list[str] = []
    left = {"n": refusals}

    def connect(dsn: str, **kwargs: Any) -> _Session:
        if sessions and left["n"] > 0:
            left["n"] -= 1
            raise _psycopg().OperationalError("connection refused")
        sessions.append(_Session(log))
        return sessions[-1]

    return connect, sessions, log


def test_a_postgres_write_waits_out_a_server_that_is_restarting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session is found dead as a write begins, and the server refuses connections for
    a while. Nothing of the write was sent, so it is sent once the server answers again."""

    monkeypatch.setenv(STORE_WAIT_ENV, "60")
    connect, sessions, log = _flaky_postgres(refusals=7)
    conn = _pg_connection("postgresql://keel@127.0.0.1:1/nope", connect)
    sessions[0].dead = True
    del log[:]
    conn.execute("BEGIN IMMEDIATE")
    assert conn._open is True and len(sessions) == 2
    assert "BEGIN" in log


def test_a_postgres_server_gone_past_the_wait_raises_one_keel_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(STORE_WAIT_ENV, "0.2")
    connect, sessions, _log = _flaky_postgres(refusals=10**6)
    url = "postgresql://keel:hunter2@127.0.0.1:1/nope"
    conn = _pg_connection(url, connect)
    sessions[0].dead = True
    with pytest.raises(StoreUnavailable) as caught:
        conn.execute("BEGIN IMMEDIATE")
    error = caught.value
    assert isinstance(error, KeelError) and isinstance(error, _psycopg().OperationalError)
    assert type(error).__name__ == "StoreUnavailable"
    said = str(error)
    assert "could not be reached" in said and "connection refused" in said
    assert "hunter2" not in said and "start the run again" in said
    assert conn._open is False


def test_a_borrowed_postgres_session_that_is_lost_raises_one_keel_error_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keel cannot open the caller's session again, so it does not wait for one."""

    from postgres_dsn import require_postgres

    monkeypatch.setenv(STORE_WAIT_ENV, "60")
    dsn = require_postgres()
    Store(dsn, policy=None).close()
    mine = _psycopg().connect(dsn, autocommit=True)
    with Store(dsn, connection=mine, policy=None) as store:
        with pytest.raises(StoreUnavailable) as caught, store.transaction() as conn:
            mine.close()
            conn.execute(_INSERT)
        assert isinstance(caught.value, _psycopg().OperationalError)
        assert caught.value.waited == 0


@pytest.fixture
def open_umask() -> Iterator[None]:
    """The usual umask, under which a plain ``open`` makes a file every local user can read."""

    old_mask = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old_mask)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _by_wrap(path: str) -> None:
    with wrap(FakeLLM([ScriptedTurn(content="hi")]), spend_cap=1, store=path, run_id="r"):
        pass


def _by_reopening(path: str) -> None:
    """A store whose file was moved away while it was open, opened again."""

    reopen_sqlite(path).close()


_CREATORS = {
    "store": lambda path: Store(path).close(),
    "ledger": lambda path: SpendLedger(path).close(),
    "from_env": lambda path: SpendGuard.from_env({"KEEL_LEDGER_PATH": path}).ledger.close(),
    "wrap": _by_wrap,
    "migrate": lambda path: migrate_main(["migrate", "--store", path]),
    "reopen": _by_reopening,
}
_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


@_POSIX
@pytest.mark.parametrize("create", _CREATORS.values(), ids=_CREATORS.keys())
def test_every_way_to_create_a_sqlite_store_makes_it_for_its_owner_only(
    tmp_path: Path, open_umask: None, create: Callable[[str], None]
) -> None:
    new = tmp_path / "new.sqlite"
    create(str(new))
    assert _mode(new) == 0o600

    # SQLite follows a link to a file that is not there yet, and creates that file.
    folder = tmp_path / "folder"
    folder.mkdir()
    link = tmp_path / "link.sqlite"
    link.symlink_to(folder / "target.sqlite")
    create(str(link))
    assert link.is_symlink()
    assert _mode(folder / "target.sqlite") == 0o600

    # A file that was there, shared on purpose, is left as it is.
    for mode in (0o640, 0o644):
        shared = tmp_path / f"shared-{mode:o}.sqlite"
        shared.touch()
        shared.chmod(mode)
        create(str(shared))
        assert _mode(shared) == mode


@_POSIX
@pytest.mark.parametrize("opener", [Store, SpendLedger])
def test_a_store_named_by_a_file_uri_is_for_its_owner_only(
    tmp_path: Path, open_umask: None, monkeypatch: pytest.MonkeyPatch, opener: Any
) -> None:
    """``file:`` is a URI or a plain file name, as this Python's SQLite was built."""

    monkeypatch.chdir(tmp_path)
    opener("file:a%20b.sqlite?cache=private").close()
    (made,) = tmp_path.iterdir()
    assert _mode(made) == 0o600
    if made.name != "a b.sqlite":
        return
    opener(f"file://{tmp_path}/whole.sqlite").close()
    assert _mode(tmp_path / "whole.sqlite") == 0o600
    # A policy that only checks the catalog opens a store that is there.
    opener(f"file://{tmp_path}/whole.sqlite", policy=Policy(spend_cap=1), **_verify(opener)).close()
    # These modes never create a file, so Keel does not either.
    for mode in ("ro", "rw"):
        with pytest.raises(StoreUnavailable):
            opener(f"file:none.sqlite?mode={mode}")
    opener("file:none.sqlite?mode=memory").close()
    assert not (tmp_path / "none.sqlite").exists()


@pytest.mark.skipif(not _reads_uris(), reason="this SQLite reads no file: URI")
@pytest.mark.parametrize(
    ("name", "file", "creates"),
    [
        (":memory:", None, False),
        ("a.db", "a.db", True),
        ("file:a.db", "a.db", True),
        ("file:a%20b.db?cache=private#part", "a b.db", True),
        ("file:///d/a.db", "/d/a.db", True),
        ("file://localhost/d/a.db?mode=rwc", "/d/a.db", True),
        ("file:", None, False),
        ("file::memory:?cache=shared", None, False),
        ("file:a.db?mode=memory", None, False),
        # SQLite creates no file for these, or not a plain one, so Keel makes none first.
        ("file://data/a.db", "/a.db", False),
        ("file:a.db?mode=ro", "a.db", False),
        ("file:a.db?mode=ro&mode=rwc", "a.db", False),
        ("file:a.db?mode=rwc&mode=ro", "a.db", False),
        ("file:a.db?mode=", "a.db", False),
        ("file:a.db?mode", "a.db", False),
        ("file:a.db?vfs=memdb", "a.db", False),
        ("file:a%ff.db", os.fsdecode(b"a\xff.db"), False),
    ],
)
def test_the_file_a_store_name_stands_for(name: str, file: str | None, creates: bool) -> None:
    assert sqlite_file(name) == (file, creates)


@pytest.mark.parametrize("opener", [Store, SpendLedger])
def test_a_store_name_sqlite_refuses_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    if _reads_uris():
        for name in ("file:a.db?vfs=nope", "file:a.db?mode=", "file:a.db?mode=ro&mode=rwc"):
            with pytest.raises(sqlite3.OperationalError):
                opener(name)
        with pytest.raises(ValueError, match="holds a null character"):
            opener("file:a%00b.db")
    with pytest.raises(ValueError, match="holds a null character"):
        opener("a\0b.db")
    assert list(tmp_path.iterdir()) == []


def _verify(opener: Any) -> dict[str, str]:
    # A ledger takes the mode from its policy.
    return {"migrate": "verify"} if opener is Store else {}


@_POSIX
@pytest.mark.parametrize("opener", [Store, SpendLedger])
@pytest.mark.parametrize("shared", [None, 0o644], ids=["new", "shared"])
def test_the_files_sqlite_keeps_beside_a_store_have_the_stores_mode(
    tmp_path: Path, open_umask: None, opener: Any, shared: int | None
) -> None:
    path = tmp_path / "new.sqlite"
    if shared is not None:
        path.touch()
        path.chmod(shared)
    expected = shared or 0o600
    with opener(str(path)) as db:
        db._conn.execute("BEGIN IMMEDIATE")
        db._conn.execute(_INSERT)
        assert _mode(tmp_path / "new.sqlite-journal") == expected
        db._conn.execute("COMMIT")
        # Keel does not turn WAL on; someone else can.
        db._conn.execute("PRAGMA journal_mode = WAL").fetchone()
        db._conn.execute(_INSERT)
        assert {file.name: _mode(file) for file in tmp_path.iterdir()} == {
            "new.sqlite": expected,
            "new.sqlite-wal": expected,
            "new.sqlite-shm": expected,
        }


@pytest.mark.parametrize(
    "policy", [Policy(spend_cap=1), Policy.dashboard()], ids=["writer", "reader"]
)
@pytest.mark.parametrize("opener", [open_store, SpendLedger])
def test_a_policy_that_only_checks_the_catalog_leaves_no_file_behind(
    tmp_path: Path, opener: Any, policy: Policy
) -> None:
    path = tmp_path / "missing.sqlite"
    with pytest.raises(NoCatalog, match="keel migrate --store"):
        opener(str(path), policy=policy)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("opener", [open_store, SpendLedger])
def test_a_keyword_dsn_with_a_policy_is_refused_without_its_password(opener: Any) -> None:
    with pytest.raises(ValueError, match="keyword DSN") as refused:
        opener("host=db dbname=keel password=hunter2", policy=Policy.dashboard())
    assert "hunter2" not in str(refused.value)
