"""A process killed while SQLite commits leaves ``<store>-journal`` and pages half written.

Nobody can read the file until that is rolled back, and SQLite rolls it back only on a
connection that may write. Every read of Keel's therefore does it, and writes nothing else.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from tests.killed import in_a_commit

import keel
from keel import Step, Tool, run
from keel.cli import main as keel_main
from keel.errors import StoreUnavailable
from keel.store import readonly
from keel.store.db import Store
from keel.store.readonly import open_readonly

_BIG = "x" * 900_000
_AS_ROOT = os.geteuid() == 0


def _start(store: str, sent: Path, *, steps: int = 2) -> Any:
    def small() -> dict[str, int]:
        return {"ok": 1}

    def big() -> dict[str, str]:
        with sent.open("a") as file:
            file.write("sent\n")
        return {"text": _BIG}

    return run(
        name="mail",
        goal="Send it",
        store=store,
        run_id="r",
        steps=[
            Step("small", tool="small", system="s", access="read"),
            Step("big", tool="big", system="s", access="write"),
        ][:steps],
        tools=[
            Tool("small", small),
            Tool("big", big, reconcile=lambda **_: {"text": _BIG} if sent.exists() else None),
        ],
        tool_allow={"s:read", "s:write"},
        model=lambda *_a, **_k: None,
        lease_seconds=1,
    )


@pytest.fixture(scope="module")
def killed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with a store whose run was killed in the commit of its second step."""

    folder = tmp_path_factory.mktemp("killed")
    store = str(folder / "keel.sqlite")
    Store(store).close()
    in_a_commit(lambda: _start(store, folder / "sent"), store)
    assert (folder / "sent").read_text() == "sent\n"
    time.sleep(1.1)  # The killed process's lease, once for every copy.
    return folder


@pytest.fixture
def store(killed: Path, tmp_path: Path) -> str:
    """The test's own copy. The store and its journal belong together, so both are copied."""

    home = tmp_path / "home"
    shutil.copytree(killed, home)
    return str(home / "keel.sqlite")


def _journal(store: str) -> Path:
    return Path(f"{store}-journal")


def _serve_reads(store: str) -> None:
    pytest.importorskip("jinja2")
    from tests.serve_support import _call, _get, _served

    with _served(Path(store)) as (_service, base):
        status, body = _get(base + "/runs/r")
        assert (status, body["run_id"]) == (200, "r")
        assert _call(base + "/")[0] == 200
        # Its status may be 503: a killed run nobody took up is what it reports.
        assert _get(base + "/health")[1]["store"] == "ok"


def _cli_health(store: str) -> None:
    # 1 once the killed run's lease is over and nobody took it up: that was read, too.
    assert keel_main(["runs", "health", "--store", store]) in (0, 1)


def _cli_reads(*argv: str) -> Callable[[str], None]:
    def read(store: str) -> None:
        assert keel_main([*argv, "--store", store]) == 0

    return read


_READS: dict[str, Callable[[str], object]] = {
    "run_status": lambda store: keel.run_status(store, "r"),
    "run_report": lambda store: keel.run_report(store, "r"),
    "recording": lambda store: keel.recording(store, "r"),
    "due_waits": lambda store: keel.due_waits(store),
    "pending_approvals": lambda store: keel.pending_approvals(store, "r"),
    "runs list": _cli_reads("runs", "list"),
    "runs show": _cli_reads("runs", "show", "r"),
    "runs report": _cli_reads("runs", "report", "r"),
    "runs due": _cli_reads("runs", "due"),
    "runs health": _cli_health,
    "traces": _cli_reads("traces", "r"),
    "migrate verify": _cli_reads("migrate", "--mode", "verify"),
    "serve": _serve_reads,
}


@pytest.mark.parametrize("name", _READS)
def test_whatever_reads_first_reads_and_the_run_goes_on(
    store: str, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # What SQLite's own rollback leaves in the file, byte for byte.
    plain = Path(store).parent.parent / "plain.sqlite"
    shutil.copy(store, plain)
    shutil.copy(_journal(store), f"{plain}-journal")
    with closing(sqlite3.connect(plain)) as conn:
        conn.execute("SELECT 1 FROM sqlite_master").fetchall()
    assert plain.read_bytes() != Path(store).read_bytes()

    _READS[name](store)
    assert capsys.readouterr().err == "" or name == "serve"
    assert not _journal(store).exists()
    assert Path(store).read_bytes() == plain.read_bytes()
    assert sorted(entry.name for entry in Path(store).parent.iterdir()) == ["keel.sqlite", "sent"]

    assert [step["status"] for step in keel.run_report(store, "r")["steps"]][0] == "done"
    sent = Path(store).parent / "sent"
    assert _start(store, sent).status == "done"
    assert sent.read_text() == "sent\n"


def test_a_reader_already_open_reads_on_when_a_writer_dies_in_a_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = "keel.sqlite"
    _start(store, tmp_path / "sent", steps=1)
    with open_readonly(store) as first, open_readonly(store) as second:
        in_a_commit(lambda: _start(str(tmp_path / store), tmp_path / "sent"), store)
        # The path was relative, and the process has moved since.
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")
        assert (
            first.at_one_moment(lambda: first.fetchall("SELECT key FROM idempotency")) is not None
        )
        assert not (tmp_path / "keel.sqlite-journal").exists()
        assert second.fetchall("PRAGMA integrity_check")[0][0] == "ok"


@pytest.mark.parametrize("within", ["a read transaction", "threads", "processes"])
def test_readers_at_once_all_read(killed: Path, tmp_path: Path, within: str) -> None:
    for turn in range(5):
        home = tmp_path / str(turn)
        shutil.copytree(killed, home)
        store = str(home / "keel.sqlite")
        if within == "a read transaction":
            conn = readonly._sqlite(store)
            conn.execute("BEGIN")
            assert readonly._read(conn, store, "SELECT 1 FROM sqlite_master", ()).fetchall()
            # Its shared lock stops no other reader.
            assert keel.run_status(store, "r").run_id == "r"
            conn.close()
        elif within == "threads":
            gate = threading.Barrier(4)
            read: list[str] = []

            def look(store: str = store, gate: threading.Barrier = gate) -> None:
                gate.wait()
                read.append(keel.run_status(store, "r").run_id)  # noqa: B023

            threads = [threading.Thread(target=look) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert read == ["r"] * 4
        else:
            go, tell = os.pipe()
            children = []
            for _ in range(4):
                pid = os.fork()
                if pid == 0:
                    code = 1
                    try:
                        os.close(tell)
                        os.read(go, 1)
                        code = 0 if keel.run_status(store, "r").run_id == "r" else 2
                    finally:
                        os._exit(code)
                children.append(pid)
            os.close(go)
            os.close(tell)
            assert [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children] == [0] * 4
        assert not _journal(store).exists()


@pytest.fixture
def writer(tmp_path: Path) -> Iterator[tuple[str, Callable[[bytes], bytes]]]:
    """A living process with a write open on a store: ``b"s"`` makes it write pages to the
    file before its commit, ``b"c"`` lets it commit after a moment."""

    store = str(tmp_path / "keel.sqlite")
    _start(store, tmp_path / "sent", steps=1)
    ask, asked = os.pipe()
    answer, answered = os.pipe()
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            conn = sqlite3.connect(store, isolation_level=None)
            while True:
                word = os.read(ask, 1)
                if word == b"b":
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute("CREATE TABLE written(x)")
                elif word == b"s":
                    conn.execute("PRAGMA cache_size = 1")
                    conn.executemany("INSERT INTO written VALUES (?)", [("y" * 3000,)] * 200)
                elif word == b"c":
                    os.write(answered, word)
                    time.sleep(0.5)
                    conn.execute("COMMIT")
                    continue
                else:
                    code = 0
                    break
                os.write(answered, word)
        finally:
            os._exit(code)

    def tell(word: bytes) -> bytes:
        os.write(asked, word)
        return os.read(answer, 1)

    try:
        yield store, tell
    finally:
        os.write(asked, b"q")
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        for end in (ask, asked, answer, answered):
            os.close(end)


def test_a_living_writer_is_never_disturbed(
    writer: tuple[str, Callable[[bytes], bytes]],
) -> None:
    store, tell = writer
    tell(b"b")
    journal = _journal(store).read_bytes()
    assert journal
    # Its journal is there and it holds the write lock: every reader reads what was before,
    # and the connection that would roll back finds nothing to undo.
    assert keel.run_status(store, "r").status == "done"
    with closing(readonly._sqlite(store)) as conn:
        readonly._roll_back(conn, store)
    assert _journal(store).read_bytes() == journal
    # With pages in the file already, a reader waits for its commit and undoes nothing.
    tell(b"s")
    tell(b"c")
    with closing(readonly._sqlite(store)) as conn:
        readonly._roll_back(conn, store)
    with open_readonly(store) as reader:
        assert reader.fetchall("SELECT count(*) AS n FROM written")[0]["n"] == 200
        assert reader.fetchall("PRAGMA integrity_check")[0][0] == "ok"


def test_no_commit_is_lost_while_readers_try_to_roll_back(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    _start(store, tmp_path / "sent", steps=1)
    with closing(sqlite3.connect(store)) as conn, conn:
        conn.execute("CREATE TABLE written(x)")
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            conn = sqlite3.connect(store, isolation_level=None, timeout=30)
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA cache_size = 1")
            for _ in range(100):
                conn.execute("BEGIN IMMEDIATE")
                conn.executemany("INSERT INTO written VALUES (?)", [("y" * 3000,)] * 10)
                conn.execute("COMMIT")
                time.sleep(0.005)
            code = 0
        finally:
            os._exit(code)
    tries = 0
    ended = 0
    while not ended:
        with closing(readonly._sqlite(store)) as conn:
            readonly._roll_back(conn, store)
        assert keel.run_status(store, "r").status == "done"
        tries += 1
        ended, status = os.waitpid(pid, os.WNOHANG)
    assert os.waitstatus_to_exitcode(status) == 0
    assert tries > 5
    with open_readonly(store) as reader:
        assert reader.fetchall("SELECT count(*) AS n FROM written")[0]["n"] == 1000
        assert reader.fetchall("PRAGMA integrity_check")[0][0] == "ok"


@pytest.mark.skipif(_AS_ROOT, reason="root writes a read-only file")
@pytest.mark.parametrize("what", ["file", "folder", "file and folder", "journal"])
def test_a_user_who_may_not_write_is_told_what_to_do(
    store: str, what: str, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = Path(store).parent
    if what == "journal":
        _journal(store).chmod(0)
    if "file" in what:
        Path(store).chmod(stat.S_IRUSR)
    if "folder" in what:
        folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        for read in (keel.run_status, keel.run_report, keel.recording):
            with pytest.raises(StoreUnavailable) as raised:
                read(store, "r")
            said = str(raised.value)
            assert said.count("cannot be") == 1
            assert f"store {store} cannot be read yet: a process was killed" in said
            assert "Give this user write access" in said
            assert "Do not delete the journal" in said
            assert "readonly database" not in said and "I/O error" not in said
            assert isinstance(raised.value, sqlite3.OperationalError)
        for argv in (["runs", "list"], ["runs", "show", "r"], ["serve", "--port", "0"]):
            assert keel_main([*argv, "--store", store]) == 1
            err = capsys.readouterr().err
            assert "cannot be read yet: a process was killed" in err
            assert len(err.strip().splitlines()) == 1, err
    finally:
        folder.chmod(stat.S_IRWXU)
        Path(store).chmod(stat.S_IRUSR | stat.S_IWUSR)
        _journal(store).chmod(stat.S_IRUSR | stat.S_IWUSR)
    # Nothing was lost: with write access the next read works.
    assert keel.run_status(store, "r").run_id == "r"


@pytest.mark.skipif(_AS_ROOT, reason="root writes a read-only file")
def test_the_journal_of_a_store_behind_a_link_is_named_where_it_is(
    store: str, tmp_path: Path
) -> None:
    link = tmp_path / "link.sqlite"
    link.symlink_to(store)
    folder = Path(store).parent
    folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(StoreUnavailable) as raised:
            keel.run_status(link, "r")
    finally:
        folder.chmod(stat.S_IRWXU)
    said = str(raised.value)
    assert f"store {link} cannot be read yet" in said
    assert f"undone from {_journal(store).resolve()} first" in said


@pytest.mark.skipif(_AS_ROOT, reason="root writes a read-only file")
def test_a_server_that_may_not_write_answers_503_and_reads_once_it_may(tmp_path: Path) -> None:
    pytest.importorskip("jinja2")
    from tests.serve_support import _exchange, _get, _served

    store = tmp_path / "keel.sqlite"
    _start(str(store), tmp_path / "sent", steps=1)
    with _served(store) as (_service, base):
        assert _get(base + "/runs/r")[0] == 200
        in_a_commit(lambda: _start(str(store), tmp_path / "sent"), str(store))
        store.chmod(stat.S_IRUSR)
        status, raw, _headers = _exchange(base + "/runs/r")
        said = json.loads(raw)
        assert (status, said["error"]) == (503, "StoreUnavailable")
        assert "the store cannot be read yet: a process was killed" in said["detail"]
        # A client is not told where on the server the file is.
        assert str(tmp_path) not in raw.decode()
        assert _get(base + "/health")[0] == 503
        store.chmod(stat.S_IRUSR | stat.S_IWUSR)
        assert _get(base + "/runs/r")[0] == 200


def test_a_wal_store_whose_writer_was_killed_reads(tmp_path: Path) -> None:
    store = str(tmp_path / "keel.sqlite")
    _start(store, tmp_path / "sent", steps=1)
    pid = os.fork()
    if pid == 0:
        conn = sqlite3.connect(store, isolation_level=None)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("CREATE TABLE written(x)")
        conn.execute("PRAGMA cache_size = 1")
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany("INSERT INTO written VALUES (?)", [("y" * 3000,)] * 200)
        os._exit(9)
    os.waitpid(pid, 0)
    before = Path(store).read_bytes(), Path(f"{store}-wal").read_bytes()
    assert keel.run_status(store, "r").status == "done"
    with open_readonly(store) as reader:
        assert reader.fetchall("SELECT count(*) AS n FROM written")[0]["n"] == 0
    assert (Path(store).read_bytes(), Path(f"{store}-wal").read_bytes()) == before
