"""Keep a child of ``os.fork`` off the store connections it copied from its parent.

A child has a copy of every ``Store``, ``SpendLedger`` and ``ReadStore`` its parent had open,
and of the connection under each: on Postgres the same server session, so a statement from the
child lands in the parent's session and closing it ends that session; on SQLite the same file
handle. The child never sends anything on a copied connection, and a copied object's ``close``
drops the connection without closing it.

What the child does instead depends on what the parent was doing at the fork. A parent with no
Keel work in flight (no run attempt, ``durable_tool`` call, wrapped run, model call through a
wrapper, spend hold or store call, in any thread), such as a pre-fork server that opened its
stores at import, is quiet: each copied object that opened its own connection opens a new one
in the child on its first call there, and goes on as the child's own. A fork made while Keel
work was in flight, such as one inside a tool's body, leaves the step, the run and their rows
to the parent: every copied object refuses every call in the child with ``ForkedStore``. So
does an object whose connection the caller passed in, which Keel cannot open again. That
holds in every process the child forks in turn. The parent's work is not the child's: a store
the child opened itself goes on in a process it forks, by the same rule.

SQLite keeps one record of each file's locks per process, shared by every connection to that
file. A child forked while a Keel call was inside a SQLite file inherits that record, with
locks that no process holds and nothing will release, so a connection the child opens to that
file itself waits on them for its whole busy timeout and fails with ``database is locked``. The
child refuses to open that file at all, with ``ForkedStore``. A file no Keel call was inside
at the fork opens in the child as usual.
"""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import TracebackType

from keel.errors import ForkedStore
from keel.store import catalog
from keel.store.dialect import is_postgres, redact_dsn
from keel.store.names import named_file

_HOW = (
    "Open stores in the child after the fork, and fork only while no Keel call is in "
    'flight, or start the child with multiprocessing\'s "spawn" or "forkserver" method.'
)


class StoreLock:
    """The lock every call on one store connection holds; in a forked child it opens a new
    connection or refuses (``reopen_with``).

    ``path`` is the store's file or URL, named in the error.
    """

    def __init__(self, path: str) -> None:
        self._lock = threading.Lock()
        self.pid = os.getpid()
        self._path = path
        self._file = _sqlite_file(path)
        self._reopen: weakref.WeakMethod[Callable[[], None]] | None = None
        # Set in a forked child when the parent was not quiet, and kept by every later child.
        self._refused = False
        _watch_forks()
        _every_lock.add(self)

    def reopen_with(self, reopen: Callable[[], None]) -> None:
        """Let a child forked from a quiet parent call ``reopen`` and then use the object.

        ``reopen`` is a bound method of the object; it runs under this lock, once, and must
        not take it. An object that never sets one refuses every call in a forked child.
        """

        self._reopen = weakref.WeakMethod(reopen)

    @contextmanager
    def within(self, seconds: float) -> Iterator[bool]:
        """Hold the lock, or yield False when another thread holds it for ``seconds``."""

        got = self._lock.acquire(timeout=seconds)
        try:
            yield got
        finally:
            if got:
                self._lock.release()

    def forked(self) -> bool:
        """True in a child ``os.fork`` made after this lock was made, until the child reopens."""

        return self.pid != os.getpid()

    def __enter__(self) -> None:
        if self.forked():
            self._adopt()
            return
        self._lock.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._lock.release()

    def _adopt(self) -> None:
        reopen = self._reopen() if self._reopen is not None else None
        if reopen is None or self._refused:
            why = (
                "Keel work was in flight in the parent at the fork"
                if reopen is not None
                else "the connection was passed in, so Keel cannot open another"
            )
            raise ForkedStore(
                f"the store {redact_dsn(self._path)} was opened before os.fork(), and this "
                "process is the child: the connection is the parent's, and a call on it here "
                f"would land in the parent's {_what(self._path)}. It is not opened again here "
                f"because {why}. Nothing was sent. {_HOW}"
            )
        self._lock.acquire()
        try:
            # Another thread of this child may have opened it while this one waited.
            if self.forked():
                reopen()
                self.pid = os.getpid()
        except BaseException:
            self._lock.release()
            raise


@contextmanager
def working() -> Iterator[None]:
    """Count Keel work in flight in this thread for the block: a fork meanwhile is not quiet.

    A run attempt, a ``durable_tool`` call, a wrapped run, a model call through a wrapper and
    a spend hold each count, so a child forked inside one of them gets no store of the
    parent's back.
    """

    parent = os.getpid()
    begin_work()
    try:
        yield
    finally:
        # A child forked in the block counts from zero (``_after_fork``).
        if os.getpid() == parent:
            end_work()


def begin_work() -> None:
    """``working`` for work that starts and ends in two calls, such as a ``with`` block's.

    Only the process that called this calls ``end_work``.
    """

    global _working
    with _working_lock:
        _working += 1


def end_work() -> None:
    global _working
    with _working_lock:
        _working -= 1


def keep_copied(conn: object) -> None:
    """Hold a connection a reopened object copied, so the child never finalizes it.

    Finalizing it would close the child's copy of the parent's file handle, or warn about an
    unclosed connection.
    """

    _copied.append(conn)


def refuse_fork_locked(path: str) -> None:
    """Raise ``ForkedStore`` before opening a SQLite file this process inherited locked."""

    file = _sqlite_file(path)
    if file is None or file not in _locked_at_fork:
        return
    raise ForkedStore(
        f"the SQLite store {path} cannot be opened in this process: it was forked while a "
        "Keel call in the parent was inside that file. SQLite keeps each file's locks in "
        "process memory, so this process inherited locks that nothing will release, and every "
        f"connection it opens to the file would fail with 'database is locked'. {_HOW}"
    )


def _what(path: str) -> str:
    return "Postgres session" if is_postgres(path) else "SQLite file handle"


def _sqlite_file(path: str) -> str | None:
    if is_postgres(path) or path == ":memory:" or path.startswith("file:"):
        return None
    return os.path.realpath(named_file(path))


# Every live lock, read in a forked child to see which were held at the fork.
_every_lock: weakref.WeakSet[StoreLock] = weakref.WeakSet()
# In a forked child: the SQLite files a Keel call was inside at the fork.
_locked_at_fork: set[str] = set()
# In a forked child: the connections ``keep_copied`` holds.
_copied: list[object] = []
# Keel work in flight in this process (``working``).
_working = 0
_working_lock = threading.Lock()
# Whether _after_fork is registered to run after a fork. It is, with the first lock, so that
# importing Keel registers nothing.
_fork_hook = False


def _watch_forks() -> None:
    global _fork_hook
    if not _fork_hook and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork)
        _fork_hook = True


def _after_fork() -> None:
    # Runs in the child alone, so nothing else changes these while they are read.
    global _working, _working_lock
    # A lock the parent refused may still read as held, by a thread of a process before it.
    live = [lock for lock in list(_every_lock) if not lock._refused]
    held = [lock for lock in live if lock._lock.locked()]
    if _working or held:
        for lock in live:
            lock._refused = True
    _locked_at_fork.update(lock._file for lock in held if lock._file is not None)
    # The parent's work stays the parent's, also a block this thread is inside.
    _working = 0
    _working_lock = threading.Lock()
    if catalog.SQLITE_MIGRATE.locked():
        # The thread that held it is not in the child, so it would stay held for good. It held
        # the lock of the file it was creating, which is refused above.
        catalog.SQLITE_MIGRATE = threading.Lock()
