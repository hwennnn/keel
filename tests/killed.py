"""Kill a forked process after each write it sends to the store, on SQLite and Postgres.

``every_write(work)`` yields once for each statement of ``work`` that is not a read, with a
process killed after it: ``os._exit`` runs no ``finally`` and commits nothing, as ``SIGKILL``
does. The caller then goes on in its own process and checks what the store holds. It ends past
the last write, where ``work`` ran to its end. A kill after a read, or before the next write,
leaves the store as the write before it did, so it is not a point of its own.
"""

from __future__ import annotations

import os
import resource
import signal
import traceback
from collections.abc import Callable, Iterator
from itertools import count
from typing import Any

_KILLED = 9
_ENDED = 0
_BROKEN = 1


def _arm(at: int) -> None:
    """Make this process exit after its ``at``-th write, or before its first statement."""

    from keel.store.names import SqliteConnection

    writes = [0]

    def killing(real: Callable[..., Any]) -> Callable[..., Any]:
        def execute(self: Any, *args: Any, **kwargs: Any) -> Any:
            if at == 0:
                os._exit(_KILLED)
            answer = real(self, *args, **kwargs)
            if str(args[0]).lstrip()[:6].upper() not in ("SELECT", "PRAGMA"):
                writes[0] += 1
                if writes[0] == at:
                    os._exit(_KILLED)
            return answer

        return execute

    SqliteConnection.execute = killing(SqliteConnection.execute)  # type: ignore[method-assign]
    try:
        from keel.store.pgconn import PgConnection
    except ImportError:
        return
    PgConnection._dispatch = killing(PgConnection._dispatch)  # type: ignore[method-assign]


def _in_child(work: Callable[[], object], at: int) -> int:
    pid = os.fork()
    if pid == 0:
        try:
            _arm(at)
            work()
        except BaseException:
            traceback.print_exc()
            os._exit(_BROKEN)
        os._exit(_ENDED)
    _pid, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def every_write(
    fresh: Callable[[], Callable[[], object]], *, part: int = 0, parts: int = 1
) -> Iterator[int]:
    """Yield 0, 1, 2 ... with ``fresh()``'s work killed after that many writes. ``fresh`` makes
    a new case and returns the work to kill in it. ``part`` of ``parts`` takes every
    ``parts``-th write, so that tests can share the points out."""

    for at in count(part, parts):
        code = _in_child(fresh(), at)  # type: ignore[arg-type]
        if code == _ENDED:
            assert at > parts, "the work sent too few writes to kill"
            return
        assert code == _KILLED, f"the work raised at write {at}"
        yield at


def in_a_commit(work: Callable[[], object], store: str, *, room: int = 200_000) -> None:
    """Run ``work`` in a process the kernel kills inside a SQLite ``COMMIT``, its pages half
    written: the store may grow by ``room`` bytes, and the write past that gets ``SIGXFSZ``.

    ``work`` must store more than ``room`` bytes in one transaction and under 1.5 MB, which
    SQLite keeps in memory until the commit.
    """

    seen, tell = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            from keel.store.names import SqliteConnection

            real = SqliteConnection.execute

            def execute(self: Any, *args: Any, **kwargs: Any) -> Any:
                os.write(tell, b"C" if str(args[0]).strip().upper() == "COMMIT" else b".")
                return real(self, *args, **kwargs)

            SqliteConnection.execute = execute  # type: ignore[method-assign]
            limit = os.path.getsize(store) + room
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
            signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
            work()
        except BaseException:
            traceback.print_exc()
            os._exit(_BROKEN)
        os._exit(_ENDED)
    os.close(tell)
    with os.fdopen(seen, "rb") as told:
        statements = told.read()
    _pid, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == -signal.SIGXFSZ
    assert statements.endswith(b"C"), "the process did not die in a commit"
    assert os.path.getsize(f"{store}-journal") > 0
