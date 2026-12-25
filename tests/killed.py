"""Kill a forked process before or after its n-th store statement, on SQLite and Postgres.

``every_statement(work)`` yields once for each statement ``work`` sends, with a process killed
there: ``os._exit`` runs no ``finally`` and commits nothing, as ``SIGKILL`` does. The caller
then goes on in its own process and checks what the store holds. It ends at the first point
past the last statement, where ``work`` ran to its end.
"""

from __future__ import annotations

import os
import resource
import signal
import traceback
from collections.abc import Callable, Iterator
from itertools import count
from typing import Any, Literal

_KILLED = 9
_KILLED_AT_A_READ = 10
_ENDED = 0
_BROKEN = 1


def _arm(at: int, when: Literal["before", "after"]) -> None:
    """Make this process exit at its ``at``-th store statement, counted from one."""

    from keel.store.names import SqliteConnection

    sent = [0]

    def killing(real: Callable[..., Any]) -> Callable[..., Any]:
        def execute(self: Any, *args: Any, **kwargs: Any) -> Any:
            sent[0] += 1
            now = sent[0] == at
            if now and when == "before":
                read = str(args[0]).lstrip()[:6].upper() in ("SELECT", "PRAGMA")
                os._exit(_KILLED_AT_A_READ if read else _KILLED)
            answer = real(self, *args, **kwargs)
            if now:
                os._exit(_KILLED)
            return answer

        return execute

    SqliteConnection.execute = killing(SqliteConnection.execute)  # type: ignore[method-assign]
    try:
        from keel.store.pgconn import PgConnection
    except ImportError:
        return
    PgConnection._dispatch = killing(PgConnection._dispatch)  # type: ignore[method-assign]


def _in_child(work: Callable[[], object], at: int, when: Literal["before", "after"]) -> int:
    pid = os.fork()
    if pid == 0:
        try:
            _arm(at, when)
            work()
        except BaseException:
            traceback.print_exc()
            os._exit(_BROKEN)
        os._exit(_ENDED)
    _pid, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def every_statement(
    fresh: Callable[[], Callable[[], object]], *, part: int = 0, parts: int = 1
) -> Iterator[str]:
    """Yield ``"before 1"``, ``"after 1"``, ``"before 2"`` ... with ``fresh()``'s work killed
    there. ``fresh`` makes a new case and returns the work to kill in it. ``part`` of ``parts``
    takes every ``parts``-th statement, so that tests can share the points out."""

    for at in count(part + 1, parts):
        for when in ("before", "after"):
            code = _in_child(fresh(), at, when)  # type: ignore[arg-type]
            if code == _ENDED:
                assert at > parts, "the work sent too few statements to kill"
                return
            assert code in (_KILLED, _KILLED_AT_A_READ), f"the work raised at {when} {at}"
            yield f"{when} {at}"
            if code == _KILLED_AT_A_READ:
                break  # A read changes nothing: after it is before the next statement.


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
