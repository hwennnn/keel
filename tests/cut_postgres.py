"""Postgres sessions a test can cut at one chosen statement, for the ``psycopg.connect`` Keel uses.

``Cutter.arm(n, when)`` cuts the n-th statement sent from then on, counted over every session
of this process. ``"before"`` ends the session first, so the server never sees the statement.
``"after"`` lets the server finish it and loses the answer, which is what a ``COMMIT`` that
landed looks like to its client. ``away`` new connections are then refused, as by a server that
restarts, and ``meanwhile`` runs while the cut session is down.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import psycopg

WHEN = ("before", "after")


class Cutter:
    def __init__(self, admin: str) -> None:
        self._admin = admin
        self._real = psycopg.connect
        self._lock = threading.Lock()
        self._armed = False
        self._at = 0
        self._when = "before"
        self.seen: list[str] = []
        self.cut: str | None = None
        self._refuse = self._away = 0
        self._meanwhile: Callable[[Any], None] | None = None

    def arm(
        self,
        at: int,
        when: str,
        *,
        away: int = 0,
        meanwhile: Callable[[Any], None] | None = None,
    ) -> None:
        with self._lock:
            self._armed, self._at, self._when = True, at, when
            self.seen, self.cut = [], None
            self._refuse, self._away, self._meanwhile = 0, away, meanwhile

    def disarm(self) -> None:
        with self._lock:
            self._armed, self._refuse = False, 0

    def connect(self, dsn: str, **kwargs: Any) -> Any:
        cutter = self
        with self._lock:
            if self._refuse > 0:
                self._refuse -= 1
                raise psycopg.OperationalError("connection refused")

        class Session(psycopg.Connection):  # type: ignore[type-arg]
            def execute(self, query: Any, params: Any = None, **options: Any) -> Any:
                if not cutter._due(str(query)):
                    return super().execute(query, params, **options)
                if cutter._when == "after":
                    super().execute(query, params, **options)
                cutter._end(self.info.backend_pid)
                if cutter._when == "after":
                    self.close()
                    raise psycopg.OperationalError("server closed the connection unexpectedly")
                return super().execute(query, params, **options)

        return Session.connect(dsn, **kwargs)

    def _due(self, statement: str) -> bool:
        with self._lock:
            if not self._armed:
                return False
            self.seen.append(" ".join(statement.split()))
            if self.cut is not None or len(self.seen) != self._at:
                return False
            self.cut = self.seen[-1]
            return True

    def _end(self, pid: int) -> None:
        with self._real(self._admin, autocommit=True) as admin:
            admin.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))
            if self._meanwhile is not None:
                self._meanwhile(admin)
        with self._lock:
            self._refuse = self._away
