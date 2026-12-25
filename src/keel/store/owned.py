"""Warn when a store that opened its own connection is collected without ``close()``.

Python before 3.13 drops an open SQLite connection without a word, so a leak in a long-lived
worker shows up only as a growing count of file handles. Every object that opens a connection
inherits ``OwnsConnection``: the warning names that object, on every Python, and the
connection is closed before the object goes, so Python 3.13 and psycopg do not warn again.
"""

from __future__ import annotations

import warnings
from typing import Self

from keel.store.forks import StoreLock


class OwnsConnection:
    """Mark an object as owning a connection until ``close`` runs.

    A subclass sets ``_lock`` before it opens the connection, takes it for every call, and
    sets ``_owns_open`` once it holds a connection it opened. A connection the caller passed
    in is the caller's, so it never sets the flag.
    """

    _owns_open = False
    _lock: StoreLock

    def forked(self) -> bool:
        """True in a child ``os.fork`` made after this object was opened.

        The child shares the object's connection with the parent. A call there opens a connection
        of the child's own when the parent had no Keel work in flight at the fork, and raises
        ``ForkedStore`` otherwise (``keel.store.forks``).
        """

        return self._lock.forked()

    def close(self) -> None:
        """Close the connection.

        In a forked child it is dropped without closing: closing a copied Postgres connection
        ends the parent's session.
        """

        if self.forked():
            self._owns_open = False
            return
        self._close_connection()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _close_connection(self) -> None:
        raise NotImplementedError

    def __del__(self) -> None:
        if not self._owns_open:
            return
        if self.forked():
            # The parent closes it; the child only drops its copy.
            return
        try:
            warnings.warn(
                f"unclosed {self!r}: call close() or open it in a with block",
                ResourceWarning,
                source=self,
                stacklevel=2,
            )
        finally:
            self.close()
