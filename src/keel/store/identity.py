"""Tell whether two ways to name a store mean the same one.

A cap set on a store has to hold however a task then opens it: through a symlink, a hard link,
a relative path, or another spelling of the same Postgres URL.
"""

from __future__ import annotations

import os
import sys
import unicodedata
from typing import NamedTuple

from keel.store.dialect import is_postgres
from keel.store.names import resolve_schema

# The default file system on these ignores case, and macOS also how an accent is written.
_FOLDS_NAMES = sys.platform in ("darwin", "win32")
_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1"})


class StoreName(NamedTuple):
    """One store as it was named: a file's full path when it was named, or a Postgres
    database and schema. ``same`` compares two of them."""

    path: str
    target: tuple[str, ...]

    @classmethod
    def of(cls, store: object, schema: str | None) -> StoreName:
        text = os.fspath(store) if isinstance(store, (str, os.PathLike)) else str(store)
        text = os.fsdecode(text)
        if is_postgres(text):
            return cls("", (*_database(text), resolve_schema(schema)))
        path = os.path.abspath(text)
        return cls(path, (_folded(os.path.realpath(path)),))

    def same(self, other: StoreName) -> bool:
        """True for the same database. Files are looked at now, so one made, linked or moved
        into place after it was named counts."""

        if self.target == other.target:
            return True
        if not self.path or not other.path:
            return False
        try:
            return os.path.samefile(self.path, other.path)
        except OSError:
            # One is not there, so no link to it is either: go by where the paths lead now.
            return _folded(os.path.realpath(self.path)) == _folded(os.path.realpath(other.path))


def _folded(path: str) -> str:
    return unicodedata.normalize("NFC", path).casefold() if _FOLDS_NAMES else path


def _database(url: str) -> tuple[str, str, str]:
    """The host, port and database ``url`` connects to; the user and the options are not part
    of which database it is."""

    try:
        from psycopg import ProgrammingError
        from psycopg.conninfo import conninfo_to_dict
    except ImportError:
        return url, "", ""
    try:
        parts = {key: str(value) for key, value in conninfo_to_dict(url).items() if value}
    except ProgrammingError:
        return url, "", ""
    host = parts.get("host") or parts.get("hostaddr") or os.environ.get("PGHOST", "")
    host = host.lower().rstrip(".")
    if host in _LOCAL_HOSTS or host.startswith(("/", "@")):
        host = "localhost"
    port = parts.get("port") or os.environ.get("PGPORT") or "5432"
    user = parts.get("user") or os.environ.get("PGUSER", "")
    return host, port, parts.get("dbname") or os.environ.get("PGDATABASE") or user
