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
# The connection parameters that do not decide which server or database a URL reaches. One
# that is not listed here, and is not read by ``_written``, may: the URL then names no
# database for sure. ``replication`` is left out on purpose.
_NOT_THE_TARGET = frozenset(
    {
        "application_name",
        "channel_binding",
        "client_encoding",
        "connect_timeout",
        "fallback_application_name",
        "gssdelegation",
        "gssencmode",
        "gsslib",
        "keepalives",
        "keepalives_count",
        "keepalives_idle",
        "keepalives_interval",
        "krbsrvname",
        "max_protocol_version",
        "min_protocol_version",
        "oauth_client_id",
        "oauth_client_secret",
        "oauth_issuer",
        "oauth_scope",
        "passfile",
        "password",
        "require_auth",
        "requirepeer",
        "scram_client_key",
        "scram_server_key",
        "ssl_max_protocol_version",
        "ssl_min_protocol_version",
        "sslcert",
        "sslcertmode",
        "sslcompression",
        "sslcrl",
        "sslcrldir",
        "sslkey",
        "sslkeylogfile",
        "sslmode",
        "sslnegotiation",
        "sslpassword",
        "sslrootcert",
        "sslsni",
        "tcp_user_timeout",
        "user",
    }
)


class StoreName(NamedTuple):
    """One store as it was named: a file's full path when it was named, or a Postgres
    database and schema. ``same`` compares two of them, and ``surely_same`` does so for a
    caller that must not take two databases for one."""

    path: str
    target: tuple[str, ...]
    # For Postgres, the server and database as the URL itself writes them; empty when
    # something outside the URL decides either (``_written``).
    server: str = ""

    @classmethod
    def of(cls, store: object, schema: str | None) -> StoreName:
        text = os.fspath(store) if isinstance(store, (str, os.PathLike)) else str(store)
        text = os.fsdecode(text)
        if is_postgres(text):
            host, port, database, parts = _database(text)
            return cls("", (host, port, database, resolve_schema(schema)), _written(parts))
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

    def surely_same(self, other: StoreName) -> bool:
        """True only when the two names cannot mean two databases.

        ``same`` takes every local name of a Postgres server for one server, which is the safe
        side for a cap: it then holds both. This is the safe side for a write that belongs in
        one of them: two Postgres URLs are one database only when each writes its host, port
        and database itself and they are equal. A URL that leaves the choice to a service
        file, to a ``PG*`` variable, to a list of hosts or to a default is never surely the
        same as another.
        """

        if self.path and other.path:
            # ``same`` folds case where the default file system does. A volume or a folder
            # can still tell ``runs.db`` from ``Runs.db``, so two files that exist are asked.
            try:
                return os.path.samefile(self.path, other.path)
            except OSError:
                pass
        if self.path or other.path:
            return self.same(other)
        return bool(self.server) and self.server == other.server and self.target == other.target


def _folded(path: str) -> str:
    return unicodedata.normalize("NFC", path).casefold() if _FOLDS_NAMES else path


def _database(url: str) -> tuple[str, str, str, dict[str, str] | None]:
    """The host, the port and the database ``url`` connects to, and its parameters as
    written (None when they cannot be read); the user and the options are not part of which
    database it is. Every local name is one host."""

    try:
        from psycopg import ProgrammingError
        from psycopg.conninfo import conninfo_to_dict
    except ImportError:
        return url, "", "", None
    try:
        parts = {key: str(value) for key, value in conninfo_to_dict(url).items() if value}
    except ProgrammingError:
        return url, "", "", None
    host = parts.get("host") or parts.get("hostaddr") or os.environ.get("PGHOST", "")
    host = host.lower().rstrip(".")
    if host in _LOCAL_HOSTS or host.startswith(("/", "@")):
        host = "localhost"
    port = parts.get("port") or os.environ.get("PGPORT") or "5432"
    user = parts.get("user") or os.environ.get("PGUSER", "")
    return host, port, parts.get("dbname") or os.environ.get("PGDATABASE") or user, parts


def _written(parts: dict[str, str] | None) -> str:
    """The server and database a Postgres URL reaches, when the URL alone decides them; else
    ``""``.

    libpq fills what a URL leaves out from a service file and from ``PG*`` variables, tries
    each host of a list, and lets ``hostaddr`` override where ``host`` leads. So the URL
    decides only when it writes one host (or one address, not both), names no service, and
    its port and database are written or can only be the defaults. A socket directory is
    told by where its path leads; ``localhost`` and ``127.0.0.1`` stay two names.
    """

    env = os.environ.get
    if parts is None or "service" in parts or env("PGSERVICE"):
        return ""
    if any(key not in _NOT_THE_TARGET and key not in _TARGET for key in parts):
        return ""
    host, address = parts.get("host", ""), parts.get("hostaddr", "")
    if bool(host) == bool(address) or (host and env("PGHOSTADDR")):
        return ""
    host = host or address
    port = parts.get("port") or ("" if env("PGPORT") else "5432")
    database = parts.get("dbname") or ("" if env("PGDATABASE") else parts.get("user", ""))
    # With one host these two choose nothing, but only their defaults say so for sure.
    attrs = parts.get("target_session_attrs") or env("PGTARGETSESSIONATTRS") or "any"
    balance = parts.get("load_balance_hosts") or env("PGLOADBALANCEHOSTS") or "disable"
    if "," in host or "," in port or not port or not database:
        return ""
    if (attrs, balance) != ("any", "disable"):
        return ""
    host = os.path.realpath(host) if host.startswith("/") else host.lower().rstrip(".")
    # ``options`` can set the search path, so it is part of what is reached.
    return "\n".join((host, port, database, parts.get("options", "")))


# The parameters ``_written`` reads.
_TARGET = frozenset(
    {"host", "hostaddr", "port", "dbname", "options", "target_session_attrs", "load_balance_hosts"}
)
