"""Rewrite the SQLite statements the runtime sends so Postgres can run them.

At execute time a Postgres connection translates ``?`` placeholders, ``INSERT OR IGNORE``,
``julianday('now')``, ``CAST(... AS REAL)`` and ``COLLATE BINARY``.
"""

import os
import re
import sqlite3
from pathlib import Path
from urllib.parse import unquote

from keel.errors import UnknownStore

# An insert that omits its identity column still needs ``lastrowid``.
_IDENTITY = {"events": "seq", "spend": "id"}

_IGNORE = re.compile(r"INSERT\s+OR\s+IGNORE\s+INTO\s+", re.IGNORECASE)
_INSERT_TABLE = re.compile(r"INSERT\s+INTO\s+([A-Za-z_][\w]*)\b", re.IGNORECASE)
# The Julian day number of the current instant, fractional like SQLite's.
_JULIAN_NOW = re.compile(r"julianday\(\s*'now'\s*\)", re.IGNORECASE)
_PG_JULIAN_NOW = "(extract(epoch from now()) / 86400.0 + 2440587.5)"
# SQLite REAL is float8 but Postgres REAL is float4, which rounds an epoch to 128-second steps.
_AS_REAL = re.compile(r"\bAS\s+REAL\s*\)", re.IGNORECASE)
# SQLite's BINARY collation and Postgres's "C" both order text by its bytes.
_BINARY = re.compile(r"\bCOLLATE\s+BINARY\b", re.IGNORECASE)
# The last code point, and the gap UTF-8 cannot encode.
_LAST_CHAR = 0x10FFFF
_SURROGATES = (0xD800, 0xDFFF)

# ``key`` starts with a prefix, written as a range so the primary key serves it; bind
# ``prefix_range(prefix)``. ``substr(key, 1, n) = prefix`` reads every row of the table. The
# range is only the prefix's keys when text is ordered by its bytes. SQLite's index on a TEXT
# primary key is; Postgres orders by the database's collation, so there the range names "C" and
# the ``idempotency_key_c`` index serves it.
KEY_STARTS = "(key COLLATE BINARY >= ? AND key COLLATE BINARY < ?)"


def counted_since(postgres: bool) -> str:
    """SQL true for a spend row that counts in a cap window; it binds two ``?``.

    A live reservation with a lease counts in every window: its money is held now, whenever
    it was reserved. A reservation with no lease counts in every window while it was made at
    or after the first ``?``, the start of its bounded life (``UNLEASED_HOLD``), and after
    that as a charge made when it was reserved. A settled row counts in the window its ``at``
    falls in, the time it settled: at or after the second ``?``, the window's start. Bind
    both with ``window_params``. The ``at`` texts are compared as timestamps on Postgres,
    where text follows the database's collation. SQLite compares text by its bytes
    (``BINARY``), which orders the UTC ``isoformat`` text Keel writes as the times it names
    (``+`` sorts before ``.``, so a whole second sorts before its fractions). The caller
    leaves out released rows and expired leases.
    """

    since = "CAST(at AS timestamptz) >= CAST(? AS timestamptz)" if postgres else "at >= ?"
    return f"((status = 'reserved' AND (lease_expires_at IS NOT NULL OR {since})) OR {since})"


def prefix_range(prefix: str) -> tuple[str, str]:
    """``(low, high)``: a text starts with ``prefix`` exactly when ``low <= text < high``.

    That holds where text is ordered by its UTF-8 bytes, which is code point order. ``high`` is
    ``prefix`` with its last character replaced by the next one. A last character that has no
    next one is dropped first, since nothing sorts between it and the character before it.

    Raises:
        ValueError: ``prefix`` is empty or only the last code point, so no text is past it.
    """

    head = prefix.rstrip(chr(_LAST_CHAR))
    if not head:
        raise ValueError(
            "a key prefix must hold a character that has a next one. "
            "This is a bug in Keel; please report it."
        )
    following = ord(head[-1]) + 1
    if _SURROGATES[0] <= following <= _SURROGATES[1]:
        following = _SURROGATES[1] + 1
    return prefix, head[:-1] + chr(following)


def adapt_sql(sql: str) -> tuple[str, str | None]:
    """Return Postgres SQL and the identity column to read back, if any."""

    text = sql.strip().rstrip(";")
    if _IGNORE.match(text):
        text = _IGNORE.sub("INSERT INTO ", text, count=1)
        if "ON CONFLICT" not in text.upper():
            text = f"{text} ON CONFLICT DO NOTHING"
    identity = None
    inserted = _INSERT_TABLE.match(text)
    if inserted and "RETURNING" not in text.upper():
        identity = _IDENTITY.get(inserted.group(1).lower())
        if identity:
            text = f"{text} RETURNING {identity}"
    text = _JULIAN_NOW.sub(_PG_JULIAN_NOW, text)
    text = _AS_REAL.sub("AS DOUBLE PRECISION)", text)
    text = _BINARY.sub('COLLATE "C"', text)
    return _placeholders(text), identity


_SCHEME = re.compile(r"postgres(?:ql)?://", re.IGNORECASE)
_PASSWORD_KEY = re.compile(r"(?i)(?:[?&]|\b)(?:password|passwd|pwd)[ \t]*=[ \t]*")


def is_postgres(path: str) -> bool:
    """True when ``path`` is a Postgres URL (scheme in any case), not a SQLite file."""

    return bool(_SCHEME.match(path))


def store_path(store: object, who: str) -> str:
    """``store`` as text: a SQLite path (``str`` or ``os.PathLike``) or a Postgres URL."""

    if isinstance(store, os.PathLike):
        store = os.fspath(store)
    if not isinstance(store, str) or not store.strip():
        raise TypeError(f"{who} store must be a database path or URL, not {type(store).__name__}")
    return store


def existing_store(store: object, who: str) -> str:
    """``store_path``, raising ``UnknownStore`` for a SQLite file that is not there."""

    path = store_path(store, who)
    if not is_postgres(path) and not Path(path).is_file():
        raise UnknownStore(path)
    return path


def redact_dsn(text: str) -> str:
    """Hide a password in a Postgres URL or a keyword DSN.

    A URL password runs through the last ``@`` before the host, so a slash or unencoded ``@``
    in it is hidden. A ``password=``, ``passwd=`` or ``pwd=`` query value (any case) runs
    through the next ``&`` or the end, spaces included; a keyword DSN value ends at whitespace
    unless quoted. When percent-decoding the text shows such a parameter, as in a mis-encoded
    ``?password%3D...``, the decoded text is returned with it hidden.
    """

    clean = _redact_password_params(_redact_url_userinfo(text))
    decoded = clean
    # Up to three rounds, for a URL encoded more than once.
    for _ in range(3):
        if "%" not in decoded:
            break
        decoded = unquote(decoded)
        hidden = _redact_password_params(_redact_url_userinfo(decoded))
        if hidden != decoded:
            return hidden
    return clean


# Postgres error classes for a session that never opened: connection, authorization, and a
# database name the server does not have. 57P03 is "cannot connect now".
_CONNECT_CLASSES = ("08", "28", "3D")


# How the driver's text starts for a connection that never opened, when it has no SQLSTATE.
_CONNECT_TEXT = (
    "connection failed",
    "connection timeout",
    "could not connect",
    "could not translate host name",
)


def connect_failure(err: BaseException) -> bool:
    """True when ``err`` is a Postgres session that never opened: refused, unreachable, the
    wrong password or database, or a server that cannot take connections now."""

    try:
        import psycopg
    except ImportError:
        return False
    if not isinstance(err, psycopg.OperationalError):
        return False
    sqlstate = err.sqlstate
    if sqlstate is not None:
        return sqlstate[:2] in _CONNECT_CLASSES or sqlstate == "57P03"
    if isinstance(err, psycopg.errors.ConnectionTimeout):
        return True
    if str(err).strip().lower().startswith(_CONNECT_TEXT):
        return True
    frame = err.__traceback__
    while frame is not None:
        code = frame.tb_frame.f_code
        if code.co_name == "connect" and "psycopg" in code.co_filename:
            return True
        frame = frame.tb_next
    return False


def hide_store_password(store: str | None, text: str) -> str:
    """``text`` with ``redact_dsn`` applied and the store URL's own password hidden."""

    hidden = redact_dsn(text)
    if store is None or not is_postgres(store):
        return hidden
    try:
        from psycopg.conninfo import conninfo_to_dict

        password = conninfo_to_dict(store).get("password")
    except Exception:
        return hidden
    if isinstance(password, str) and password:
        hidden = hidden.replace(password, "***")
    return hidden


def store_failure(store: str | None, err: BaseException) -> str | None:
    """One line for a Postgres store error, or ``None`` for any other error.

    That is an ``OperationalError``, or a URL the driver cannot read. The line has the store
    URL with its password hidden, the error's class name and its SQLSTATE. For a session that
    never opened, the driver's own text is left out: it can quote the password. For an error
    inside a running command, such as a deadlock or a connection lost mid-command, the
    driver's text follows, with the password hidden.
    """

    try:
        import psycopg
        from psycopg.conninfo import conninfo_to_dict
    except ImportError:
        return None
    postgres = store is not None and is_postgres(store)
    shown = redact_dsn(store) if store is not None and postgres else "the Postgres store"
    if isinstance(err, psycopg.ProgrammingError) and err.sqlstate is None and store and postgres:
        # The driver raises this for a URL it cannot read, and for a statement it cannot
        # send. Only the first is the caller's to fix, so the URL is read again to tell.
        try:
            conninfo_to_dict(store)
        except psycopg.ProgrammingError:
            return f"the Postgres driver cannot read the store URL {shown}"
        return None
    if not isinstance(err, psycopg.OperationalError):
        return None
    sqlstate = err.sqlstate
    label = f"{type(err).__name__} {sqlstate}" if sqlstate else type(err).__name__
    if connect_failure(err):
        return f"cannot connect to the store {shown}: {label}"
    detail = " ".join(hide_store_password(store, str(err)).split())
    said = f"{label}: {detail}" if detail else label
    if sqlstate is None:
        return f"lost the connection to the store {shown} during the command: {said}"
    return f"the store {shown} stopped the command: {said}"


def _redact_password_params(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    for match in _PASSWORD_KEY.finditer(text):
        pieces.append(text[cursor : match.start()])
        pieces.append(match.group(0))
        start = match.end()
        if start < len(text) and text[start] in "'\"":
            end = text.find(text[start], start + 1)
            cursor = len(text) if end < 0 else end + 1
        elif match.group(0)[0] in "?&":
            end = text.find("&", start)
            cursor = len(text) if end < 0 else end
        else:
            end = start
            while end < len(text) and text[end] not in " \t\r\n&#":
                end += 1
            cursor = end
        pieces.append("***")
    pieces.append(text[cursor:])
    return "".join(pieces)


def _redact_url_userinfo(text: str) -> str:
    """Hide a URL password through the ``@`` that ends userinfo, even if it holds ``/?#``."""

    pieces: list[str] = []
    cursor = 0
    for match in _SCHEME.finditer(text):
        pieces.append(text[cursor : match.end()])
        start = match.end()
        end = start
        while end < len(text) and text[end] not in " \t\r\n":
            end += 1
        token = text[start:end]
        at = _userinfo_at(token)
        if at >= 0 and ":" in token[:at]:
            user = token[:at].split(":", 1)[0]
            pieces.append(f"{user}:***{token[at:]}")
        else:
            pieces.append(token)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _userinfo_at(token: str) -> int:
    """Index of the ``@`` after ``user:password``, or -1 when there is none."""

    seen_colon = False
    last_at = -1
    for index, char in enumerate(token):
        if char == ":" and last_at < 0:
            seen_colon = True
        elif char == "@" and seen_colon:
            last_at = index
        elif char in "/?#" and last_at >= 0:
            return last_at
        elif char in "/?#" and not seen_colon:
            return -1
    return last_at


def _placeholders(sql: str) -> str:
    """Turn ``?`` into ``%s`` outside quoted, dollar-quoted, and commented text."""

    pieces: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        if sql.startswith("--", index):
            end = sql.find("\n", index)
            end = length if end < 0 else end + 1
            pieces.append(sql[index:end])
            index = end
            continue
        if sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            end = length if end < 0 else end + 2
            pieces.append(sql[index:end])
            index = end
            continue
        if sql[index] == "$":
            tag = _dollar_quote_at(sql, index)
            if tag is not None:
                close = sql.find(tag, index + len(tag))
                end = length if close < 0 else close + len(tag)
                pieces.append(sql[index:end])
                index = end
                continue
        quote = sql[index]
        if quote in {"'", '"'}:
            end = index + 1
            while end < length:
                if sql[end] == quote:
                    if end + 1 < length and sql[end + 1] == quote:
                        end += 2
                        continue
                    end += 1
                    break
                end += 1
            pieces.append(sql[index:end])
            index = end
            continue
        if quote == "?":
            pieces.append("%s")
        else:
            pieces.append(quote)
        index += 1
    return "".join(pieces)


def _dollar_quote_at(sql: str, index: int) -> str | None:
    """The ``$$`` or ``$tag$`` opener at ``index``, if one starts there."""

    if index >= len(sql) or sql[index] != "$":
        return None
    end = index + 1
    if end < len(sql) and (sql[end].isalpha() or sql[end] == "_"):
        end += 1
        while end < len(sql) and (sql[end].isalnum() or sql[end] == "_"):
            end += 1
    if end < len(sql) and sql[end] == "$":
        return sql[index : end + 1]
    return None


def missing_relation(err: BaseException) -> bool:
    """True only for a missing table, so a status read of an unmigrated database is empty."""

    if isinstance(err, sqlite3.OperationalError):
        return "no such table" in str(err).lower()
    try:
        import psycopg
    except ImportError:
        return False
    return isinstance(err, psycopg.errors.UndefinedTable)
