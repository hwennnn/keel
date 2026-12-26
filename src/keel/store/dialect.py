"""Rewrite the SQLite statements the runtime sends so Postgres can run them.

At execute time a Postgres connection translates ``?`` placeholders, ``INSERT OR IGNORE``,
``julianday('now')``, ``CAST(... AS REAL)`` and ``COLLATE BINARY``.
"""

import os
import re
import sqlite3
import stat
from urllib.parse import quote, unquote

from keel._units import DUST, MOST, MOST_DUST, PER_USD
from keel.errors import StoreUnavailable, UnknownStore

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


# A time that does not parse counts as this one: in every cap window, so that a row nobody can
# date never makes room under a cap.
_NEVER = "9999-12-31T00:00:00+00:00"
# ISO 8601 as programs write it: a date that exists, a time to the hour or finer, and an offset
# of at most 14 hours. The cast of anything else would fail the write that a trigger counts.
_PG_DATE = (
    "([0-9]{4}-((0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])|(0[469]|11)-(0[1-9]|[12][0-9]|30)"
    "|02-(0[1-9]|1[0-9]|2[0-8]))"
    "|([0-9]{2}(0[48]|[2468][048]|[13579][26])|([02468][048]|[13579][26])00)-02-29)"
)
_PG_TIME = (
    f"^(?!0000){_PG_DATE}([T ]([01][0-9]|2[0-3])(:[0-5][0-9](:[0-5][0-9]([.][0-9]+)?)?)?"
    "([Zz]|[+-](0[0-9]|1[0-4])(:?[0-5][0-9])?)?)?$"
)
_PG_OFFSET = ":.*([Zz]|[+-][0-9]{2}(:?[0-9]{2})?)$"


def utc_time(at: str, postgres: bool) -> str:
    """SQL for the moment the ISO text ``at`` names, as something that orders by time.

    Keel writes every time in UTC. Another program may write an offset, so the text cannot be
    compared as it is. A time with no offset is UTC, whatever the session's time zone, and one
    that does not parse is ``_NEVER``. On Postgres it is a ``timestamptz``. On SQLite it is ISO
    text in UTC, which orders by its bytes.

    Every time takes one form first: whole seconds, minutes and seconds filled in. A fraction is
    cut, never rounded, so a time stays in its own day, and no window starts inside a second.
    """

    if postgres:
        whole = f"regexp_replace({at}, '[.][0-9]+', '')"
        whole = f"regexp_replace({whole}, '^(.{{13}})([Zz+-]|$)', '\\1:00\\2')"
        return (
            f"(CASE WHEN {at} ~ '{_PG_TIME}' "
            f"THEN {whole} || CASE WHEN {whole} ~ '{_PG_OFFSET}' THEN '' ELSE '+00' END "
            f"ELSE '{_NEVER}' END)::timestamptz"
        )
    after, two = f"substr({at}, 11)", "[0-9][0-9]"

    def cut(text: str) -> str:
        # SQLite would round 23:59:59.9999 up to the next day, and reads no hour on its own.
        head = f"substr({text}, 1, 19)"
        return f"{head} || CASE length({head}) WHEN 13 THEN ':00' ELSE '' END"

    def moved(length: int, offset: str) -> str:
        return f"{cut(f'substr({at}, 1, length({at}) - {length})')} || {offset}"

    sign_to_minutes = f"substr({at}, -5, 3) || ':' || substr({at}, -2)"
    hours = f"substr({at}, -3) || ':00'"
    bare = cut(f"rtrim({at}, 'Zz')")
    whole = (
        f"CASE WHEN {after} GLOB '*[^-+0-9T :.Zz]*' THEN NULL "
        f"WHEN {after} GLOB '*[+-]{two}:{two}' THEN {moved(6, f'substr({at}, -6)')} "
        f"WHEN {after} GLOB '*[+-]{two}{two}' "
        f"THEN {moved(5, sign_to_minutes)} "
        f"WHEN {after} GLOB '*[+-]{two}' THEN {moved(3, hours)} "
        f"WHEN {after} GLOB '*[+-]*' THEN NULL "
        f"ELSE {bare} END"
    )
    # SQLite reads 31 February as 3 March, so the date has to come back as it was written.
    return (
        f"(CASE WHEN strftime('%Y-%m-%d', substr({at}, 1, 10)) IS NOT substr({at}, 1, 10) "
        f"OR {at} < '0001' "
        f"THEN '{_NEVER}' "
        f"ELSE COALESCE(strftime('%Y-%m-%dT%H:%M:%S', {whole}) || '+00:00', '{_NEVER}') END)"
    )


def utc_day(at: str, postgres: bool) -> str:
    """SQL for the UTC day of ``at`` (``utc_time``), as ``YYYY-MM-DD``."""

    moment = utc_time(at, postgres)
    if postgres:
        return f"to_char({moment} AT TIME ZONE 'UTC', 'YYYY-MM-DD')"
    return f"substr({moment}, 1, 10)"


def units_sql(usd: str, postgres: bool) -> str:
    """SQL for ``keel._units.units`` of the dollars in ``usd``, to the same unit."""

    if postgres:
        scaled = f"({usd} * {PER_USD}::float8)"
        dust = f"LEAST({scaled} * {DUST}::float8, {MOST_DUST}::float8)"
        return f"ceil(LEAST({scaled} - {dust}, {MOST}::float8))::bigint"
    scaled = f"({usd} * {float(PER_USD)!r})"
    cut = f"MIN({scaled} - MIN({scaled} * {DUST}, {MOST_DUST}), {MOST})"
    # SQLite may be built without ceil().
    return f"(CAST({cut} AS INTEGER) + ({cut} > CAST({cut} AS INTEGER)))"


def counted_since(postgres: bool) -> str:
    """SQL true for a spend row that counts in a cap window; it binds two ``?``.

    A live reservation with a lease counts in every window: its money is held now, whenever
    it was reserved. A reservation with no lease counts in every window while it was made at
    or after the first ``?``, the start of its bounded life (``UNLEASED_HOLD``), and after
    that as a charge made when it was reserved. A settled row counts in the window its ``at``
    falls in, the time it settled: at or after the second ``?``, the window's start. Bind
    both with ``window_params``. Times are compared as moments (``utc_time``), whatever offset
    they were written with. The caller leaves out released rows and expired leases.
    """

    since = f"{utc_time('at', postgres)} >= {'CAST(? AS timestamptz)' if postgres else '?'}"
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
# ``sslpassword`` is the passphrase of the client certificate's key.
_PASSWORD_KEY = re.compile(r"(?i)(?:[?&]|\b)(?:(?:ssl)?password|passwd|pwd)[ \t]*=[ \t]*")


def is_postgres(path: str) -> bool:
    """True when ``path`` is a Postgres URL (scheme in any case), not a SQLite file."""

    return bool(_SCHEME.match(path))


_KEYWORD_DSN = re.compile(r"(?i)(?:^|\s)(?:host|hostaddr|port|dbname|user|password|sslmode)\s*=")


def keyword_dsn(store: str) -> bool:
    """True for a libpq keyword string (``host=... password=...``), which is no SQLite path."""

    return "://" not in store and _KEYWORD_DSN.search(store) is not None


def refuse_keyword_dsn(store: str) -> None:
    """Raise ``ValueError`` for a keyword string. As a path it would make a SQLite file whose
    name holds the password. The message does not hold the text."""

    if keyword_dsn(store):
        raise ValueError(
            "the store looks like a keyword DSN (host=... dbname=...). Pass a postgresql:// URL, "
            "or the path of a SQLite file. Nothing was created."
        )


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
    if not is_postgres(path) and not has_file(path):
        raise UnknownStore(path)
    return path


def has_file(path: str) -> bool:
    """Whether the SQLite file ``path`` is there. ``StoreUnavailable`` when a folder on the way
    does not let this user look, so that a store nobody may read is not taken for a missing one."""

    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except PermissionError as err:
        # ``names`` imports this module.
        from keel.store.names import worded

        said = sqlite3.OperationalError(f"unable to open database file: {err.strerror}")
        raise worded(path, said) from err
    except (OSError, ValueError):
        return False


def redact_dsn(text: str) -> str:
    """Hide a password in a Postgres URL or a keyword DSN.

    A URL password runs through the last ``@`` before the host, so a slash or unencoded ``@``
    in it is hidden. A ``password=``, ``sslpassword=``, ``passwd=`` or ``pwd=`` query value (any
    case) runs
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


def shown_store(store: str) -> str:
    """A store as an error line names it: ``redact_dsn``, with the whole of ``store`` read as
    one URL, so a URL password that holds a space is hidden whole. For a store given on a
    command line, where the text is the store and nothing else. A copy of the password in
    another part of the URL, such as ``?options=``, is hidden too."""

    literals = password_literals(store)
    scheme = _SCHEME.match(store)
    if scheme is not None:
        rest = store[scheme.end() :]
        at = _userinfo_at(rest)
        if at >= 0 and ":" in rest[:at]:
            user = rest[:at].split(":", 1)[0]
            store = f"{store[: scheme.end()]}{user}:***{rest[at:]}"
    shown = redact_dsn(store)
    for literal in literals:
        shown = shown.replace(literal, "***")
    return shown


def password_literals(store: str) -> list[str]:
    """Password spellings in ``store``, raw and percent-coded, longest first.

    Pieces split by ``@`` are included so a host parse that swallowed part of the password
    cannot quote that piece.
    """

    found: list[str] = []

    def add(value: str) -> None:
        value = value.strip().strip("'\"")
        if len(value) < 3 or value in found:
            return
        found.append(value)
        decoded = unquote(value)
        if decoded != value and len(decoded) >= 3 and decoded not in found:
            found.append(decoded)
        encoded = quote(value, safe="")
        if encoded != value and len(encoded) >= 3 and encoded not in found:
            found.append(encoded)

    if "://" in store:
        rest = store.split("://", 1)[1]
        query = ""
        if "?" in rest:
            rest, query = rest.split("?", 1)
            for value in _query_passwords(query):
                add(value)
        if "@" in rest:
            userinfo, _host = rest.rsplit("@", 1)
            if ":" in userinfo:
                add(userinfo.split(":", 1)[1])
            for piece in userinfo.split("@")[1:]:
                add(piece)
    for value in _query_passwords(store):
        add(value)
    found.sort(key=len, reverse=True)
    return found


def _query_passwords(text: str) -> list[str]:
    """Every ``password=`` query value, through the next ``&``."""

    return re.findall(r"(?i)(?:^|[?&\s])password=([^&]*)", text)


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

    if store is None or not is_postgres(store):
        return redact_dsn(text)
    for literal in password_literals(store):
        text = text.replace(literal, "***")
    hidden = redact_dsn(text)
    try:
        from psycopg.conninfo import conninfo_to_dict

        password = conninfo_to_dict(store).get("password")
    except Exception:
        return hidden
    if isinstance(password, str) and password:
        hidden = hidden.replace(password, "***")
    return hidden


# SQLite's result codes for a file that is not a database, or is one that is damaged.
_NOT_A_DATABASE = (26, 11)
_SQLITE_REFUSALS: tuple[tuple[int, str, str], ...] = (
    (
        8,
        "readonly database",
        "cannot be written: the file or its folder is read-only for this user ({said}). "
        "Nothing more was stored. Give this user write access to both, then try again.",
    ),
    (
        14,
        "unable to open database file",
        "cannot be opened ({said}): check that its folder exists and that this user may "
        "read and write it, then try again.",
    ),
    (
        13,
        "disk is full",
        "cannot be written: the disk is full ({said}). Nothing more was stored. Free some "
        "space on it, then try again.",
    ),
    (
        10,
        "disk i/o error",
        "cannot be read or written ({said}): check the disk the file is on.",
    ),
)


def sqlite_refusal(shown: str, err: BaseException) -> str | None:
    """One line for a file SQLite cannot open or write, or None for any other error."""

    if not isinstance(err, sqlite3.OperationalError):
        return None
    said = " ".join(str(err).split())
    code = getattr(err, "sqlite_errorcode", None)
    for number, text, words in _SQLITE_REFUSALS:
        if text in said.lower() or (code is not None and int(code) & 0xFF == number):
            return f"{shown} {words.format(said=said)}"
    return None


def store_away(err: BaseException) -> bool:
    """True for a failure of the store that may pass by itself: one that stayed away
    (``StoreUnavailable``), or the driver's own class for a server or a file that could not
    serve the call, such as no free connection, a serialization failure, a lost connection or
    a file that cannot be opened. False for a statement the store does not know."""

    if isinstance(err, StoreUnavailable):
        return True
    if isinstance(err, sqlite3.OperationalError):
        return getattr(err, "sqlite_errorcode", None) != sqlite3.SQLITE_ERROR
    try:
        import psycopg
    except ImportError:
        return False
    return isinstance(err, psycopg.OperationalError | psycopg.InterfaceError)


def _sqlite_failure(store: str | None, err: BaseException) -> str | None:
    """One line for a SQLite file that cannot be used as a store, or None for another error."""

    if not isinstance(err, sqlite3.DatabaseError):
        return None
    shown = f"store {store}" if store is not None and not is_postgres(store) else "the store"
    said = " ".join(str(err).split())
    code = getattr(err, "sqlite_errorcode", None)
    primary = None if code is None else int(code) & 0xFF
    lowered = said.lower()
    if primary in _NOT_A_DATABASE or "not a database" in lowered or "malformed" in lowered:
        return (
            f"{shown} is not a SQLite database Keel can read ({said}). Name the file a run "
            "or keel migrate made, a path that does not exist yet, or a postgresql:// URL."
        )
    if not isinstance(err, sqlite3.OperationalError):
        return None
    refused = sqlite_refusal(shown, err)
    if refused is not None:
        return refused
    if primary == 5 or "database is locked" in lowered:
        return (
            f"{shown} is locked by another connection ({said}). Nothing was changed. Close "
            "the sqlite3 shell, database browser or backup that holds it, and try again."
        )
    return None


def store_failure(store: str | None, err: BaseException) -> str | None:
    """One line for an error that is the store's, or ``None`` for any other error.

    A SQLite file that is not a database, is read-only, locked or on a full disk; a store
    that stayed away (``StoreUnavailable``); a Postgres role that may not do what was asked, or
    cannot use the schema; and a Postgres ``OperationalError``, or a URL the driver cannot read.
    The Postgres line has the store URL with its password hidden, the error's class name and its
    SQLSTATE. For a session that never opened, the driver's own text is left out: it can quote
    the password. For an error inside a running command, such as a deadlock or a connection lost
    mid-command, the driver's text follows, with the password hidden.
    """

    if isinstance(err, StoreUnavailable):
        return str(err)
    file_words = _sqlite_failure(store, err)
    if file_words is not None:
        return file_words
    try:
        import psycopg
        from psycopg.conninfo import conninfo_to_dict
    except ImportError:
        return None
    postgres = store is not None and is_postgres(store)
    shown = shown_store(store) if store is not None and postgres else "the Postgres store"
    if isinstance(err, psycopg.errors.InsufficientPrivilege):
        detail = " ".join(hide_store_password(store, str(err)).split())
        return (
            f"the database role of the store {shown} may not do this: {detail}. Nothing was "
            "changed. Reading runs takes the reader role; starting, ticking and steering runs "
            "(approve, deny, signal, cancel, pause, retry, label) the writer; keel migrate and "
            "keel runs prune the migrator. Use a store URL of that role, and see keel grants."
        )
    if isinstance(err, psycopg.errors.InvalidSchemaName):
        detail = " ".join(hide_store_password(store, str(err)).split())
        return (
            f"the database role of the store {shown} cannot use the schema: {detail}. Nothing "
            "was changed. Create the store with keel migrate, then run keel grants --apply, "
            "both as the role that owns the schema."
        )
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
    """The ``$$`` or ``$tag$`` opener that the ``$`` at ``index`` starts, if it starts one."""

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
