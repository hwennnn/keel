"""Read and check what ``keel serve`` is given: the app spec, host and token, worker, lease and
queue values, and the store URL; and print to stderr without the store password.
"""

from __future__ import annotations

import math
import re
import sys
import traceback
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import quote, unquote

from keel.runtime.credentials import all_known_secrets, known_secrets, scrub, scrub_message
from keel.runtime.run import check_store
from keel.store.dialect import is_postgres, redact_dsn

_LOOPBACK = frozenset({"127.0.0.1", "::1"})


class ServeError(Exception):
    """An HTTP refusal: ``message`` is the body's ``error``, ``detail`` its ``detail``."""

    def __init__(self, status: int, message: str, detail: str | None = None) -> None:
        self.status = status
        self.message = message
        self.detail = detail
        super().__init__(message)


def print_stderr(
    text: str,
    store: str | None = None,
    *,
    one_line: bool = False,
    secrets: list[str] | None = None,
) -> None:
    """Print to stderr scrubbed as stored error text is; ``one_line`` folds a driver message.

    A worker's log is read outside the store, so a step error that echoes a provider key or a
    secret pattern is redacted here too. ``secrets`` are tenant credentials to redact as well;
    they go first, from the whole text, since one may hold a newline. Then each line is
    scrubbed on its own: a traceback can run past the 64 KB ``scrub_message`` reads, and no
    key spans a line.
    """

    if secrets:
        text = scrub(text, secrets)
    lines = (scrub_message(line, []) for line in text.split("\n"))
    cleaned = _scrub("\n".join(lines), store)
    if one_line:
        cleaned = " ".join(cleaned.split())
    print(cleaned, file=sys.stderr, flush=True)


def log_internal(exc: BaseException, store: str, tenant: str | None = None) -> None:
    """Log a handler failure. The HTTP body stays a generic 500.

    The headline and the traceback lose the credentials ``tenant``'s runs resolved in this
    process. With no ``tenant``, where the failing run's tenant is not known, they lose every
    tenant's: the log is the operator's, and no tenant reads it back.
    """

    log_store_error(
        exc,
        store,
        f"keel serve: InternalError {type(exc).__name__}: {exc}",
        tenant,
    )


def log_store_error(
    exc: BaseException, store: str, headline: str, tenant: str | None = None
) -> None:
    """Log ``headline`` and the traceback of ``exc``, scrubbed as ``log_internal`` says."""

    secrets = all_known_secrets() if tenant is None else list(known_secrets(tenant))
    detail = "".join(traceback.format_exception(exc))
    print_stderr(f"{headline}\n{detail}", store, secrets=secrets)


def resolve_host(explicit: str | None) -> str:
    """Loopback unless ``--host`` was passed; ``localhost`` folds to ``127.0.0.1``."""

    if explicit is None:
        return "127.0.0.1"
    host = explicit.strip()
    if not host:
        raise ServeError(400, "host is empty")
    if host.lower() == "localhost":
        return "127.0.0.1"
    return host


def is_loopback(host: str) -> bool:
    return host in _LOOPBACK or host.lower() == "localhost"


def require_token(host: str, token: str | None) -> None:
    if token is None and not is_loopback(host):
        raise ServeError(1, "a non-loopback host requires a token")


_HOST_NAME = re.compile(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\Z")
_HOST_V6 = re.compile(r"\[[0-9a-f:.]+\]\Z")


def allowed_hosts_value(flags: Iterable[str] | None, environ: str | None) -> tuple[str, ...]:
    """The extra ``Host`` names from ``--allowed-host`` and ``KEEL_SERVE_ALLOWED_HOSTS``.

    The flag repeats and the variable is a comma-separated list; both count. Each name is a
    DNS name or an address with no port, lower-cased. An IPv6 address is kept in brackets, as
    a ``Host`` header writes it. Raises ``ServeError`` for any other value.
    """

    given = list(flags or ())
    if environ is not None:
        given += [part for part in environ.split(",") if part.strip()]
    found: list[str] = []
    for value in given:
        name = _host_name(value)
        if name not in found:
            found.append(name)
    return tuple(found)


def _host_name(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ServeError(1, "allowed host is empty")
    name = value.strip().lower()
    if name.count(":") >= 2 and not name.startswith("["):
        name = f"[{name}]"
    if name.startswith("["):
        if _HOST_V6.fullmatch(name) is None:
            raise ServeError(1, f"allowed host {value.strip()!r} is not a host name or address")
        return name
    if ":" in name and _HOST_NAME.fullmatch(name.split(":", 1)[0]) is not None:
        raise ServeError(
            1, f"allowed host {value.strip()!r} must not include a port; give the name alone"
        )
    if _HOST_NAME.fullmatch(name) is None:
        raise ServeError(1, f"allowed host {value.strip()!r} is not a host name or address")
    return name


def require_public(host: str, token: str | None, allowed_hosts: Iterable[str]) -> None:
    """Refuse a non-loopback host that has no token or no allowed ``Host`` name.

    Off loopback, clients send the server's DNS name or address as ``Host``, and the service
    answers only the names it was given. With none it would answer ``403`` to every one of
    them, so it does not start.
    """

    if is_loopback(host):
        return
    named = any(True for _name in allowed_hosts)
    hint = "--allowed-host for each Host name or address clients will send"
    if token is None and not named:
        raise ServeError(1, f"a non-loopback host requires a token, and {hint}")
    require_token(host, token)
    if not named:
        raise ServeError(1, f"a non-loopback host requires {hint}")


def resolve_token(*, text: str | None, path: str | None, environ: str | None) -> str | None:
    """The bearer token from the file, ``--token``, or the environment; None when all are unset.

    Refuses set sources that disagree after trimming, a token file that is not UTF-8, and any
    value ``_checked`` rejects. The returned text is the secret; callers must not print it.
    """

    found: list[str] = []
    if path is not None:
        found.append(_checked(_read_token_file(path)))
    if text is not None:
        found.append(_checked(text.strip()))
    if environ is not None:
        found.append(_checked(environ.strip()))
    if not found:
        return None
    if any(value != found[0] for value in found):
        raise ServeError(
            1, "--token, --token-file and KEEL_SERVE_TOKEN give different tokens; set one"
        )
    return found[0]


def _read_token_file(path: str) -> str:
    try:
        raw = Path(path).read_bytes()
    except OSError as err:
        raise ServeError(1, "cannot read the token file") from err
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError as err:
        raise ServeError(1, "token file is not UTF-8") from err


def _checked(value: str) -> str:
    """Refuse an empty, non-ASCII, spaced, or control-character token without echoing it."""

    if value == "":
        raise ServeError(1, "token is empty")
    if any(ord(char) > 127 for char in value):
        raise ServeError(1, "token must be ASCII")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ServeError(1, "token contains a control character")
    if any(char.isspace() for char in value):
        raise ServeError(1, "token contains whitespace")
    return value


def workers_value(value: object) -> int:
    """An integer from 1 to 256. A string must be an ASCII decimal of at most 3 digits."""

    if isinstance(value, bool) or value is None:
        raise ValueError("workers must be an integer from 1 to 256")
    if isinstance(value, str):
        if not (value.isascii() and value.isdecimal() and len(value) <= 3):
            raise ValueError("workers must be an integer from 1 to 256")
        value = int(value)
    if isinstance(value, int) and 1 <= value <= 256:
        return value
    raise ValueError("workers must be an integer from 1 to 256")


_LEASE_TEXT = re.compile(r"[0-9]+(\.[0-9]+)?\Z")


def lease_value(value: object) -> float:
    """Seconds from 2 to 3600; a string must be an ASCII float literal."""

    if isinstance(value, bool) or value is None:
        raise ValueError("lease-seconds must be a finite number from 2 to 3600")
    if isinstance(value, str):
        if _LEASE_TEXT.fullmatch(value) is None:
            raise ValueError("lease-seconds must be a finite number from 2 to 3600")
        number = float(value)
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError("lease-seconds must be a finite number from 2 to 3600")
    if not math.isfinite(number) or number < 2 or number > 3600:
        raise ValueError("lease-seconds must be a finite number from 2 to 3600")
    return number


def request_seconds_value(value: object) -> float:
    """Seconds from 0.1 to 3600 a client has to send one whole request."""

    message = "request-seconds must be a finite number from 0.1 to 3600"
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    if isinstance(value, str):
        if _LEASE_TEXT.fullmatch(value) is None:
            raise ValueError(message)
        number = float(value)
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(message)
    if not math.isfinite(number) or number < 0.1 or number > 3600:
        raise ValueError(message)
    return number


def max_requests_value(value: object, workers: int) -> int:
    """How many connections are served at once: an integer from 1 to 4096.

    ``None`` is the default: 32, or ``workers + 8`` when that is more, since without
    ``--queue`` each run holds its request's thread and reads must still get one.
    """

    message = "max-requests must be an integer from 1 to 4096"
    if value is None:
        return max(32, workers + 8)
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, str):
        if not (value.isascii() and value.isdecimal() and len(value) <= 4):
            raise ValueError(message)
        value = int(value)
    if isinstance(value, int) and 1 <= value <= 4096:
        if value < workers + 2:
            raise ValueError(
                f"max-requests ({value}) must be at least workers plus 2 ({workers + 2}): "
                "without --queue each run holds a connection, and reads still need one"
            )
        return value
    raise ValueError(message)


def queue_flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError("queue must be true or false")


def queue_size_value(value: object) -> int:
    """An integer from 1 to 10000. A string must be an ASCII decimal of at most 5 digits."""

    message = "queue-size must be an integer from 1 to 10000"
    if isinstance(value, bool) or value is None:
        raise ValueError(message)
    if isinstance(value, str):
        if not (value.isascii() and value.isdecimal() and len(value) <= 5):
            raise ValueError(message)
        value = int(value)
    if isinstance(value, int) and 1 <= value <= 10000:
        return value
    raise ValueError(message)


_KEYWORD_DSN = re.compile(r"(?i)(?:^|\s)(?:host|hostaddr|port|dbname|user|password|sslmode)\s*=")


def _keyword_dsn(store: str) -> bool:
    """True for a libpq keyword string, which is not a SQLite path."""

    return "://" not in store and _KEYWORD_DSN.search(store) is not None


def accept_store(store: str) -> str:
    """Fold and check ``store``. Does not open a connection."""

    if _keyword_dsn(store):
        raise ServeError(1, "store looks like a keyword DSN; use a postgresql:// URL")
    try:
        return check_store(store)
    except (TypeError, ValueError) as err:
        raise _store_error(" ".join(_scrub(str(err), store).split())) from None


def prepare_store(store: str) -> str:
    """Check ``--store`` and probe Postgres; a SQLite path is not created.

    Raises ``ServeError`` with a one-line, password-free message for a missing driver, an
    empty URL, or a failed connect.
    """

    checked = accept_store(store)
    if is_postgres(checked):
        probe_postgres(checked)
    return checked


def probe_postgres(url: str) -> None:
    """Open and close one connection. A few seconds at most."""

    try:
        from keel.store.pgconn import open_session
    except ImportError:
        raise _store_error(
            "Postgres needs the postgres extra: pip install keel-runtime[postgres]"
        ) from None
    conn = None
    try:
        conn = open_session(url, connect_timeout=3, autocommit=True)
    except Exception as err:
        raise _store_error(_connect_message(url, err)) from None
    finally:
        if conn is not None:
            conn.close()


def _connect_message(url: str, err: BaseException) -> str:
    """One line. The driver text is not included; it quotes the password."""

    kind = type(err).__name__
    sqlstate = getattr(err, "sqlstate", None)
    label = f"{kind} {sqlstate}" if isinstance(sqlstate, str) and sqlstate else kind
    shown = _scrub(url, url)
    return " ".join(f"cannot connect to the store {shown}: {label}".split())


def _store_error(message: str) -> ServeError:
    """A store failure whose chain does not carry the driver exception."""

    wrapped = ServeError(1, message)
    wrapped.__cause__ = None
    wrapped.__context__ = None
    wrapped.__suppress_context__ = True
    return wrapped


def _scrub(text: str, store: str | None) -> str:
    """Hide a URL password and any copy of it quoted in a driver error.

    Literals go first because ``redact_dsn`` cuts a query password at the first space and
    would leave the rest for the literal pass to miss.
    """

    cleaned = text
    if store:
        for literal in _password_literals(store):
            cleaned = cleaned.replace(literal, "***")
    return redact_dsn(cleaned)


def _password_literals(store: str) -> list[str]:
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
