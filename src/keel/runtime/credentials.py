"""Hand a tool step its tenant's credential, and keep the secret out of everything the run keeps.

``current_credential`` asks the run's ``credentials(tenant_id, system)`` resolver for the running
tool step's secret and remembers it for the tenant, for as long as the process lives. Before a
step's result, error message or check reason is stored or passed on, every remembered secret
becomes ``[redacted]``, in the forms ``_forms`` lists: as given, escaped the way ``repr`` and
JSON write it, percent-encoded, hex, and base64 at any byte offset. A model provider's API key
that a Keel client or wrapper was built with (``remember_key``) is redacted the same way. That
is all the store loses: no pattern runs over stored text (``store_text``, ``scrub_result``),
so a replay sees what the live call saw, and a ``KEEL_SECRET_ENV`` value is kept as produced
and masked on every way out (``display_secrets``). Patterns are for display:
``scrub_message`` and ``public_message`` mask text that leaves the process (logs, an HTTP
``detail``, Temporal) with broad masking (``keel.runtime.secret_names.mask_secrets``).

A secret that reaches the store some other way is not caught: one the tool got without
``current_credential``, one that was encoded twice, encrypted, hashed or split, and one in the
run's ``input``.
"""

import base64
import json
import os
import re
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, overload
from urllib.parse import quote, quote_plus

from keel.errors import CredentialInError
from keel.runtime.secret_names import known_formats, mask_secrets
from keel.store.dialect import redact_dsn

# ``credentials(tenant_id, system)``: the secret a tool step may use for that system.
CredentialResolver = Callable[[str, str], str]

# (resolver, tenant, system, the tenant's remembered secrets) for the tool step now running.
tool_credential: ContextVar[tuple[CredentialResolver | None, str, str, list[str]] | None] = (
    ContextVar("keel_tool_credential", default=None)
)


REDACTED = "[redacted]"


_MIN_CREDENTIAL = 6

# The newest secrets and tenants are kept, so a process that serves many tenants or rotates
# tokens for years does not grow without bound. ``current_credential`` moves a secret to the
# newest end each time it is resolved, so a tenant loses only a secret none of its steps has
# asked for while 256 others were resolved.
_SECRETS_KEPT = 256
_TENANTS_KEPT = 1024
# Provider keys, counted by spelling. ``remember_key`` moves a key to the newest end each time a
# client is built with it, so only a key no client has used for a long time is dropped; one
# process may hold a client per tenant, so the cap is the tenants' and not the secrets'.
_PROVIDER_KEYS_KEPT = 1024
# Real provider keys run to 40 characters and more; a shorter value is a placeholder.
_MIN_PROVIDER_KEY = 16
_KNOWN: OrderedDict[str, list[str]] = OrderedDict()
_KNOWN_LOCK = threading.Lock()
_PROVIDER_KEYS: list[str] = []


def known_secrets(tenant_id: str) -> list[str]:
    """The live list of secrets this process resolved for ``tenant_id``.

    Shared by every run of the tenant, so a client a tool built in one step, attempt or run and
    reused in the next is still redacted there.
    """

    with _KNOWN_LOCK:
        secrets = _KNOWN.setdefault(tenant_id, [])
        _KNOWN.move_to_end(tenant_id)
        while len(_KNOWN) > _TENANTS_KEPT:
            _KNOWN.popitem(last=False)
        return secrets


def all_known_secrets() -> list[str]:
    """Every secret this process remembers, for every tenant.

    For text only the operator reads and no tenant gets back, such as a worker's log, when the
    tenant is not known where it is written. Never for text a caller is sent: a tenant could
    then learn another's secret by sending a guess and reading what comes back redacted.
    """

    with _KNOWN_LOCK:
        return list(dict.fromkeys(secret for held in _KNOWN.values() for secret in held))


def remember_key(key: object) -> None:
    """Redact ``key``, a model provider's API key, from every message this process stores.

    Keel's provider clients and ``wrap_messages`` and ``wrap_openai`` call it with the key they
    send, since a provider can echo it in an error body. A key that is not a string, is
    shorter than 16 characters, or is made only of letters is ignored: a local server's
    placeholder such as ``ollama`` or ``lm-studio`` is not a secret, and redacting it would
    mangle every message that names the server. Each call makes ``key`` the newest one kept;
    past 1,024 the key used least recently is dropped.
    """

    if not isinstance(key, str):
        return
    bare = key.strip()
    if len(bare) < _MIN_PROVIDER_KEY or bare.isalpha():
        return
    with _KNOWN_LOCK:
        for copy in dict.fromkeys((key, key.strip())):
            if copy in _PROVIDER_KEYS:
                _PROVIDER_KEYS.remove(copy)
            _PROVIDER_KEYS.append(copy)
        del _PROVIDER_KEYS[:-_PROVIDER_KEYS_KEPT]


# Env vars, comma separated, whose values are secrets every way out masks, the approval view
# included: ``KEEL_SECRET_ENV=STRIPE_KEY,DB_PASSWORD``. Masked on display only: the store keeps
# them, so a later step, a model reply and a replay see the value the run produced.
SECRET_ENV = "KEEL_SECRET_ENV"
# A registered value is matched exactly, anywhere in a text. A shorter one is a word or a
# number (``admin``, ``guest``, ``1234``) and would hide ordinary text, so it is refused.
MIN_SECRET_ENV = 8
# The names already warned about, so a value read on every display warns once per process.
_WARNED: set[str] = set()
# What the caller of ``public_message`` sent (``echoed``): a registered value spelled inside it
# is the caller's own, so the display pass leaves it as sent (``display_secrets``).
_SPARED: ContextVar[tuple[str, ...]] = ContextVar("keel_spared", default=())


def env_secrets() -> list[str]:
    """The values of the env vars ``KEEL_SECRET_ENV`` names, read now.

    A name that is not set gives nothing. A value shorter than 8 characters once stripped is
    refused: it is ignored, with one ``UserWarning`` per name and process, since so short a
    value matches ordinary words and numbers wherever it is masked. Refused, not fatal: this
    list is read on every display (a log line, an HTTP error), and an error there would hide
    the one being shown. The value as set and stripped are both kept.
    """

    found: list[str] = []
    for name in os.environ.get(SECRET_ENV, "").split(","):
        value = os.environ.get(name.strip()) if name.strip() else None
        if value is None:
            continue
        if len(value.strip()) < MIN_SECRET_ENV:
            _warn_short(name.strip())
            continue
        found += [copy for copy in dict.fromkeys((value, value.strip())) if copy not in found]
    return found


def _warn_short(name: str) -> None:
    with _KNOWN_LOCK:
        if name in _WARNED:
            return
        _WARNED.add(name)
    warnings.warn(
        f"{SECRET_ENV} names {name}, whose value is shorter than {MIN_SECRET_ENV} characters: "
        "it is not masked, since so short a value also matches ordinary text. Use a longer "
        "secret, or leave it out of KEEL_SECRET_ENV.",
        UserWarning,
        stacklevel=3,
    )


def display_secrets() -> list[str]:
    """The registered env values (``env_secrets``) the shared detector masks on every way out
    (``keel.runtime.secret_names.known_formats``), less one spelled inside what the caller of
    ``public_message`` sent: a caller who sends a guess learns nothing from the answer."""

    found = env_secrets()
    spared = _SPARED.get()
    if not found or not spared:
        return found
    return [
        value
        for value in found
        if not any(form in sent for form in _forms(value)[0] for sent in spared)
    ]


def registered_secrets() -> list[str]:
    """The secrets this process masks by exact value on every way out: the provider keys
    ``remember_key`` holds and the values of the env vars ``KEEL_SECRET_ENV`` names.

    A provider key and a tenant's credential from ``current_credential`` are also redacted
    before anything is stored (``exact_secrets``); a ``KEEL_SECRET_ENV`` value is not.
    """

    with _KNOWN_LOCK:
        keys = list(_PROVIDER_KEYS)
    return [*keys, *(value for value in env_secrets() if value not in keys)]


def exact_secrets(secrets: list[str]) -> list[str]:
    """``secrets`` (a tenant's credentials) and the provider keys ``remember_key`` holds: the
    values redacted by value before anything is stored.

    A step's result, a ``durable_tool`` result, a stored model reply, an error and an error's
    class name are scrubbed with these and with no pattern: a result is data the caller asked
    for, and a pattern would also take a value that only looks like a secret. Both kinds are
    secrets by how Keel got them (a tool asked for the credential; a client was built with the
    key, 16 characters or more and not only letters), so the live value and the stored one
    lose them alike and a replay sees what the live call saw. A ``KEEL_SECRET_ENV`` value is
    not among them: it is an operator's word for a secret, which may also be ordinary data
    (``postgres``), so the store keeps it and every way out masks it (``display_secrets``).
    """

    with _KNOWN_LOCK:
        keys = list(_PROVIDER_KEYS)
    return [*secrets, *(key for key in keys if key not in secrets)]


def scrub_result(value: Any, secrets: list[str]) -> Any:
    """``value`` as a result is stored and passed on: ``scrub`` with ``exact_secrets``."""

    return scrub(value, exact_secrets(secrets))


def scope_secrets() -> list[str]:
    """The secrets of the tenant whose tool step is running here, or none outside one."""

    scope = tool_credential.get()
    return [] if scope is None else scope[3]


def current_credential() -> str:
    """Resolve the secret for this run's tenant and the current tool step's system.

    Call it inside a tool function or ``reconcile``; ``credentials(tenant_id, system)``
    supplies it. That is a ``run()`` tool step, or a ``durable_tool`` that has a tenant and a
    declared ``system``. Keel never stores it: a copy in what any step of the tenant's runs
    returns or raises afterwards becomes ``[redacted]`` before the result, the error message
    or a check reason is stored, passed on, or written to a span. That covers the secret as
    given, stripped, ``repr``- or JSON-escaped, percent-encoded, hex, and base64 (alone or
    inside a longer value such as ``user:secret``). It does not cover a
    secret encoded twice, encrypted or hashed.
    The process remembers the 256 secrets a tenant resolved most recently; each call makes
    its secret the newest, so only one that no step asked for while 256 others were resolved is
    forgotten, and a copy of it a client still holds is then stored as it is.
    Raises ``RuntimeError`` outside a tool step, with no resolver, or for a blank secret, and
    ``ValueError`` for a secret shorter than 6 characters.
    """

    scope = tool_credential.get()
    if scope is None:
        raise RuntimeError(
            "current_credential() only works inside a tool step, or inside a durable_tool "
            "that has a tenant: pass tenant_id=, credentials= and system= to the wrapper or "
            "to durable_tool"
        )
    resolver, tenant, system, seen = scope
    if not system:
        # Only a ``durable_tool`` can get here: a ``run()`` tool step always names a system.
        raise RuntimeError(
            "current_credential() needs the tool's system: declare system= on durable_tool"
        )
    if resolver is None:
        raise RuntimeError(
            "this run has no credentials resolver: pass credentials= to run(), App, the "
            "wrapper or durable_tool"
        )
    secret = resolver(tenant, system)
    if not isinstance(secret, str) or not secret.strip():
        raise RuntimeError(f"credentials for system {system!r} must be a non-blank string")
    if len(secret.strip()) < _MIN_CREDENTIAL:
        # Redaction replaces every copy in stored output; a value this short also matches
        # ordinary text, so the stored result would be mangled and the secret easy to guess.
        raise ValueError(
            f"credentials for system {system!r} must be at least {_MIN_CREDENTIAL} characters "
            "so redaction can find them without matching ordinary text"
        )
    # A tool that strips a secret read from a file (``"tok\n"``) leaks the stripped copy.
    with _KNOWN_LOCK:
        # Newest last, also when it is already held: a secret a long-lived client asks for on
        # every step is then never the one dropped.
        for copy in dict.fromkeys((secret, secret.strip())):
            if copy in seen:
                seen.remove(copy)
            seen.append(copy)
        del seen[:-_SECRETS_KEPT]
    return secret


_BASE64_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/-_")
# Base64 characters that encode only the secret. Fewer would also match ordinary text.
_MIN_BASE64_RUN = 7


@lru_cache(maxsize=4096)
def _forms(secret: str) -> tuple[tuple[str, ...], tuple[tuple[str, bool, bool], ...]]:
    """The spellings of ``secret`` to redact: literal texts, and base64 runs.

    A base64 run is ``(text, before, after)``. Base64 packs three bytes into four characters, so
    a secret that follows one or two other bytes (``user:secret``) is spelled differently at
    each offset, and the characters at its edges mix its bits with its neighbours'. The run is
    the characters that hold only the secret; ``before`` and ``after`` say a mixed character
    sits on that side, and it is redacted with the run.
    """

    raw = secret.encode()
    escaped = raw.decode("latin-1").encode("unicode_escape").decode("ascii")
    escaped_text = secret.encode("unicode_escape").decode("ascii")
    literal = {secret, raw.hex(), raw.hex().upper()}
    for text in (escaped, escaped_text):
        literal |= {text, text.replace("'", "\\'"), text.replace('"', '\\"')}
    literal |= {json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]}
    for encoded in (quote(secret, safe=""), quote(secret), quote_plus(secret)):
        literal |= {encoded, re.sub(r"%[0-9A-F]{2}", lambda found: found[0].lower(), encoded)}
    runs: set[tuple[str, bool, bool]] = set()
    for lead in range(3):
        text = base64.b64encode(b"\0" * lead + raw).decode().rstrip("=")
        cut = (len(raw) + lead) % 3 != 0
        run = text[(0, 2, 3)[lead] : len(text) - (1 if cut else 0)]
        if len(run) >= _MIN_BASE64_RUN:
            runs |= {(run, lead > 0, cut), (run.replace("+", "-").replace("/", "_"), lead > 0, cut)}
    by_length = sorted(literal, key=len, reverse=True)
    return tuple(by_length), tuple(sorted(runs, key=lambda run: len(run[0]), reverse=True))


def _without_run(text: str, run: str, before: bool, after: bool, mask: str = REDACTED) -> str:
    """``text`` with each ``run`` redacted, with the mixed character on each flagged side."""

    kept: list[str] = []
    done = 0
    at = text.find(run)
    while at >= 0:
        start = at - 1 if before and at > done and text[at - 1] in _BASE64_CHARS else at
        end = at + len(run)
        if after and end < len(text) and text[end] in _BASE64_CHARS:
            end += 1
        while end < len(text) and text[end] == "=" and end - at - len(run) < 3:
            end += 1
        kept += [text[done:start], mask]
        done = end
        at = text.find(run, end)
    kept.append(text[done:])
    return "".join(kept)


@lru_cache(maxsize=256)
def _all_forms(
    secrets: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, bool, bool], ...]]:
    forms = [_forms(secret) for secret in secrets]
    # Longest first, so a secret that contains another goes whole.
    literal = sorted({item for found in forms for item in found[0]}, key=len, reverse=True)
    return tuple(literal), tuple(run for found in forms for run in found[1])


def _scrub_text(text: str, secrets: tuple[str, ...], mask: str = REDACTED) -> str:
    literal, runs = _all_forms(secrets)
    for item in literal:
        if item in text:
            text = text.replace(item, mask)
    for run, before, after in runs:
        if run in text:
            text = _without_run(text, run, before, after, mask)
    return text


def scrub_with(text: str, secrets: list[str], mask: str) -> str:
    """``text`` with every form of ``secrets`` (``_forms``) replaced by ``mask``: the exact-value
    pass of the shared detector (``keel.runtime.secret_names.known_formats``)."""

    return _scrub_text(text, tuple(secrets), mask) if secrets and text else text


@overload
def scrub(value: str, secrets: list[str]) -> str: ...
@overload
def scrub(value: Any, secrets: list[str]) -> Any: ...
def scrub(value: Any, secrets: list[str]) -> Any:
    """Return ``value`` with every form of ``secrets`` redacted, through dicts, lists and tuples.

    Returns a copy and leaves ``value`` as it was. A container that holds itself, such as a
    list appended to itself, comes back with ``[cycle]`` where it repeats, and a container
    nested more than 100 deep comes back as ``[too deep]``, so neither raises
    ``RecursionError``. With no ``secrets``, ``value`` itself is returned.
    """

    known = tuple(secrets)
    if not known:
        return value
    return _walk(value, known, set())


CYCLE = "[cycle]"
TOO_DEEP = "[too deep]"
# Far below Python's recursion limit, which the caller's own frames also count against.
_MAX_DEPTH = 100


def _walk(value: Any, secrets: tuple[str, ...], path: set[int]) -> Any:
    """``path`` holds the ids of the containers between the top value and this one."""

    if isinstance(value, str):
        return _scrub_text(value, secrets)
    if not isinstance(value, (dict, list, tuple)):
        return value
    if id(value) in path:
        return CYCLE
    if len(path) >= _MAX_DEPTH:
        return TOO_DEEP
    path.add(id(value))
    try:
        if isinstance(value, dict):
            return {
                _walk(key, secrets, path): _walk(item, secrets, path) for key, item in value.items()
            }
        items = [_walk(item, secrets, path) for item in value]
    finally:
        path.discard(id(value))
    if not isinstance(value, tuple):
        return items
    if hasattr(type(value), "_fields"):
        try:
            return type(value)(*items)
        except TypeError:
            pass
    return tuple(items)


# A message is read this far: a body a provider repeats can run to megabytes, and only the
# first thousand characters are stored.
SCRUB_HEAD = 64 * 1024
# The longest word at a cut that is dropped with it.
_CUT_WORD = 256


def scrub_patterns(text: str) -> str:
    """``text`` as a log line, an HTTP ``detail`` or a Temporal error shows it: masked broadly
    (``keel.runtime.secret_names.mask_secrets``), with ``[redacted]`` for each secret. Never for
    text that is stored: the store keeps what the run produced.
    """

    # The exact secrets were redacted already, by the caller's own list (``scrub_message``,
    # ``public_message``), which leaves out what the caller sent.
    shown: str = mask_secrets(text, REDACTED, secrets=())
    return shown


def scrub_message(text: str, secrets: list[str]) -> str:
    """Return text as it may leave the process to a person or another system: a log line,
    telemetry, an HTTP ``detail``.

    ``secrets`` and the registered secrets (``registered_secrets``: the provider keys
    ``remember_key`` holds and the values ``KEEL_SECRET_ENV`` names) go first, in every form,
    then ``scrub_patterns``. Only the first 64 KB of ``text``, and a margin past it, is read;
    the redacted text is cut to 64 KB. Stored text goes through ``store_text`` instead.
    """

    return _scrub_head(text, [*secrets, *registered_secrets()])[0]


def store_text(text: str, secrets: list[str], limit: int = SCRUB_HEAD) -> str:
    """Return an error message, a check reason or an argument's text as the store keeps it.

    Exact values only: ``secrets`` (the tenant's, from ``current_credential``) and the provider
    keys ``remember_key`` holds are redacted in every form, as a result is (``scrub_result``),
    and no pattern runs, so what is stored is what the run produced and a replay raises the
    same text the live call did. A ``KEEL_SECRET_ENV`` value is kept. Every way out masks it
    for display (``mask_secrets``).

    A text longer than ``limit`` is read to the limit and a margin past it (the longest
    spelling of a secret, plus 256 characters), so a secret that starts before the cut is
    redacted whole, then cut to ``limit`` characters. When the cut splits a word that holds a
    known credential format (``known_formats``), the whole word goes, so no head of a key is
    left for a display to miss.
    """

    known = exact_secrets(secrets)
    if len(text) <= limit:
        return scrub(text, known)
    clean = scrub(text[: limit + _longest_form(known) + _CUT_WORD], known)
    if len(clean) <= limit:
        return clean
    # A marker the cut would tear goes whole, so no part of it reads as text.
    marker = clean.find(REDACTED, max(0, limit - len(REDACTED) + 1), limit + len(REDACTED) - 1)
    if -1 < marker < limit:
        return clean[:marker]
    start, end = limit, limit
    while start > max(0, limit - _CUT_WORD) and not clean[start - 1].isspace():
        start -= 1
    while end < min(len(clean), limit + _CUT_WORD) and not clean[end].isspace():
        end += 1
    word = clean[start:end]
    if start < limit and known_formats(word, REDACTED) != word:
        return clean[:start]
    return clean[:limit]


def cut_head(text: str, limit: int = SCRUB_HEAD) -> str:
    """Return the first ``limit`` characters of ``text``, less the word the cut splits.

    A secret the cut splits leaves a head no form or pattern matches, so up to 256 characters
    of the word at the cut go too. ``text`` is returned as it is when it fits.
    """

    if len(text) <= limit:
        return text
    end = limit
    stop = max(0, limit - _CUT_WORD)
    while end > stop and not text[end - 1].isspace():
        end -= 1
    return text[:end]


def _longest_form(secrets: list[str]) -> int:
    """Return the length of the longest spelling of any of ``secrets`` that ``scrub`` redacts."""

    if not secrets:
        return 0
    literal, runs = _all_forms(tuple(secrets))
    # A base64 run is redacted with a mixed character on each side and up to two ``=``.
    return max(
        [len(item) for item in literal[:1]] + [len(run) + 4 for run, _b, _a in runs], default=0
    )


def _scrub_head(text: str, secrets: list[str], *, dsn: bool = False) -> tuple[str, int]:
    """Return the first 64 KB of ``text`` redacted, and how many characters the cut left out.

    The scrub reads past the cut by the longest spelling of a secret plus 256 characters, so
    a secret that starts before the cut is read whole, and only then is the clean text cut.
    A secret the end of that read splits lies in its last characters, no more than that
    margin, so the margin is dropped first: redactions before it may have shortened the text
    and moved the split secret under the cut. ``dsn`` also takes a Postgres URL's password
    out. The count is of the redacted text: the clean read, then the rest unread.
    """

    window, margin = text, 0
    if len(text) > SCRUB_HEAD:
        margin = _longest_form(secrets) + _CUT_WORD
        window = text[: SCRUB_HEAD + margin]
    clean = scrub_patterns(scrub(window, secrets))
    if dsn:
        clean = redact_dsn(clean)
    unread = len(text) - len(window)
    if unread:
        head = cut_head(clean, max(0, min(SCRUB_HEAD, len(clean) - margin)))
    else:
        head = cut_head(clean)
    return head, len(clean) - len(head) + unread


def _public_secrets(tenant_id: str | None, echoed: tuple[str, ...]) -> list[str]:
    keys = registered_secrets()
    secrets = [*([] if tenant_id is None else known_secrets(tenant_id)), *keys]
    if echoed:
        secrets = [
            secret
            for secret in secrets
            if not any(form in sent for form in _forms(secret)[0] for sent in echoed)
        ]
    return secrets


def public_message(text: str, tenant_id: str | None = None, *, echoed: tuple[str, ...] = ()) -> str:
    """Return an error message as it may leave the process: an HTTP ``detail`` or CLI output.

    ``scrub_message`` with the secrets remembered for ``tenant_id``, then a Postgres URL loses
    its password. With no tenant no tenant's secret is used, or a caller could send a guess and
    learn from the answer whether it is one; the provider keys ``remember_key`` holds,
    ``scrub_patterns`` and the password rule still apply. A provider key is the operator's,
    shared by every tenant's model calls, and a provider error can echo it into any message, so
    leaving it in would send the key itself to the caller. ``echoed`` holds what the caller sent
    and the message may repeat, such as a run id. A secret or key spelled inside one is already
    the caller's, so it is left as sent, and a guess sent this way learns nothing.
    """

    return public_head(text, tenant_id, echoed=echoed)[0]


def public_head(
    text: str, tenant_id: str | None = None, *, echoed: tuple[str, ...] = ()
) -> tuple[str, int]:
    """Return ``public_message(text, ...)`` and how many characters of the redacted text the
    64 KB cut left out."""

    spared = _SPARED.set(echoed)
    try:
        return _scrub_head(text, _public_secrets(tenant_id, echoed), dsn=True)
    finally:
        _SPARED.reset(spared)


def _error_chain(exc: BaseException) -> list[BaseException]:
    found: list[BaseException] = []
    todo: list[BaseException | None] = [exc]
    while todo:
        item = todo.pop()
        if item is None or any(item is seen for seen in found):
            continue
        found.append(item)
        todo.extend((item.__cause__, item.__context__))
        if isinstance(item, BaseExceptionGroup):
            # Each member has a cause, a context and notes of its own, and may be a group.
            todo.extend(item.exceptions)
    return found


def _shows(item: BaseException, secrets: list[str]) -> bool:
    try:
        text = f"{item!r} {item} {getattr(item, '__dict__', {})!r}"
        text += repr(getattr(item, "__notes__", ""))
    except Exception:
        return True
    return scrub(text, secrets) != text


def scrub_error(exc: BaseException, secrets: list[str], step: str) -> BaseException:
    """Redact ``secrets`` in place across the error chain and return the error to raise.

    One that still shows a secret (say, through its own ``__str__``) becomes
    ``CredentialInError``.
    """

    chain = _error_chain(exc)
    for item in chain:
        try:
            item.args = scrub(tuple(item.args), secrets)
        except Exception:
            pass
        if isinstance(item, OSError):
            for attr in ("strerror", "filename", "filename2"):
                value = getattr(item, attr, None)
                if isinstance(value, str):
                    try:
                        setattr(item, attr, scrub(value, secrets))
                    except Exception:
                        pass
        attrs = getattr(item, "__dict__", None)
        if isinstance(attrs, dict):
            for name, value in list(attrs.items()):
                attrs[name] = scrub(value, secrets)
        notes = getattr(item, "__notes__", None)
        if isinstance(notes, list):
            notes[:] = scrub(list(notes), secrets)
    if isinstance(exc, Exception) and any(_shows(item, secrets) for item in chain):
        return CredentialInError(step, scrub(type(exc).__name__, secrets))
    return exc
