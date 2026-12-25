"""What is a secret, and the two maskers every way out shows values through, one per purpose.

Masking is for display only. The store keeps what a run produced, less a tenant's
credentials and the provider keys ``remember_key`` holds, because replay and an approval's
hash need the real values, so the store is as sensitive as the systems a run touched. The
values of the env vars ``KEEL_SECRET_ENV`` names are kept too, and both maskers hide them on
every way out. Each way out masks what it shows, with the masker its purpose needs:

- ``mask_for_approval``, the approval view, for the ways out ``keel.ops.approval_view`` lists
  and through its ``approval_view`` only: ``pending_approvals``, ``keel runs show`` and
  ``GET /runs/<id>`` (``waiting_on``) for a request that waits for a decision now, the run
  page's approval panel and that request's Input tab, and the approval-request event. A
  person decides on what will run, so it masks only what is certainly a secret: an exact
  registered secret (a provider key ``remember_key`` holds, the value of an env var
  ``KEEL_SECRET_ENV`` names), in values and dict keys, and a whole token of a known credential
  format (``known_tokens``: the formats the docs' Masking page lists). It parses no text and
  never hides anything by its name: ``{"password": "Welcome1"}`` is shown.
- ``mask_secrets``, broad masking: logs, telemetry, the report, list pages, traces, Temporal
  payloads, ``keel runs start`` and ``tick``, every other CLI and HTTP output, a decided
  approval request and a stored error's text. It masks what the approval view masks, a known
  format glued to other text too, and adds two rules:

  - the value under a dict key whose name holds a secret word (``is_secret_name``);
  - three shapes in text: the value after ``Bearer`` or an ``Authorization`` header's scheme,
    the password in ``scheme://user:password@host``, and the value after a secret word
    written ``name=value``, ``name: value`` or ``"name": "value"``.

  Nothing else is guessed: a password under another name (``db_pass``), a command line's
  flag (``mysql -pSecret``, ``curl -u user:pw``) and a bare value are shown. Register a secret
  (``current_credential``, ``remember_key``, ``KEEL_SECRET_ENV``) to have it masked
  everywhere, in every encoding.

A value the approval view masked is marked (``ApprovalView``): ``mask_secrets`` keeps it as it
is, so one page or payload can hold the approver's view and broad masking side by side.

The approval view hides a token only when the whole of what it hides is the token's own
alphabet and shape (``token_spans``): a PEM block whose body is base64 lines, a JWT whose
header and payload decode to JSON objects. Anything else between a BEGIN and an END line is
shown. And it counts what it hid (``mask_call_for_approval``), so every view of a request says
next to an argument that part of it is masked: a decision is never taken on hidden text that
nothing marks.
"""

import base64
import binascii
import functools
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# --- The name rule (broad masking only) -------------------------------------------------------
#
# A name is split into lower-case parts at ``_``, ``-``, ``.``, ``/``, spaces and camel case.
# It names a secret when a part, or parts joined with no joiner, ends in one of these words or
# in the word and ``s``: ``db_password``, ``X-API-Key``, ``clientSecret``, ``SESSION_COOKIES``.
SECRET_WORDS = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "apikey",
    "privatekey",
    "accesskey",
    "signingkey",
    "encryptionkey",
    "credential",
    "cookie",
    "authorization",
)
# ``token`` counts only as the end of the last part: ``github_token``, ``X-Api-Token`` and
# ``csrftoken`` name a secret; ``token_count``, ``token_address`` and ``max_tokens`` do not.
_LAST_WORD = "token"
# Extra words, comma separated, read by the same rule: ``KEEL_SECRET_NAMES=ssn,db_pass``.
SECRET_NAMES_ENV = "KEEL_SECRET_NAMES"
# The most parts of a name the rule reads: the last ones.
_MAX_PARTS = 12

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_JOINER = re.compile(r"[^a-z0-9]+")


def is_secret_name(name: object) -> bool:
    """True when ``name`` (a dict key, or the name before ``=`` or ``:`` in text) names a
    secret for broad masking: a part, or adjacent parts joined, ends in a word of
    ``SECRET_WORDS`` or of ``KEEL_SECRET_NAMES`` (or in it and ``s``), or the last part ends in
    ``token``. The approval view reads no names."""

    if not isinstance(name, str) or not name.strip():
        return False
    return _names_secret(name.strip()[:200], os.environ.get(SECRET_NAMES_ENV, ""))


def is_secret(name: object, value: object) -> bool:
    """True when broad masking hides ``value`` found under ``name``: the name names a secret
    (``is_secret_name``) and the value is filled. ``None``, a bool, an empty value and one Keel
    masked already are shown."""

    return _filled(value) and not isinstance(value, bool) and is_secret_name(name)


@functools.lru_cache(maxsize=8192)
def _names_secret(name: str, extra: str) -> bool:
    parts = [
        part for part in _JOINER.split(_CAMEL.sub("_", name).lower()) if part.strip("0123456789")
    ][-_MAX_PARTS:]
    if not parts:
        return False
    if parts[-1].rstrip("0123456789").endswith(_LAST_WORD):
        return True
    words = SECRET_WORDS + _extra_words(extra)
    joins = (
        "".join(parts[at:end]) for at in range(len(parts)) for end in range(at + 1, len(parts) + 1)
    )
    stems = (join.rstrip("0123456789") for join in joins)
    return any(stem.endswith(words) or stem.removesuffix("s").endswith(words) for stem in stems)


@functools.lru_cache(maxsize=32)
def _extra_words(raw: str) -> tuple[str, ...]:
    words = (_JOINER.sub("", word.strip().lower()) for word in raw.split(","))
    return tuple(word for word in words if word)


# --- The two maskers --------------------------------------------------------------------------

# What a secret is shown as on the run page, in the report, over HTTP and in telemetry.
MASK = "***"
# A structure nested deeper than this is shown as ``MASK`` below that depth.
_MAX_DEPTH = 64


def mask_secrets(value: Any, mask: str = MASK, *, secrets: Sequence[str] | None = None) -> Any:
    """``value`` as every way out but the approval view shows it: broad masking. Logs,
    telemetry, the run report, list pages, ``keel traces``, Temporal payloads, every ``keel
    runs`` command but what an approval shows, HTTP run payloads and a stored error's display.
    It is best-effort defense in depth, with known gaps (``SECURITY.md``).

    Through dicts, lists and tuples it masks all that ``mask_for_approval`` masks (exact
    registered secrets and known credential formats, here also glued to other text), every
    value under a key that names a secret (``is_secret``), and in each text the three shapes
    ``_text_shapes`` reads. It returns a copy: the value itself, and the store, keep what the
    run produced.

    ``secrets`` are the exact values to redact, in every form ``scrub`` knows; ``None`` means
    the registered ones (``keel.runtime.credentials.registered_secrets``: provider keys and
    the values ``KEEL_SECRET_ENV`` names). The ``KEEL_SECRET_ENV`` values are masked whatever
    ``secrets`` is. A value ``mask_for_approval`` returned is left as it is: a page that shows
    both keeps the approver's view of the request.
    """

    return _broad_walk(value, mask, _exact(secrets), 0)


def mask_for_approval(value: Any, mask: str = MASK, *, secrets: Sequence[str] | None = None) -> Any:
    """``value`` as a person deciding an approval sees it: high-precision masking only.

    Called only through ``keel.ops.approval_view.approval_view``, for the ways out its
    ``APPROVAL_VIEW`` lists: ``pending_approvals``, ``keel runs show`` and ``GET /runs/<id>``
    for a request that waits for a decision now, the run page's approval panel and that
    request's Input tab, and the approval-request event.

    Only two things are masked, and nothing by name:

    - exact registered secrets, in every form ``scrub`` knows, in values and in dict keys:
      ``secrets``, or with ``None`` the provider keys ``remember_key`` holds and the values of
      the env vars ``KEEL_SECRET_ENV`` names, which are masked whatever ``secrets`` is (a
      tenant's credentials are redacted before the store keeps the request);
    - whole tokens of a known credential format (``known_tokens``): the vendor key formats in
      ``KNOWN_FORMATS`` (``sk-ant-``, ``sk-proj-``, ``sk_live_``, ``whsec_``, ``ghp_``,
      ``xoxb-``, ``AKIA``, ``AIza`` ...), a Slack or Discord webhook URL, a JWT and a PEM
      private-key block. A token counts only as a whole, between the start or end of the
      text, whitespace, a quote, a bracket, ``,``, ``;``, ``=``, ``&``, ``:`` or a JSON
      escape, and is replaced where it stands.

    Text is not parsed: a URL's password, a percent-encoded or ``+``-encoded value, a form
    body and a header are shown as they are, unless they hold one of the two above. A value
    under ``password`` is shown: the approver sees what will run. The invariant: this view
    changes no character outside an exact registered secret or a known token. The result is
    marked (``ApprovalView``), so ``mask_secrets`` over a page that holds it leaves it as it
    is.
    """

    return _approval_walk(value, mask, _exact(secrets), 0)


def mask_call_for_approval(
    call: Mapping[str, Any], mask: str = MASK, *, secrets: Sequence[str] | None = None
) -> tuple[Any, dict[str, int]]:
    """An approval request's ``call`` as ``mask_for_approval`` shows it, and how many values
    that hid, by where: ``{"statement": 1, "reads.report": 2}``.

    A place is an argument's name, or ``reads.<name>`` and ``shows.<name>`` for an earlier
    output and a ``shows=`` field, as ``cut`` names a value too long to show. Its number is
    the masked spans in everything under it: each whole known token, each run an exact
    registered secret was replaced in, and each dict key that was one. Empty when the view
    hid nothing, so a ``***`` the approver reads then is the text itself. Called only through
    ``keel.ops.approval_view.approval_call``.
    """

    found: dict[str, int] = {}
    shown = _approval_walk(call, mask, _exact(secrets), 0, "", found)
    return shown, {
        where.removeprefix("arguments."): count for where, count in found.items() if count
    }


class ApprovalView:
    """Marks a value ``mask_for_approval`` returned: ``mask_secrets`` leaves it as it is."""

    __slots__ = ()


class ApprovalDict(dict[Any, Any], ApprovalView):
    """A dict as the approver sees it (``mask_for_approval``)."""


class ApprovalList(list[Any], ApprovalView):
    """A list as the approver sees it (``mask_for_approval``)."""


class ApprovalTuple(tuple[Any, ...], ApprovalView):
    """A tuple as the approver sees it (``mask_for_approval``)."""

    __slots__ = ()


class ApprovalText(str, ApprovalView):
    """A text as the approver sees it (``mask_for_approval``)."""

    __slots__ = ()


def _exact(secrets: Sequence[str] | None) -> tuple[str, ...]:
    if secrets is not None:
        return tuple(secrets)
    # Imported here: ``credentials`` imports this module.
    from keel.runtime.credentials import registered_secrets

    return tuple(registered_secrets())


# How deep a place is named when masked values are counted: ``arguments.<name>``.
_NAMED_DEPTH = 2


def _approval_walk(
    value: Any,
    mask: str,
    secrets: tuple[str, ...],
    depth: int,
    where: str = "",
    found: dict[str, int] | None = None,
) -> Any:
    """``value`` masked for the approver, each dict, list and text in it marked
    (``ApprovalView``), so a part taken out of it (``call["arguments"]``) is still the
    approver's view where a page shows it. With ``found``, each masked span is counted there
    under the place it is in (``mask_call_for_approval``): ``where``, which names the first
    two levels of dict keys."""

    if isinstance(value, ApprovalView):
        return value
    if depth > _MAX_DEPTH:
        # Too deep to walk: shown as its text, with the same shapes masked.
        try:
            text = json.dumps(value, default=str)
        except (TypeError, ValueError, RecursionError):
            text = repr(value)
        return ApprovalText(_approval_text(text, mask, secrets, where, found))
    if isinstance(value, Mapping):
        shown = ApprovalDict()
        for key, item in value.items():
            name = _shown_key(key, mask, secrets, shown)
            at = where
            if found is not None and depth < _NAMED_DEPTH:
                at = f"{where}.{name}"[:200] if where else str(name)[:200]
            if found is not None and isinstance(key, str) and not name.startswith(key):
                found[at] = found.get(at, 0) + 1
            shown[name] = _approval_walk(item, mask, secrets, depth + 1, at, found)
        return shown
    if isinstance(value, list | tuple):
        walked = (_approval_walk(item, mask, secrets, depth + 1, where, found) for item in value)
        return ApprovalList(walked) if isinstance(value, list) else ApprovalTuple(walked)
    if isinstance(value, str):
        return ApprovalText(_approval_text(value, mask, secrets, where, found))
    return value


def _broad_walk(value: Any, mask: str, secrets: tuple[str, ...], depth: int) -> Any:
    """``value`` masked broadly; a part the approval view returned is left as it is."""

    if isinstance(value, ApprovalView):
        return value
    if depth > _MAX_DEPTH:
        return mask if _filled(value) else value
    if isinstance(value, Mapping):
        shown: dict[Any, Any] = {}
        for key, item in value.items():
            named = known_formats(key, mask) if isinstance(key, str) else key
            shown[_shown_key(named, mask, secrets, shown)] = (
                item
                if isinstance(item, ApprovalView)
                else mask
                if is_secret(key, item)
                else _broad_walk(item, mask, secrets, depth + 1)
            )
        return shown
    if isinstance(value, list | tuple):
        walked = [_broad_walk(item, mask, secrets, depth + 1) for item in value]
        return walked if isinstance(value, list) else tuple(walked)
    if isinstance(value, str):
        text = _exact_text(value, mask, secrets)
        document = _json_document(text)
        if document is not None:
            walked = _broad_walk(document, mask, secrets, depth + 1)
            if walked == document:
                return text
            # Written back as compact as it came, so what is not masked reads the same.
            spaced = '": ' in text or '", ' in text
            return json.dumps(walked, separators=None if spaced else (",", ":"))
        return _text_shapes(known_formats(text, mask), mask) if text else text
    return value


def _json_document(text: str) -> Any:
    """The object or array ``text`` holds when the whole text is one JSON document, such as a
    stored step result or span detail a page shows as text; else None."""

    head, tail = text[:1], text[-1:]
    if not ((head == "{" and tail == "}") or (head == "[" and tail == "]")):
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _approval_text(
    text: str,
    mask: str,
    secrets: tuple[str, ...],
    where: str = "",
    found: dict[str, int] | None = None,
) -> str:
    """``text`` with exact secrets and whole known tokens masked, and nothing else. With
    ``found``, the spans masked are added to ``found[where]``."""

    exact = _exact_text(text, mask, secrets)
    spans = token_spans(exact)
    if found is not None:
        hidden = len(spans)
        if exact != text:
            # One for each mask the exact pass wrote: a mask the text held already is not one.
            wrote = sum(exact.count(mark) - text.count(mark) for mark in {mask, "[redacted]"})
            hidden += max(1, wrote)
        if hidden:
            found[where] = found.get(where, 0) + hidden
    return masked_spans(exact, spans, mask)


def _exact_text(text: str, mask: str, secrets: tuple[str, ...]) -> str:
    """``text`` with every form of ``secrets`` (as ``[redacted]``) and of the registered env
    values (``display_secrets``, as ``mask``) masked: exact values only."""

    if not text:
        return text
    from keel.runtime.credentials import display_secrets, scrub, scrub_with

    if secrets:
        text = scrub(text, list(secrets))
    registered = display_secrets()
    return scrub_with(text, registered, mask) if registered else text


def _shown_key(key: Any, mask: str, secrets: tuple[str, ...], taken: Mapping[Any, Any]) -> Any:
    """A dict key as both views show it: a text key with its exact registered secrets masked
    (``_exact_text``), and nothing else. A masked key that one before it already took gets
    ``#2``, ``#3`` and so on, so no entry is lost from the display."""

    if not isinstance(key, str):
        return key
    shown = _exact_text(key, mask, secrets)
    if shown not in taken:
        return shown
    count = 2
    while f"{shown}#{count}" in taken:
        count += 1
    return f"{shown}#{count}"


def _filled(value: object) -> bool:
    return (
        value not in (None, "")
        and not (isinstance(value, list | tuple | dict) and not value)
        and not (isinstance(value, str) and masked_already(value))
    )


# What a value reads once Keel masked it. It is shown as it is, so a stored ``[redacted]`` or
# a ``[default]`` keeps saying what it is.
_MARKER = re.compile(r"\*\*\*|\[redacted\]|\[default\]|\[\d+ bytes\]")
_SCHEME = re.compile(r"(?i)(?:bearer|basic|token|digest)[ \t]+")


def masked_already(value: str) -> bool:
    """Whether ``value`` is a mask Keel writes (``***``, ``[redacted]``, ``[default]``,
    ``[N bytes]``), alone, quoted, or after a scheme such as ``Bearer``."""

    shown = value.strip().strip("\\").strip("\"'").strip("\\")
    scheme = _SCHEME.match(shown)
    if scheme is not None:
        shown = shown[scheme.end() :]
    return _MARKER.fullmatch(shown) is not None


# --- The three text shapes (broad masking only) -----------------------------------------------

# ``Bearer <token>``: 8 or more characters up to a space, a quote, a comma, a semicolon, an
# ``&``, a backslash or a bracket, with a character other than a letter in them, so ``Bearer
# authentication`` stays as written. ``Bearer`` is kept.
_BEARER_END = r"\s\"'`,;&\\()\[\]{}<>"
_BEARER = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(bearer[ \t]+)"
    rf"(?=[^{_BEARER_END}]*[^A-Za-z{_BEARER_END}])[^{_BEARER_END}]{{8,}}"
)
# A name before ``=`` or ``:`` in text: bare, quoted as JSON or a ``repr`` writes a key, or
# quoted inside text that is itself a JSON string (``\"name\"``), up to seven times over
# (``\\\"name\\\"`` is JSON text kept as a string inside JSON text kept as a string). After an
# escaped newline, tab or carriage return in JSON text (``\npassword=``) the letter before it
# is the escape's.
_NAME = re.compile(
    r"""(?:(?<![\w.\\])|(?<=\\[ntr]))((?:\\{0,63}["'])?)"""
    r"""([A-Za-z_/][\w./-]{0,100})\1[ \t]*[:=][ \t]*"""
)
# The value after it: a JSON, ``repr`` or escaped-JSON string, or one bare token. A comma or a
# semicolon ends a bare token before a space, the end, or the next ``name=``
# (``password=hunter2,amount=500`` keeps ``amount``); a closing bracket ends it before a space,
# the end, punctuation or a quote (``connect(passwd=x)`` keeps its ``)``).
_QUOTED = (
    re.compile(r'"(?:[^"\\\n]|\\.)*"'),
    re.compile(r"'(?:[^'\\\n]|\\.)*'"),
)
# The quote that opens a string inside text that is itself a quoted string: backslashes, then
# the quote (``\"`` in JSON text kept as a string, ``\\\"`` one string further in).
_ESCAPED_QUOTE = re.compile(r"""\\{1,63}["']""")
_BARE = re.compile(
    r"""(?:[^\s"'&\\,;)\]}]|[,;](?!\s|$|[A-Za-z_][\w.-]*=)|[)\]}](?![\s,;)\]}'"&]|$))+"""
)
# A scheme word before an ``Authorization`` value that is not one of ``_SCHEME``'s (``SSWS``,
# ``Bot``, ``HMAC-SHA256``): it goes with the credential after it.
_SCHEME_WORD = re.compile(r"[A-Za-z]+[0-9]*(?:[-_.][A-Za-z]+[0-9]*){0,4}[ \t]+(?=[^\s\"',;])")
# An ``Authorization`` value written as ``name=value`` parameters (``Digest username="sam",
# response="..."``, ``Token token="..."``): it goes whole.
_PARAM = r"""[A-Za-z_][\w-]{0,31}=(?:\\{0,63}"[^"\\\r\n]*\\{0,63}"|[^\s",;\\]+)"""
_PARAMS = re.compile(rf"{_PARAM}(?:[ \t]*,[ \t]*{_PARAM})*")
_UNQUOTED_EMPTY = frozenset({"null", "None", "true", "True", "false", "False"})
_ERROR_TYPES = ("Error", "Exception", "Warning")
# A value that starts with a mask Keel wrote: alone it is written with this masker's mask, so
# a surface shows one mask (``token=[redacted]`` reads ``token=***`` on a page); with text glued
# after it (``[redacted]x``) it goes whole.
_MASK_START = re.compile(r"""([\\"']*)(?:\*\*\*|\[redacted\])""")


def _text_shapes(text: str, mask: str) -> str:
    """``text`` with the three shapes broad masking reads in text masked: the token after
    ``Bearer``, the password of ``scheme://user:password@host`` (``url_password_spans``), and
    the value after a name that names a secret (``is_secret_name``) written ``name=value``,
    ``name: value``, ``"name": "value"`` or ``'name': 'value'``, a scheme word such as
    ``Bearer`` kept. Each reads the text once, so the cost grows with its length."""

    if "bearer" in text.lower():
        text = _BEARER.sub(lambda found: found[1] + mask, text)
    text = masked_spans(text, url_password_spans(text), mask)
    out: list[str] = []
    done = at = 0
    while (found := _NAME.search(text, at)) is not None:
        at = found.end()
        # ``CredentialInError: message`` is an exception's type and its message, and in
        # ``https://x-access-token:<password>@host`` the name is a URL's user.
        name = found[2]
        if name.endswith(_ERROR_TYPES) or name.startswith("//") or not is_secret_name(name):
            continue
        end, shown = _value(text, found.end(), found[2], bool(found[1]), mask)
        if end > found.end():
            out += [text[done : found.end()], shown]
            done = at = end
    if not out:
        return text
    out.append(text[done:])
    return "".join(out)


def _value(text: str, start: int, name: str, quoted: bool, mask: str) -> tuple[int, str]:
    """Where the value after ``name`` at ``start`` ends, and what is shown in its place;
    ``start`` when it is shown as it is. A scheme word before it is kept (``Bearer ***``);
    after ``Authorization`` any other scheme word goes with the credential."""

    at, kept = start, ""
    scheme = _SCHEME.match(text, at)
    if scheme is not None and text[scheme.end() : scheme.end() + 1] not in ("", "-", "\n", "\r"):
        at, kept = scheme.end(), scheme[0]
    mark = _MASK_START.match(text, at)
    if mark is not None:
        glued = _BARE.match(text, mark.end())
        return (glued or mark).end(), kept + ("" if glued else mark[1]) + mask
    if text[at : at + 1] in ("", "[", "{", "("):
        return start, ""
    for pattern in _QUOTED:
        found = pattern.match(text, at)
        if found is not None:
            opener = found[0][:2] if found[0][0] == "\\" else found[0][0]
            return _quoted_value(found[0], opener, found.end(), start, kept, mask)
    escaped = _ESCAPED_QUOTE.match(text, at)
    if escaped is not None:
        end = _escaped_end(text, escaped.end(), escaped[0])
        if end is not None:
            return _quoted_value(text[at:end], escaped[0], end, start, kept, mask)
    if name.lower().endswith("authorization"):
        params = _PARAMS.match(text, at)
        if params is not None and '"' in params[0]:
            return params.end(), kept + mask
    found = _BARE.match(text, at)
    if found is None or (quoted and found[0] in _UNQUOTED_EMPTY):
        return start, ""
    end = found.end()
    if not kept and name.lower().endswith("authorization"):
        word = _SCHEME_WORD.match(text, at)
        after = _BARE.match(text, word.end()) if word is not None else None
        if after is not None:
            end = after.end()
    return end, kept + mask


def _quoted_value(
    whole: str, opener: str, end: int, start: int, kept: str, mask: str
) -> tuple[int, str]:
    """``_value`` for a quoted string ``whole`` that ends at ``end``: its quotes stay."""

    inner = whole[len(opener) : -len(opener)]
    if not inner.strip() or masked_already(inner):
        return start, ""
    head = _SCHEME.match(inner)
    return end, kept + opener + (head[0] if head else "") + mask + opener


def _escaped_end(text: str, at: int, opener: str) -> int | None:
    """Where the string that ``opener`` (backslashes and a quote) opened before ``at`` ends.

    Each time text is kept as a string, the backslashes before a quote in it double, and JSON
    adds one. So the quote that closes the string has as many as the opener, plus a full
    round for each backslash the value ends with; a quote that is part of the value is half
    a round off. A quote with fewer closes a string around this one, which then never
    closed: None.
    """

    slashes, quote = len(opener) - 1, opener[-1]
    # A full round: the power of two above twice the opener's backslashes.
    round_ = 1 << (2 * slashes).bit_length()
    while (found := text.find(quote, at)) >= 0:
        run = 0
        while found - run > at and text[found - run - 1] == "\\":
            run += 1
        if run < slashes:
            return None
        if run % round_ == slashes:
            return found + 1
        at = found + 1
    return None


# ``scheme://user:password@host``: ``_URL_START`` finds where an authority starts, and
# ``_AUTHORITY_END`` where it ends: at whitespace, a ``/``, a ``?``, a ``#``, a quote or a
# backslash. The next ``://`` is after that end, so each stretch of text is read once.
_URL_START = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,30}://")
_AUTHORITY_END = re.compile(r"""[\s/?#"]""")
# A user name holds none of these: a ``://`` whose user would is not read as a URL's.
_NOT_USER = frozenset("'\",\\")
# Past the first ``@``, one of these ends the password's search for a later ``@``: a comma, a
# quote or a backslash starts the next field or list item
# (``http://svc:Tok3n@api.example.com,ops@example.com``).
_NOT_HOST = frozenset(",'\\")


def url_password_spans(text: str) -> list[tuple[int, int]]:
    """Where the password of each ``scheme://user:password@host`` in ``text`` is, in order.

    The authority runs from ``://`` to whitespace, a ``/``, a ``?``, a ``#`` or a ``"``. The
    password runs from the first ``:`` after the user to the last ``@`` before the host: the
    first ``@``, and each later one that only host characters lead to. So a password may hold
    an ``@``, a ``:``, a ``,``, a quote or a backslash (``mongodb://admin:Wel,come1@db1,db2``).
    A user that holds a quote, a comma or a backslash is no URL's."""

    if "://" not in text:
        return []
    spans: list[tuple[int, int]] = []
    done = 0
    for start in _URL_START.finditer(text):
        begin = start.end()
        if begin < done:
            continue
        stop = _AUTHORITY_END.search(text, begin)
        end = len(text) if stop is None else stop.start()
        done = end
        first = text.find("@", begin, end)
        colon = text.find(":", begin, first) if first >= 0 else -1
        if colon < 0 or any(ch in _NOT_USER for ch in text[begin:colon]):
            continue
        last = first
        while True:
            later = text.find("@", last + 1, end)
            if later < 0 or any(ch in _NOT_HOST for ch in text[last + 1 : later]):
                break
            last = later
        if last > colon + 1:
            spans.append((colon + 1, last))
    return spans


def masked_spans(text: str, spans: list[tuple[int, int]], mask: str) -> str:
    """``text`` with each of ``spans`` (in order, apart) replaced by ``mask``."""

    if not spans:
        return text
    out: list[str] = []
    done = 0
    for start, end in spans:
        out += [text[done:start], mask]
        done = end
    out.append(text[done:])
    return "".join(out)


# --- Known credential formats -----------------------------------------------------------------
#
# The one list of credential formats Keel knows by shape alone (``KNOWN_FORMATS``). The
# approval view masks each as a whole token (``known_tokens``); broad masking masks each
# wherever it starts, glued to other text too (``known_formats``).
#
# A key starts where a word starts: after anything but a letter or a digit. Escapes that end in
# a letter or a digit count as a boundary too, so a key at the start of a line inside JSON text
# or a ``repr`` is read: a newline, tab, carriage return, form feed or backspace written as two
# characters, as ``repr``, JSON and C write them; C's bell and vertical tab (``\\a``, ``\\v``,
# which Go's ``%q`` writes too) and GCC's ESC (``\\e``, ``\\E``); a C octal escape of one to
# three digits (``\\0``, ``\\12``, ``\\012``); a ``\\xNN`` escape, as ``repr`` writes a control
# character; a ``\\uXXXX`` escape, as JSON writes ``<`` or a no-break space; a ``\\UXXXXXXXX``
# escape, as ``repr`` writes a character it cannot print past U+FFFF; a ``%XX`` escape, one
# encoded twice (``%25XX``), and JavaScript's ``%uXXXX``. ``\\``, ``\"`` and ``\'`` end in a
# character the first rule already lets in, and so do quotes and brackets.
ESCAPED_BEFORE = (
    r"(?<=\\[ntrfbaveE])|(?<=\\x[0-9A-Fa-f]{2})|(?<=\\u[0-9A-Fa-f]{4})"  # \f; \x0c; <
    r"|(?<=\\[0-7])|(?<=\\[0-7]{2})|(?<=\\[0-7]{3})"  # \0; \12; \012
    r"|(?<=\\U[0-9A-Fa-f]{8})"  # \U000f0000
    r"|(?<=%[0-9A-Fa-f]{2})|(?<=%25[0-9A-Fa-f]{2})|(?<=%u[0-9A-Fa-f]{4})"  # %3A; %253A; %u00A0
)
# A terminal escape ends in a letter or digit too and has no fixed length, so it is matched and
# kept as ``lead``, raw or as ``repr``, JSON and C write the ESC: a CSI sequence such as a
# colour code, ``ESC[`` or the 8-bit ``0x9b``, then parameter bytes ``0-9:;<=>?``
# (``ESC[38:5:196m``, ``ESC[>4;2m``), intermediate bytes and one final byte; or a two-byte
# escape such as ``ESC(B`` (``tput sgr0`` writes it) or ``ESC7``, intermediate bytes and one
# final byte. ECMA-48 defines both.
_ESC = r"(?:\x1b|\\x1[bB]|\\u001[bB]|\\033|\\e)"
_C1_CSI = r"(?:\x9b|\\x9[bB]|\\u009[bB])"
CSI_LEAD = (
    rf"(?P<lead>{_ESC}(?:\[[0-?]*[ -/]*[@-~]|[ -/]*[0-~])"  # ESC[1m; ESC(B; ESC7
    rf"|{_C1_CSI}[0-?]*[ -/]*[@-~])"  # 0x9b 31m
)
# Where a known format may start.
_KEY_START = rf"(?:{CSI_LEAD}|(?<![A-Za-z0-9])|{ESCAPED_BEFORE})"
# Where a whole token starts and ends in the approval view (``known_tokens``): the start or end
# of the text, whitespace, a quote, a bracket, ``,``, ``;``, ``=``, ``&``, ``:``, or a JSON
# escape (``\n``, ``\"``, ``\\``, ``\/``, ``\u000a``).
_TOKEN_EDGE = r"""\s"'`()\[\]{}<>,;=&:"""
TOKEN_START = rf"""(?:\A|(?<=[{_TOKEN_EDGE}])|(?<=\\[nrtbf"\\/])|(?<=\\u[0-9A-Fa-f]{{4}}))"""
TOKEN_END = rf"""(?=\Z|[{_TOKEN_EDGE}]|\\[nrtbf"\\/]|\\u[0-9A-Fa-f]{{4}})"""
_TOKEN_AFTER = re.compile(TOKEN_END)
# A UUID, as Langfuse writes the body of its keys.
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_LOWER_HEX = re.compile(r"[0-9a-f]{32,}")


def _kinds(text: str) -> int:
    """How many of upper case, lower case and digits ``text`` holds."""

    return (
        any(ch.isupper() for ch in text)
        + any(ch.islower() for ch in text)
        + any(ch.isdigit() for ch in text)
    )


def _has_digit(body: str) -> bool:
    return any(ch.isdigit() for ch in body)


def _digit_or_mixed(body: str) -> bool:
    """A digit, or upper and lower case: no word written in one case."""

    return _has_digit(body) or (
        any(ch.isupper() for ch in body) and any(ch.islower() for ch in body)
    )


def _hex_key(body: str) -> bool:
    """Hex that holds a digit and a letter."""

    return _has_digit(body) and any(ch.isalpha() for ch in body)


def _digit_and_mixed(body: str) -> bool:
    """A digit and a letter, and upper and lower case: two kinds of letter and a number."""

    return _kinds(body) == 3


def _vendor_body(body: str) -> bool:
    """The body of a vendor-tagged ``sk-<tag>-`` key: 20 or more letters and digits that mix
    upper case, lower case and digits, or 32 or more lowercase hex digits.
    ``sk-learn-pipeline`` and ``sk-hynix-semiconductor`` are none of these."""

    if _LOWER_HEX.fullmatch(body) is not None:
        return _hex_key(body)
    return len(body) >= 20 and _digit_and_mixed(body)


def _base64_digits(part: str) -> bool:
    """True when ``part``, base64 or base64url, decodes to a run of digits: a Discord id."""

    try:
        raw = base64.urlsafe_b64decode(part.replace("+", "-").replace("/", "_") + "==")
    except (ValueError, binascii.Error):
        return False
    return 15 <= len(raw) <= 20 and raw.isdigit()


# A PEM private key's first line, as base64 of ``-----BEGIN ... PRIVATE KEY`` decodes.
_PEM_LINE = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ ){0,4}PRIVATE KEY")


def _pem_base64(body: str) -> bool:
    """True when ``LS0tLS1CRUdJTi`` and ``body`` decode to a PEM private key's first line."""

    head = ("LS0tLS1CRUdJTi" + body)[:96]
    try:
        raw = base64.b64decode(head[: len(head) // 4 * 4])
    except (ValueError, binascii.Error):
        return False
    return _PEM_LINE.match(raw) is not None


@dataclass(frozen=True)
class KnownFormat:
    """One credential format known by shape: a vendor's prefix and the body after it.

    ``prefix`` and ``body`` are regular expressions, matched with case as written. ``check``,
    when set, must accept the body: a minimum of character kinds, so a word that starts with
    the prefix is not taken for a key. ``fixed``: the body has a set length, so no letter or
    digit may follow it. ``not_after``: characters that may not stand right before the prefix,
    besides letters and digits. ``needles``: text one of which must be in a text for the
    format to be looked for.
    """

    vendor: str
    prefix: str
    body: str
    needles: tuple[str, ...]
    check: Any = None
    fixed: bool = False
    not_after: str = ""

    def pattern(self) -> re.Pattern[str]:
        before = f"(?<![{self.not_after}])" if self.not_after else ""
        after = "(?![A-Za-z0-9])" if self.fixed else ""
        return re.compile(f"{_KEY_START}{before}{self.prefix}(?P<body>{self.body}){after}")


# OpenAI's, Anthropic's and OpenRouter's ``sk-`` keys (``_sk_key``): the vendor tags they write.
_SK_VENDOR = re.compile(r"(?:ant|proj|svcacct|admin|None|or-v[0-9]+)-")
_JOIN = re.compile(r"[-_]")
# ``secrets.token_urlsafe(16)``, the body of a LiteLLM virtual key, which may hold ``-`` or ``_``.
_LITELLM_BODY = 22
# A bare ``sk-`` key whose letters and digits mix upper case, lower case and digits is this long
# at least: OpenAI's older keys are 48. A shorter run (``ProductLaunchPlan2024``) is a name.
_MIXED_RUN = 24


def _sk_key(body: str) -> bool:
    """True when ``sk-`` and ``body`` hold a provider key: after ``sk-ant-``, ``sk-proj-``,
    ``sk-svcacct-``, ``sk-admin-``, ``sk-None-`` or ``sk-or-v1-``, 20 or more characters that
    mix upper case, lower case and digits; after any ``sk-``, letters and digits up to the
    first ``-`` or ``_`` that are 32 or more lowercase hex digits, 24 or more that mix all three
    kinds, or 40 or more that mix two; after a bare ``sk-``, a LiteLLM virtual key's 22
    characters mixing two kinds, with an upper-case letter if they hold a ``-`` or ``_``, and a
    ``-``, a ``_`` or the end after them. An ``sk-`` joined after ``-`` or ``_`` is read the same
    way, so ``sk-learn-<key>`` holds a key and ``sk-ProductLaunchPlan2024-Final`` none. Each
    ``sk-`` is read once."""

    text = "sk-" + body
    vendor = _SK_VENDOR.match(text, 3)
    vendored = vendor is not None and len(text) - vendor.end() >= 20
    at = vendor.end() if vendor is not None and vendored else 3
    mixed = True
    while True:
        found, mixed = _key_at(text, at, vendored, mixed)
        if found:
            return True
        joined = _joined_sk(text, at)
        if joined is None:
            return False
        at, vendored = joined


def _key_at(text: str, start: int, vendored: bool, mixed: bool) -> tuple[bool, bool]:
    """Whether the body at ``text[start]`` is a key (``_sk_key``), and ``mixed`` updated: False
    once a vendored body lacked a kind, since every later body is a tail of it."""

    if vendored and mixed:
        if _kinds(text[start:]) == 3:
            return True, True
        mixed = False
    join = _JOIN.search(text, start)
    run = text[start : len(text) if join is None else join.start()]
    kinds = _kinds(run)
    if (
        _LOWER_HEX.fullmatch(run)
        or (len(run) >= _MIXED_RUN and kinds == 3)
        or (len(run) >= 40 and kinds >= 2)
    ):
        return True, mixed
    if (
        not vendored
        and len(text) - start >= _LITELLM_BODY
        and not text[start + _LITELLM_BODY : start + _LITELLM_BODY + 1].isalnum()
    ):
        head = text[start : start + _LITELLM_BODY]
        if _kinds(head) >= 2 and (any(ch.isupper() for ch in head) or _JOIN.search(head) is None):
            return True, mixed
    return False, mixed


def _joined_sk(text: str, after: int) -> tuple[int, bool] | None:
    """Where the body of the next ``sk-`` from ``text[after]`` on that follows ``-`` or ``_`` and
    has 20 or more characters after it starts, and whether a vendor tag came before it."""

    at = text.find("sk-", after)
    while at != -1:
        if text[at - 1] in "-_":
            vendor = _SK_VENDOR.match(text, at + 3)
            if vendor is not None and len(text) - vendor.end() >= 20:
                return vendor.end(), True
            if len(text) - (at + 3) >= 20:
                return at + 3, False
        at = text.find("sk-", at + 1)
    return None


# Every format, most specific first. Each body has a minimum length and the characters its
# vendor writes; a short or word-like prefix (``key-``, ``fc-``, ``secret_``) takes a set length
# and a mix of kinds.
KNOWN_FORMATS: tuple[KnownFormat, ...] = (
    # Groq's ``gsk_`` keys and xAI's ``xai-`` keys: 40 or more letters and digits that mix two
    # of upper case, lower case and digits. Before ``sk-`` keys: an ``sk-`` word joined in front
    # of one would otherwise take the key's first characters as its own body.
    KnownFormat("groq", "gsk_", "[A-Za-z0-9]{40,}", ("gsk_",), lambda body: _kinds(body) >= 2),
    KnownFormat("xai", "xai-", "[A-Za-z0-9]{40,}", ("xai-",), lambda body: _kinds(body) >= 2),
    # OpenAI's, Anthropic's and OpenRouter's ``sk-`` keys, and a LiteLLM virtual key: the
    # whole ``sk-`` word, when it holds a key (``_sk_key``).
    KnownFormat("sk-provider", "sk-", "[A-Za-z0-9_-]{20,}", ("sk-",), _sk_key, not_after="_-"),
    # Langfuse's ``sk-lf-<uuid>``, and a vendor-tagged ``sk-<tag>-`` key as vendors that copy
    # OpenAI's scheme write it: 20 or more letters and digits that mix upper case, lower case
    # and digits, or 32 or more lowercase hex digits. A UUID after any other tag
    # (``sk-tee-<uuid>``, a product SKU) is shown.
    KnownFormat("langfuse", "sk-lf-", _UUID.pattern, ("sk-lf-",), fixed=True, not_after="_-"),
    KnownFormat(
        "sk-<tag>-",
        r"sk-(?!(?:ant|proj|svcacct|admin|None|or)-)[a-z]{2,8}-",
        r"[A-Za-z0-9]{20,}(?![A-Za-z0-9-])",
        ("sk-",),
        _vendor_body,
        not_after="_-",
    ),
    # Stripe's secret and restricted keys, and its webhook signing secrets.
    KnownFormat(
        "stripe",
        "(?:sk|rk)_(?:live|test)_",
        "[A-Za-z0-9]{8,}",
        ("k_live_", "k_test_"),
        _digit_or_mixed,
        not_after="_-",
    ),
    KnownFormat("stripe-webhook", "whsec_", "[A-Za-z0-9+/]{24,}", ("whsec_",), _digit_or_mixed),
    # AWS access key ids, long-term and temporary: 16 capitals and digits, and no more.
    KnownFormat("aws", "(?:AKIA|ASIA)", "[0-9A-Z]{16}", ("AKIA", "ASIA"), fixed=True),
    # GitHub personal, OAuth, app, user-to-server and refresh tokens; GitLab's.
    KnownFormat("github", "gh[poshur]_", "[A-Za-z0-9]{16,}", ("gh",)),
    KnownFormat("github", "github_pat_", "[A-Za-z0-9_]{16,}", ("github_pat_",)),
    KnownFormat("gitlab", "glpat-", "[A-Za-z0-9_-]{16,}", ("glpat-",)),
    # Shopify access, custom app, partner and shared secret tokens; Docker Hub tokens.
    KnownFormat("shopify", "shp(?:at|ca|pa|ss)_", "[a-fA-F0-9]{32}", ("shp",)),
    KnownFormat("docker", "dckr_pat_", "[A-Za-z0-9_-]{20,}", ("dckr_pat_",)),
    # Slack bot, user, app, legacy and refresh tokens, and app-level tokens.
    KnownFormat("slack", "xox[abpr]-", "[A-Za-z0-9-]{8,}", ("xox",)),
    KnownFormat("slack", "xox[es]-", "[A-Za-z0-9-]{12,}", ("xoxe-", "xoxs-"), _has_digit),
    KnownFormat("slack", "xapp-", "[A-Za-z0-9-]{8,}", ("xapp-",)),
    # Google API keys, OAuth access tokens and client secrets.
    KnownFormat("google", "AIza", "[A-Za-z0-9_-]{30,}", ("AIza",)),
    KnownFormat("google", r"ya29\.", "[A-Za-z0-9_-]{20,}", ("ya29.",)),
    KnownFormat("google", "GOCSPX-", "[A-Za-z0-9_-]{20,}", ("GOCSPX-",)),
    # npm and PyPI tokens.
    KnownFormat("npm", "npm_", "[A-Za-z0-9]{30,}", ("npm_",)),
    KnownFormat("pypi", "pypi-", "[A-Za-z0-9_-]{40,}", ("pypi-",)),
    # Hugging Face access tokens, and SendGrid's ``SG.<22>.<43>`` keys.
    KnownFormat("huggingface", "hf_", "[A-Za-z0-9]{30,}", ("hf_",)),
    KnownFormat("sendgrid", r"SG\.", r"[A-Za-z0-9_-]{16,32}\.[A-Za-z0-9_-]{30,64}", ("SG.",)),
    # HashiCorp Vault service and batch tokens, Databricks, Notion, Linear, Replicate and
    # Perplexity keys.
    KnownFormat("vault", r"hv[sb]\.", "[A-Za-z0-9_-]{20,}", ("hvs.", "hvb.")),
    KnownFormat("databricks", "dapi", "[0-9a-f]{30,}", ("dapi",)),
    KnownFormat("notion", "ntn_", "[A-Za-z0-9]{40,}", ("ntn_",)),
    KnownFormat("notion", "secret_", "[A-Za-z0-9]{43}", ("secret_",), _digit_and_mixed, True, "_-"),
    KnownFormat("linear", "lin_api_", "[A-Za-z0-9]{32,}", ("lin_api_",)),
    KnownFormat("replicate", "r8_", "[A-Za-z0-9]{32,}", ("r8_",)),
    KnownFormat("perplexity", "pplx-", "[A-Za-z0-9]{40,}", ("pplx-",)),
    # The agent stack: Tavily, LangSmith, Pinecone, E2B and Firecrawl.
    KnownFormat("tavily", "tvly-", "[A-Za-z0-9-]{20,}", ("tvly-",), _digit_or_mixed),
    KnownFormat("langsmith", "lsv2_(?:pt|sk)_", "[A-Za-z0-9_]{20,}", ("lsv2_",), _has_digit),
    KnownFormat("pinecone", "pcsk_", "[A-Za-z0-9_]{20,}", ("pcsk_",), _has_digit),
    KnownFormat("e2b", "e2b_", "[A-Za-z0-9]{32,}", ("e2b_",), _has_digit),
    # Firecrawl's ``fc-`` and Mailgun's ``key-`` keys are a short word and 32 hex digits, as an
    # md5 cache key is (``key-5d41402a...``): no shape tells them apart, so neither is here.
    # Cloud and developer platforms: DigitalOcean personal, OAuth and refresh tokens, Sentry
    # organisation and user tokens, Supabase personal and secret keys, Atlassian API tokens,
    # Square access tokens and secrets, Postman, New Relic user keys, Doppler tokens and Figma
    # personal tokens.
    KnownFormat("digitalocean", "do[opr]_v1_", "[0-9a-f]{64}", ("_v1_",), fixed=True),
    KnownFormat("sentry", "sntry[su]_", "[A-Za-z0-9+/=_]{20,}", ("sntry",), _has_digit),
    KnownFormat("supabase", "sbp_", "[A-Za-z0-9]{40,}", ("sbp_",), _has_digit),
    KnownFormat("supabase", "sb_secret_", "[A-Za-z0-9_-]{20,}", ("sb_secret_",), _digit_or_mixed),
    KnownFormat("atlassian", "ATATT", "[A-Za-z0-9_=+/-]{40,}", ("ATATT",), _has_digit),
    KnownFormat("square", "sq0(?:csp|atp)-", "[A-Za-z0-9_-]{22,}", ("sq0",)),
    KnownFormat("postman", "PMAK-", "[A-Za-z0-9]{16,}-[A-Za-z0-9]{24,}", ("PMAK-",), _has_digit),
    KnownFormat("newrelic", "NRAK-", "[A-Z0-9]{27}", ("NRAK-",), fixed=True),
    # Doppler: ``dp.<kind>.``, an optional config name and a dot, then 40 to 44 letters and
    # digits with a digit and a letter. A dotted host name (``api.dp.ct.eu-west-1.internal``)
    # has no such run.
    KnownFormat(
        "doppler",
        r"dp\.(?:st|pt|sa|ct|scim|audit)\.",
        r"(?:[a-z0-9_-]{2,35}\.)?[A-Za-z0-9]{40,44}(?![A-Za-z0-9.-])",
        ("dp.",),
        lambda body: _hex_key(body.rpartition(".")[2]),
    ),
    KnownFormat("figma", "figd_", "[A-Za-z0-9_-]{40,}", ("figd_",), _has_digit),
    # Messaging bots. A Discord bot token is the bot's id in base64 (it
    # decodes to digits), a 6-character timestamp and an HMAC. A Telegram bot token is the
    # bot's id, ``:`` and 35 characters starting with ``A``. Slack's session tokens are
    # ``xoxc-`` and the ``d`` cookie's ``xoxd-``.
    KnownFormat(
        "discord-bot",
        "",
        r"[MNO][A-Za-z0-9_-]{23,27}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,40}",
        (".",),
        lambda body: _base64_digits(body.partition(".")[0]),
        True,
        "._-",
    ),
    KnownFormat(
        "telegram-bot", "", "[0-9]{5,16}:A[A-Za-z0-9_-]{34}", (":A",), fixed=True, not_after="_-"
    ),
    KnownFormat("slack", "xox[cd]-", "[A-Za-z0-9%/+=_-]{20,}", ("xoxc-", "xoxd-"), _has_digit),
    # Cloud and identity: an Azure Entra (AD) client secret (three characters, a digit,
    # ``Q~`` and 31 to 34 more), a Square ``EAAA`` or Meta Graph ``EAA`` access token, Heroku's
    # ``HRKU-``, a 1Password service account's ``ops_eyJ``, a PEM private key in base64 (a
    # kubeconfig's ``client-key-data``: it decodes to a ``-----BEGIN ... PRIVATE KEY``
    # line), and an age secret key.
    KnownFormat(
        "azure-entra",
        "[A-Za-z0-9_~.]{3}[0-9]Q~",
        "[A-Za-z0-9_~.-]{31,34}",
        ("Q~",),
        fixed=True,
        not_after="~.-",
    ),
    # Square's ``EAAA`` access token, as Square documents it (gitleaks' ``square-access-token``):
    # letters, digits, ``_`` and ``-``, 22 or more, as its ``sq0atp-`` row reads. Before Meta's,
    # whose body has no ``_`` or ``-``.
    KnownFormat("square", "EAAA", "[A-Za-z0-9_-]{22,}", ("EAAA",), _digit_or_mixed, False, "_-"),
    KnownFormat("meta", "EAA", "[A-Za-z0-9]{56,}", ("EAA",), _digit_and_mixed),
    KnownFormat("heroku", "HRKU-", "[A-Za-z0-9_-]{40,}", ("HRKU-",), _digit_or_mixed),
    KnownFormat("1password", "ops_eyJ", "[A-Za-z0-9+/_=-]{40,}", ("ops_eyJ",)),
    KnownFormat(
        "pem-base64", "LS0tLS1CRUdJTi", "[A-Za-z0-9+/=]{20,}", ("LS0tLS1CRUdJTi",), _pem_base64
    ),
    KnownFormat(
        "age",
        "AGE-SECRET-KEY-1",
        "[QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L]{50,}",
        ("AGE-SECRET-KEY-1",),
        fixed=True,
    ),
    # CI and registries: GitLab's CI job, deploy, runner, trigger, feed, OAuth app, incoming
    # mail, agent and SCIM tokens; Docker organisation access tokens; Hugging Face org tokens.
    KnownFormat(
        "gitlab",
        "gl(?:cbt|dt|rt|rtr|ptt|ft|soat|imt|agent|oas|scim)-",
        "[A-Za-z0-9_-]{20,}",
        ("gl",),
        _digit_or_mixed,
        not_after="_-",
    ),
    KnownFormat("docker", "dckr_oat_", "[A-Za-z0-9_-]{20,}", ("dckr_oat_",), _digit_or_mixed),
    KnownFormat("huggingface", "api_org_", "[A-Za-z0-9]{30,}", ("api_org_",), _digit_or_mixed),
    # Observability: Grafana Cloud ``glc_`` and service-account ``glsa_`` tokens, PostHog
    # personal keys ``phx_`` (its project key ``phc_`` is public), New Relic insert keys
    # ``NRII-`` and Dynatrace ``dt0c01.`` tokens.
    KnownFormat("grafana", "glc_", "[A-Za-z0-9+/]{32,}={0,2}", ("glc_",), _has_digit),
    KnownFormat("grafana", "glsa_", "[A-Za-z0-9]{32}_[A-Fa-f0-9]{8}", ("glsa_",), fixed=True),
    KnownFormat("posthog", "phx_", "[A-Za-z0-9]{30,}", ("phx_",), _digit_or_mixed),
    KnownFormat("newrelic", "NRII-", "[A-Za-z0-9_-]{30,40}", ("NRII-",), _has_digit, True),
    KnownFormat("dynatrace", r"dt0c01\.", r"[A-Z0-9]{24}\.[A-Z0-9]{64}", ("dt0c01.",), fixed=True),
    # SaaS APIs: HubSpot private app tokens (``pat-<region>-<uuid>``), Airtable personal access
    # tokens (``pat``, 14 letters and digits, a dot, 64 hex digits) and Mapbox secret tokens.
    KnownFormat(
        "hubspot", "pat-(?:na|eu|ap)[0-9]-", _UUID.pattern, ("pat-",), fixed=True, not_after="_-"
    ),
    KnownFormat(
        "airtable", "pat", r"[A-Za-z0-9]{14}\.[0-9a-f]{64}", ("pat",), _digit_or_mixed, True
    ),
    KnownFormat("mapbox", r"sk\.eyJ", r"[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}", ("sk.eyJ",)),
    # Databases: PlanetScale service tokens and passwords, Neon API keys.
    KnownFormat(
        "planetscale",
        "pscale_(?:tkn|pw|oauth)_",
        "[A-Za-z0-9_.-]{30,}",
        ("pscale_",),
        _digit_or_mixed,
    ),
    KnownFormat("neon", "napi_", "[a-z0-9]{40,}", ("napi_",), _hex_key),
    # Model providers and email: ElevenLabs ``sk_`` and 48 hex digits; Brevo ``xkeysib-``.
    KnownFormat("elevenlabs", "sk_", "[0-9a-f]{48}", ("sk_",), _hex_key, True, "_-"),
    KnownFormat("brevo", "xkeysib-", "[0-9a-f]{64}-[A-Za-z0-9]{16}", ("xkeysib-",), fixed=True),
    # The secret path of a Slack or Discord webhook URL; the host stays.
    KnownFormat(
        "slack-webhook",
        r"(?<=hooks\.slack\.com/services/)",
        "[A-Za-z0-9]+/[A-Za-z0-9]+/[A-Za-z0-9]{16,}",
        ("hooks.slack.com/services/",),
    ),
    KnownFormat(
        "slack-webhook",
        r"(?<=hooks\.slack\.com/workflows/)",
        "[A-Za-z0-9]+/[A-Za-z0-9]+/[A-Za-z0-9/]{16,}",
        ("hooks.slack.com/workflows/",),
    ),
    KnownFormat(
        "discord-webhook",
        r"(?<=discord\.com/api/webhooks/)",
        "[0-9]+/[A-Za-z0-9_-]{20,}",
        ("discord.com/api/webhooks/",),
    ),
    KnownFormat(
        "discord-webhook",
        r"(?<=discordapp\.com/api/webhooks/)",
        "[0-9]+/[A-Za-z0-9_-]{20,}",
        ("discordapp.com/api/webhooks/",),
    ),
)

_KNOWN_PATTERNS = tuple((known, known.pattern()) for known in KNOWN_FORMATS)
# The formats with a needle as short as ``.`` or ``gh``, which much text holds, and one pattern
# that finds any needle of all the others. A short text, such as a key or a word, is asked for
# that pattern first: most hold none, and then only the few formats here are left to try.
_SHORT_NEEDLES = tuple(
    pair for pair in _KNOWN_PATTERNS if any(len(needle) < 4 for needle in pair[0].needles)
)
_LONG_NEEDLE = re.compile(
    "|".join(
        re.escape(needle)
        for pair in _KNOWN_PATTERNS
        if pair not in _SHORT_NEEDLES
        for needle in pair[0].needles
    )
)
# In a longer text the plain search for each needle is the faster one.
_SHORT_TEXT = 200


def _token_pattern(known: KnownFormat) -> tuple[KnownFormat, re.Pattern[str], bool]:
    """``known`` as the approval view reads it (``known_tokens``): the whole token, read once
    (the body is atomic, so a shorter body is never tried), with a token edge on each side.
    A webhook's prefix is the host and path its secret follows: there the token is the whole
    URL, and the third item says to mask only the body."""

    prefix, url = known.prefix, known.prefix.startswith("(?<=")
    if url:
        prefix = "https?://" + prefix[len("(?<=") : -1]
    body = f"(?P<body>(?>{known.body}))"
    return known, re.compile(f"{TOKEN_START}{prefix}{body}{TOKEN_END}"), url


_TOKEN_PATTERNS = tuple(_token_pattern(known) for known in KNOWN_FORMATS)

# A JWT: three base64url parts, the first a JSON header (``{"`` is ``eyJ``). Each part is read
# once (possessive), so a long run of letters costs one pass. Broad masking reads one where a
# known format may start (a colour code before it is kept as ``lead``); the approval view reads
# a whole token.
_JWT_BODY = r"eyJ[A-Za-z0-9_-]{4,}+\.[A-Za-z0-9_-]++\.[A-Za-z0-9_-]*+"
_JWT = re.compile(rf"(?:{CSI_LEAD}|(?<![A-Za-z0-9_-])|{ESCAPED_BEFORE}){_JWT_BODY}")
_JWT_TOKEN = re.compile(rf"{TOKEN_START}{_JWT_BODY}{TOKEN_END}")
# A PEM private key, RSA, EC, OpenSSH, PKCS#8 or PGP, from its BEGIN line to its END line.
_PEM_BEGIN = re.compile(r"-----BEGIN (?:[A-Z0-9]+ ){0,4}PRIVATE KEY(?: BLOCK)?-----")
_PEM_END = re.compile(r"-----END (?:[A-Z0-9]+ ){0,4}PRIVATE KEY(?: BLOCK)?-----")
_PEM_TOKEN_BEGIN = re.compile(TOKEN_START + _PEM_BEGIN.pattern)
# With no END line within this many characters, broad masking takes the base64 run after the
# BEGIN line; the approval view, which masks whole tokens only, shows it.
_PEM_SPAN = 64 * 1024
_PEM_BODY = re.compile(r"[A-Za-z0-9+/=\s\\]*+")


def known_tokens(text: str, mask: str = MASK) -> str:
    """``text`` with each whole token of a known credential format replaced by ``mask``, where
    it stands: the approval view's detector (``mask_for_approval``). It parses nothing.

    A token is what a format of ``KNOWN_FORMATS`` matches (a Slack or Discord webhook as its
    whole URL, of which only the secret path goes), a JWT, or a PEM private key block from its
    BEGIN line to its END line. It counts only as a whole: the start of the text, whitespace,
    a quote, a bracket, ``,``, ``;``, ``=``, ``&``, ``:`` or a JSON escape (``\\n``, ``\\"``,
    ``\\u000a``) on each side. So no character outside a token changes, and a token glued to
    other text (``/ghp_...``, ``%0Aghp_...``, ``ghp_....``) is shown. Each format is read in
    one pass."""

    return masked_spans(text, token_spans(text), mask) if text else text


def token_spans(text: str) -> list[tuple[int, int]]:
    """Where each whole token of a known credential format is in ``text``, in order and apart:
    what ``known_tokens`` masks, and what the approval view counts as masked.

    A span is a token only when all of it is the token's own alphabet and shape, so no other
    text can ride inside one: a format of ``KNOWN_FORMATS`` matches letters, digits and the few
    marks its vendor writes; a JWT's header and payload must decode to JSON objects
    (``_jwt_token``); a PEM block's body must be base64 lines (``_pem_token``), and base64 that
    starts as a PEM block must decode to one whole (``_pem_base64_token``)."""

    if not text:
        return []
    spans = _pem_spans(text, whole=True)
    for known, pattern, url in _TOKEN_PATTERNS:
        if not any(needle in text for needle in known.needles):
            continue
        whole = _WHOLE_CHECKS.get(known.vendor)
        for found in pattern.finditer(text):
            if known.check is not None and not known.check(found["body"]):
                continue
            if whole is not None and not whole(found["body"]):
                continue
            spans.append((found.start("body") if url else found.start(), found.end()))
    if "eyJ" in text:
        spans += [found.span() for found in _JWT_TOKEN.finditer(text) if _jwt_token(found[0])]
    joined: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if joined and start < joined[-1][1]:
            joined[-1] = (joined[-1][0], max(end, joined[-1][1]))
        else:
            joined.append((start, end))
    return joined


def _base64url_object(part: str) -> Any:
    """The JSON object ``part`` holds as unpadded base64url, or None."""

    if len(part) % 4 == 1:
        return None
    try:
        raw = base64.b64decode(part + "=" * (-len(part) % 4), altchars=b"-_", validate=True)
        found = json.loads(raw)
    except (ValueError, binascii.Error, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def _jwt_token(token: str) -> bool:
    """True when ``token``, three base64url parts, is a JWT: its header decodes to a JSON
    object that names an ``alg``, and its payload to a JSON object. ``eyJ...`` followed by two
    dotted words (``eyJhIjoiYiJ9.drop_table.now``) is none, and the approval view shows it."""

    header, payload, _signature = token.split(".")
    head = _base64url_object(header)
    return (
        head is not None
        and isinstance(head.get("alg"), str)
        and _base64url_object(payload) is not None
    )


# What a PEM block holds between its BEGIN and END lines, as the approval view reads it
# (``_pem_token``). A line ends with a newline, real or as JSON or a ``repr`` writes one, once
# or inside text that was itself written so (one backslash or more, then ``n``); a gap is that
# or a space, so a key pasted on one line is read too.
_PEM_NL = r"(?:\r?\n|(?:\\+r)?\\+n)"
_PEM_GAP = rf"(?:[ \t]|{_PEM_NL})"
# RFC 1421 headers of an encrypted key, the only ones with a set form.
_PEM_ENCRYPTED = (
    rf"Proc-Type:[ \t]?4,ENCRYPTED{_PEM_NL}"
    rf"DEK-Info:[ \t]?[A-Z0-9-]{{3,24}}(?:,[0-9A-Fa-f]{{8,64}})?{_PEM_NL}[ \t]*{_PEM_NL}"
)
# Any other header line (a PGP block's ``Version:`` and ``Comment:``) is free text: it is
# shown, and the body after the blank line that ends the headers is the token.
_PEM_HEADERS = rf"(?:[A-Za-z][A-Za-z0-9-]{{0,30}}:[^\r\n\\]*+{_PEM_NL})++[ \t]*{_PEM_NL}"
_PEM_BLOCK = re.compile(
    rf"{_PEM_GAP}*+(?:(?P<strict>{_PEM_ENCRYPTED})|(?P<free>{_PEM_HEADERS}))?+{_PEM_GAP}*+"
    rf"(?P<body>[A-Za-z0-9+/]++(?:{_PEM_GAP}++[A-Za-z0-9+/]++)*+={{0,2}})"
    rf"(?:{_PEM_GAP}++=[A-Za-z0-9+/]{{4}})?+{_PEM_GAP}*+"
)
_PEM_GAPS = re.compile(rf"{_PEM_GAP}+")
# A full line of a PEM body: 64 characters (RFC 7468), 70 (OpenSSH) or up to 76 (MIME, PGP).
_PEM_LINE_WIDTHS = range(64, 77)
# The shortest private key there is, an Ed25519 key in PKCS#8, is 64 base64 characters.
_PEM_SHORTEST = 64


def _pem_token(text: str, start: int, end: int) -> int | None:
    """Where the token of the PEM block whose BEGIN line ends at ``start`` and whose END line
    starts at ``end`` begins, counted from ``start``: 0 when everything between the two lines
    is a PEM body, a later place when free-text headers come first (they are shown), and None
    when what is between the lines is not a PEM body, so the approval view shows all of it.

    A PEM body is base64 and nothing else: an encrypted key's ``Proc-Type`` and ``DEK-Info``
    headers, then lines of ``A-Z a-z 0-9 + /`` that are all as long as the first (64 to 76
    characters) but the last, which may be shorter and end in ``=``; a PGP block's checksum
    line (``=XXXX``) may follow. It is at least 64 characters, and may stand on one line. A
    sentence, a SQL statement or a shell command is none of that."""

    found = _PEM_BLOCK.fullmatch(text, start, end)
    if found is None:
        return None
    lines = _PEM_GAPS.split(found["body"])
    width = len(lines[0])
    if len(lines) > 1 and not (
        width in _PEM_LINE_WIDTHS
        and all(len(line) == width for line in lines[:-1])
        and len(lines[-1]) <= width
    ):
        return None
    if sum(len(line) for line in lines) < _PEM_SHORTEST:
        return None
    return found.start("body") - start if found["free"] else 0


def _pem_base64_token(body: str) -> bool:
    """True when ``LS0tLS1CRUdJTi`` and ``body`` are base64 of one PEM private key block and
    nothing else (a kubeconfig's ``client-key-data``), read as ``_pem_token`` reads a block."""

    try:
        raw = base64.b64decode("LS0tLS1CRUdJTi" + body, validate=True)
        text = raw.decode("ascii")
    except (ValueError, binascii.Error):
        return False
    begin = _PEM_BEGIN.match(text)
    end = _PEM_END.search(text, begin.end()) if begin is not None else None
    return (
        begin is not None
        and end is not None
        and not text[end.end() :].strip()
        and _pem_token(text, begin.end(), end.start()) == 0
    )


# Formats whose alphabet could spell other text: the approval view takes one for a token only
# when the whole of it passes, by ``KnownFormat.vendor``.
_WHOLE_CHECKS = {"pem-base64": _pem_base64_token}


def known_formats(text: str, mask: str = MASK) -> str:
    """``text`` with every known credential format masked wherever it starts: broad masking's
    detector. It reads the same ``KNOWN_FORMATS`` as the approval view's ``known_tokens``, a
    JWT and a PEM private key block, and also a key glued to other text: after an escape that
    ends in a letter (``\\n``, ``\\u003c``, ``%0A``, ``%3D``) or a terminal colour code, which
    is kept, and with other text after it. A PEM BEGIN line with no END line within 64 KB
    takes the base64 run after it."""

    if not text:
        return text
    text = masked_spans(text, _pem_spans(text, whole=False), mask)
    few = len(text) <= _SHORT_TEXT and _LONG_NEEDLE.search(text) is None
    for known, pattern in _SHORT_NEEDLES if few else _KNOWN_PATTERNS:
        if any(needle in text for needle in known.needles):
            text = pattern.sub(functools.partial(_masked_key, known=known, mask=mask), text)
    if "eyJ" in text:
        text = _JWT.sub(lambda found: (found["lead"] or "") + mask, text)
    return text


def _masked_key(found: re.Match[str], known: KnownFormat, mask: str) -> str:
    if known.check is not None and not known.check(found["body"]):
        return found[0]
    return (found["lead"] or "") + mask


def _pem_spans(text: str, *, whole: bool) -> list[tuple[int, int]]:
    """Where each PEM private key block is: from a BEGIN line to the first END line after it.
    With ``whole``, the approval view's reading, both lines must stand as whole tokens, a
    block with no END line is none, and what is between the lines must be a PEM body
    (``_pem_token``): a block that holds anything else is shown, all of it. Without ``whole``,
    broad masking's reading, a closed block goes whatever it holds, and one with no END line
    runs to the end of the base64 after its BEGIN line. The END
    line is looked for once per block, from where the last search left off, so many BEGIN
    lines and no END are read in one pass."""

    if "PRIVATE KEY" not in text:
        return []
    spans: list[tuple[int, int]] = []
    done = 0
    end: re.Match[str] | None = None
    looked = False
    for begin in (_PEM_TOKEN_BEGIN if whole else _PEM_BEGIN).finditer(text):
        if begin.start() < done:
            continue
        if not looked or (end is not None and end.start() < begin.end()):
            end = _PEM_END.search(text, begin.end())
            looked = True
        closed = end is not None and end.start() - begin.end() <= _PEM_SPAN
        if whole:
            if not closed or end is None or _TOKEN_AFTER.match(text, end.end()) is None:
                continue
            token = _pem_token(text, begin.end(), end.start())
            if token is None:
                continue
            stop = end.end()
            if token:
                # Free-text headers are shown: the token is the body and the END line.
                spans.append((begin.end() + token, stop))
                done = stop
                continue
        elif closed and end is not None:
            stop = end.end()
        else:
            body = _PEM_BODY.match(text, begin.end())
            stop = begin.end() if body is None else body.end()
        spans.append((begin.start(), stop))
        done = stop
    return spans
