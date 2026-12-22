"""Classify a provider error for a retry, and the policy the wrappers' retry layer follows.

``classify_failure`` decides whether one exception is worth another try, what kind it is, how
long a ``Retry-After`` asks to wait and what the provider billed for it. ``never_billed``,
``refused_connection`` and ``charge_known`` say whether a failed try could have been billed.
The retry loop itself is ``keel.wrappers.middleware.RetryLayer``.
"""

from __future__ import annotations

import email.utils
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

import httpx

from keel._checks import as_dollars
from keel.errors import BudgetExceeded, KeelError, NotSent

_RETRYABLE = frozenset({"rate_limit", "server", "connection", "timeout"})
_QUOTA_CLASSES = frozenset(
    {
        "EnforcedSpendLimitReachedError",
        "ContractSpendLimitReachedError",
        "RampLimitExceededError",
        "LinkedOrganizationSpendLimitReachedError",
        "PaymentRequiredError",
    }
)
_QUOTA_TEXT = ("insufficient_quota", "spend_limit", "ramp_limit")


class Clock(Protocol):
    """Monotonic seconds. ``sleep`` advances the same clock."""

    def time(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to try, and how long the waits may last.

    ``max_attempts`` counts the first call. The wait doubles from ``base_delay``, never
    undercuts a numeric ``Retry-After``, and a wait that would pass ``total_seconds`` is not
    taken.
    """

    max_attempts: int = 3
    base_delay: float = 0.5
    total_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay < 0:
            raise ValueError("base_delay must be at least 0")
        if self.total_seconds < 0:
            raise ValueError("total_seconds must be at least 0")


@dataclass(frozen=True)
class Failure:
    """What ``classify_failure`` decided about one exception."""

    retryable: bool
    kind: str
    retry_after: float | None
    billed_usd: float | None


class CallError(KeelError):
    """A provider call failed before a completion was mapped.

    ``kind`` is ``rate_limit``, ``server``, ``connection``, ``timeout``, ``quota``, ``auth``,
    ``bad_request`` or ``hard``; unset, the status code and exception type decide. ``billed_usd``
    is the provider's charge for this failed attempt, and ``retry_after`` is seconds.
    """

    def __init__(
        self,
        message: str = "",
        *,
        status: int | None = None,
        retry_after: float | None = None,
        billed_usd: float | None = None,
        kind: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.status_code = status
        self.retry_after = retry_after
        self.billed_usd = billed_usd
        self.kind = kind

    @property
    def retryable(self) -> bool:  # type: ignore[override]
        """Temporal retries a rate limit, a 5xx, a timeout or no answer."""

        cause = getattr(self, "cause", None)
        return classify_failure(cause if isinstance(cause, BaseException) else self).retryable


def classify_failure(exc: BaseException) -> Failure:
    """Retry only a rate limit, a 5xx, a connection error, or a timeout.

    The provider's ``x-should-retry`` header overrides that: ``false`` stops, and ``true``
    retries anything but a quota error.

    A 429 that is ``insufficient_quota``, a spend limit or a ramp limit is quota, like a 402.
    A ``billed_usd`` that is not a finite number of zero or more is ignored.
    """

    billed = _billed(exc)
    retry_after = _retry_after(exc)
    if isinstance(exc, CallError) and exc.kind:
        return Failure(exc.kind in _RETRYABLE, exc.kind, retry_after, billed)
    kind = _kind(exc)
    retryable = kind in _RETRYABLE
    # The provider's own say, as the anthropic and openai SDKs honour it: ``x-should-retry:
    # false`` stops, and ``true`` retries anything but a quota error.
    should = _header(_headers_of(exc), "x-should-retry")
    if should is not None and should.strip().lower() == "false":
        retryable = False
    elif should is not None and should.strip().lower() == "true" and kind != "quota":
        retryable = True
    return Failure(retryable, kind, retry_after, billed)


def _kind(exc: BaseException) -> str:
    status = _status(exc)
    name = type(exc).__name__
    if _is_quota(exc, status):
        return "quota"
    if status == 401 or name == "AuthenticationError":
        return "auth"
    if status == 400 or name == "BadRequestError":
        return "bad_request"
    if status == 429 or name == "RateLimitError":
        return "rate_limit"
    if (status is not None and 500 <= status <= 599) or name == "InternalServerError":
        return "server"
    if isinstance(exc, httpx.TimeoutException) or "Timeout" in name:
        return "timeout"
    if isinstance(exc, httpx.ConnectError) or "Connection" in name:
        return "connection"
    return "hard"


def _is_quota(exc: BaseException, status: int | None) -> bool:
    """Spend limits and payment-required errors are quota, even on a 429."""

    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & _QUOTA_CLASSES:
        return True
    if status == 402:
        return True
    text = _error_text(exc)
    return any(token in text for token in _QUOTA_TEXT)


def _status(exc: BaseException) -> int | None:
    raw = getattr(exc, "status_code", None)
    if raw is None:
        raw = getattr(exc, "status", None)
    if raw is None:
        response = getattr(exc, "response", None)
        raw = getattr(response, "status_code", None)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


# A status that says the request timed out on the way, so the provider may still have run it.
_TIMEOUT_STATUSES = frozenset({408, 504, 524, 598, 599})


def never_billed(exc: BaseException) -> bool:
    """True when ``exc`` proves the provider did not bill the request.

    That is ``NotSent`` (``NetworkDisabled`` is one: nothing left the process), a connection
    that never opened, raised or behind the error raised (``refused_connection``), and an
    error the provider answered with a status (a 400, 401, 402, 403, 404, 429, 500 or 503 ...):
    providers do not bill an error answer, and a failure they do bill carries ``billed_usd``,
    which is recorded on a row of its own. A timeout status (408, 504) is not one. A read
    timeout, a connection reset after the request was sent, a cancel and any other error are
    not either.
    """

    if isinstance(exc, NotSent):
        return True
    if refused_connection(exc):
        return True
    status = _status(exc)
    return status is not None and 400 <= status <= 599 and status not in _TIMEOUT_STATUSES


# The errors of each HTTP library, by the first part of its module, that say the connection
# never opened, so no request left. The name is matched against every class in the error's
# MRO, so an SDK built on either ``httpx`` (anthropic 0.x and 1.x, openai 1.x and 2.x) or
# ``httpx2`` (anthropic 2.x, openai 3.x) is recognised. ``requests.ConnectionError`` and
# aiohttp's ``ClientOSError`` are left out: they also stand for a connection reset after the
# request was sent. The error behind them is looked at instead.
_NOT_OPENED: dict[str, frozenset[str]] = {
    "httpx": frozenset({"ConnectError", "ConnectTimeout"}),
    "httpx2": frozenset({"ConnectError", "ConnectTimeout"}),
    "httpcore": frozenset({"ConnectError", "ConnectTimeout"}),
    "requests": frozenset({"ConnectTimeout"}),
    "urllib3": frozenset({"NewConnectionError", "ConnectTimeoutError", "NameResolutionError"}),
    "aiohttp": frozenset({"ClientConnectorError", "ConnectionTimeoutError"}),
    "builtins": frozenset({"ConnectionRefusedError"}),
    "socket": frozenset({"gaierror"}),
}
# How many errors ``refused_connection`` looks at, the raised one included.
_BEHIND = 16


def refused_connection(exc: BaseException) -> bool:
    """True when ``exc``, or an error behind it, says the connection never opened.

    Behind it are its ``__cause__`` (an SDK's ``APIConnectionError`` is raised from the HTTP
    library's error), its ``reason`` (urllib3's ``MaxRetryError``) and the errors in its
    ``args`` (``requests.ConnectionError`` holds the ``MaxRetryError``). ``__context__`` is
    not: an error raised while handling another may have been sent anyway."""

    seen: list[BaseException] = []
    todo: list[object] = [exc]
    while todo and len(seen) < _BEHIND:
        item = todo.pop(0)
        if not isinstance(item, BaseException) or any(item is one for one in seen):
            continue
        seen.append(item)
        if isinstance(item, httpx.ConnectError | httpx.ConnectTimeout):
            return True
        for cls in type(item).__mro__:
            names = _NOT_OPENED.get(cls.__module__.split(".")[0])
            if names is not None and cls.__name__ in names:
                return True
        todo.append(item.__cause__)
        todo.append(getattr(item, "reason", None))
        todo.extend(arg for arg in item.args[:4] if isinstance(arg, BaseException))
    return False


def charge_known(exc: BaseException) -> bool:
    """True when the call that ended with ``exc`` owes nothing past what is already recorded,
    so its reservation may be released.

    That is ``never_billed``, a failure that reports what the provider billed for it
    (``billed_usd``, recorded on a row of its own), and ``BudgetExceeded``: Keel raises it
    before a request is sent, or after it recorded such a bill past a cap.
    """

    if never_billed(exc) or isinstance(exc, BudgetExceeded):
        return True
    return classify_failure(exc).billed_usd is not None


def _error_text(exc: BaseException) -> str:
    parts = [type(exc).__name__, str(exc)]
    for attr in ("code", "type", "body"):
        value = getattr(exc, attr, None)
        if value is not None:
            parts.append(str(value))
    response = getattr(exc, "response", None)
    body = getattr(response, "body", None) if response is not None else None
    if body is not None:
        parts.append(str(body))
    return " ".join(parts).lower()


# The longest wait a ``Retry-After`` is honoured for. A longer one is ignored and the backoff
# used instead, as the anthropic and openai SDKs do, so a retry never holds a lease for long.
MAX_RETRY_AFTER = 60.0


def _retry_after(exc: BaseException) -> float | None:
    """The wait the provider asked for, in seconds: ``retry_after`` on the error, or the
    ``retry-after-ms``, ``retry-after`` (seconds or an HTTP date) header. ``None`` when there
    is none, or it is over ``MAX_RETRY_AFTER``."""

    explicit = getattr(exc, "retry_after", None)
    if explicit is not None:
        return _honoured(_as_seconds(explicit))
    headers = _headers_of(exc)
    raw_ms = _header(headers, "retry-after-ms")
    if raw_ms is not None:
        millis = _as_seconds(raw_ms)
        if millis is not None:
            return _honoured(millis / 1000)
    raw = _header(headers, "retry-after")
    if raw is None:
        return None
    seconds = _as_seconds(raw)
    if seconds is None:
        seconds = _http_date_wait(raw)
    return _honoured(seconds)


def _honoured(seconds: float | None) -> float | None:
    if seconds is None or seconds > MAX_RETRY_AFTER:
        return None
    return seconds


def _http_date_wait(raw: str) -> float | None:
    """Seconds until the HTTP date ``raw`` (``Wed, 21 Oct 2026 07:28:00 GMT``), at least 0."""

    try:
        when = email.utils.parsedate_to_datetime(raw.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _headers_of(exc: BaseException) -> object:
    headers = getattr(exc, "headers", None)
    response = getattr(exc, "response", None)
    if headers is None and response is not None:
        headers = getattr(response, "headers", None)
    return headers


def _header(headers: object, name: str) -> str | None:
    if headers is None or not isinstance(headers, Mapping):
        return None
    for key in (name, name.title(), name.lower()):
        value = headers.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return None


def _as_seconds(raw: object) -> float | None:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None
    return value


def _billed(exc: BaseException) -> float | None:
    raw = getattr(exc, "billed_usd", None)
    if raw is None:
        body = getattr(exc, "body", None)
        if isinstance(body, Mapping):
            raw = body.get("billed_usd")
            usage = body.get("usage")
            if raw is None and isinstance(usage, Mapping):
                raw = usage.get("cost_usd")
    if raw is None:
        return None
    return _as_money(raw)


def _as_money(raw: object) -> float | None:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return as_dollars(value, zero_ok=True)
