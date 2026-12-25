"""Whether a wrapped model call's request left the process, and what each try's end proves.

The cap layer reserves a call's estimate before it runs. When the call fails, the reservation is
released only when the provider provably did not bill it; every other end settles it at the
full estimate, since a request that was sent and then timed out, lost its connection or was
cancelled may have been billed (``SpendGuard.authorized`` follows the same rule).

``wrap_messages`` and ``wrap_openai`` call the SDK inside ``sending()``. When the SDK client
sends through ``httpx`` or ``httpx2``, Keel puts a request hook on that HTTP client
(``count_requests``). A try is released as unsent only on positive proof that nothing went
out (``proves_unsent``): the hook is on the transport the try used, it saw no request, and the
try raised ``NotSent``, a refused connection, or an error an SDK raises from its own checks
before any I/O (its "streaming is required" check, a missing argument, a missing optional
dependency). Any other try that raised is billed unless its error proves the provider did not
bill it (``charge_known``). So a transport the hook does not see (the OpenAI Responses
WebSocket, anything unknown) is billed whatever the hook saw: no hook event is no proof. A hook
that saw no request for a try that answered is not on the transport the client uses, and is
not trusted again (``RequestHook``). A client with no HTTP client Keel can hook (a fake, a
client of your own) is judged by the error alone.
"""

from __future__ import annotations

import inspect
import json
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any


class RequestHook:
    """The request hook on one client's HTTP client. True while Keel trusts it to see every
    request the client sends: until a try answered with no request seen, which proves the
    client sends some other way (a WebSocket, a transport of its own)."""

    __slots__ = ("live",)

    def __init__(self) -> None:
        self.live = True

    def __bool__(self) -> bool:
        return self.live


class Sends:
    """What the tries of one wrapped call did. ``entered``: the last try called the model, and
    may owe for it. ``marked``: the model marks its sends.
    ``billed``: a try was sent and may have been billed. ``in_flight``: a try is out now.
    ``requests``: the HTTP requests the current try sent, counted by the request hook.
    ``counted``: the current try's requests are counted. ``unsent``: the last try that ended
    sent no request."""

    __slots__ = ("billed", "counted", "entered", "in_flight", "marked", "requests", "unsent")

    def __init__(self) -> None:
        self.entered = False
        self.marked = False
        self.billed = False
        self.in_flight = False
        self.counted = False
        self.requests = 0
        self.unsent = False

    def unbilled(self, exc: BaseException) -> bool:
        """True when the call that ended with ``exc`` provably cost nothing, so its
        reservation may be released."""

        if self.marked:
            return not self.billed and not self.in_flight
        return not self.entered or charge_known(exc)


_sends: ContextVar[Sends | None] = ContextVar("keel_wrap_sends", default=None)


def watch() -> tuple[Sends, Token[Sends | None]]:
    """Start watching one wrapped call's tries; reset the token when the call ends."""

    sends = Sends()
    return sends, _sends.set(sends)


def stop_watching(token: Token[Sends | None]) -> None:
    _sends.reset(token)


def charged() -> None:
    """The tries so far are charged on rows of their own (the retry layer charged a failed
    try at its estimate): only a later try can leave the call owing more."""

    sends = _sends.get()
    if sends is not None:
        sends.billed = sends.entered = False


def last_try_unsent() -> bool:
    """True when the try that just failed sent no request (it ended before the model was
    called, or its client's requests are counted and none reached the transport), so it owes
    nothing."""

    sends = _sends.get()
    return sends is not None and (sends.unsent or not sends.entered)


@contextmanager
def entering() -> Iterator[None]:
    """Wrap one try's call of the model. A try that ends before it, such as one whose row was
    lost or whose store was away, called nothing and owes nothing."""

    sends = _sends.get()
    if sends is None:
        yield
        return
    sends.entered = True
    try:
        yield
    except BaseException as exc:
        sends.entered = not charge_known(exc)
        raise


@contextmanager
def sending(*, counted: bool | RequestHook | None = False) -> Iterator[None]:
    """Wrap the SDK call that sends a request (one try).

    ``counted`` is the client's ``RequestHook`` (``count_requests``), or True, when its HTTP
    requests are counted on the transport this try uses. A try that sent no request and raised
    an error that proves nothing went out (``proves_unsent``) owes nothing. A try that answers
    was billed; any other try that raised was billed unless its error proves otherwise
    (``charge_known``). A try that answered while the hook saw no request turns the hook off
    for good: the client does not send through it."""

    sends = _sends.get()
    if sends is None:
        yield
        return
    hooked = bool(counted)
    sends.marked = True
    sends.in_flight = True
    sends.counted = hooked
    sends.requests = 0
    sends.unsent = False
    try:
        yield
    except BaseException as exc:
        unsent = hooked and sends.requests == 0 and proves_unsent(exc)
        sends.unsent = unsent
        if not unsent and not charge_known(exc):
            sends.billed = True
        raise
    else:
        sends.billed = True
        if hooked and sends.requests == 0 and isinstance(counted, RequestHook):
            counted.live = False
    finally:
        sends.in_flight = False
        sends.counted = False


def proves_unsent(exc: BaseException) -> bool:
    """True when ``exc``, raised by a try whose hooked transport saw no request, proves the
    request never left: ``NotSent``, a refused connection, or an error an SDK raises from its
    own checks before any I/O (``TypeError``, ``ValueError``, ``ImportError``, and Pydantic
    AI's ``ModelRequestRejectedError`` for a request it knows the API refuses). A decoding
    error and a pydantic ``ValidationError`` are ``ValueError`` too, but an answer can raise
    them, so they prove nothing; nor does any other error."""

    from keel.errors import NotSent
    from keel.llm.retry import refused_connection

    if isinstance(exc, NotSent) or refused_connection(exc):
        return True
    if isinstance(exc, UnicodeError | json.JSONDecodeError):
        return False
    names = {base.__name__ for base in type(exc).__mro__}
    if "ValidationError" in names:
        return False
    if "ModelRequestRejectedError" in names:
        return True
    return isinstance(exc, TypeError | ValueError | ImportError)


def note_request() -> None:
    """One HTTP request reached the transport of a counted client."""

    sends = _sends.get()
    if sends is not None and sends.in_flight and sends.counted:
        sends.requests += 1


def _sync_hook(_request: object) -> None:
    note_request()


async def _async_hook(_request: object) -> None:
    note_request()


def http_client_of(client: object) -> Any | None:
    """The ``httpx`` or ``httpx2`` client an anthropic or openai SDK client sends through
    (``client._client``), or None when it has none Keel can hook."""

    http = getattr(client, "_client", None)
    hooks = getattr(http, "event_hooks", None)
    send = getattr(http, "send", None)
    if not isinstance(hooks, dict) or not callable(send):
        return None
    if not isinstance(hooks.get("request"), list):
        return None
    return http


def count_requests(client: object) -> RequestHook | None:
    """Count the HTTP requests ``client`` sends, from now on: the ``RequestHook`` that says
    whether they are counted, or None.

    A request hook goes on the client's ``httpx`` or ``httpx2`` client (``http_client_of``),
    once. The SDK's ``with_options`` copies share that HTTP client, so the hook sees their
    requests too, and every wrapper of a client that sends through one HTTP client shares its
    ``RequestHook``: once a try answers with no request seen, no wrapper of that client trusts
    the hook again in this process. The hook does nothing outside a wrapped call's try: the
    client is unchanged for every other use, and the hook stays on it after the wrapper is
    gone, at the cost of one function call per request. None for a client with no HTTP client
    Keel can hook.
    """

    http = http_client_of(client)
    if http is None:
        return None
    hooks: list[Any] = http.event_hooks["request"]
    if not any(hook is _sync_hook or hook is _async_hook for hook in hooks):
        hook = _async_hook if inspect.iscoroutinefunction(http.send) else _sync_hook
        try:
            hooks.append(hook)
        except Exception:
            return None
    return _hook_of(http)


# One ``RequestHook`` per HTTP client, so "not trusted again" holds for every wrapper of that
# client in this process, not only the one that saw the answered try. Kept as long as the
# HTTP client lives.
_HOOKS: weakref.WeakKeyDictionary[Any, RequestHook] = weakref.WeakKeyDictionary()
_HOOKS_LOCK = threading.Lock()


def _hook_of(http: Any) -> RequestHook:
    """The ``RequestHook`` of ``http``: the one every wrapper of a client that sends through
    it shares. A new one for an HTTP client that cannot be weakly referenced."""

    with _HOOKS_LOCK:
        try:
            found = _HOOKS.get(http)
            if found is None:
                found = _HOOKS[http] = RequestHook()
        except TypeError:
            return RequestHook()
    return found


def charge_known(exc: BaseException) -> bool:
    """``keel.llm.retry.charge_known``, imported when a try fails: workflow replay loads
    ``keel`` without the HTTP stack."""

    from keel.llm.retry import charge_known as known

    return known(exc)
