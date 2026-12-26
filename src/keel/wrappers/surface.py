"""What a wrapped client answers for everything that is not a guarded ``create``.

A wrapped client is not the SDK's client: it has the calls Keel guards and nothing else, so no
call can go around the cap or the record by accident. This module says which is which.

- **Guarded** (capped, recorded, replayed): ``messages.create``, ``chat.completions.create``
  and ``responses.create``; ``with_options`` and ``copy``, which return a wrapped client of
  the same run whose calls carry the options.
- **Passed to the client as it is** (they cost nothing and send no turn, and are not
  recorded): Anthropic ``messages.count_tokens``, OpenAI ``responses.input_tokens`` and
  ``models`` on both.
- **Refused before anything is sent**: ``stream()`` and ``stream=True`` (``StreamRefused``).
- **Everything else** raises ``NotGuarded``, which names the method and says how to call it
  on purpose: ``parse``, ``with_raw_response``, ``with_streaming_response``, ``beta``,
  ``batches``, ``embeddings``, ``responses.retrieve`` and the rest.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, NoReturn

from keel.errors import NotGuarded, TimeoutRequired, WrapError
from keel.wrappers.byo import check_no_stream, refuse_stream, retry_count, sent_request
from keel.wrappers.middleware import call_attempts

# Resources that cost nothing and send no model turn: read from the client as they are.
FREE = frozenset({"models"})
MESSAGES_GUARDED = "messages.create, with_options and copy, and passes messages.count_tokens on"
OPENAI_GUARDED = "chat.completions.create, responses.create, with_options and copy"


def absent(wrapper: str, path: str, guarded: str) -> AttributeError:
    """The error for ``client.{path}`` on a client made by ``wrapper``.

    A private or dunder name is a plain ``AttributeError``: Python and its tools probe for
    those (``copy``, ``pickle``, a debugger), and none is a method of the SDK's client.
    """

    name = path.rpartition(".")[2]
    if name.startswith("_"):
        return AttributeError(name)
    return NotGuarded(
        f"{wrapper} does not guard client.{path}: a call through it would not be capped, "
        f"recorded or replayed, and nothing was sent. The wrapped client guards {guarded}. "
        f"To call {path} anyway, outside the run's cap and record, call it on the client you "
        f"passed to {wrapper}."
    )


def needs_timeout(exc: BaseException, wrapper: str, kwargs: Mapping[str, Any]) -> BaseException:
    """``exc``, or ``TimeoutRequired`` when it is the SDK's refusal of a long call."""

    text = str(exc)
    if type(exc) is not ValueError or "Streaming is" not in text or "10 minutes" not in text:
        return exc
    asked = sent_request(kwargs).get("max_tokens")
    size = f" (max_tokens={asked})" if isinstance(asked, int) else ""
    return TimeoutRequired(
        f"{wrapper}: the anthropic SDK refuses a call that could run longer than 10 minutes"
        f"{size} without streaming or a timeout, and Keel does not stream. The SDK sent "
        "nothing. Pass timeout= in seconds, such as create(..., timeout=900) or "
        "client.with_options(timeout=900), or lower max_tokens."
    )


# ``with_options`` arguments a wrapped client can honour for each call, and the ``create``
# argument each becomes. Every other one would need a new SDK client under the same run.
_PER_CALL = {"default_headers": "extra_headers", "default_query": "extra_query"}
_OPTIONS = ("timeout", "max_retries", *_PER_CALL)


class CallOptions:
    """The options of ``wrapped.with_options(...)``, applied to each ``create`` it makes.

    ``timeout`` becomes the call's ``timeout``, ``default_headers`` and ``default_query`` are
    merged under the call's own ``extra_headers`` and ``extra_query``, and ``max_retries``
    sets the tries Keel makes for the call (``max_retries + 1``): the SDK client's own
    retries stay off. None of them changes which stored turn a request replays.
    """

    def __init__(self, wrapper: str, options: Mapping[str, Any], base: CallOptions | None) -> None:
        given = {name: value for name, value in options.items() if not _left_out(name, value)}
        unknown = sorted(set(given) - set(_OPTIONS))
        if unknown:
            raise WrapError(
                f"{wrapper}: with_options({', '.join(f'{name}=' for name in unknown)}) cannot "
                "be applied to a wrapped client, which keeps the client it was made with. A "
                f"wrapped client takes {', '.join(_OPTIONS)}. Make the SDK client with the "
                f"option and pass that client to {wrapper}."
            )
        retries = retry_count(given.get("max_retries"))
        if "max_retries" in given and retries is None:
            raise WrapError(f"{wrapper}: max_retries must be a whole number of 0 or more")
        self._kwargs: dict[str, Any] = dict(base._kwargs) if base is not None else {}
        self.attempts: int | None = base.attempts if base is not None else None
        if "timeout" in given:
            self._kwargs["timeout"] = given["timeout"]
        for option, argument in _PER_CALL.items():
            if option in given:
                self._kwargs[argument] = {**self._kwargs.get(argument, {}), **given[option]}
        if retries is not None:
            self.attempts = retries + 1

    def apply(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """``kwargs`` with the options under them: what the call itself sets wins."""

        merged = dict(kwargs)
        for name, value in self._kwargs.items():
            own = merged.get(name)
            if name not in merged or _left_out(name, own):
                merged[name] = value
            elif isinstance(value, Mapping) and isinstance(own, Mapping):
                merged[name] = {**value, **own}
        return merged

    def call(self, wrapper: str, create: Callable[..., Any], awaitable: bool) -> Callable[..., Any]:
        """``create`` with the options applied, sync or a coroutine as ``awaitable`` says."""

        def sync(**kwargs: Any) -> Any:
            token = call_attempts.set(self.attempts or call_attempts.get())
            try:
                return create(**self.apply(kwargs))
            finally:
                call_attempts.reset(token)

        def later(**kwargs: Any) -> Any:
            # Here, not in the coroutine, so an async caller is refused before it awaits.
            check_no_stream(wrapper, kwargs)

            async def run() -> Any:
                token = call_attempts.set(self.attempts or call_attempts.get())
                try:
                    made = create(**self.apply(kwargs))
                    return await made if inspect.isawaitable(made) else made
                finally:
                    call_attempts.reset(token)

            return run()

        return later if awaitable else sync


def _left_out(name: str, value: object) -> bool:
    """Whether a ``with_options`` argument was left at its default."""

    if type(value).__name__ in ("NotGiven", "Omit"):
        return True
    # ``timeout=None`` is a value (no timeout); for every other option None is the default.
    return value is None and name != "timeout"


class _View:
    """A wrapped client seen through ``with_options``: the same run, store and ``with``
    block as the client it came from."""

    _wrapper: str
    _guarded: str

    def __init__(self, parent: Any, options: CallOptions) -> None:
        self._parent = parent
        self._options = options

    def close(self) -> None:
        self._parent.close()

    def __enter__(self) -> Any:
        self._parent.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Any:
        return self._parent.__exit__(exc_type, exc, tb)

    async def __aenter__(self) -> Any:
        await self._parent.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Any:
        return await self._parent.__aexit__(exc_type, exc, tb)

    def with_options(self, **options: Any) -> Any:
        """A view with these options over the ones this view has."""

        return type(self)(self._parent, CallOptions(self._wrapper, options, self._options))

    def copy(self, **options: Any) -> Any:
        """``with_options`` under the SDK's other name for it."""

        return self.with_options(**options)

    def __getattr__(self, name: str) -> Any:
        # ``copy.copy`` asks a view that has no attributes yet.
        held = self.__dict__
        if name in FREE and "_parent" in held:
            return getattr(held["_parent"], name)
        raise absent(held.get("_wrapper", "wrap"), name, self._guarded)


def wrapped_behind(client: object, kind: str) -> object:
    """The ``WrappedModel`` that a ``create`` of ``kind`` on ``client`` reaches first, when
    ``client`` was made by a wrapper of an SDK client (or is a view of one), else None."""

    while isinstance(client, _View):
        client = client._parent
    # Not ``getattr``: a wrapped client answers a name it does not have with ``NotGuarded``.
    made = getattr(client, "__dict__", {}).get("_wrapped_models")
    return made.get(kind) if isinstance(made, dict) else None


class MessagesView(_View):
    """``wrap_messages(...).with_options(...)``: ``messages.create`` with the options."""

    _guarded = MESSAGES_GUARDED

    def __init__(self, parent: Any, options: CallOptions) -> None:
        super().__init__(parent, options)
        self._wrapper = parent._wrapper
        self.messages = self
        awaitable = inspect.iscoroutinefunction(parent.create)
        self.create = options.call(self._wrapper, parent.create, awaitable)

    def stream(self, *args: object, **kwargs: object) -> NoReturn:
        """Refused: a streamed turn would be neither capped, billed nor replayed."""

        raise refuse_stream(self._wrapper, "messages.stream()")

    def count_tokens(self, *args: Any, **kwargs: Any) -> Any:
        """The client's own ``messages.count_tokens``, unchanged."""

        return self._parent.count_tokens(*args, **kwargs)


class Resource:
    """One guarded resource of a wrapped client, such as ``chat.completions``: ``create``,
    the refused ``stream``, the free calls it passes on (``passed``), and ``NotGuarded`` for
    the rest."""

    def __init__(
        self,
        wrapper: str,
        path: str,
        guarded: str,
        *,
        create: Callable[..., Any] | None = None,
        children: Mapping[str, Any] | None = None,
        passed: Mapping[str, Callable[[], Any]] | None = None,
    ) -> None:
        self._wrapper = wrapper
        self._path = path
        self._guarded = guarded
        self._passed = dict(passed or {})
        if create is not None:
            self.create = create
        for name, child in (children or {}).items():
            setattr(self, name, child)

    def stream(self, *args: object, **kwargs: object) -> NoReturn:
        """Refused: a streamed turn would be neither capped, billed nor replayed."""

        if "create" not in self.__dict__:
            raise absent(self._wrapper, f"{self._path}.stream", self._guarded)
        raise refuse_stream(self._wrapper, f"{self._path}.stream()")

    def __getattr__(self, name: str) -> Any:
        # ``copy.copy`` asks a resource that has no attributes yet.
        held = self.__dict__
        read = held.get("_passed", {}).get(name)
        if read is not None:
            return read()
        path = f"{held.get('_path', '')}.{name}"
        raise absent(held.get("_wrapper", "wrap"), path, held.get("_guarded", ""))


class OpenAIView(_View):
    """``wrap_openai(...).with_options(...)``: both ``create`` calls with the options."""

    _guarded = OPENAI_GUARDED

    def __init__(self, parent: Any, options: CallOptions) -> None:
        super().__init__(parent, options)
        self._wrapper = parent._wrapper
        awaitable = parent._awaitable
        self.chat = None
        self.responses = None
        if parent.chat is not None:
            create = options.call(self._wrapper, parent.chat.completions.create, awaitable)
            completions = Resource(self._wrapper, "chat.completions", self._guarded, create=create)
            self.chat = Resource(
                self._wrapper, "chat", self._guarded, children={"completions": completions}
            )
        if parent.responses is not None:
            create = options.call(self._wrapper, parent.responses.create, awaitable)
            self.responses = Resource(
                self._wrapper,
                "responses",
                self._guarded,
                create=create,
                passed=parent.responses._passed,
            )
