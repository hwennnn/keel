"""What the three adapters share: the tool wrapper and the SDK's call id. Imports no SDK."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import inspect
import re
import threading
from collections.abc import Callable, Coroutine, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, NoReturn, TypeVar

from keel.errors import MissingExtra
from keel.llm.types import CompletionRequest
from keel.runtime.tool_step import durable_tool
from keel.spend.guard import estimate_input_tokens
from keel.spend.pricing import OPENAI_WRITES, UnknownPrice, cache_factors
from keel.wrappers.byo import (
    StreamRefused,
    check_no_stream,
    cost_fields,
    named_model,
    payload_tokens,
    sent_request,
)

T = TypeVar("T")

# The id the SDK gave the tool call that is running, set by the SDK's tool object around the
# call. Only a ``guarded_tool`` reads it, so a ``durable_tool`` called inside one is not
# keyed by it.
_call_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "keel_sdk_call_id", default=None
)
_KEY_SAFE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")

STREAM_LIMIT = (
    "does not stream: Keel reserves a model turn's cost before the call and stores the whole "
    "reply after it. A streamed turn would be neither capped, billed nor replayed."
)


class UnnamedModel(UnknownPrice, ValueError):
    """``guarded_model`` was given a model with no name and no ``priced_as``: an
    ``UnknownPrice``, as a name the price table lacks is, and a ``ValueError``."""


def unnamed(example: str) -> UnnamedModel:
    """The error for a model ``guarded_model`` cannot price; ``example`` is a model id."""

    return UnnamedModel(
        "guarded_model cannot tell which model to price the token counts as. "
        f'Pass priced_as=, such as priced_as="{example}".'
    )


def refuse_stream(adapter: str, instead: str) -> StreamRefused:
    """The error for a streamed run: ``StreamRefused``, which the wrapped clients raise too,
    so ``except KeelError`` and ``except NotImplementedError`` both match it."""

    return StreamRefused(f"keel.integrations.{adapter} {STREAM_LIMIT} {instead}")


def as_sent(request: CompletionRequest, settings: Mapping[str, Any]) -> CompletionRequest:
    """``request`` with what ``settings`` do to its cost: the settings the SDK sends beside the
    messages, under the provider's own names, with any ``extra_body`` laid over them.

    ``max_output_tokens`` stays the larger of the request's own and the limit sent.
    """

    extra = settings.get("extra_body")
    check_no_stream("guarded_model", {"extra_body": extra})
    sent = sent_request(settings)
    fields = cost_fields(sent, "max_completion_tokens", "max_tokens", "max_output_tokens")
    limits = (request.max_output_tokens or 0, fields.pop("max_output_tokens") or 0)
    if extra:
        fields["input_estimate"] = estimate_input_tokens(request) + payload_tokens(
            {"extra_body": extra}, ignored=frozenset()
        )
    model = named_model(sent, request.model or "")
    return replace(request, model=model, max_output_tokens=max(limits) or None, **fields)


def long_cache(model: str) -> str:
    """The lifetime a request names for the dearer of the two caches ``model`` is billed for:
    OpenAI's ``"12h"``, or Anthropic's ``"1h"``, which an unlisted model is priced by."""

    return "12h" if (cache_factors(model) or ())[:2] == OPENAI_WRITES else "1h"


# Where a request says how long its cache is kept, each as ``{"ttl": ...}``.
_CACHE_FIELDS = ("prompt_cache_options", "prompt_cache_breakpoint", "cache_control")


def asks_cache(sent: object, ttl: str) -> bool:
    """Whether what the request carries asks anywhere for a cache kept for ``ttl``.

    The SDKs drop from a reply which cache its tokens were written to. The request still says
    it, on the whole request or on one content block.
    """

    if isinstance(sent, Mapping):
        return any(
            (name in _CACHE_FIELDS and isinstance(value, Mapping) and value.get("ttl") == ttl)
            or asks_cache(value, ttl)
            for name, value in sent.items()
        )
    return isinstance(sent, (list, tuple)) and any(asks_cache(item, ttl) for item in sent)


def missing(error: ModuleNotFoundError, package: str, extra: str, what: str) -> NoReturn:
    """Raise ``MissingExtra`` when ``package`` is what the import lacked, else ``error``."""

    if (error.name or "").split(".")[0] != package:
        raise error
    raise MissingExtra(extra, what) from None


def key_safe(call_id: object) -> str | None:
    """An SDK's tool-call id as ``durable_tool(call_id=)`` takes it, or None when it has none.

    An id that is not 1 to 128 characters of ``A-Za-z0-9._-`` is replaced by a hash of it.
    """

    if not isinstance(call_id, str) or not call_id:
        return None
    if _KEY_SAFE.match(call_id):
        return call_id
    return "h" + hashlib.sha256(call_id.encode("utf-8")).hexdigest()[:40]


@contextmanager
def sdk_call(call_id: object) -> Iterator[None]:
    """Name the SDK's tool call for the ``guarded_tool`` function that runs inside."""

    token = _call_id.set(key_safe(call_id))
    try:
        yield
    finally:
        _call_id.reset(token)


def guard(
    fn: Callable[..., Any], approval: str | None, options: dict[str, Any]
) -> Callable[..., Any]:
    """``fn`` as a ``durable_tool`` keyed by the SDK's call id, behind an optional approval.

    The result is a plain function with the name, docstring and signature of ``fn``, sync or
    async as ``fn`` is, so the SDK reads its schema from it. The approval is the tool's own
    (``durable_tool(approval=)``): one decision for each call, asked for before the step is
    claimed, so a run that waits has not failed the tool. ``approval_when=`` in ``options``
    limits it to the calls whose arguments need it.
    """

    if not callable(fn):
        raise ValueError(f"guarded_tool needs a function, not {fn!r}")
    if approval is not None and (not isinstance(approval, str) or not approval.strip()):
        raise ValueError("approval must be the approval's name, such as 'review'")
    step = durable_tool(fn, call_id=_call_id.get, approval=approval, **options)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def call_async(*args: Any, **kwargs: Any) -> Any:
            return await step(*args, **kwargs)

        return call_async

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        return step(*args, **kwargs)

    return call


def wait(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to its result from sync code, on a new thread when a loop runs here."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}
    context = contextvars.copy_context()

    def work() -> None:
        try:
            box["value"] = context.run(asyncio.run, coro)
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=work, name="keel-integration-call")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]  # type: ignore[no-any-return]
