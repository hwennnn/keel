"""Pieces the Anthropic and OpenAI wrappers share for a client the caller already has.

``hash_call`` is the request hash both wrappers store with a checkpoint: every ``create``
argument except the transport knobs the wrapper names in ``ignored``. ``None``, ``NotGiven``
and ``Omit`` count as leaving the argument out.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import warnings
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, cast

from keel._aio import run_sync
from keel._checks import canon
from keel.errors import KeelError, StepMismatch, WrapError
from keel.llm.types import Completion, CompletionRequest, Model
from keel.runtime.control import ensure_running
from keel.runtime.keys import check_run_id
from keel.runtime.stored_errors import stored_class
from keel.runtime.tool_run import NO_SCOPE, RunScope, stopping
from keel.spend.pricing import require_price
from keel.store.db import Store
from keel.wrappers.middleware import WrappedModel, wrap
from keel.wrappers.store_layers import LEASE_SECONDS, checkpoint_owner, read_checkpoint, replayed

if TYPE_CHECKING:
    from keel.llm.retry import RetryPolicy

_Client = TypeVar("_Client")

# A value from the caller's SDK call (a keyword argument, a message, a tool spec): a dict or an
# SDK object. No SDK is imported, so it is read with ``isinstance`` and ``getattr``.
SdkValue: TypeAlias = Any

# The call the loop just made. The model step forwards it unchanged.
call_kwargs_var: contextvars.ContextVar[dict[str, SdkValue] | None] = contextvars.ContextVar(
    "keel_byo_kwargs", default=None
)

_UNSET_TYPE_NAMES = frozenset({"NotGiven", "Omit"})
# The packages whose response classes a stored turn may name. A checkpoint is data: no other
# module is imported because one says so.
_SDK_PACKAGES = ("anthropic", "openai")


class StreamRefused(KeelError, NotImplementedError, ValueError):
    """A streamed call was asked of a wrapped client. Nothing was sent or reserved."""


def refuse_stream(wrapper: str, call: str) -> StreamRefused:
    """The error for a streamed call on ``wrapper``; ``call`` is what the caller wrote."""

    return StreamRefused(
        f"{wrapper} does not stream, so {call} is refused and nothing was sent. Keel reserves "
        "a turn's cost before the call and stores the whole reply after it; a streamed turn "
        "would be neither capped, billed nor replayed. Call create() without stream=True."
    )


def check_no_stream(wrapper: str, kwargs: Mapping[str, SdkValue]) -> None:
    """Raise ``StreamRefused`` when the ``create`` arguments ask for a stream."""

    value = kwargs.get("stream")
    if is_unset(value) or not value:
        return
    raise refuse_stream(wrapper, "create(stream=True)")


def _sdk_class(value: object) -> bool:
    module = str(getattr(type(value), "__module__", "") or "")
    return module.split(".")[0] in _SDK_PACKAGES


def _json_of(dump: Callable[..., Any]) -> Any:
    """``dump(mode="json")`` for a pydantic ``model_dump``, under pydantic 1 and 2 alike.

    No ``warnings=`` is passed: the SDKs' pydantic 1 shim refuses any value of it. A warning
    pydantic 2 gives about a field the provider filled loosely is not shown.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dump(mode="json")


def sdk_raw(response: object) -> dict[str, Any] | None:
    """``response`` as a checkpoint keeps it, when it is an SDK's own response object.

    That is a pydantic model from the ``anthropic`` or ``openai`` package: its class and its
    JSON. Anything else (a recorded fake's namespace, a dict) gives None. An SDK object that
    cannot be written as JSON raises ``WrapError``: a look-alike stored in its place would
    break the loop on its next turn.
    """

    cls = type(response)
    module = str(getattr(cls, "__module__", "") or "")
    dump = getattr(response, "model_dump", None)
    if not _sdk_class(response) or not callable(dump):
        return None
    try:
        body = _json_of(dump)
    except Exception as err:
        raise WrapError(
            f"the SDK's {cls.__qualname__} could not be stored as JSON ({type(err).__name__}), "
            "so this turn cannot be kept. Install a pydantic and SDK version pair the SDK "
            "supports."
        ) from err
    if not isinstance(body, dict):
        raise WrapError(f"the SDK's {cls.__qualname__} did not dump to a JSON object")
    return {"type": ":".join((module, cls.__qualname__)), "body": body}


def sdk_object(raw: object) -> Any:
    """The SDK's response object a checkpoint's ``raw`` describes, or None when it has none.

    None when the turn stored no SDK object (a fake's turn): the caller then builds the plain
    shape from the completion. A stored SDK object that this process cannot build again (the
    SDK is not installed here, or its class no longer reads the stored body) raises
    ``WrapError`` instead of handing the loop a look-alike.
    """

    if not isinstance(raw, dict):
        return None
    named, body = raw.get("type"), raw.get("body")
    if not isinstance(named, str) or not isinstance(body, dict):
        return None
    module, _, qualname = named.partition(":")
    if module.split(".")[0] not in _SDK_PACKAGES or not qualname:
        return None
    # The rule a replayed error's class follows: a module this process loaded (``import
    # openai`` loads every response type). A stored row never makes this process import a
    # module, which would run its code.
    target: Any = stored_class(module, qualname)
    if target is None:
        raise WrapError(
            f"this turn was stored as {named}, which this process has not loaded. Import the "
            "SDK the run was started with (the wrapped client's)."
        )
    # The SDK builds its responses without validating, so a field a provider left out is
    # None, not an error. ``construct`` is that same builder; ``model_validate`` is for a
    # class that has none.
    for lenient in (True, False):
        try:
            made = target.construct(**body) if lenient else target.model_validate(body)
        except Exception:
            continue
        if isinstance(made, target):
            return made
    raise WrapError(
        f"this turn was stored as {named}, and that class no longer reads the stored reply. "
        "Install the SDK version the run was started with."
    )


def plain(value: SdkValue) -> SdkValue:
    """``value`` with each SDK object in it replaced by its JSON, for hashing.

    A loop appends the response's own blocks to its transcript. Their JSON is the same on the
    live call and on a replay, in this process and the next. An SDK object that cannot be
    written as JSON raises ``WrapError``, since its hash would differ from one process to the
    next.
    """

    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        try:
            return _json_of(dump)
        except Exception as err:
            if _sdk_class(value):
                raise WrapError(
                    f"the SDK's {type(value).__qualname__} in this request could not be read "
                    f"as JSON ({type(err).__name__}), so the turn cannot be matched on replay."
                ) from err
            return value
    return value


def is_unset(value: object) -> bool:
    """True when a kwarg value means the caller did not set it.

    The type name is checked so no provider SDK is imported. ``Omit`` stringifies with a memory
    address, which would make one process's hash differ from the next.
    """

    return value is None or type(value).__name__ in _UNSET_TYPE_NAMES


def positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def hash_call(
    kwargs: Mapping[str, SdkValue],
    model: str,
    *,
    ignored: frozenset[str],
) -> str:
    """Hash one ``create`` call's arguments, leaving out the transport knobs in ``ignored``.

    ``None``, ``NotGiven`` and ``Omit`` count as leaving the argument out. The model is the
    one the call names, or ``model`` when it names none.
    """

    named = kwargs.get("model")
    body: dict[str, SdkValue] = {
        "model": str(named).strip() if isinstance(named, str) and named.strip() else model,
    }
    for key, value in kwargs.items():
        if key in body or key in ignored or is_unset(value):
            continue
        body[str(key)] = value
    encoded = json.dumps(
        canon(plain(body)), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def invocations(client: object) -> int:
    calls = getattr(client, "calls", None)
    if isinstance(calls, list):
        return len(calls)
    return 0


class DurableStep:
    """One ``create`` that checkpoints, checks the request hash, and caps spend."""

    def __init__(
        self,
        *,
        client: object,
        wrapped: WrappedModel,
        store: Store,
        run_id: str,
        model: str,
        after_turn: Callable[[int], None] | None,
        request_from: Callable[[Mapping[str, SdkValue], str], CompletionRequest],
        to_response: Callable[[Completion, str], SimpleNamespace],
        wrapper: str = "wrap_messages",
        priced: bool = False,
    ) -> None:
        self._client = client
        self._wrapped = wrapped
        self._store = store
        self._run_id = run_id
        self._model = model
        self._after_turn = after_turn
        self._request_from = request_from
        self._to_response = to_response
        # The wrapper's name, for its errors, and whether it was given ``rates=``.
        self._wrapper = wrapper
        self._priced = priced
        self._real_calls = 0

    def close(self) -> None:
        """Close the store and the middleware connections ``open_wrapped`` opened."""

        self._wrapped.close()
        self._store.close()

    def create(self, **kwargs: SdkValue) -> Any:
        """Run one turn, on a worker thread when the caller is already inside an event loop.

        The async wrappers await ``acreate`` instead.
        """

        check_no_stream(self._wrapper, kwargs)
        return run_sync(self.acreate(**kwargs))

    def _response(self, completion: Completion, request: CompletionRequest) -> Any:
        """The SDK's own response object when the turn stored one, else the plain shape."""

        made = sdk_object(completion.raw)
        if made is not None:
            return made
        return self._to_response(completion, request.model or self._model)

    async def acreate(self, **kwargs: SdkValue) -> Any:
        check_no_stream(self._wrapper, kwargs)
        request = self._request_from(kwargs, self._model)
        token = call_kwargs_var.set(dict(kwargs))
        try:
            with (
                stopping(None, self._run_id, model=True),
                self._wrapped.placed(request) as at,
            ):
                return await self._turn(at)
        finally:
            call_kwargs_var.reset(token)

    async def _turn(self, request: CompletionRequest) -> Any:
        """One turn, replayed from its checkpoint or sent and stored."""

        key = f"{self._run_id}:{request.step}"
        saved = read_checkpoint(self._store, key)
        if saved is not None:
            completion, stored_hash = saved
            if stored_hash != request.request_hash:
                raise StepMismatch(self._run_id, str(request.step))
            # A crash between the checkpoint and the settle left the call reserved.
            self._wrapped.settle_replayed(
                request, completion, owner_token=checkpoint_owner(self._store, key)
            )
            return self._response(completion, request)
        if not self._priced:
            # Before the run is claimed and before anything is reserved or sent.
            require_price(
                request.model or self._model,
                "Pass rates=(input, output), in dollars per million tokens, to "
                f"{self._wrapper}, or a model= the table has.",
            )
        ensure_running(self._store, self._run_id)
        before = invocations(self._client)
        completion = await self._wrapped.complete(request)
        real = invocations(self._client) > before or not replayed.get()
        # A replay returns before the client is called. ``replayed`` covers
        # a client that does not expose a call list.
        if replayed.get():
            real = False
        if real:
            self._real_calls += 1
            if self._after_turn is not None:
                self._after_turn(self._real_calls)
        return self._response(completion, request)


def retry_count(value: object) -> int | None:
    """``value`` when it is a usable ``max_retries``, an int of 0 or more; else None."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def request_digest(body: object) -> str:
    """The SHA-256 of ``body`` as sorted JSON: what an adapter's model was asked."""

    encoded = json.dumps(body, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def without_sdk_retries(client: _Client) -> tuple[_Client, RetryPolicy | None]:
    """The SDK client a wrapper calls, and the retry policy Keel uses for it.

    The anthropic and openai clients retry a failed request themselves (``max_retries``, 2
    by default) inside one ``create``. Keel would see one call while the provider got up to
    three requests, each of which may have been billed. So Keel makes the retries instead, and
    charges each try that sent a request (``keel.wrappers.sends``): a client with
    ``with_options`` and ``max_retries`` above 0 is called as
    ``client.with_options(max_retries=0)``, which keeps the client's timeout, headers and HTTP
    client, and Keel's retry layer makes the same number of tries
    (``RetryPolicy(max_attempts=max_retries + 1)``). A client with ``max_retries=0`` is called
    as it is and tried once (``RetryPolicy(max_attempts=1)``). A client with no
    ``max_retries`` (a fake, a wrapper of your own) is called as it is, with Keel's default
    policy (3 tries). A client whose ``with_options`` raises is called as it is, with Keel's
    default policy: its own retries are then not counted.
    """

    retries = retry_count(getattr(client, "max_retries", None))
    if retries is None:
        return client, None
    # Lazy, as in ``RetryLayer``: workflow replay loads ``keel`` without the HTTP stack.
    from keel.llm.retry import RetryPolicy

    if retries == 0:
        return client, RetryPolicy(max_attempts=1)
    quiet = quiet_copy(client)
    if quiet is None:
        return client, None
    return cast(_Client, quiet), RetryPolicy(max_attempts=retries + 1)


def quiet_copy(client: object) -> Any | None:
    """``client.with_options(max_retries=0)``, handed the client's own HTTP client
    (``http_client=client._client``) so the copy sends through it, with its proxy, transport
    and Keel's request hook: some SDK versions (anthropic before 2.6, Bedrock's) make a fresh
    default HTTP client for a copy otherwise. None when the client has no ``with_options`` or
    it raises."""

    with_options = getattr(client, "with_options", None)
    if not callable(with_options):
        return None
    http = getattr(client, "_client", None)
    if http is not None and callable(getattr(http, "send", None)):
        try:
            return with_options(max_retries=0, http_client=http)
        except Exception:
            pass
    try:
        return with_options(max_retries=0)
    except Exception:
        return None


def open_wrapped(
    model: Model,
    *,
    store: str | os.PathLike[str],
    spend_cap: float,
    run_id: str,
    lease_seconds: float | None = None,
    scope: RunScope = NO_SCOPE,
    retry_policy: RetryPolicy | None = None,
) -> tuple[Store, WrappedModel]:
    """Open the spend store and the middleware chain for one client.

    ``lease_seconds`` replaces the middleware default for how long a crashed reservation holds.
    ``scope`` is the run's tenant, policy and task name, which ``wrap`` records and enforces.
    ``retry_policy`` replaces Keel's default retry policy (``without_sdk_retries``).
    """

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("a wrapped client needs a run_id. A restart has to find the same steps.")
    run_id = check_run_id(run_id)
    db = Store(store, policy=None)
    lease = LEASE_SECONDS if lease_seconds is None else lease_seconds
    try:
        wrapped = wrap(
            model,
            spend_cap=spend_cap,
            store=store,
            run_id=run_id,
            lease_seconds=lease,
            policy=scope.policy,
            tenant_id=scope.tenant_id,
            task=scope.task,
            input=scope.input,
            max_turns=scope.limits.max_turns,
            max_tool_calls=scope.limits.max_tool_calls,
            max_repeats=scope.limits.max_repeats,
            retry_policy=retry_policy,
        )
    except BaseException:
        db.close()
        raise
    return db, wrapped
