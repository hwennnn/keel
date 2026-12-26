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
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, TypeAlias, TypeVar, cast

from keel._aio import run_sync
from keel._checks import canon, check_lease
from keel.errors import StepMismatch, StreamRefused, WrapError
from keel.llm.adapters import refuse_cut_empty
from keel.llm.retry_policy import RetryPolicy
from keel.llm.types import Completion, CompletionRequest, Model, same_request
from keel.runtime.control import ensure_running, refuse_other_schema
from keel.runtime.keys import check_run_id
from keel.runtime.stored_errors import stored_class
from keel.runtime.tool_run import NO_SCOPE, RunScope, stopping
from keel.spend.guard import estimate_payload_tokens
from keel.spend.pricing import require_price
from keel.store.db import Store
from keel.wrappers.middleware import WrappedModel, wrap
from keel.wrappers.store_layers import LEASE_SECONDS, checkpoint_owner, read_checkpoint, replayed

_Client = TypeVar("_Client")

# A value from the caller's SDK call (a keyword argument, a message, a tool spec): a dict or an
# SDK object. No SDK is imported, so it is read with ``isinstance`` and ``getattr``.
SdkValue: TypeAlias = Any

# The call the loop just made, in lists and dicts of its own (``own_containers``). The model
# step forwards it unchanged.
call_kwargs_var: contextvars.ContextVar[dict[str, SdkValue] | None] = contextvars.ContextVar(
    "keel_byo_kwargs", default=None
)

_UNSET_TYPE_NAMES = frozenset({"NotGiven", "Omit"})
# The packages whose response classes a stored turn may name. A checkpoint is data: no other
# module is imported because one says so.
_SDK_PACKAGES = ("anthropic", "openai")


_CONTAINERS = frozenset({dict, list, tuple})


def own_containers(value: SdkValue) -> SdkValue:
    """``value`` with a copy of every dict, list and tuple in it, and the same leaves.

    A call is hashed first and sent once the store has its reservation. A caller that edits
    its transcript in between would have the reply to one request stored under another. An
    SDK object, and a dict or list of a class of the caller's own, is not copied.
    """

    kind = type(value)
    if kind is tuple:
        return tuple([own_containers(item) for item in value])
    if kind not in _CONTAINERS:
        return value
    # ``copy`` is one step for another thread, so nothing changes while it is walked.
    own = value.copy()
    for key, item in own.items() if kind is dict else enumerate(own):
        if type(item) in _CONTAINERS:
            own[key] = own_containers(item)
    return own


def refuse_stream(wrapper: str, call: str) -> StreamRefused:
    """The error for a streamed call on ``wrapper``; ``call`` is what the caller wrote."""

    return StreamRefused(
        f"{wrapper} does not stream, so {call} is refused and nothing was sent. Keel reserves "
        "a turn's cost before the call and stores the whole reply after it; a streamed turn "
        "would be neither capped, billed nor replayed. Call create() without stream=True."
    )


def check_no_stream(wrapper: str, kwargs: Mapping[str, SdkValue]) -> None:
    """Raise ``StreamRefused`` when the ``create`` arguments ask for a stream."""

    for value, call in (
        (kwargs.get("stream"), "create(stream=True)"),
        (sent_request(kwargs).get("stream"), 'create(extra_body={"stream": True})'),
    ):
        if not is_unset(value) and value:
            raise refuse_stream(wrapper, call)


# Settings an adapter's own SDK adds to the request, handed to ``create`` beside the arguments
# Keel hashes. They count as sent, as ``extra_body`` does, and are no part of the hash.
ADDED = "keel_added"
# The names of the arguments an adapter hands ``create`` that Keel 0.4 left out of the hash.
# ``request_fields`` lists the digest without them as an earlier one.
LEFT_OUT = "keel_left_out"
_LAID_OVER = frozenset({"extra_body", ADDED, LEFT_OUT})


def sent_request(kwargs: Mapping[str, SdkValue]) -> dict[str, SdkValue]:
    """The request the SDK sends for these ``create`` arguments: ``extra_body`` laid over them.

    Both SDKs merge it key by key at the top level, and its value wins (``_merge_mappings`` in
    their ``_base_client``). Everything Keel reads to price or refuse a call is read from
    here. The request hash and the step are not: a stored turn keeps the ones it has.
    """

    sent = {key: value for key, value in kwargs.items() if key not in _LAID_OVER}
    for name in (ADDED, "extra_body"):
        more = kwargs.get(name)
        if isinstance(more, Mapping):
            # An adapter's settings can hold an ``extra_body`` of their own.
            sent.update(sent_request(more) if name == ADDED else more)
        elif not is_unset(more):
            sent[name] = more
    return sent


def _whole(sent: Mapping[str, SdkValue], name: str) -> int | None:
    """The whole number the request gives for ``name``, or None when it gives none.

    Any other value raises ``WrapError``: read as "not given", it would shrink the estimate.
    """

    value = sent.get(name)
    if is_unset(value):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise WrapError(
            f"{name}={value!r} is not a whole number, so Keel cannot tell what this call may "
            f"cost. Nothing was sent. Pass {name} as an int."
        )
    return value


def cost_fields(sent: Mapping[str, SdkValue], *limits: str) -> dict[str, Any]:
    """The ``CompletionRequest`` fields that say how much ``sent`` may write, and at what rate.

    ``limits`` are the names the API has for the output limit; the largest one given counts.
    """

    given = [number for name in limits if (number := _whole(sent, name)) is not None]
    return {
        "max_output_tokens": positive_int(max(given, default=0)),
        "choices": max(1, _whole(sent, "n") or 1),
        "premium": premium_mode(sent),
    }


# The request fields that buy a faster answer at a higher price per token, and their values.
# https://platform.claude.com/docs/en/build-with-claude/fast-mode,
# https://developers.openai.com/api/docs/guides/priority-processing and
# https://developers.openai.com/api/docs/guides/ultrafast-mode, read on 2026-12-23.
_PREMIUM = {"speed": ("fast",), "service_tier": ("fast", "priority", "ultrafast")}


def premium_mode(sent: Mapping[str, SdkValue]) -> str:
    """The setting in ``sent`` that costs more than the price table's standard rates, or ""."""

    for name, values in _PREMIUM.items():
        value = sent.get(name)
        if isinstance(value, str) and value.strip().lower() in values:
            return f"{name}={value.strip()!r}"
    return ""


def named_model(sent: Mapping[str, SdkValue], model: str) -> str:
    """The model the request names, or ``model`` when it names none."""

    named = sent.get("model")
    return named.strip() if isinstance(named, str) and named.strip() else model


def is_sdk_object(value: object) -> bool:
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
    if not is_sdk_object(response) or not callable(dump):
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


def plain(value: SdkValue, *, nulls: bool = False) -> SdkValue:
    """``value`` with each SDK object in it replaced by its JSON, for hashing.

    A loop appends the response's own blocks to its transcript. Their JSON is the same on the
    live call and on a replay, in this process and the next. A field of an SDK object that is
    None is left out, so the JSON is also the same under an SDK version that added an
    optional field to the class: a run stored under one version replays under the next.
    ``nulls=True`` keeps them, which is what Keel 0.1 hashed. An SDK object that cannot be
    written as JSON raises ``WrapError``, since its hash would differ from one process to the
    next.
    """

    if isinstance(value, Mapping):
        return {key: plain(item, nulls=nulls) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, nulls=nulls) for item in value]
    body = _dumped(value)
    if body is _NO_DUMP:
        return value
    return body if nulls else _set_fields(body)


_NO_DUMP = object()


def _dumped(value: SdkValue) -> Any:
    """The JSON of an SDK object in a request, or ``_NO_DUMP`` for any other value."""

    dump = getattr(value, "model_dump", None)
    if not callable(dump) or isinstance(value, type):
        return _NO_DUMP
    try:
        return _json_of(dump)
    except Exception as err:
        if is_sdk_object(value):
            raise WrapError(
                f"the SDK's {type(value).__qualname__} in this request could not be read "
                f"as JSON ({type(err).__name__}), so the turn cannot be matched on replay."
            ) from err
        return _NO_DUMP


def _set_fields(body: Any) -> Any:
    """An SDK object's JSON without the fields that are None, at any depth."""

    if isinstance(body, dict):
        return {key: _set_fields(item) for key, item in body.items() if item is not None}
    if isinstance(body, list):
        return [_set_fields(item) for item in body]
    return body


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
    nulls: bool = False,
) -> str:
    """Hash one ``create`` call's arguments, leaving out the transport knobs in ``ignored``.

    ``None``, ``NotGiven`` and ``Omit`` count as leaving the argument out. The model is the
    one the call names, or ``model`` when it names none. ``nulls`` is ``plain``'s.
    """

    return _hash(canon(plain(_hashed(kwargs, model, ignored), nulls=nulls)))


def _hashed(
    kwargs: Mapping[str, SdkValue], model: str, ignored: frozenset[str]
) -> dict[str, SdkValue]:
    """The arguments of a ``create`` call that its hash covers."""

    named = kwargs.get("model")
    body: dict[str, SdkValue] = {
        "model": str(named).strip() if isinstance(named, str) and named.strip() else model,
    }
    for key, value in kwargs.items():
        if key in body or key in ignored or is_unset(value):
            continue
        body[str(key)] = value
    return body


def _hash(body: object, default: Callable[[Any], Any] | None = None) -> str:
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=default
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# The types ``json`` writes just as ``canon`` leaves them.
_JSON_TYPES = frozenset({str, int, float, bool, type(None)})
_JSON_OWN = (Mapping, list, tuple, str, int, float)


class _Reading:
    """One walk of a request: ``plain`` of it, and what both of its hashes need besides.

    ``odd`` says it holds a value or a key that ``canon`` would write another way than
    ``json`` does. ``dumps`` has the JSON of each SDK object in it, by ``id``.
    """

    def __init__(self) -> None:
        self.odd = False
        self.dumps: dict[int, Any] = {}

    def read(self, value: SdkValue) -> SdkValue:
        kind = type(value)
        if kind in _JSON_TYPES:
            return value
        if kind in _CONTAINERS:
            return self._within(value)
        # ``json`` writes a subclass of its own types by itself and asks for no dump of it.
        body = _NO_DUMP if isinstance(value, _JSON_OWN) else _dumped(value)
        if body is _NO_DUMP:
            self.odd = True
            return plain(value)
        self.dumps[id(value)] = body
        self.odd = self.odd or not _is_json(body)
        return _set_fields(body)

    def _within(self, value: Any) -> Any:
        """``value`` itself, or a copy when something in it reads as another value."""

        named = type(value) is dict
        read = value
        for key, item in value.items() if named else enumerate(value):
            if named and type(key) is not str:
                self.odd = True
            if type(item) in _JSON_TYPES:
                continue
            new = self.read(item)
            if new is not item:
                if read is value:
                    read = value.copy() if named else list(value)
                read[key] = new
        return read


def _is_json(body: Any) -> bool:
    """Whether an SDK object's dump holds only what ``json`` and ``canon`` write alike."""

    kind = type(body)
    if kind is dict:
        return all(type(key) is str and _is_json(item) for key, item in body.items())
    if kind is list or kind is tuple:
        return all(_is_json(item) for item in body)
    return kind in _JSON_TYPES


def request_fields(
    kwargs: Mapping[str, SdkValue],
    sent: Mapping[str, SdkValue],
    model: str,
    *,
    ignored: frozenset[str],
) -> dict[str, Any]:
    """``request_hash``, ``earlier_hashes`` and ``input_estimate`` of one ``create`` call.

    ``sent`` is ``sent_request(kwargs)``. A transcript grows with every turn, so it is read
    once here for all three. ``kwargs`` is the call's own copy (``own_containers``): another
    thread that changed its lists meanwhile would mix up what is read.

    The earlier hash is what Keel 0.1 stored: the same digest with each SDK object's None
    fields kept. It is listed only when it differs, which is when the transcript holds an SDK
    object, so a run stored by 0.1 replays under the SDK version it was stored with. A call
    with ``LEFT_OUT`` arguments lists the digest without them instead: Keel 0.1 had no adapters.
    """

    given = _hashed(kwargs, model, ignored)
    reading = _Reading()
    read = reading.read(given)
    if reading.odd:
        now = _hash(canon(read))
        was = _hash(canon(plain(given, nulls=True)))
    else:
        now = _hash(read)
        was = _hash(given, lambda each: reading.dumps[id(each)]) if reading.dumps else now
    if left_out := kwargs.get(LEFT_OUT):
        was = hash_call(kwargs, model, ignored=ignored | set(left_out))
    return {
        "request_hash": now,
        "earlier_hashes": () if was == now else (was,),
        "input_estimate": _payload_tokens(kwargs, sent, ignored, given, read),
    }


def payload_tokens(kwargs: Mapping[str, SdkValue], *, ignored: frozenset[str]) -> int:
    """The input tokens to reserve for one ``create`` call: everything it sends, counted
    high (``estimate_payload_tokens``), leaving out the transport knobs in ``ignored``."""

    return _payload_tokens(kwargs, sent_request(kwargs), ignored, {}, {})


def _payload_tokens(
    kwargs: Mapping[str, SdkValue],
    sent: Mapping[str, SdkValue],
    ignored: frozenset[str],
    given: Mapping[str, SdkValue],
    read: Mapping[str, SdkValue],
) -> int:
    """``payload_tokens``. ``read`` is ``plain(given)``, for the values that are sent as given."""

    # A field only ``extra_body`` names may be prompt text Keel does not know.
    text = _PROMPT_TEXT | (sent.keys() - kwargs.keys())
    body = [
        read[key] if key in given and given[key] is value else plain(value)
        for key, value in sent.items()
        if key not in ignored
        and not is_unset(value)
        # Text the model reads, and every structured argument. A plain option beside them
        # (``max_tokens``, ``temperature``, ``tool_choice="auto"``) is no part of the prompt.
        and (key in text if isinstance(value, (str, int, float, bool)) else True)
    ]
    return estimate_payload_tokens(body)


# The ``create`` arguments whose text is prompt: Messages ``system``, Responses
# ``instructions`` and ``input``, and a completion's ``prompt``.
_PROMPT_TEXT = frozenset({"system", "instructions", "input", "prompt"})


def note_replay(client: object) -> None:
    """Tell a scripted fake that the turn it would have answered was replayed.

    ``FakeMessages`` and ``FakeOpenAI`` pick a turn from the requests they have seen. After
    a restart the stored turns never reach the fake, so the wrapper shows it each replayed
    request (``client._keel_replayed(**kwargs)``); it then answers the first live request
    with the turn the first process would have got. A client with no such method is left
    alone.
    """

    seen = getattr(client, "_keel_replayed", None)
    if callable(seen):
        seen(**(call_kwargs_var.get() or {}))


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
        earlier_model: str | None = None,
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
        # The model an earlier Keel used for a call that names none, when that was another.
        self._earlier_model = earlier_model
        self._real_calls = 0

    def _requested(self, kwargs: Mapping[str, SdkValue]) -> CompletionRequest:
        """The request of one ``create`` call, with the digests an earlier Keel gave it."""

        request = self._request_from(kwargs, self._model)
        was = self._as_earlier(kwargs)
        if was is None or was.request_hash is None:
            return request
        hashes = (*request.earlier_hashes, was.request_hash, *was.earlier_hashes)
        return replace(request, earlier_hashes=hashes)

    def _as_earlier(self, kwargs: Mapping[str, SdkValue]) -> CompletionRequest | None:
        """The request an earlier Keel made of a call that names no model, or None when the
        call names one or the default was the same."""

        named = kwargs.get("model")
        if self._earlier_model is None or (isinstance(named, str) and named.strip()):
            return None
        return self._request_from(kwargs, self._earlier_model)

    def _as_stored(self, request: CompletionRequest, stored_hash: str | None) -> CompletionRequest:
        """``request`` on the model its stored turn was made with."""

        if stored_hash == request.request_hash:
            return request
        was = self._as_earlier(call_kwargs_var.get() or {})
        if was is None or not same_request(stored_hash, was):
            return request
        return replace(request, model=was.model)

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
        kwargs = own_containers(kwargs)
        request = self._requested(kwargs)
        token = call_kwargs_var.set(kwargs)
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
            if not same_request(stored_hash, request):
                raise StepMismatch(self._run_id, str(request.step))
            request = self._as_stored(request, stored_hash)
            # A crash between the checkpoint and the settle left the call reserved.
            self._wrapped.settle_replayed(
                request, completion, owner_token=checkpoint_owner(self._store, key)
            )
            note_replay(self._client)
            # As the live call ended: a reply cut before any text is the same error again.
            return self._response(refuse_cut_empty(completion), request)
        if not self._priced:
            # Before the run is claimed and before anything is reserved or sent.
            require_price(
                request.model or self._model,
                "Pass rates=(input, output), in dollars per million tokens, to "
                f"{self._wrapper}, or a model= the table has.",
                premium=request.premium,
            )
        ensure_running(self._store, self._run_id)
        completion = await self._wrapped.complete(request)
        if replayed.get():
            note_replay(self._client)
        else:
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
    # Before the store is opened, so a task started in a named schema creates no tables in
    # the default one on its way to being refused.
    refuse_other_schema("a wrapped loop")
    held = LEASE_SECONDS if lease_seconds is None else check_lease(lease_seconds)
    db = Store(store, policy=None)
    try:
        wrapped = wrap(
            model,
            spend_cap=spend_cap,
            store=store,
            run_id=run_id,
            lease_seconds=held,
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


def read_field(item: object, name: str, default: object = None) -> Any:
    """``name`` of a request's message, block or tool, a dict or an object of the SDK."""

    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)
