"""A tool call's arguments in one exact form: what an approver is shown and what is hashed.

``bound_arguments`` names every argument by its parameter, with the function's defaults
filled in, so ``pay("a")`` and ``pay(to="a")`` are one call. An approval shows and is bound
to the defaults too (``approval_form``), so a default the approver never typed is still shown,
and a deploy that changes it while the run waits makes the call a different one.
``canonical`` writes the values as JSON with one form per value: JSON values as they are,
and dataclasses, pydantic models, enums, dates, times, ``Decimal``, ``UUID``, paths, bytes
and sets as tagged objects that keep every field.

An approval must hold for exactly the values it was shown, so ``exact_arguments`` refuses,
with a ``TypeError`` that names the argument, any passed value with no exact form: an object
whose text could hide a field (``str`` or ``repr`` can leave the amount out). A call is also
hashed without its defaults (``arguments_digest``), to tell a replay with other arguments
(``StepMismatch``) and to count repeats: there a value with no exact form is written as its
type and its ``repr`` (its ``str`` when the type keeps ``object``'s ``repr``, which holds a
memory address).
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import enum
import hashlib
import inspect
import json
import math
import uuid
from collections.abc import Callable, Collection, Mapping
from decimal import Decimal
from pathlib import PurePath
from types import SimpleNamespace
from typing import Any

from keel._checks import signature_of
from keel.errors import KeelError

# Nesting past this depth has no exact form: a cycle or a very deep body ends there.
_DEPTH = 32


class NotCanonical(KeelError, TypeError):
    """A value with no exact JSON form. ``where`` names it, as ``p`` or ``p.items[0]``.

    Raised by ``canonical(strict=True)`` and turned into the ``TypeError`` an approval
    raises (``exact_arguments``); it does not reach a caller itself.
    """

    def __init__(self, where: str, value: object) -> None:
        self.where = where
        self.type_name = _type_name(value)
        super().__init__(f"{where} is a {self.type_name}, which has no exact JSON form")


@dataclasses.dataclass(frozen=True)
class Bound:
    """A call's arguments by parameter name: ``named`` holds the defaults ``fn`` filled in
    too, and ``filled`` names those."""

    named: dict[str, Any]
    filled: frozenset[str]

    def given(self) -> dict[str, Any]:
        """Only the arguments the caller passed."""

        return {name: value for name, value in self.named.items() if name not in self.filled}


def bound_arguments(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    injected: Collection[str] = (),
) -> Bound | None:
    """The call's arguments by parameter name, with ``fn``'s defaults applied.

    A parameter in ``injected`` that the caller did not pass is left out: Keel passes it
    (``idempotency_key``, a step's ``prior`` or ``input``). An empty ``*args`` or ``**kwargs``
    the caller did not use is left out too. None when the arguments do not fit ``fn``'s
    signature, or it has none to read.
    """

    try:
        signature = signature_of(fn)
        bound = signature.bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return None
    given = set(bound.arguments)
    bound.apply_defaults()
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    named: dict[str, Any] = {}
    for name, value in bound.arguments.items():
        if name not in given:
            if name in injected or signature.parameters[name].kind in variadic:
                continue
        named[name] = value
    return Bound(named, frozenset(set(named) - given))


def canonical(
    value: object,
    *,
    strict: bool,
    where: str = "arguments",
    depth: int = 0,
) -> Any:
    """``value`` as JSON with one form per value; see the module.

    With ``strict`` a value with no exact form raises ``NotCanonical``; without it, it is
    written as its type and its ``repr`` (or ``str``). Nothing is masked: a form is what a
    hash covers and what the store keeps, and every way out masks it for display.
    """

    def inner(item: object, at: str, name: object = None) -> Any:
        return canonical(item, strict=strict, where=at, depth=depth + 1)

    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"$float": repr(value)}
    if depth >= _DEPTH:
        return _loose(value, strict, where)
    if isinstance(value, enum.Enum):
        return {"$type": _type_name(value), "value": inner(value.value, where)}
    if isinstance(value, SimpleNamespace):
        value = vars(value)
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {key: inner(item, f"{where}.{key}", key) for key, item in value.items()}
        pairs = [
            [inner(key, f"{where} key"), inner(item, where + at_key(n), key)]
            for n, (key, item) in enumerate(value.items(), 1)
        ]
        return {"$map": sorted(pairs, key=_order)}
    if isinstance(value, list | tuple):
        return [inner(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, set | frozenset):
        items = [inner(item, f"{where} item") for item in value]
        return {"$set": sorted(items, key=_order)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            field.name: inner(getattr(value, field.name), f"{where}.{field.name}", field.name)
            for field in dataclasses.fields(value)
        }
        return {"$type": _type_name(value), "fields": fields}
    dumped = _model_fields(value)
    if dumped is not None:
        return {"$type": _type_name(value), "fields": inner(dumped, where)}
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return {"$type": _type_name(value), "iso": value.isoformat()}
    if isinstance(value, dt.timedelta):
        return {"$type": "timedelta", "seconds": inner(value.total_seconds(), where)}
    if isinstance(value, Decimal):
        return {"$type": "Decimal", "text": str(value)}
    if isinstance(value, uuid.UUID):
        return {"$type": "UUID", "text": str(value)}
    if isinstance(value, PurePath):
        return {"$type": _type_name(value), "text": str(value)}
    if isinstance(value, bytes | bytearray | memoryview):
        return {"$type": "bytes", "base64": base64.b64encode(bytes(value)).decode("ascii")}
    return _loose(value, strict, where)


def at_key(number: int) -> str:
    """The place of a dict's entry, for a message: its number, since a key can be a secret, or
    an object whose text prints one."""

    return f", key {number}"


def approval_form(
    bound: Bound | None, args: tuple[Any, ...], kwargs: Mapping[str, Any], tool: str
) -> dict[str, Any]:
    """The arguments an approval shows and is bound to, in their exact form.

    By parameter name, with the defaults filled in, so a default changed by a deploy while
    the run waits is a different call. A default with no exact form (a client, a lock) is
    configuration, not a value to approve, and is left out. An argument the caller passed
    with no exact form raises ``TypeError`` (``exact_arguments``).
    """

    if bound is None:
        return exact_arguments({"args": list(args), **kwargs}, tool)
    kept: dict[str, Any] = {}
    for name, value in bound.named.items():
        if name in bound.filled:
            try:
                kept[name] = canonical(value, strict=True, where=name)
            except NotCanonical:
                continue
        else:
            kept[name] = value
    return exact_arguments(kept, tool)


def exact_arguments(named: Mapping[str, Any], tool: str) -> dict[str, Any]:
    """``named`` in its exact form, for an approval; a ``TypeError`` names a value with none."""

    try:
        found = {
            str(name): canonical(value, strict=True, where=str(name))
            for name, value in named.items()
        }
    except NotCanonical as exc:
        raise no_exact_form(exc, tool) from None
    return found


def no_exact_form(exc: NotCanonical, tool: str) -> TypeError:
    return TypeError(
        f"tool {tool!r} asks for an approval, but its argument {exc.where} is a "
        f"{exc.type_name}, which Keel cannot write in one exact form: two different "
        "values could look the same to the approver, so the approval could not be bound "
        "to the values it was shown. Pass JSON values, or dataclasses, pydantic models, "
        "enums, dates, Decimal or UUID values, which Keel writes field by field."
    )


def digest(form: object) -> str:
    """The SHA-256 of ``form``'s JSON, keys sorted: what an approval and a replay compare."""

    encoded = json.dumps(form, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def arguments_digest(bound: Bound | None, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> str:
    """The hash a call is stored under, to tell a replay with other arguments.

    The arguments the caller passed, by parameter name (``bound_arguments``), else the raw
    ones. Defaults are left out: one can be a live object (a client, a lock, a list the
    function fills) whose form changes from one start to the next.
    """

    if bound is not None:
        return digest({"bound": canonical(bound.given(), strict=False)})
    return digest({"raw": canonical({"args": list(args), "kwargs": dict(kwargs)}, strict=False)})


def repeat_digest(bound: Bound | None, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> str:
    """The hash ``max_repeats`` counts a call under: what the function receives.

    By parameter name with the defaults applied, so ``charge("4242")`` and ``charge("4242",
    amount=5)`` (``amount=5`` the default) are one call. A whole-number float counts as the
    int it equals, so ``amount=5.0`` is that call too. A default with no exact form (a client,
    a lock) is left out, as an approval leaves it out. Values with no exact form are written
    as their type and text (``canonical(strict=False)``). The raw arguments when they do not
    fit the function's signature.
    """

    if bound is None:
        named: dict[str, Any] = {"args": list(args), "kwargs": dict(kwargs)}
    else:
        named = {}
        for name, value in bound.named.items():
            if name in bound.filled:
                try:
                    canonical(value, strict=True, where=name)
                except NotCanonical:
                    continue
            named[name] = value
    return digest({"repeat": _whole(canonical(named, strict=False))})


def _whole(form: Any) -> Any:
    """``form`` with each whole-number float written as an int, for counting repeats."""

    if isinstance(form, float) and form.is_integer():
        return int(form)
    if isinstance(form, list):
        return [_whole(item) for item in form]
    if isinstance(form, dict):
        return {key: _whole(item) for key, item in form.items()}
    return form


def filled(value: object) -> bool:
    """True when ``value`` holds something: not None, and not an empty text, bytes or
    container."""

    if value is None:
        return False
    if isinstance(value, str | bytes | bytearray | memoryview | Collection):
        try:
            return len(value) > 0
        except TypeError:
            return True
    return True


def _loose(value: object, strict: bool, where: str) -> Any:
    if strict:
        raise NotCanonical(where, value)
    own_repr = type(value).__repr__ is not object.__repr__
    return {"$type": _type_name(value), "$text": repr(value) if own_repr else str(value)}


def _model_fields(value: object) -> Any:
    """A pydantic model's fields (v2 ``model_dump``, v1 ``dict``), or None for anything else."""

    if isinstance(value, type):
        return None
    dump = getattr(value, "model_dump", None)
    if callable(dump) and hasattr(type(value), "model_fields"):
        return dump(mode="python")
    old = getattr(value, "dict", None)
    if callable(old) and hasattr(type(value), "__fields__"):
        return old()
    return None


def _type_name(value: object) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def _order(item: object) -> str:
    return json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
