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

An object can hold more than it writes out. A pydantic model's dump leaves out a field with
``exclude=True`` and the fields a subclass adds to the type it is declared as, a serializer can
change a value, and ``SecretStr`` prints as stars. ``cover`` finds those: a subclass's fields
are written in place, and any other hidden value is named (``HIDDEN``) and covered by the hash
without being shown or stored. A call that hides nothing keeps the form and the hash it had
before ``cover``.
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
from collections.abc import Callable, Collection, Iterable, Mapping
from decimal import Decimal
from pathlib import PurePath
from types import SimpleNamespace
from typing import Any, NamedTuple

from keel._checks import signature_of
from keel.errors import KeelError

# Nesting past this depth has no exact form: a cycle or a very deep body ends there.
_DEPTH = 32

# What an approval request shows for a value its own type keeps out of its output.
HIDDEN = "[hidden: this value is not shown, and the approval covers it]"

# Rounds of PBKDF2 over the hidden values of one call. The hash is stored, and a hidden value
# can be a short secret, so each guess at it is made to cost tens of milliseconds.
_ROUNDS = 200_000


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


@dataclasses.dataclass
class _Cover:
    """What ``cover`` found on one walk of a value.

    ``refuse`` raises ``NotCanonical`` for a hidden value with no exact form; without it the
    value's type stands for it. ``reveal`` writes hidden values out: the form of a value that
    is hidden already, which is only hashed. ``models`` is set by any model, whose form here
    may differ from the plain one, and ``found`` once the plain form misses something.
    """

    refuse: bool
    reveal: bool = False
    models: bool = False
    found: bool = False
    hidden: list[Any] = dataclasses.field(default_factory=list)

    def hide(self, value: object, where: str, depth: int) -> Any:
        if self.reveal:
            return canonical(value, strict=self.refuse, where=where, depth=depth, cover=self)
        inside = _Cover(self.refuse, reveal=True)
        form = canonical(value, strict=self.refuse, where=where, depth=depth, cover=inside)
        self.found = True
        self.hidden.append([where, form])
        return HIDDEN


@dataclasses.dataclass(frozen=True)
class Covered:
    """A value's form with what its type hides.

    ``form`` is safe to show, ``hidden`` holds the hidden values for the hash only, and
    ``before`` is the form 0.4.0 and earlier hashed when it is another one, else None.
    """

    form: Any
    hidden: list[Any]
    before: Any = None


class Digests(NamedTuple):
    """The hash of a call, and the one 0.4.0 and earlier stored for it when that is another."""

    now: str
    before: str | None


def cover(value: object, *, strict: bool, where: str = "arguments", refuse: bool = True) -> Covered:
    """``value``'s form with everything its type hides found; see the module.

    ``strict`` is ``canonical``'s. With it a hidden value with no exact form raises
    ``NotCanonical`` too, unless ``refuse`` is False.
    """

    seen = _Cover(refuse=strict and refuse)
    form = canonical(value, strict=strict, where=where, cover=seen)
    if not seen.models and not seen.found:
        return Covered(form, [])
    before = canonical(value, strict=strict, where=where)
    return Covered(form, seen.hidden, before) if seen.found else Covered(before, [])


def canonical(
    value: object,
    *,
    strict: bool,
    where: str = "arguments",
    depth: int = 0,
    cover: _Cover | None = None,
) -> Any:
    """``value`` as JSON with one form per value; see the module.

    With ``strict`` a value with no exact form raises ``NotCanonical``; without it, it is
    written as its type and its ``repr`` (or ``str``). Nothing is masked: a form is what a
    hash covers and what the store keeps, and every way out masks it for display. ``cover``
    collects what the plain form misses (the function ``cover``).
    """

    def inner(item: object, at: str, name: object = None) -> Any:
        return canonical(item, strict=strict, where=at, depth=depth + 1, cover=cover)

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
            [inner(key, f"{where} key"), inner(item, f"{where}[{key!r}]", key)]
            for key, item in value.items()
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
        if cover is None:
            return {"$type": _type_name(value), "fields": inner(dumped, where)}
        cover.models = True
        return {
            "$type": _type_name(value),
            "fields": _covered_model(value, dumped, strict, where, depth, cover),
        }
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
    if cover is not None:
        if cover.reveal and hasattr(type(value), "get_secret_value"):
            return {"$type": _type_name(value), "secret": inner(_secret(value), where)}
        if not strict:
            return _covered_loose(value, where, depth, cover)
    return _loose(value, strict, where)


def approval_form(
    bound: Bound | None, args: tuple[Any, ...], kwargs: Mapping[str, Any], tool: str
) -> Covered:
    """The arguments an approval shows and is bound to, in their exact form.

    By parameter name, with the defaults filled in, so a default changed by a deploy while
    the run waits is a different call. A default with no exact form (a client, a lock) is
    configuration, not a value to approve, and is left out. An argument the caller passed
    with no exact form raises a ``TypeError`` that names it, and so does a hidden field of one.
    """

    named: Mapping[str, Any] = {"args": list(args), **kwargs} if bound is None else bound.named
    filled_in: Collection[str] = () if bound is None else bound.filled
    found: dict[str, Covered] = {}
    for name, value in named.items():
        given = name not in filled_in
        try:
            found[str(name)] = cover(value, strict=True, where=str(name), refuse=given)
        except NotCanonical as exc:
            if not given:
                continue
            raise TypeError(
                f"tool {tool!r} asks for an approval, but its argument {exc.where} is a "
                f"{exc.type_name}, which Keel cannot write in one exact form: two different "
                "values could look the same to the approver, so the approval could not be bound "
                "to the values it was shown. Pass JSON values, or dataclasses, pydantic models, "
                "enums, dates, Decimal or UUID values, which Keel writes field by field."
            ) from None
    changed = any(one.before is not None for one in found.values())
    return Covered(
        {name: one.form for name, one in found.items()},
        [item for one in found.values() for item in one.hidden],
        {name: one.form if one.before is None else one.before for name, one in found.items()}
        if changed
        else None,
    )


def digest(form: object) -> str:
    """The SHA-256 of ``form``'s JSON, keys sorted: what an approval and a replay compare."""

    encoded = json.dumps(form, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def digests(found: Covered, of: Callable[[Any], Any]) -> Digests:
    """The hashes of ``of(form)``. The hidden values are in the first one, stretched
    (``_ROUNDS``) and salted with the rest of the call."""

    now = digest(of(found.form))
    if found.hidden:
        secret = digest(found.hidden).encode("ascii")
        stretched = hashlib.pbkdf2_hmac("sha256", secret, now.encode("ascii"), _ROUNDS)
        now = digest({"covered": now, "hidden": stretched.hex()})
    return Digests(now, None if found.before is None else digest(of(found.before)))


def arguments_digest(
    bound: Bound | None, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> Digests:
    """The hash a call is stored under, to tell a replay with other arguments.

    The arguments the caller passed, by parameter name (``bound_arguments``), else the raw
    ones. Defaults are left out: one can be a live object (a client, a lock, a list the
    function fills) whose form changes from one start to the next.
    """

    if bound is not None:
        return digests(cover(bound.given(), strict=False), lambda form: {"bound": form})
    raw = {"args": list(args), "kwargs": dict(kwargs)}
    return digests(cover(raw, strict=False), lambda form: {"raw": form})


def repeat_digest(bound: Bound | None, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> str:
    """The hash ``max_repeats`` counts a call under: what the function receives.

    By parameter name with the defaults applied, so ``charge("4242")`` and ``charge("4242",
    amount=5)`` (``amount=5`` the default) are one call. A whole-number float counts as the
    int it equals, so ``amount=5.0`` is that call too. A default with no exact form (a client,
    a lock) is left out, as an approval leaves it out. Values with no exact form are written
    as their type and text (``canonical(strict=False)``). A field its type hides is not looked
    at, so calls that differ only there are repeats. The raw arguments when they do not fit
    the function's signature.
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


def _covered_loose(value: object, where: str, depth: int, cover: _Cover) -> Any:
    """``_loose`` for a value whose text can leave something out: a secret type, or an attrs
    object with a field kept out of its ``repr``. A hidden value is its type alone here, since
    a text can hold a memory address."""

    kind = type(value)
    if cover.reveal:
        return {"$type": _type_name(value)}
    form = _loose(value, False, where)
    if hasattr(kind, "get_secret_value"):
        return {**form, "$hidden": cover.hide(value, where, depth)}
    fields = getattr(kind, "__attrs_attrs__", ())
    hidden = {
        field.name: cover.hide(getattr(value, field.name, None), f"{where}.{field.name}", depth + 1)
        for field in fields
        if field.repr is not True
    }
    return {**form, "$hidden": hidden} if hidden else form


def _secret(value: Any) -> object:
    return value.get_secret_value()


def _covered_model(
    value: Any, dumped: Any, strict: bool, where: str, depth: int, cover: _Cover
) -> Any:
    """A model's fields with each one its dump leaves out or changes; see ``cover``.

    A field that is missing from the dump and is None is passed over: any other value there is
    found, so the two never have one hash.
    """

    def form(item: object, name: str) -> Any:
        at = f"{where}.{name}"
        return canonical(item, strict=strict, where=at, depth=depth + 1, cover=cover)

    raw = _raw_fields(value)
    if getattr(type(value), "__pydantic_root_model__", False) and "root" in raw:
        dumped, whole = {"root": dumped}, True
    else:
        whole = False
    shown = dumped if isinstance(dumped, Mapping) else {}
    fields: dict[Any, Any] = {}
    for name, (alias, item) in raw.items():
        key = alias if alias in shown else name
        if key not in shown:
            if item is not None:
                fields[name] = cover.hide(item, f"{where}.{name}", depth + 1)
        elif _same(shown[key], item):
            fields[key] = form(item, name)
        elif _only_narrowed(value, name, item):
            cover.found = True
            fields[key] = form(item, name)
        elif not _exact(item):
            # What the caller's serializer writes is the only form there is, as an array's.
            fields[key] = canonical(shown[key], strict=strict, where=f"{where}.{name}")
        else:
            fields[key] = {
                "$dumped": canonical(shown[key], strict=strict, where=f"{where}.{name}"),
                "$hidden": cover.hide(item, f"{where}.{name}", depth + 1),
            }
    if whole:
        return fields["root"]
    if dumped is not shown:
        fields["$dumped"] = canonical(dumped, strict=strict, where=where, depth=depth + 1)
    for key, item in shown.items():
        if key not in fields:  # a computed field, or one a serializer added
            fields[key] = canonical(item, strict=strict, where=f"{where}.{key}", depth=depth + 1)
    return canonical(fields, strict=strict, where=where, depth=depth + 1)


def _raw_fields(value: Any) -> dict[str, tuple[str, Any]]:
    """What a model holds, by field name: the name its dump may use instead, and the value."""

    held = getattr(value, "__dict__", {})
    if not hasattr(type(value), "model_fields"):
        return {name: (name, item) for name, item in held.items()}
    raw = {
        name: (getattr(field, "serialization_alias", None) or name, held[name])
        for name, field in type(value).model_fields.items()
        if name in held
    }
    extra = getattr(value, "__pydantic_extra__", None) or {}
    return raw | {name: (name, item) for name, item in extra.items()}


def _opened(value: Any) -> Any:
    """``value`` as a dump writes it: a model or a dataclass as a dict of its fields."""

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    dumped = _model_fields(value)
    return value if dumped is None else dumped


def _same(dumped: Any, raw: Any, depth: int = 0) -> bool:
    """Whether ``dumped`` holds all that ``raw`` writes for itself, so nothing was dropped or
    changed on the way."""

    if dumped is raw:
        return True
    if depth >= _DEPTH:
        return False
    dumped, raw = _opened(dumped), _opened(raw)
    if isinstance(raw, Mapping):
        return (
            isinstance(dumped, Mapping)
            and len(dumped) == len(raw)
            and all(key in dumped and _same(dumped[key], raw[key], depth + 1) for key in raw)
        )
    if isinstance(raw, list | tuple):
        return (
            isinstance(dumped, list | tuple)
            and len(dumped) == len(raw)
            and all(_same(one, other, depth + 1) for one, other in zip(dumped, raw, strict=True))
        )
    if isinstance(dumped, bool) is isinstance(raw, bool) and bool(dumped == raw):
        return True
    # A serializer that writes a value's own exact text or number changes nothing.
    try:
        exact = canonical(raw, strict=True)
    except NotCanonical:
        return False
    return isinstance(exact, dict) and any(
        name in exact and type(exact[name]) is type(dumped) and exact[name] == dumped
        for name in ("text", "iso", "value")
    )


def _exact(value: object) -> bool:
    try:
        canonical(value, strict=True, cover=_Cover(refuse=True, reveal=True))
    except NotCanonical:
        return False
    return True


def _only_narrowed(value: Any, name: str, item: object) -> bool:
    """Whether field ``name`` lost something in the dump only because ``item`` is, or holds, a
    subclass of the type the field declares. Its fields are then ones anybody may see.

    False when code of the caller's own writes the field: what it left out, it left out on
    purpose.
    """

    dump = getattr(type(value), "model_dump", None)
    if getattr(dump, "__module__", "") != "pydantic.main" or not _holds_fields(item):
        return False
    own = _find(
        getattr(type(value), "__pydantic_core_schema__", None),
        lambda part: part.get("type") == "model" and part.get("cls") is type(value),
    )
    if own is None or "serialization" in own:
        return False
    if name not in type(value).model_fields:
        return True
    if own.get("root_model"):
        return not _serialized(own.get("schema"))
    fields = _find(own.get("schema"), lambda part: part.get("type") == "model-fields")
    field = None if fields is None else fields["fields"].get(name)
    return field is not None and not _serialized(field)


def _holds_fields(item: object) -> bool:
    if isinstance(item, Mapping):
        return any(_holds_fields(one) for one in item.values())
    if isinstance(item, list | tuple | set | frozenset):
        return any(_holds_fields(one) for one in item)
    return _opened(item) is not item


def _find(part: Any, wanted: Callable[[dict[str, Any]], bool]) -> dict[str, Any] | None:
    """The first dict in a pydantic core schema that is ``wanted``."""

    if isinstance(part, dict):
        if wanted(part):
            return part
        inside: Iterable[Any] = part.values()
    elif isinstance(part, list):
        inside = part
    else:
        return None
    return next((found for one in inside if (found := _find(one, wanted)) is not None), None)


def _serialized(part: Any) -> bool:
    """Whether a serializer is set in ``part`` of a core schema, down to the models it names:
    those write themselves (``_covered_model``)."""

    if isinstance(part, list | tuple):
        return any(_serialized(one) for one in part)
    if not isinstance(part, dict):
        return False
    if "serialization" in part:
        return True
    return part.get("type") != "model" and any(_serialized(one) for one in part.values())


def _type_name(value: object) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def _order(item: object) -> str:
    return json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
