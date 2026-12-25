"""What an approval must cover of a value that its own type does not write out.

A pydantic model writes itself with ``model_dump()``, which leaves out an ``exclude=True``
field and the fields a subclass adds to the type its field declares, shows what a serializer
makes of a value, and does not name the class. ``look`` walks a value next to that dump. It
names each such value to the approver (``HIDDEN``) by its place, and never shows one: a type may
leave a password out on purpose, and the key of a dict can be one. The approval is then bound to
``whole``, which reads every value and is only hashed (``seal``), never stored. A value with
nothing hidden is left as ``canonical`` writes it, with the hash it always had.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
import functools
import hashlib
import json
import types
import typing
import uuid
from collections.abc import Mapping
from decimal import Decimal
from pathlib import PurePath
from types import SimpleNamespace
from typing import Any

from keel.runtime.arguments import (
    NotCanonical,
    _model_fields,
    _order,
    _type_name,
    at_key,
    canonical,
)

HIDDEN = "[hidden: this value is not shown, and the approval covers it]"
PARTLY = "[only what is shown here is covered: Keel cannot write the value itself]"

# The hash of a hidden value is stored, and it can be a short secret, so each guess at it has
# to cost some 20 ms. The rounds are in the hash's text, so they can change later.
_ROUNDS = 200_000
# A hidden value nested deeper than this has no exact form. ``canonical`` stops the rest at 32.
_DEEP = 64
# What ``canonical`` writes with its type, and a dump may write as its text or value alone.
_WRITTEN = (enum.Enum, dt.date, dt.time, Decimal, uuid.UUID, PurePath)
_FRESH: Any = object()
# The packages whose classes a model inherits without its author defining anything.
_LIBRARY = frozenset({"abc", "builtins", "pydantic", "pydantic_settings", "typing"})


@dataclasses.dataclass
class Look:
    """What ``look`` found: the value as the approver sees it, the places of the hidden values
    and of those marked ``PARTLY``, and ``whole``, set when the plain form misses something."""

    refuse: bool = True
    shown: Any = None
    hidden: list[str] = dataclasses.field(default_factory=list)
    partly: list[str] = dataclasses.field(default_factory=list)
    found: bool = False
    whole: Any = None
    # The parts ``whole`` has read, by id, so none is read twice.
    done: dict[int, tuple[object, Any]] = dataclasses.field(default_factory=dict)


def look(value: object, where: str, *, refuse: bool = True) -> Look:
    """See the module. ``value`` has a plain form (``canonical(strict=True)``).

    A left-out value with no exact form raises ``NotCanonical``, unless ``refuse`` is False. A
    model with an extra field named like a field or attribute of its own raises ``TypeError``.
    """

    seen = Look(refuse)
    seen.shown = _shown(seen, value, value, _FRESH, where)
    if seen.found:
        seen.whole = whole(value, where, seen.done)
    return seen


def seal(form: object) -> str:
    """The stored hash of a form that holds hidden values, with how it was made."""

    made = hashlib.pbkdf2_hmac("sha256", _hash(form).encode(), b"keel approval", _ROUNDS)
    return f"v1:pbkdf2-sha256:{_ROUNDS}:{made.hex()}"


def _hash(form: object) -> str:
    # ASCII, so a text with half a surrogate pair has a hash too.
    text = json.dumps(form, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def whole(
    value: object,
    where: str,
    done: dict[int, tuple[object, Any]] | None = None,
    *,
    strict: bool = False,
) -> Any:
    """``value`` with nothing left out, for ``seal`` only: each part that holds others is the
    hash of them. One with no exact form is written as its type, or raises ``NotCanonical``
    when ``strict``. ``done`` holds the parts read before."""

    done = {} if done is None else done
    if not strict:
        done = dict(done)  # A part read here may name a type only, which strict must refuse.

    def form(item: object, depth: int) -> Any:
        if item is None or isinstance(item, bool | int | str):
            return item
        if id(item) in done:
            return done[id(item)][1]
        if depth >= _DEEP:
            raise NotCanonical(where, item)
        made = {"$whole": _hash(_parts(item, where, strict, lambda one: form(one, depth + 1)))}
        done[id(item)] = (item, made)
        return made

    return form(value, 0)


def _parts(value: Any, where: str, strict: bool, inner: typing.Callable[[object], Any]) -> Any:
    fields = _fields(value, where)
    if fields is not None:
        held = {name: inner(item) for name, (_key, item, _type, _at) in fields.items()}
        return {"$type": _type_name(value), "fields": held}
    if hasattr(type(value), "get_secret_value"):
        return {"$type": _type_name(value), "secret": inner(value.get_secret_value())}
    if isinstance(value, SimpleNamespace):
        value = vars(value)
    if isinstance(value, Mapping):
        pairs = [[inner(key), inner(item)] for key, item in value.items()]
        return {"$map": sorted(pairs, key=_order)}
    if isinstance(value, list | tuple):
        return [inner(item) for item in value]
    if isinstance(value, set | frozenset):
        return {"$set": sorted((inner(item) for item in value), key=_order)}
    try:
        return canonical(value, strict=True, where=where)
    except NotCanonical:
        if strict:
            raise
        return {"$type": _type_name(value)}


def _shown(look: Look, raw: Any, dumped: Any, declared: Any, where: str) -> Any:
    """``raw`` as the approver sees it, where its dump is ``dumped``.

    ``declared`` is the type the field around it names, or ``_FRESH`` for a value no dump wrote
    yet, which is then ``dumped`` itself.
    """

    if dumped is raw and (raw is None or type(raw) in (bool, int, str)):
        return raw
    fresh = declared is _FRESH or dumped is raw
    fields = _fields(raw, where)
    if fields is not None:
        if fresh:
            dumped = _model_fields(raw)
            if dumped is None and hasattr(type(raw), "__pydantic_serializer__"):
                dumped = type(raw).__pydantic_serializer__.to_python(raw)
            elif dumped is None:  # a plain dataclass, whose values are written one by one
                dumped = {name: item for name, (_key, item, _type, _at) in fields.items()}
                fields = {
                    name: (name, item, _FRESH, at) for name, (_, item, _, at) in fields.items()
                }
        root = getattr(type(raw), "__pydantic_root_model__", False)
        if root:
            dumped = {"root": dumped}
        if not isinstance(dumped, Mapping):
            return _changed(look, raw, dumped, where)
        out = _held(look, fields, dumped, where)
        body = out["root"] if root else out
        if not fresh and _plain(declared) is not type(raw):
            look.found = True
        elif not fresh:
            return body
        return {"$type": _type_name(raw), "fields": body}
    if isinstance(raw, SimpleNamespace) and dumped is raw:
        raw = dumped = vars(raw)
    if isinstance(raw, Mapping) and isinstance(dumped, Mapping):
        kind = _FRESH if fresh else _plain(declared)
        types_of = _hints(kind) if hasattr(kind, "__required_keys__") else {}
        each = _value_type(kind)
        entries = {
            key: (key, item, types_of.get(key, each), f".{key}" if key in types_of else at_key(n))
            for n, (key, item) in enumerate(raw.items(), 1)
        }
        out = _held(look, entries, dumped, where)
        if all(isinstance(key, str) for key in out):
            return out
        pairs = [
            [_shown(look, key, key, _FRESH, f"{where}{at_key(n)} itself"), item]
            for n, (key, item) in enumerate(out.items(), 1)
        ]
        return {"$map": sorted(pairs, key=_order)}
    if (
        isinstance(raw, list | tuple)
        and isinstance(dumped, list | tuple)
        and len(raw) == len(dumped)
    ):
        kinds = _item_types(_FRESH if fresh else _plain(declared), len(raw))
        return [
            _shown(look, item, seen, kind, f"{where}[{index}]")
            for index, (item, seen, kind) in enumerate(zip(raw, dumped, kinds, strict=True))
        ]
    if isinstance(raw, set | frozenset) and fresh:
        shown = [_shown(look, item, item, _FRESH, f"{where} item") for item in raw]
        return {"$set": sorted(shown, key=_order)}
    return _leaf(look, raw, dumped, where)


# What a value holds, by name: the key its dump uses, the value, its declared type, and its
# place after that of the value around it.
_Held = Mapping[Any, tuple[Any, Any, Any, str]]


def _held(look: Look, fields: _Held, dumped: Mapping[Any, Any], where: str) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for name, (key, item, declared, at) in fields.items():
        key = key if key in dumped else name
        if key in dumped:
            out[key] = _shown(look, item, dumped[key], declared, where + at)
            continue
        # Only a name from the code is shown. A key is data, and what left it out may mask it.
        label = name if at == f".{name}" else f"[{at.lstrip(', ')}]"
        while label in dumped or label in out:
            label = f"[{label}]"
        out[label] = _hide(look, item, where + at)
    # A computed field, or a value a serializer added.
    rest = {key: canonical(item, strict=True) for key, item in dumped.items() if key not in out}
    return out | rest


def _leaf(look: Look, raw: Any, dumped: Any, where: str) -> Any:
    if dumped is raw:
        text = bytes_text(raw)
        return canonical(raw, strict=True, where=where) if text is None else text
    written = canonical(dumped, strict=True, where=where)
    try:
        exact = canonical(raw, strict=True, where=where)
    except NotCanonical:
        return _changed(look, raw, dumped, where)
    same = [exact]
    if isinstance(raw, _WRITTEN) and isinstance(exact, dict):
        same += [exact[name] for name in ("text", "iso", "value") if name in exact]
    if _order(written) in map(_order, same):
        return written
    return _changed(look, raw, dumped, where)


def _changed(look: Look, raw: Any, dumped: Any, where: str) -> dict[str, Any]:
    """A value a serializer wrote in its own way, with what that is and what it may hide."""

    written = canonical(dumped, strict=True, where=where)
    try:
        return {"$shown": written, "$note": _hide(look, raw, where, strict=True)}
    except NotCanonical:
        look.partly.append(where)
        return {"$shown": written, "$note": PARTLY}


def _hide(look: Look, raw: Any, where: str, *, strict: bool | None = None) -> str:
    whole(raw, where, look.done, strict=look.refuse if strict is None else strict)
    look.found = True
    look.hidden.append(where)
    return HIDDEN


def _fields(value: Any, where: str) -> dict[str, tuple[Any, Any, Any, str]] | None:
    """What a model or a dataclass holds, by field, as ``_Held`` says. None for another value."""

    kind = type(value)
    if isinstance(value, type):
        return None
    if dataclasses.is_dataclass(kind):
        own = getattr(kind, "__pydantic_fields__", {})
        hints = {name: field.annotation for name, field in own.items()} or _hints(kind)
        names = [field.name for field in dataclasses.fields(value)]
        extra = {}
        if (getattr(kind, "__pydantic_config__", None) or {}).get("extra") == "allow":
            # An input key that is no field is an attribute, which the dump leaves out.
            extra = {name: one for name, one in vars(value).items() if name not in names}
        return {
            name: (_alias(own.get(name)) or name, getattr(value, name), hints.get(name), f".{name}")
            for name in names
        } | _extras(extra)
    held = getattr(value, "__dict__", {})
    if callable(getattr(value, "model_dump", None)) and hasattr(kind, "model_fields"):
        own = kind.model_fields
        extra = getattr(value, "__pydantic_extra__", None) or {}
        for name in {*own, *map(_alias, own.values()), *_defined(kind.__mro__)} & {*extra}:
            raise TypeError(
                f"an approval is asked for {where}, a {_type_name(value)} with an extra field "
                f"{name!r} beside its own field or attribute of that name. The approver could "
                "read one of them while the tool uses the other, so nothing was asked. Drop or "
                "rename the extra field before the model is built."
            )
        return {
            name: (_alias(info) or name, held[name], getattr(info, "annotation", None), f".{name}")
            for name, info in own.items()
            if name in held
        } | _extras(extra)
    if callable(getattr(value, "dict", None)) and hasattr(kind, "__fields__"):  # pydantic v1
        own = kind.__fields__
        return {
            name: (
                name,
                item,
                getattr(own.get(name), "outer_type_", None),
                f".{name}" if name in own else f", extra {n}",
            )
            for n, (name, item) in enumerate(held.items(), 1)
        }
    return None


def _extras(extra: Mapping[str, Any]) -> dict[str, tuple[Any, Any, Any, str]]:
    return {
        name: (name, item, None, f", extra {n}") for n, (name, item) in enumerate(extra.items(), 1)
    }


@functools.lru_cache(maxsize=1024)
def _defined(mro: tuple[type, ...]) -> frozenset[str]:
    """What a model's own classes define beside fields: properties, methods, class variables and
    private attributes. The tool reads those, not an extra field of the same name.

    Pydantic's own names are left out: a payload may well have a key ``copy`` or ``json``.
    """

    names: set[str] = set()
    for one in mro:
        if one.__module__.partition(".")[0] not in _LIBRARY:
            names.update(vars(one), getattr(one, "__private_attributes__", ()))
    return frozenset(name for name in names if not name.startswith("__"))


def _alias(info: Any) -> str | None:
    return getattr(info, "serialization_alias", None)


@functools.lru_cache(maxsize=1024)
def _hints(kind: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(kind, include_extras=True)
    except Exception:  # a name only its own module knows: its class is then named
        return {}


def _plain(declared: Any) -> Any:
    """``declared`` without ``Annotated``, a type alias or ``| None`` around it."""

    while True:
        origin = typing.get_origin(declared)
        if hasattr(declared, "__value__"):
            declared = declared.__value__
        elif origin in (typing.Annotated, typing.Required, typing.NotRequired):
            declared = typing.get_args(declared)[0]
        elif origin in (typing.Union, types.UnionType):
            left = [one for one in typing.get_args(declared) if one is not type(None)]
            if len(left) != 1:
                return None
            declared = left[0]
        else:
            return declared


def _value_type(kind: Any) -> Any:
    """The declared type of what a dict or a list of type ``kind`` holds; ``_FRESH`` for a value
    no dump wrote."""

    args = [one for one in typing.get_args(kind) if one is not Ellipsis]
    return _FRESH if kind is _FRESH else args[-1] if args else None


def _item_types(kind: Any, size: int) -> list[Any]:
    args = typing.get_args(kind)
    if typing.get_origin(kind) is tuple and Ellipsis not in args and len(args) == size:
        return list(args)
    return [_value_type(kind)] * size


def bytes_text(value: object) -> str | None:
    """``bytes`` as an approver reads them: their UTF-8 text, or ``[N bytes]``. None for any
    other value."""

    if not isinstance(value, bytes | bytearray | memoryview):
        return None
    raw = bytes(value)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"[{len(raw)} bytes]"
