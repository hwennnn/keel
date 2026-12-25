"""What an approval must cover of a value that its own type does not write out.

A pydantic model writes itself with ``model_dump()``, which leaves out an ``exclude=True``
field and the fields a subclass adds to the type its field declares, shows what a serializer
makes of a value, and does not name the class. ``look`` walks a value next to that dump. It
names each such value to the approver (``HIDDEN``) and never shows one: a type may leave a
password out on purpose. The approval is then bound to ``whole``, which writes every value out
and is only hashed (``seal``), never stored. A value with nothing hidden is left as
``canonical`` writes it, with the hash it always had.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import types
import typing
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from keel.runtime.arguments import (
    NotCanonical,
    _model_fields,
    _order,
    _type_name,
    canonical,
    digest,
)

HIDDEN = "[hidden: this value is not shown, and the approval covers it]"
PARTLY = "[only what is shown here is covered: Keel cannot write the value itself]"

# The hash of a hidden value is stored, and it can be a short secret, so each guess at it has
# to cost some 20 ms. The rounds are in the hash's text, so they can change later.
_ROUNDS = 200_000
# A hidden value nested deeper than this has no exact form. ``canonical`` stops the rest at 32.
_DEEP = 64
_FRESH: Any = object()


@dataclasses.dataclass
class Look:
    """What ``look`` found: the value as the approver sees it, the names of the hidden values,
    whether the plain form misses something, and whether a value is marked ``PARTLY``."""

    refuse: bool = True
    shown: Any = None
    hidden: list[str] = dataclasses.field(default_factory=list)
    found: bool = False
    partly: bool = False


def look(value: object, where: str, *, refuse: bool = True) -> Look:
    """See the module. ``value`` has a plain form (``canonical(strict=True)``).

    A left-out value with no exact form raises ``NotCanonical``, unless ``refuse`` is False.
    """

    seen = Look(refuse)
    seen.shown = _shown(seen, value, value, _FRESH, where)
    return seen


def seal(form: object) -> str:
    """The stored hash of a form that holds hidden values, with how it was made."""

    made = hashlib.pbkdf2_hmac("sha256", digest(form).encode(), b"keel approval", _ROUNDS)
    return f"v1:pbkdf2-sha256:{_ROUNDS}:{made.hex()}"


def whole(value: object, where: str, *, strict: bool = False, above: tuple[int, ...] = ()) -> Any:
    """``value`` with nothing left out, for ``seal`` only. One with no exact form is written
    as its type, or raises ``NotCanonical`` when ``strict``."""

    if value is None or isinstance(value, bool | int | str):
        return value
    if id(value) in above or len(above) >= _DEEP:
        raise NotCanonical(where, value)

    def inner(item: object) -> Any:
        return whole(item, where, strict=strict, above=(*above, id(value)))

    fields = _fields(value)
    if fields is not None:
        held = {name: inner(item) for name, (_key, item, _declared) in fields.items()}
        return {"$type": _type_name(value), "fields": held}
    if hasattr(type(value), "get_secret_value"):
        return {"$type": _type_name(value), "secret": inner(value.get_secret_value())}  # type: ignore[attr-defined]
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
    fields = _fields(raw)
    if fields is not None:
        if fresh:
            dumped = _model_fields(raw)
            if dumped is None:  # a dataclass, whose values are written one by one
                dumped = {name: item for name, (key, item, _type) in fields.items() if key}
                fields = {name: (name, item, _FRESH) for name, (_k, item, _t) in fields.items()}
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
        types_of = _hints(kind) if typing.is_typeddict(kind) else {}
        each = _value_type(kind)
        out = _held(
            look,
            {key: (key, item, types_of.get(key, each)) for key, item in raw.items()},
            dumped,
            where,
        )
        if not all(isinstance(key, str) for key in out):
            pairs = [
                [_shown(look, key, key, _FRESH, f"{where} key"), item] for key, item in out.items()
            ]
            return {"$map": sorted(pairs, key=_order)}
        if isinstance(kind, type) and _is_object(kind):  # a dict where a model is meant
            look.found = True
            return {"$type": _type_name(raw), "fields": out}
        return out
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


def _held(
    look: Look, fields: Mapping[Any, tuple[Any, Any, Any]], dumped: Mapping[Any, Any], where: str
) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for name, (key, item, declared) in fields.items():
        at = f"{where}.{name}"
        key = key if key in dumped else name
        if key in dumped:
            out[key] = _shown(look, item, dumped[key], declared, at)
        else:
            out[name] = _hide(look, item, at)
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
    # A date, a Decimal or an enum may be dumped as its own exact text or value.
    kept = (
        [exact[name] for name in ("text", "iso", "value") if name in exact]
        if (isinstance(exact, dict) and "$type" in exact)
        else []
    )
    if _order(written) in map(_order, (exact, *kept)):
        return written
    return _changed(look, raw, dumped, where)


def _changed(look: Look, raw: Any, dumped: Any, where: str) -> dict[str, Any]:
    """A value a serializer wrote in its own way, with what that is and what it may hide."""

    written = canonical(dumped, strict=True, where=where)
    try:
        return {"$shown": written, "$note": _hide(look, raw, where, strict=True)}
    except NotCanonical:
        look.partly = True
        return {"$shown": written, "$note": PARTLY}


def _hide(look: Look, raw: Any, where: str, *, strict: bool | None = None) -> str:
    whole(raw, where, strict=look.refuse if strict is None else strict)
    look.found = True
    look.hidden.append(where)
    return HIDDEN


def _fields(value: Any) -> dict[str, tuple[Any, Any, Any]] | None:
    """What a model or a dataclass holds, by field: the name its dump may use instead (None for
    a pydantic dataclass's excluded field), the value, and the declared type."""

    kind = type(value)
    if isinstance(value, type):
        return None
    if dataclasses.is_dataclass(kind):
        own = getattr(kind, "__pydantic_fields__", {})
        hints = {name: field.annotation for name, field in own.items()} or _hints(kind)
        found = {}
        for field in dataclasses.fields(value):
            item, info = getattr(value, field.name), own.get(field.name)
            name = None if _excluded(info, item) else _alias(info) or field.name
            found[field.name] = (name, item, hints.get(field.name))
        return found
    held = getattr(value, "__dict__", {})
    if callable(getattr(value, "model_dump", None)) and hasattr(kind, "model_fields"):
        extra = getattr(value, "__pydantic_extra__", None) or {}
        return {
            name: (_alias(info) or name, held[name], getattr(info, "annotation", None))
            for name, info in kind.model_fields.items()
            if name in held
        } | {name: (name, item, None) for name, item in extra.items()}
    if callable(getattr(value, "dict", None)) and hasattr(kind, "__fields__"):  # pydantic v1
        return {
            name: (name, item, getattr(kind.__fields__.get(name), "outer_type_", None))
            for name, item in held.items()
        }
    return None


def _alias(info: Any) -> str | None:
    return getattr(info, "serialization_alias", None)


def _excluded(info: Any, item: object) -> bool:
    when = getattr(info, "exclude_if", None)
    return bool(getattr(info, "exclude", None)) or (when is not None and bool(when(item)))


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


def _is_object(kind: type) -> bool:
    return dataclasses.is_dataclass(kind) or hasattr(kind, "model_fields")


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
