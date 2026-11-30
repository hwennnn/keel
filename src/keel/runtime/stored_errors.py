"""A tool error as the store keeps it, and the error a replay raises from what was kept.

A ``durable_tool`` or ``run()`` tool step that raised stores its error (``error_fields``).
Every later call of the same step, which is every resume after a crash, an approval or a
``wait_for``, raises it again without running the tool (``reraise``). A loop that hands the
error to a model as a ``tool_result`` then sends the same request, so the resume replays.

What a replay guarantees:

- ``str()`` and ``repr()`` of the replayed error equal the live error's, always (up to the
  64 KB a stored text keeps, and less the exact known secrets the live error also lost).
- When the live class's module is loaded in this process, the error is an instance of the
  live class, so ``except TheClass`` catches it on resume as it did live: the class itself,
  made without its constructor from the stored fields, when that gives the stored text, else
  a subclass of it made here, with the same name and module, whose ``str()`` and ``repr()``
  are the stored ones. An exception group is made again with its members rebuilt the same way.
- Otherwise it is a ``keel.ReplayedError``. That error also subclasses the nearest base of the
  live class whose module is loaded (``ValueError`` for a pydantic ``ValidationError`` read in
  a process without pydantic), and carries the live class's name and module.
- ``args`` and the attributes the live error carried are set again when they are JSON, and an
  ``OSError``'s ``errno``, ``strerror`` and filenames. A response, a request, bytes and other
  objects are absent on replay. ``__cause__`` is rebuilt one level deep.

A class is looked up only in a module that is already imported (in ``sys.modules``), reading
the module's and each class's own namespace, never through a module's ``__getattr__``. A stored
row never makes a resume import a module, which would run its code.
"""

from __future__ import annotations

import builtins
import json
import sys
import threading
from typing import Any, NoReturn

from keel.api import JSON, Stored
from keel.errors import REPLAYED_REPR, REPLAYED_TEXT, ReplayedError
from keel.runtime.credentials import scope_secrets, scrub_result, store_text

# The most characters of one stored error or argument text. A replay raises the stored text,
# so a message up to this long replays exactly; a longer one replays cut.
STORED_TEXT_LIMIT = 64 * 1024
# Nesting past this depth is stored as text: a cycle or a very deep body ends there.
ARG_DEPTH = 16

# The fields of an ``OSError`` that ``str()`` reads and ``args`` may not hold.
_OS_ERROR_FIELDS = ("errno", "strerror", "filename", "filename2")
# The most attributes of one error a replay restores, and members of one group it stores.
_ATTRS_KEPT = 32
_GROUP_KEPT = 64


def stored_text(text: str) -> str:
    """Text as stored: exact known secrets redacted, with the tenant's inside a ``run()`` tool
    step, and no pattern (``store_text``), so a replay raises what the live call raised."""

    return store_text(text, scope_secrets(), STORED_TEXT_LIMIT)


def stored_arg(value: object, depth: int = 0) -> JSON:
    """One exception argument, or one approval argument, as stored: JSON as the run produced it.

    Only exact known secrets (the tenant's, and the provider keys) are redacted, as from the
    live error (``store_text``); every way out masks them for display (``mask_secrets``). As in
    JSON, a tuple is stored as a list and a number, bool or ``None`` dict key as its JSON text.
    Any other value is stored as its ``repr``, bytes included.
    """

    if isinstance(value, str):
        return stored_text(value)
    if value is None or isinstance(value, bool | int | float):
        return value
    if depth < ARG_DEPTH and isinstance(value, list | tuple):
        return [stored_arg(item, depth + 1) for item in value]
    if (
        depth < ARG_DEPTH
        and isinstance(value, dict)
        and all(key is None or isinstance(key, str | bool | int | float) for key in value)
    ):
        return {
            stored_text(key if isinstance(key, str) else json.dumps(key)): stored_arg(
                item, depth + 1
            )
            for key, item in value.items()
        }
    return stored_text(repr(value))


def _json(value: object, depth: int = 0) -> bool:
    if value is None or isinstance(value, str | bool | int | float):
        return True
    if depth >= ARG_DEPTH:
        return False
    if isinstance(value, list | tuple):
        return all(_json(item, depth + 1) for item in value)
    return isinstance(value, dict) and all(
        isinstance(key, str) and _json(item, depth + 1) for key, item in value.items()
    )


def error_fields(exc: BaseException, cause: bool = True) -> Stored:
    """What a replay raises ``exc`` again from: its class's names, its text as the live call
    raised it (``exc`` already lost the exact known secrets in place), and its JSON fields."""

    # A class can be named after a secret, so its names lose known values too.
    seen = scope_secrets()
    cls = type(exc)
    fields: Stored = {
        "error_type": scrub_result(cls.__name__, seen),
        "error_module": scrub_result(cls.__module__, seen),
        "error_qualname": scrub_result(cls.__qualname__, seen),
        "error_message": stored_text(error_text(exc)),
        "error_repr": stored_text(error_repr(exc)),
        "error_mro": [
            [scrub_result(base.__module__, seen), scrub_result(base.__qualname__, seen)]
            for base in cls.__mro__[1:]
            if base is not object
        ],
        "error_args": [stored_arg(arg) for arg in exc.args],
    }
    if isinstance(exc, OSError):
        # ``filename`` is outside ``args``: ``str()`` of a ``FileNotFoundError`` names it.
        fields["error_os"] = {
            name: stored_arg(getattr(exc, name, None)) for name in _OS_ERROR_FIELDS
        }
    try:
        found = dict(vars(exc))
    except TypeError:
        found = {}
    attrs = {
        name: stored_arg(value)
        for name, value in found.items()
        if isinstance(name, str) and not name.startswith(("__", "_keel_")) and _json(value)
    }
    if attrs:
        fields["error_attrs"] = dict(list(attrs.items())[:_ATTRS_KEPT])
    if cause:
        if isinstance(exc, BaseExceptionGroup):
            fields["error_group"] = {
                "message": stored_text(str(exc.message)),
                "members": [error_fields(item) for item in exc.exceptions[:_GROUP_KEPT]],
            }
        if exc.__cause__ is not None:
            fields["error_cause"] = error_fields(exc.__cause__, cause=False)
    return fields


def error_text(exc: BaseException) -> str:
    try:
        return str(exc)
    except Exception:
        return f"<{type(exc).__name__} with no str>"


def error_repr(exc: BaseException) -> str:
    try:
        return repr(exc)
    except Exception:
        return f"<{type(exc).__name__} with no repr>"


def reraise(saved: Stored) -> NoReturn:
    """Raise a stored tool error again as the caller saw it live (see the module's guarantee)."""

    raise rebuild(saved)


def rebuild(saved: Stored) -> BaseException:
    """The error ``error_fields`` stored, made again: never ``None``."""

    module = str(saved.get("error_module") or "")
    qualname = str(saved.get("error_qualname") or saved.get("error_type") or "Exception")
    name = str(saved.get("error_type") or qualname.rsplit(".", 1)[-1])
    message = str(saved.get("error_message") or "")
    shown = saved.get("error_repr")
    stored_args = saved.get("error_args")
    args = tuple(stored_args) if isinstance(stored_args, list) else (message,)
    cls = exception_type(module, qualname)
    instance: BaseException | None = None if cls is None else _made(cls, args, saved)
    if cls is not None and not _gives(instance, message, shown):
        # A class whose ``str()`` reads fields only its constructor sets (a
        # ``UnicodeDecodeError``'s ``reason`` and ``start``) is made from the stored args.
        instance = _made(cls, args, saved, construct=True)
    if not _gives(instance, message, shown):
        # The class itself does not give the stored text: a subclass made here pins it.
        instance = None if cls is None else _made(_pinned(cls), args, saved)
        if instance is None:
            instance = _replayed_error(name, module, qualname, args, saved, message)
        for field, value in ((REPLAYED_TEXT, message), (REPLAYED_REPR, shown)):
            instance.__dict__[field] = value if isinstance(value, str) else None
    assert instance is not None
    cause = saved.get("error_cause")
    if isinstance(cause, dict):
        # Setting ``__cause__`` also sets ``__suppress_context__``, as ``raise from`` does.
        instance.__cause__ = rebuild(cause)
    return instance


def _gives(instance: BaseException | None, message: str, shown: object) -> bool:
    return instance is not None and (error_text(instance), error_repr(instance)) == (message, shown)


def _made(
    cls: type[BaseException] | None, args: tuple[Any, ...], saved: Stored, construct: bool = False
) -> Any:
    """An instance of ``cls`` with the stored fields, made without its ``__init__`` unless
    ``construct``."""

    if cls is None:
        return None
    try:
        group = saved.get("error_group")
        instance: Any
        if construct:
            instance = cls(*args)
        elif isinstance(group, dict) and issubclass(cls, BaseExceptionGroup):
            members = [
                rebuild(item) for item in group.get("members") or [] if isinstance(item, dict)
            ]
            instance = cls.__new__(cls, str(group.get("message") or ""), members)
        else:
            instance = cls.__new__(cls)
        instance.args = args
    except Exception:
        return None
    os_fields = saved.get("error_os")
    for field, value in os_fields.items() if isinstance(os_fields, dict) else ():
        # An unset filename stays unset: set to None, ``OSError`` pickles it into its args.
        if field in _OS_ERROR_FIELDS and value is not None:
            setattr(instance, field, value)
    attrs = saved.get("error_attrs")
    for field, value in attrs.items() if isinstance(attrs, dict) else ():
        if isinstance(field, str) and not field.startswith(("__", "_keel_")):
            try:
                setattr(instance, field, value)
            except Exception:
                continue
    return instance


_MADE: dict[tuple[Any, ...], type[BaseException] | None] = {}
_MADE_LOCK = threading.Lock()


def _pinned(cls: type[BaseException]) -> type[BaseException] | None:
    """A subclass of ``cls`` with its name and module whose ``str()`` and ``repr()`` are the
    texts a replay stored on the instance; ``None`` when ``cls`` cannot be subclassed here."""

    def __str__(self: BaseException) -> str:  # noqa: N807
        stored = self.__dict__.get(REPLAYED_TEXT)
        return stored if isinstance(stored, str) else cls.__str__(self)

    def __repr__(self: BaseException) -> str:  # noqa: N807
        stored = self.__dict__.get(REPLAYED_REPR)
        return stored if isinstance(stored, str) else cls.__repr__(self)

    body = {"__str__": __str__, "__repr__": __repr__}
    return _subclass((cls,), cls.__name__, cls.__module__, cls.__qualname__, body)


def _subclass(
    bases: tuple[type[BaseException], ...], name: str, module: str, qualname: str, body: Any
) -> type[BaseException] | None:
    """One class per ``bases`` and names, made once. A base with a metaclass of its own or an
    ``__init_subclass__`` is refused: making a subclass would run its package's code."""

    key = (bases, name, module, qualname)
    with _MADE_LOCK:
        if key not in _MADE:
            made = None
            if all(_plain(base) for base in bases):
                try:
                    made = type(
                        name, bases, {**body, "__module__": module, "__qualname__": qualname}
                    )
                except Exception:
                    made = None
            _MADE[key] = made
        return _MADE[key]


def _plain(cls: type[BaseException]) -> bool:
    if type(cls) is not type:
        return False
    return not any(
        "__init_subclass__" in vars(kind) for kind in cls.__mro__ if kind.__module__ != "builtins"
    )


def _replayed_error(
    name: str, module: str, qualname: str, args: tuple[Any, ...], saved: Stored, message: str
) -> BaseException:
    """A ``ReplayedError`` that also subclasses the nearest loaded base of the live class."""

    chain = saved.get("error_mro")
    for item in [*(chain if isinstance(chain, list) else []), ["builtins", "Exception"]]:
        ok = isinstance(item, list) and len(item) == 2
        base = exception_type(str(item[0]), str(item[1])) if ok else None
        if base is None:
            continue
        bases = (ReplayedError,) if issubclass(ReplayedError, base) else (ReplayedError, base)
        made = _made(
            _subclass(bases, name, module or ReplayedError.__module__, qualname, {}), args, saved
        )
        if made is not None:
            break
    else:
        made = ReplayedError(name, message, module)
    assert isinstance(made, BaseException)
    # Keel's own fields lose to the live error's attributes (a ``.message`` of its own).
    for field, value in (("type_name", name), ("message", message), ("module", module)):
        made.__dict__.setdefault(field, value)
    return made


def exception_type(module: str, qualname: str) -> type[BaseException] | None:
    """The exception class named ``module`` and ``qualname`` in a loaded module, or ``None``."""

    found = vars(builtins).get(qualname) if module == "builtins" else stored_class(module, qualname)
    return found if isinstance(found, type) and issubclass(found, BaseException) else None


def stored_class(module: str, qualname: str) -> type | None:
    """The class a stored row names by ``module`` and ``qualname``, or ``None``: the one rule
    for every class a store names (a replayed error's, a wrapped SDK reply's).

    Only a module already imported (in ``sys.modules``) is read: a stored row cannot make a
    resume run a module's code that no code of the program imported. Names are read from the
    module's and each class's own namespace (``vars``), never through a module's
    ``__getattr__``, which could import more.
    """

    current: object = sys.modules.get(module)
    for part in qualname.split(".") if current is not None else ():
        try:
            current = vars(current).get(part)
        except Exception:
            return None
        if current is None:
            return None
    return current if isinstance(current, type) else None
