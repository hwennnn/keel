"""Small value checks shared across the runtime: text, dollar amounts, stored JSON, timestamps."""

from __future__ import annotations

import inspect
import json
import math
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, TypeVar

T = TypeVar("T")

# The longest ``lease_seconds``: a year. Far above it a date or a timer overflows, and a step
# whose process died would be held for longer than anybody waits.
MAX_LEASE_SECONDS = 365 * 86400.0


def require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def signature_of(fn: Callable[..., Any]) -> inspect.Signature:
    """``inspect.signature``, also when an annotation names something imported for type
    checkers only.

    From Python 3.14 an unquoted annotation is evaluated when it is read, and that raises
    ``NameError``. Such a name stays a ``ForwardRef`` here, as it stayed text before.
    """

    if sys.version_info >= (3, 14):
        import annotationlib

        return inspect.signature(fn, annotation_format=annotationlib.Format.FORWARDREF)
    return inspect.signature(fn)


def either(value: T | None, alias: T | None, name: str, alias_name: str) -> T | None:
    """The one value given for an argument that has two spellings, ``name`` and ``alias_name``.

    Raises ``ValueError`` when both are given and differ: nothing says which was meant.
    """

    if value is not None and alias is not None and value != alias:
        raise ValueError(f"pass {name}= or {alias_name}=, not both: they name the same thing")
    return alias if value is None else value


def as_dollars(value: object, *, zero_ok: bool = False) -> float | None:
    """Return ``value`` as a float if it is a finite number above 0 (0 too with ``zero_ok``).

    Anything else gives None, a bool included, so ``True`` is never one dollar. A ``Cap``
    comes back as it is, so its window (``per``) and its joined caps stay with it.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    amount = float(value)
    if not math.isfinite(amount) or amount < 0 or (amount == 0 and not zero_ok):
        return None
    from keel.spend.caps import Cap

    return value if isinstance(value, Cap) else amount


def dollars(
    value: object,
    name: str,
    *,
    zero_ok: bool = False,
    error: type[Exception] = ValueError,
    hint: str = "",
) -> float:
    """Return ``as_dollars(value)`` or raise ``error`` with a message that names ``name``."""

    amount = as_dollars(value, zero_ok=zero_ok)
    if amount is None:
        bound = "0 or more" if zero_ok else "greater than 0"
        tail = f" {hint}" if hint else ""
        raise error(f"{name} must be a finite number of dollars {bound}, got {value!r}.{tail}")
    return amount


def check_lease(value: object) -> float:
    """A ``lease_seconds`` a caller gave: seconds above 0 and up to ``MAX_LEASE_SECONDS``.

    Zero is refused: a renewal with it stores no deadline, so a step whose process died would
    be held for good.
    """

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= MAX_LEASE_SECONDS
    ):
        raise ValueError(
            "lease_seconds must be a number of seconds above 0 and at most "
            f"{MAX_LEASE_SECONDS:.0f} (a year), not {value!r:.40}"
        )
    return float(value)


# The input is a text column or None; the result is whatever JSON it held.
def json_or_raw(raw: Any) -> Any:
    """Decode a stored JSON column. Text that is not JSON comes back as it is."""

    if raw is None or raw == "":
        return None
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return raw


def as_utc(raw: object) -> datetime | None:
    """Parse an ISO timestamp, reading one without an offset as UTC."""

    if not raw:
        return None
    try:
        stamp = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp


# The value is anything a caller passed as an argument; the result is JSON-ready.
def canon(value: object) -> Any:
    """A JSON-ready copy of ``value`` with a stable shape, for hashing a call's arguments."""

    if isinstance(value, SimpleNamespace):
        return canon(vars(value))
    if isinstance(value, Mapping):
        return {str(key): canon(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canon(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
