"""Token counts as the provider reported them.

A missing usage block, or a count field the provider left out, stays
``None``. An explicit ``0`` stays ``0``. A negative count is clamped to
``0`` so a later price cannot be negative.
"""

from __future__ import annotations

from collections.abc import Mapping


def reported_count(value: object) -> int | None:
    """``None`` when the provider omitted the count. Negatives become 0."""

    if value is None:
        return None
    try:
        # A provider can send any JSON value here; ``int`` refusing it is the check.
        number: int = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None
    if number < 0:
        return 0
    return number


def attr_count(obj: object, name: str) -> int | None:
    """One field of an SDK usage object or a usage dict. A missing field is ``None``."""

    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return reported_count(obj.get(name))
    if not hasattr(obj, name):
        return None
    return reported_count(getattr(obj, name))


def sum_counts(*values: int | None) -> int | None:
    """Sum the counts that were reported. ``None`` when none of them were."""

    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present)


def counts_missing(incoming: int | None, outgoing: int | None) -> bool:
    """True when the pair is not a measurement.

    Both counts absent is missing. One absent count beside a zero is
    missing too: a lone zero does not show that the other side was
    measured. An explicit zero on both sides is a measurement.
    """

    if incoming is None and (outgoing is None or outgoing == 0):
        return True
    return outgoing is None and incoming == 0
