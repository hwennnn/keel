"""Token counts as the provider reported them.

A missing usage block, or a count field the provider left out, stays
``None``. An explicit ``0`` stays ``0``. A value no token count can be (a negative
number, a fraction, ``NaN``, a number past ``MOST_TOKENS``, text that is no number) is
``None`` too: it is not a count, and a call is never priced from it.

``usage_problem`` is the check a provider's reply gets before it is priced: counts a call
cannot have are not a measurement, so the call settles at its estimate.
"""

from __future__ import annotations

from collections.abc import Mapping

# More tokens than one call can use. A count above it is a provider's or a gateway's mistake.
MOST_TOKENS = 1_000_000_000


def reported_count(value: object) -> int | None:
    """The count ``value`` holds, or ``None`` when it holds none.

    ``None`` for a count the provider omitted and for a value no count can be: a negative
    number, a fraction, ``NaN`` or infinity, a number past ``MOST_TOKENS``, a bool, or
    anything that is no number.
    """

    if value is None or isinstance(value, bool):
        return None
    try:
        # A provider can send any JSON value here; ``int`` refusing it is the check.
        number: int = int(value)  # type: ignore[call-overload]
        whole = number == value or isinstance(value, str)
    except (TypeError, ValueError, OverflowError):
        return None
    if not whole or number < 0 or number > MOST_TOKENS:
        return None
    return number


def usage_problem(
    reported: Mapping[str, object], incoming: int | None, outgoing: int | None, replied: bool
) -> str | None:
    """Why a provider reply's token counts are not a measurement, or ``None`` when they are.

    ``reported`` is each count field as the reply gave it, ``incoming`` and ``outgoing`` the
    counts read from them, and ``replied`` whether the reply has text or a tool call. Not a
    measurement: a field that holds no count (``reported_count``), no input tokens at all
    (every request sends some), and no output tokens on a reply that has output. A reply
    with no usage at all is ``None`` here: it is missing, not wrong (``counts_missing``).

    The text names the fields as they were sent, for the run's record.
    """

    given = {name: value for name, value in reported.items() if value is not None}
    if not given:
        return None
    bad = [name for name, value in given.items() if reported_count(value) is None]
    if not bad and not incoming:
        bad = ["no input tokens"]
    elif not bad and replied and not outgoing:
        bad = ["no output tokens for a reply that has output"]
    if not bad:
        return None
    shown = ", ".join(f"{name}={_shown(value)}" for name, value in given.items())
    return f"the provider reported token counts no call can have ({shown})"


def _shown(value: object) -> str:
    text = repr(value) if isinstance(value, (int, float, str)) else type(value).__name__
    return text if len(text) <= 40 else text[:37] + "..."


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
