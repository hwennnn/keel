"""Dollars as the report, the CLI and the dashboard print them.

One rule for every surface: a value is read at twelve significant digits, which drops the
float dust a sum leaves (``0.005 + 0.01`` is ``0.015000000000000001``, and ``0.015`` itself is
stored as ``0.01499...``), then rounded half up. So one amount prints the same in the report,
the overview and "Today", however it was added up.
"""

from __future__ import annotations

import math
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal

# The most decimals a cap refusal prints.
_MOST = 8


def usd(amount: float) -> str:
    """``$0.12`` for a cent or more, and for less the digits it takes to show the amount.

    An amount under a cent keeps its first four significant digits, so a ``$0.00025`` cap
    never reads ``$0.00`` and ``0.001755`` reads ``$0.001755``. Zero is ``$0.00``. Halves round
    up: ``0.015`` is ``$0.02`` wherever it is printed.
    """

    value = float(amount)
    if not math.isfinite(value):
        return f"${value}"
    exact = _exact(value)
    size = abs(exact)
    if size == 0 or size >= Decimal("0.01"):
        return f"${_round(exact, 2)}"
    places = min(12, 3 - math.floor(math.log10(size)))
    text = format(_round(exact, places), "f").rstrip("0")
    return f"${text}"


def usd_over_cap(spent: float, added: float, cap: float) -> tuple[str, str, str]:
    """``spent``, ``added`` and ``cap`` printed so that the sum visibly passes the cap.

    The cap is printed exactly, with as many decimals as it needs (up to eight; a cap that
    needs more is cut down, never rounded up). Spend and amount are rounded to at least as
    many decimals, more when a rounding would hide the refusal, until the printed spend plus
    the printed amount is more than the printed cap: never ``$0.06 plus $0.01 exceeds the cap
    $0.07``, and a ``$0.0025`` cap never reads ``$0.003``.
    """

    values = (float(spent), float(added), float(cap))
    if not all(math.isfinite(value) for value in values):
        return usd(values[0]), usd(values[1]), usd(values[2])
    held = _exact(values[2])
    exponent = held.normalize().as_tuple().exponent if held else 0
    least = min(_MOST, max(2, -exponent if isinstance(exponent, int) else 2))
    limit = held.quantize(Decimal(1).scaleb(-least), rounding=ROUND_FLOOR)
    spend, amount = _exact(values[0]), _exact(values[1])
    for places in range(least, _MOST + 1):
        shown = (_round(spend, places), _round(amount, places))
        visible = all(
            exact == 0 or abs(exact) >= Decimal(1).scaleb(-places) for exact in (spend, amount)
        )
        if shown[0] + shown[1] > limit and visible:
            return _fixed(shown[0]), _fixed(shown[1]), _fixed(limit)
    # A refusal by less than the last printed place: the amount is shown rounded up, by one
    # place more where it takes that for the sum to pass the cap.
    step = Decimal(1).scaleb(-_MOST)
    shown_spend = _round(spend, _MOST)
    up = max(amount.quantize(step, rounding=ROUND_CEILING), limit - shown_spend + step)
    return _fixed(shown_spend), _fixed(up), _fixed(limit)


def _exact(value: float) -> Decimal:
    """``value`` at twelve significant digits: the float dust of a sum dropped."""

    return Decimal(f"{value:.12g}")


def _round(value: Decimal, places: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _fixed(value: Decimal) -> str:
    """``value`` with trailing zeros dropped down to cents."""

    whole, _, fraction = format(value, "f").partition(".")
    fraction = fraction.rstrip("0").ljust(2, "0")
    return f"${whole}.{fraction}"
