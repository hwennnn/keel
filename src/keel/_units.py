"""Dollars in whole units, for every sum a cap is checked against.

A float cannot hold most amounts exactly, so a long sum of floats drifts, and a cap then lets a
call through that does not fit or refuses one that does. Cap checks add whole units instead: a
unit is a billionth of a dollar, so every price in the table is a whole number of units for each
token.

One rule turns dollars into units, for a charge, a reservation and the kept totals alike: a
part of a unit counts as a whole one, so what is counted is never under what was spent. The last
digits of a float are not a part of a unit (``0.1 + 0.2`` is $0.30, not a unit more). A cap
is cut down to whole units. ``units_sql`` in ``keel.store.dialect`` is the same rule in SQL.
"""

from __future__ import annotations

import math

PER_USD = 1_000_000_000

# How much of an amount is float dust: about four of a float's last places, and never more than
# half a unit.
DUST = 1e-15
MOST_DUST = 0.5
# The most units one amount or cap may be, $9 billion: what a 64-bit integer holds. More is
# refused before anything is reserved (``require_countable``). A bill that is already past it is
# still recorded, and counts as this much, which leaves no room under any cap.
MOST = 9e18


def units(usd: float) -> int:
    """``usd`` in whole units, a part of one counted as one."""

    scaled = float(usd) * float(PER_USD)
    if math.isnan(scaled):
        return int(MOST)
    return math.ceil(min(scaled - min(scaled * DUST, MOST_DUST), MOST))


def require_countable(usd: float, what: str) -> None:
    """Raise ``ValueError`` for a finite amount past what the units hold."""

    if math.isfinite(usd) and usd * PER_USD > MOST:
        raise ValueError(
            f"{what} of ${usd:,.2f} is more than Keel can count (${MOST / PER_USD:,.0f}), so "
            "nothing was reserved. Pass a smaller amount."
        )


def cap_units(cap: float) -> int:
    """A finite cap in whole units, cut down. ``ValueError`` for one too large to count."""

    require_countable(float(cap), "a cap")
    scaled = float(cap) * float(PER_USD)
    return math.floor(scaled + min(abs(scaled) * DUST, MOST_DUST))


class Spent(float):
    """A sum of spend: the dollars, to print, and the exact ``units`` a cap is checked with."""

    units: int

    def __new__(cls, whole: int) -> Spent:
        made = super().__new__(cls, whole / PER_USD)
        made.units = whole
        return made
