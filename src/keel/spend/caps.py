"""The caps a reservation is checked against, and the names a refusal gives them.

The account and spend caps come from the policy or the environment; a tenant's cap is bound on the
context for one run. ``naming_caps`` picks the names a ``BudgetExceeded`` message uses, so a
refusal inside ``run()`` says ``spend_cap`` and one from the environment says
``KEEL_SPEND_CAP``.
"""

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from keel._clock import utcnow
from keel._money import usd as usd
from keel.errors import BudgetExceeded

Window = Literal["lifetime", "day", "month"]
WINDOWS: tuple[Window, ...] = ("lifetime", "day", "month")


class Cap(float):
    """A cap in dollars that counts spend over a window: ``Cap(5.00, per="day")``.

    ``per`` is ``"lifetime"`` (the default: everything ever charged counts), ``"day"`` (what
    was charged since midnight UTC) or ``"month"`` (since the first of the month, UTC). A
    ``Cap`` is a ``float``, so it goes wherever a cap in dollars goes:
    ``Policy(tenant_caps={"north": Cap(5.00, per="day")})`` or ``Policy(account_cap=Cap(200,
    per="month"))``. A live reservation counts in every window while it is live, whenever it
    was made, so money in flight across midnight is never missed. A charge counts in the
    window it settled in, a late bill and a reservation claimed back after a crash included.
    A reservation with no lease (a loose call's, ``SpendGuard.authorize``'s) counts in every
    window for an hour after it was made (``UNLEASED_HOLD``), then in the window it was made
    in, so one a crash left behind never fills later windows. Raises ``ValueError`` for
    another ``per``.

    ``tightest`` joins caps of different windows into one ``Cap`` that carries the others on
    ``also``; a copy or a pickle keeps them.
    """

    per: Window

    def __new__(cls, usd: float, per: str = "lifetime") -> "Cap":
        if per not in WINDOWS:
            raise ValueError(
                f"per={per!r} is not a cap window. Use per='day' or per='month' (UTC), or leave "
                "it out for a cap on all spend."
            )
        made = super().__new__(cls, usd)
        made.per = per
        return made

    def __repr__(self) -> str:
        return f"Cap({float(self)!r}, per={self.per!r})"

    __str__ = float.__repr__

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuilt, (float(self), self.per, tuple(getattr(self, "also", ()))))


def _rebuilt(usd: float, per: str, also: tuple[float, ...] = ()) -> Cap:
    """A ``Cap`` as ``__reduce__`` stored it, with the caps ``tightest`` joined to it."""

    made = Cap(usd, per)
    if also:
        made.also = tuple(also)  # type: ignore[attr-defined]
    return made


def cap_window(cap: object) -> Window:
    """The window ``cap`` counts spend over: a ``Cap``'s ``per``, else ``"lifetime"``."""

    per = getattr(cap, "per", "lifetime")
    return per if per in WINDOWS else "lifetime"


def window_start(per: str, now: datetime | None = None) -> datetime | None:
    """When the current ``per`` window began, in UTC, or None for ``"lifetime"``."""

    if per not in ("day", "month"):
        return None
    moment = (now or utcnow()).astimezone(UTC)
    start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.replace(day=1) if per == "month" else start


def window_since(cap: object, now: datetime | None = None) -> str | None:
    """The ``at`` a spend row must be at or after to count against ``cap``, or None."""

    start = window_start(cap_window(cap), now)
    return None if start is None else start.isoformat()


# How long a reservation with no lease counts as money in flight in every cap window. One a
# loose call or ``SpendGuard.authorize`` made has no lease, and a crash leaves it reserved for
# good. Past this it counts in a window as a charge made when it was reserved: in the window
# it was made in, and in lifetime caps, as before, until it is settled or released
# (``release_hold``). No model call takes this long.
UNLEASED_HOLD = timedelta(hours=1)


def window_params(since: str, now: datetime | None = None) -> tuple[str, str]:
    """The parameters of ``counted_since`` for a window from ``since``: when a reservation
    with no lease must have been made to count as in flight, then ``since``."""

    return ((now or utcnow()).astimezone(UTC) - UNLEASED_HOLD).isoformat(), since


def stuck_since(now: datetime | None = None) -> str:
    """A reservation with no lease made before this is stuck: its call is long over, and it
    holds lifetime cap room until it is settled or released."""

    return ((now or utcnow()).astimezone(UTC) - UNLEASED_HOLD).isoformat()


def no_window(value: object, name: str, error: type[Exception] = ValueError) -> None:
    """Refuse a ``Cap`` with a window where the window would be ignored.

    A run's ``spend_cap``, a ``durable_tool(spend_cap=)``, a wrapper's ``spend_cap`` and a
    provider cap count everything ever charged: a run or a call has no day of its own. Only
    ``account_cap`` and tenant caps keep a window. Raises ``error`` naming ``name``.
    """

    per = cap_window(value)
    if per != "lifetime":
        raise error(
            f"{name} is Cap(..., per={per!r}), but {name} has no window: it counts everything "
            "ever charged, so the window would be ignored. Pass a number of dollars. A cap "
            "per day or per month works on account_cap and on tenant caps "
            "(Policy(tenant_caps=...))."
        )


def window_words(cap: object) -> str:
    """``" a day (UTC)"`` for a daily cap, ``" a month (UTC)"``, or ``""`` for a lifetime one."""

    per = cap_window(cap)
    return "" if per == "lifetime" else f" a {per} (UTC)"


def tightest(caps: Iterable[float]) -> float | None:
    """The cap to hold a spender to from several: the smallest for each window.

    One window gives the smallest cap, a ``Cap`` when it has a window. Caps of different
    windows all hold, so the smallest comes back with the others on ``also``: a daily cap
    under a larger lifetime cap still stops at the lifetime cap.
    """

    best: dict[str, float] = {}
    for given in caps:
        # An already joined cap gives each of its parts; the part is kept without ``also``.
        joined = bool(getattr(given, "also", ()))
        for cap in cap_parts(given):
            if joined:
                cap = Cap(float(cap), cap_window(cap))
            per = cap_window(cap)
            if per not in best or float(cap) < float(best[per]):
                best[per] = cap
    if not best:
        return None
    ordered = sorted(best.values(), key=float)
    if len(ordered) == 1:
        return ordered[0]
    first = ordered[0]
    return _rebuilt(float(first), cap_window(first), tuple(ordered[1:]))


def cap_parts(cap: float) -> tuple[float, ...]:
    """Every cap ``tightest`` joined into ``cap``, ``cap`` first."""

    return (cap, *getattr(cap, "also", ()))


# Float dust, not overage: ``0.1 + 0.07 + 0.04378`` must not exceed ``0.21378``.
_DUST = 1e-9


def provider_cap_name(provider: str) -> str:
    if provider.strip().lower() == "openai":
        return "KEEL_OPENAI_CAP"
    return f"provider_caps.{provider}"


def exceeds_cap(spent: float, added: float, cap: float) -> bool:
    """``+inf`` is unlimited; ``NaN``, ``-inf`` and unparsable values are over the cap."""

    try:
        cap_value = float(cap)
        total = float(spent) + float(added)
    except (TypeError, ValueError):
        return True
    if math.isnan(cap_value) or math.isnan(total) or cap_value == float("-inf"):
        return True
    if cap_value == float("inf"):
        return False
    return (total - cap_value) > _DUST


# (tenant id, cap; a ``Cap`` keeps its window): when set, ``reserve_within`` and claims of
# expired rows check the tenant's spend across all its runs.
_TENANT_CAP: ContextVar[tuple[str, float] | None] = ContextVar("keel_tenant_cap", default=None)


TENANT_HEAD = "keel|tenant|"


def tenant_key(tenant_id: str, run_id: str) -> str:
    """The idempotency key that says ``run_id`` belongs to ``tenant_id``."""

    return TENANT_HEAD + tenant_id + "|" + run_id


def bind_tenant_cap(tenant_id: str, cap: float | None) -> Token[tuple[str, float] | None]:
    """Cap every reservation on this context at the tenant's total spend.

    ``None`` clears it, so a nested run for an uncapped tenant is not held to the outer tenant.
    """

    return _TENANT_CAP.set(None if cap is None else (tenant_id, _kept(cap)))


def _kept(cap: float) -> float:
    """``cap`` as a cap check reads it: a ``Cap`` keeps its window, anything else a float."""

    return cap if isinstance(cap, Cap) else float(cap)


def bound_tenant_cap() -> tuple[str, float] | None:
    return _TENANT_CAP.get()


def reset_tenant_cap(token: Token[tuple[str, float] | None]) -> None:
    _TENANT_CAP.reset(token)


# Where the account and spend caps came from, as a BudgetExceeded message names them.
ENV_CAP_NAMES = ("KEEL_ACCOUNT_CAP", "KEEL_SPEND_CAP")


APP_CAP_NAMES = ("account_cap", "spend_cap")


_CAP_NAMES: ContextVar[tuple[str, str] | None] = ContextVar("keel_cap_names", default=None)


@contextmanager
def naming_caps(names: tuple[str, str], *, outer_wins: bool = False) -> Iterator[None]:
    """Name the account and spend caps in refusals raised on this context.

    With ``outer_wins`` an enclosing ``naming_caps`` keeps its names: a ``wrap`` inside a
    ``run()`` step is still capped by that run's ``spend_cap`` and ``account_cap``.
    """

    if outer_wins and _CAP_NAMES.get() is not None:
        yield
        return
    token = _CAP_NAMES.set(names)
    try:
        yield
    finally:
        _CAP_NAMES.reset(token)


def cap_name(index: int) -> str:
    names = _CAP_NAMES.get() or ("the account cap", "the spend cap")
    return names[index]


def billed_past_cap(
    billed: float,
    provider_error: BaseException,
    refused: BudgetExceeded,
    *,
    estimate: bool = False,
) -> BudgetExceeded:
    """The error for a provider's bill on a failed call that the ledger kept past a cap.

    The message says what happened and which cap the total passed. It names the provider
    error's type and status, never its text, which can quote a credential. With ``estimate``
    the amount is Keel's estimate for a call that may have been billed (it was sent, then
    failed without saying what it cost), and the message says so.
    """

    status = getattr(provider_error, "status", None)
    what = type(provider_error).__name__
    if isinstance(status, int) and not isinstance(status, bool):
        what += f", HTTP {status}"
    passed = (
        f"{refused.holder} is now over {refused.cap}"
        if refused.holder and refused.cap
        else str(refused)
    )
    return BudgetExceeded(
        (
            f"Keel's estimate of {usd(billed)} was charged for a failed call that may have "
            f"been billed ({what}); {passed}"
            if estimate
            else f"the provider billed {usd(billed)} for a failed call ({what}); {passed}"
        ),
        holder=refused.holder,
        cap=refused.cap,
        provider_error=provider_error,
        kind=refused.kind,
        window=refused.window,
        spent=refused.spent,
        # The bill already happened: no call is waiting for room.
        amount=None,
        limit=refused.limit,
    )
