"""The caps a reservation is checked against, and the names a refusal gives them.

The spend cap comes from the policy or the environment; a tenant's cap is bound on the
context for one run. An account cap carries where it was given (``CapSource``), so a refusal
names it and says how to change it; ``keel.spend.guard.account_cap_for`` is the one rule that
picks it. ``naming_caps`` picks the names a ``BudgetExceeded`` message uses, so a
refusal inside ``run()`` says ``spend_cap`` and one from the environment says
``KEEL_SPEND_CAP``.
"""

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, NamedTuple, TypeVar

from keel._clock import utcnow
from keel._money import usd as usd
from keel._units import MOST, PER_USD, Spent, cap_units, units
from keel.errors import BudgetExceeded, LeaseHeld
from keel.store.identity import StoreName

Window = Literal["lifetime", "day", "month"]
WINDOWS: tuple[Window, ...] = ("lifetime", "day", "month")


class CapSource(NamedTuple):
    """Where an account cap was given: what a refusal calls it, and how to change it."""

    kind: Literal["default", "environment", "policy", "argument"]
    name: str
    change: str


FROM_DEFAULT = CapSource(
    "default",
    "the built-in account cap",
    "To set your own, set KEEL_ACCOUNT_CAP, account_cap in the policy or account_cap= to the "
    "dollars all the runs in this store may ever spend, or pass Cap(dollars, per='day') for a "
    "cap per day",
)
FROM_ENV = CapSource(
    "environment", "KEEL_ACCOUNT_CAP", "set in the environment: change KEEL_ACCOUNT_CAP there"
)
FROM_POLICY_FILE = CapSource(
    "policy", "account_cap", "from the KEEL_POLICY file: change account_cap there"
)
FROM_POLICY = CapSource("policy", "account_cap", "from the policy: change its account_cap")
FROM_ARGUMENT = CapSource("argument", "account_cap", "passed as account_cap=: change it there")
FROM_SERVER = CapSource(
    "argument",
    "account_cap",
    "given to the command or server that started the run: change its --account-cap",
)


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
    # Where an account cap was given, None for a cap that has not been through
    # ``account_cap_for``.
    source: CapSource | None = None

    def __new__(cls, usd: float, per: str = "lifetime") -> "Cap":
        if per not in WINDOWS:
            raise ValueError(
                f"per={per!r} is not a cap window. Use per='day' or per='month' (UTC), or leave "
                "it out for a cap on all spend."
            )
        made = super().__new__(cls, usd)
        made.per = per
        return made

    @property
    def usd(self) -> float:
        """The cap in dollars: ``float(cap)``, under the name the constructor takes it by."""

        return float(self)

    def __repr__(self) -> str:
        return f"Cap({float(self)!r}, per={self.per!r})"

    __str__ = float.__repr__

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuilt, (float(self), self.per, tuple(getattr(self, "also", ())), self.source))


def _rebuilt(
    usd: float, per: str, also: tuple[float, ...] = (), source: CapSource | None = None
) -> Cap:
    """A ``Cap`` as ``__reduce__`` stored it, with the caps ``tightest`` joined to it."""

    made = Cap(usd, per)
    made.source = source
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


def window_end(per: str, now: datetime | None = None) -> datetime | None:
    """When the current ``per`` window ends and the next begins, in UTC, or None for
    ``"lifetime"``."""

    start = window_start(per, now)
    if start is None:
        return None
    # The longest day and month, then back to the start of the one that is in.
    return window_start(per, start + timedelta(days=31 if per == "month" else 1))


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
    with no lease must have been made to count as in flight, then ``since``. Both are whole
    seconds, as ``utc_time`` compares."""

    held = (now or utcnow()).astimezone(UTC) - UNLEASED_HOLD
    return held.replace(microsecond=0).isoformat(), since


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
                cap = _rebuilt(float(cap), cap_window(cap), (), cap_source(cap))
            per = cap_window(cap)
            if per not in best or float(cap) < float(best[per]):
                best[per] = cap
    if not best:
        return None
    ordered = sorted(best.values(), key=float)
    if len(ordered) == 1:
        return ordered[0]
    first = ordered[0]
    return _rebuilt(float(first), cap_window(first), tuple(ordered[1:]), cap_source(first))


def cap_source(cap: object) -> CapSource | None:
    """Where ``cap`` was given, or None when it does not say."""

    return getattr(cap, "source", None)


def given_by(cap: float, source: CapSource) -> tuple[float, ...]:
    """Each part of ``cap`` marked with ``source``; a part that already says where it was
    given keeps that."""

    return tuple(
        _rebuilt(float(part), cap_window(part), (), cap_source(part) or source)
        for part in cap_parts(cap)
    )


def cap_parts(cap: float) -> tuple[float, ...]:
    """Every cap ``tightest`` joined into ``cap``, ``cap`` first."""

    return (cap, *getattr(cap, "also", ()))


def provider_cap_name(provider: str) -> str:
    if provider.strip().lower() == "openai":
        return "KEEL_OPENAI_CAP"
    return f"provider_caps.{provider}"


def exceeds_cap(spent: float, added: float, cap: float) -> bool:
    """True when ``added`` does not fit under ``cap``, in whole units (``keel._units``): an
    exact fit passes, and nothing over it does.

    ``+inf`` is unlimited; ``NaN``, ``-inf`` and unparsable values are over the cap, and so is
    an amount too large to count. A cap too large to count raises ``ValueError``.
    """

    try:
        limit, before, amount = float(cap), float(spent), float(added)
    except (TypeError, ValueError):
        return True
    if math.isnan(limit) or math.isnan(before) or math.isnan(amount) or limit == -math.inf:
        return True
    if limit == math.inf:
        return False
    most = cap_units(limit)
    if amount * PER_USD > MOST:
        return True
    counted = spent.units if isinstance(spent, Spent) else units(before)
    return counted + units(amount) > most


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


# The account caps of the run or command around this context, each with the store it is for: a
# ``run(account_cap=)`` holds the wrapped loops and priced tools inside its steps, and
# ``keel serve --account-cap`` every task it starts.
_ACCOUNT_CAPS: ContextVar[tuple[tuple[StoreName, float], ...]] = ContextVar(
    "keel_account_caps", default=()
)


@contextmanager
def holding_account_cap(
    store: object, schema: str | None, cap: float | None, source: CapSource
) -> Iterator[None]:
    """Hold every spender on ``store`` in the block to ``cap`` too; None adds nothing.

    The cap is on the database, not on how it is named (``StoreName``).

    A cap that is only the built-in default adds nothing: whoever spends in the block falls
    back to it alone, unless a cap was given there.
    """

    parts = () if cap is None else given_by(cap, source)
    where = StoreName.of(store, schema)
    kept = tuple((where, part) for part in parts if cap_source(part) != FROM_DEFAULT)
    token = _ACCOUNT_CAPS.set((*_ACCOUNT_CAPS.get(), *kept))
    try:
        yield
    finally:
        _ACCOUNT_CAPS.reset(token)


def held_account_caps(store: object, schema: str | None) -> tuple[float, ...]:
    """The caps ``holding_account_cap`` holds ``store`` to on this context."""

    bound = _ACCOUNT_CAPS.get()
    if not bound:
        return ()
    where = StoreName.of(store, schema)
    return tuple(cap for held, cap in bound if held.same(where))


# What a BudgetExceeded message calls the account and spend caps. An account cap that says
# where it was given (``CapSource``) goes by that name instead.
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


def account_cap_said(cap: float) -> tuple[str, str]:
    """What a refusal calls the account cap ``cap``, and what it adds: where the cap was given
    and how to change it."""

    source = cap_source(cap)
    if source is None:
        return cap_name(0), ""
    if source != FROM_DEFAULT:
        return source.name, f" ({source.change})"
    per = cap_window(cap)
    ends = window_end(per)
    each = "" if ends is None else f" per {per}"
    resets = "" if ends is None else f"It resets at {ends:%Y-%m-%d %H:%M} UTC. "
    said = f"no account cap is set, so the built-in one holds. {resets}{source.change}"
    return source.name, f"{each} ({said})"


_Stop = TypeVar("_Stop", bound=BudgetExceeded | LeaseHeld)


@dataclass(frozen=True)
class _RefusedCall:
    """The store and the run of the call a cap refused."""

    where: StoreName
    run_id: str


def refused_for(refused: _Stop, store: object, schema: str | None, run_id: str) -> _Stop:
    """Note on ``refused`` that Keel refused a call of ``run_id`` in ``store``, or found it
    held; return it."""

    refused._keel_refused = _RefusedCall(StoreName.of(store, schema), run_id)
    return refused


def is_run_stop(exc: BaseException, store: object, schema: str | None, run_id: str) -> bool:
    """True when ``exc`` is Keel's own refusal of a call of ``run_id`` in ``store``: a cap had no
    room for it, or another call still holds its step.

    False for a ``BudgetExceeded`` the user's code made, for another run's or another store's,
    and for a stored one a replay raises again: none carries ``refused_for``'s note for this run.
    """

    call = exc._keel_refused if isinstance(exc, BudgetExceeded | LeaseHeld) else None
    return (
        isinstance(call, _RefusedCall)
        and call.run_id == run_id
        and call.where.same(StoreName.of(store, schema))
    )


def inner_cap(exc: BaseException, cap: float | None) -> None:
    """Note on a refusal that leaves a tool's function whether code inside it gave the cap.

    ``cap`` is the run's, which ``tick`` reads before it calls the function. It never sees a
    lower one that a call inside was given (its ``spend_cap=``, or a block of its own).
    """

    if isinstance(exc, BudgetExceeded) and exc.kind == "run" and exc.limit is not None:
        exc._keel_own = exc._keel_own or exc.limit < (math.inf if cap is None else cap)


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
    passed_cap = BudgetExceeded(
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
    passed_cap._keel_refused = refused._keel_refused
    passed_cap._keel_held = refused._keel_held
    return passed_cap
