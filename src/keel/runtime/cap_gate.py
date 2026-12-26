"""Ask, reading only, whether a run a spend cap stopped would get past that cap now.

A run whose call did not fit a cap reads ``failed`` with a stored ``BudgetExceeded``. Starting
it again while the cap has not moved only fails again. ``tick`` therefore starts such a run
under ``probing``: ``run()`` then calls ``check_cap_moved`` before it opens the attempt, which
repeats the refused check against today's caps and today's spend. While the call still does
not fit it raises ``StillOverCap`` and nothing is claimed, charged or written.

The amount is the one the refused reservation asked for. A run stores its refusal as fields
on the failed mark (``BudgetExceeded.refusal``: the cap's kind and window, what it had
counted, the amount and the cap), and the gate reads those, not the message. A stop with no
amount, such as a provider's
bill that passed a cap, is let through once every cap has room again. A provider cap is not
known to a run, so a run one stopped is left for a person to start.

A wrapped loop or an SDK agent has no ``run()``: its task function passes its caps to the
wrapper on each start. The wrapper's block calls ``check_cap_moved`` as it opens, with the
caps it was given, so the same check holds before anything is recorded. When the
call fits only because a cap is now larger than the one that refused it, the run goes on and
``Probe.note`` says so, for ``tick`` to print: a run is never continued under a larger cap
without a word.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from keel._units import Spent, cap_units
from keel.errors import BudgetExceeded
from keel.runtime.control import FailedView, cap_needs, stopped_by_cap, view_run
from keel.runtime.status import expired_reservation
from keel.runtime.stored_refusal import to_go_on, with_stored
from keel.spend.caps import (
    TENANT_HEAD,
    cap_parts,
    cap_window,
    exceeds_cap,
    refused_for,
    usd,
    window_params,
    window_since,
    window_words,
)
from keel.spend.ledger import HOLD_PROVIDER, subtree_sql
from keel.store.dialect import KEY_STARTS, counted_since, is_postgres, prefix_range, units_sql
from keel.store.idempotency import COMPLETED, completed_result
from keel.store.readonly import ReadStore, open_readonly


@dataclass
class Probe:
    """One start ``tick`` makes under the gate.

    ``refused`` is why the start was refused, ``""`` when it was not. ``note`` is set when
    the run goes on only because a cap is now larger than the one that stopped it. ``passed``
    is True once the caps were checked and had room.
    """

    run_id: str
    refused: str = ""
    note: str = ""
    passed: bool = False


_NOTHING = "Nothing was started or charged."
# What ``tick`` says instead when a block inside a tool checks the caps again.
_INSIDE = "The code before this check ran again, and the call was not made."
_UNSEEN = (
    " Code inside a tool sets that cap, and tick does not see it change there: raise it, then "
    "start the run yourself."
)

# The start ``tick`` is making under the gate, or None.
_PROBED: ContextVar[Probe | None] = ContextVar("keel_cap_probe", default=None)


class StillOverCap(BudgetExceeded):
    """The cap that stopped the run still has no room for its next call. Nothing was changed."""

    _keel_gate = True


def stopped_by_provider_cap(failed: FailedView | None) -> bool:
    """Whether a cap stop came from a provider cap, which ``tick`` cannot check or continue."""

    if not stopped_by_cap(failed) or failed is None:
        return False
    refused = failed.get("cap")
    return refused is not None and refused.get("kind") == "provider"


def refused_amount(failed: FailedView) -> float | None:
    """What the refused call asked for, or None when the stop names no amount."""

    refused = failed.get("cap")
    amount = refused.get("amount") if refused is not None else None
    return float(amount) if isinstance(amount, int | float) else None


@contextmanager
def probing(run_id: str) -> Iterator[Probe]:
    """Have a start of ``run_id`` in this block check the caps before it opens the attempt."""

    probe = Probe(run_id)
    token = _PROBED.set(probe)
    try:
        yield probe
    finally:
        _PROBED.reset(token)


def unchecked(run_id: str) -> bool:
    """True while ``tick`` is starting ``run_id`` and nothing has checked its caps yet."""

    probe = _PROBED.get()
    return probe is not None and probe.run_id == run_id and not probe.passed


def check_cap_moved(
    store: str,
    run_id: str,
    *,
    run_cap: float | None,
    tenant: str,
    tenant_cap: float | None,
    account_cap: float | None,
    schema: str | None = None,
    ledger: str | None = None,
    outside: bool = False,
) -> None:
    """Raise ``StillOverCap`` when ``tick`` is probing ``run_id`` and its cap check still fails.

    The caps are the ones this start holds the run to: a ``run()`` start's, or the ones a
    task function passed to a wrapped loop's or an SDK agent's wrapper. Does nothing for any
    other start, or when the run is no longer stopped by a cap. ``ledger`` is the second
    database the run's model calls are charged in, if any (``Policy.ledger``). ``outside`` is
    True for a tool outside a block, which knows only the cap the run was last given.
    """

    probe = _PROBED.get()
    if probe is None or probe.run_id != run_id:
        return
    try:
        _check(
            probe,
            (store, schema),
            tenant=tenant.strip(),
            run_cap=run_cap,
            tenant_cap=tenant_cap,
            account_cap=account_cap,
            ledger=ledger,
            outside=outside,
        )
        probe.passed = True
    except StillOverCap as refused:
        # A tool this start is inside of must not keep it as its own failure.
        refused_for(refused, store, schema, run_id)
        raise


def _check(
    probe: Probe,
    where: tuple[str, str | None],
    *,
    tenant: str,
    run_cap: float | None,
    tenant_cap: float | None,
    account_cap: float | None,
    ledger: str | None,
    outside: bool,
) -> None:
    store, schema = where
    run_id = probe.run_id
    with contextlib.ExitStack() as opened:
        reader = spend = opened.enter_context(open_readonly(store, schema=schema))
        failed = with_stored(reader, run_id, view_run(reader, run_id).failed)
        if not stopped_by_cap(failed):
            return
        assert failed is not None
        if to_go_on(failed["message"]):
            probe.refused = f"{failed['message']} Nothing was started."
            raise StillOverCap(probe.refused)
        if stopped_by_provider_cap(failed):
            probe.refused = (
                f"run {run_id} was stopped by a provider cap, which tick cannot check. "
                "Nothing was started. Start it yourself once the cap has room."
            )
            raise StillOverCap(probe.refused)
        amount, needs = refused_amount(failed), cap_needs(reader, run_id)
        refused = failed.get("cap") or {}
        in_step = failed["step"] is not None  # A ``run()`` has no cap for a tool outside it.
        no_cap = refused.get("kind") == "run" and refused.get("limit") is None
        said = _INSIDE if probe.passed else _NOTHING
        if needs.get("inside") and not probe.passed:
            probe.refused = f"{failed['message']}. {_NOTHING}{_UNSEEN}"
            raise StillOverCap(probe.refused)
        if no_cap and (in_step or run_cap is None):
            probe.refused = f"{failed['message']} {said}"
            probe.refused += _UNSEEN if in_step or outside else ""
            raise StillOverCap(probe.refused)
        stores = [reader]
        if ledger:
            # The model calls are held there, also when a tool, charged in the run's own store,
            # was the one refused.
            stores.append(opened.enter_context(open_readonly(ledger, schema=schema)))
        if needs.get("apart"):
            spend = stores[-1]
        if not probe.passed and any(_is_held(one, run_id) for one in stores):
            probe.refused = (
                f"a call of run {run_id} is held by another process, or by one that stopped "
                f"less than a lease ago. {_NOTHING} The next tick after the lease ends goes on."
            )
            raise StillOverCap(probe.refused)
        beside = sum(
            cost for key, cost in needs.get("held") or () if _held_again(reader, spend, key)
        )
        if needs.get("own"):
            # The cap is in the code of a tool, which tick has not run: only its last value is
            # known, and the run's cap does not raise it.
            run_cap = min(math.inf if run_cap is None else run_cap, float(refused["limit"] or 0))
        caps: tuple[tuple[str, float | None, Callable[[str | None], Spent]], ...] = (
            ("the account", account_cap, lambda since: _account_spend(spend, since)),
            (f"run {run_id}", run_cap, lambda _since: _run_spend(spend, run_id)),
            (
                f"tenant {tenant}",
                tenant_cap if tenant else None,
                lambda since: _tenant_spend(spend, tenant, since),
            ),
        )
        for holder, held, spent_of in caps:
            if held is None:
                continue
            # A cap with a window counts only that window's rows: a daily cap has room again
            # after midnight UTC.
            for cap in cap_parts(held):
                spent = spent_of(window_since(cap))
                # With no amount to go by, any room at all lets the run try its call.
                full = exceeds_cap(spent, (amount or 0) + beside, cap) or (
                    amount is None and _is_full(spent, cap)
                )
                if full:
                    asks = f" plus {usd(amount)}" if amount is not None else ""
                    if beside:
                        asks += f" plus {usd(beside)} that its other calls hold meanwhile"
                    words = window_words(cap)
                    probe.refused = (
                        f"run {run_id} is still stopped by a spend cap: {holder} has spent "
                        f"{usd(spent)}{asks} against a cap of {usd(float(cap))}{words}. "
                        f"{said} Raise the cap where the task sets it, or start the run "
                        "again yourself."
                    )
                    if (outside or needs.get("own")) and holder == f"run {run_id}":
                        probe.refused += _UNSEEN
                    raise StillOverCap(probe.refused, holder=holder, cap=usd(float(cap)) + words)
        probe.note = _raised_note(
            run_id, failed, {"run": run_cap, "tenant": tenant_cap, "account": account_cap}
        )


def _held_again(reader: ReadStore, spend: ReadStore, key: str) -> bool:
    """Whether a start holds the reservation of step ``key`` again before the refused call.

    Not once the call has finished: it was charged, or its outcome is stored. Nor while the
    row still stands: it counts as spent until its lease runs out, and after that it was the
    hold of a process that died, which gives room.
    """

    last = "SELECT status FROM spend WHERE step_key = ? ORDER BY id DESC LIMIT 1"
    row = spend.fetchone(last, (key,))
    if row is not None and row["status"] != "released":
        return False
    return completed_result(reader.fetchone(COMPLETED, (key,))) is None


def _is_held(reader: ReadStore, run_id: str) -> bool:
    """Whether a call of the run holds its step now, as one that was cancelled beside the refused
    one does until its lease ends. A start before that calls the tool around it for nothing."""

    expired, clock = expired_reservation("?")
    row = reader.fetchone(
        "SELECT 1 AS held FROM spend WHERE run_id = ? AND status = 'reserved' "
        f"AND lease_expires_at IS NOT NULL AND NOT ({expired}) LIMIT 1",
        (run_id, *clock),
    )
    return row is not None


def _is_full(spent: Spent, cap: float) -> bool:
    return math.isfinite(cap) and spent.units >= cap_units(cap)


def _raised_note(run_id: str, failed: FailedView, now: dict[str, float | None]) -> str:
    """Say so when the cap that stopped the run is larger now, or gone; ``""`` otherwise."""

    refused = failed.get("cap") or {}
    kind, limit = refused.get("kind"), refused.get("limit")
    if kind not in now or not isinstance(limit, int | float):
        return ""
    window = str(refused.get("window") or "lifetime")
    held = now[kind]
    which = "a run" if kind == "run" else f"the {kind}"
    if held is None:
        return (
            f"run {run_id} goes on with no {kind} cap; it was stopped under "
            f"{which} cap of {usd(float(limit))}."
        )
    same = [float(c) for c in cap_parts(held) if cap_window(c) == window]
    if same and min(same) > float(limit):
        return (
            f"run {run_id} goes on under {which} cap of {usd(min(same))}, raised from the "
            f"{usd(float(limit))} it was stopped under."
        )
    return ""


def _sum(
    reader: ReadStore,
    where: str = "",
    params: tuple[object, ...] = (),
    *,
    head: str = "",
    head_params: tuple[object, ...] = (),
) -> Spent:
    """Reserved plus settled dollars of the rows ``where`` picks, as ``SpendLedger`` sums them.

    A released row and a reservation whose lease ran out are not counted. ``head`` is a
    ``WITH`` clause the statement starts with.
    """

    expired, clock = expired_reservation("?")
    row = reader.fetchone(
        f"{head}SELECT COALESCE(SUM({units_sql('cost_usd', is_postgres(reader.path))}), 0) AS n "
        "FROM spend "
        "WHERE status NOT IN ('released', 'abandoned') "
        f"AND NOT ({expired}) AND provider <> ?{where}",
        (*head_params, *clock, HOLD_PROVIDER, *params),
    )
    return Spent(int(row["n"]) if row is not None else 0)


def _account_spend(reader: ReadStore, since: str | None = None) -> Spent:
    return _sum(reader, *_since(reader, since))


def _since(reader: ReadStore, since: str | None) -> tuple[str, tuple[object, ...]]:
    """The rows a cap window from ``since`` counts, as ``SpendLedger`` counts them."""

    if since is None:
        return "", ()
    return " AND " + counted_since(is_postgres(reader.path)), window_params(since)


def _run_spend(reader: ReadStore, run_id: str) -> Spent:
    """What the run's cap is checked against: its root run and every run below that."""

    row = reader.fetchone(
        "WITH RECURSIVE above(run_id) AS (SELECT CAST(? AS TEXT) UNION "
        "SELECT p.parent_run_id FROM run_parent AS p JOIN above AS a ON p.run_id = a.run_id "
        "WHERE p.parent_run_id <> '') "
        "SELECT a.run_id FROM above AS a WHERE NOT EXISTS (SELECT 1 FROM run_parent AS p "
        "WHERE p.run_id = a.run_id AND p.parent_run_id <> '')",
        (run_id,),
    )
    root = run_id if row is None else str(row["run_id"])
    return _sum(
        reader,
        " AND run_id IN (SELECT run_id FROM subtree)",
        head=subtree_sql("?"),
        head_params=(root,),
    )


def _tenant_spend(reader: ReadStore, tenant: str, since: str | None = None) -> Spent:
    head = TENANT_HEAD + tenant + "|"
    extra, extra_params = _since(reader, since)
    return _sum(
        reader,
        f" AND run_id IN (SELECT substr(key, ?) FROM idempotency WHERE {KEY_STARTS}){extra}",
        (len(head) + 1, *prefix_range(head), *extra_params),
    )
