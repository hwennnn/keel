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

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from keel._units import Spent, cap_units
from keel.errors import BudgetExceeded
from keel.runtime.control import FailedView, stopped_by_cap, view_run
from keel.runtime.status import expired_reservation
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
from keel.store.readonly import ReadStore, open_readonly


@dataclass
class Probe:
    """One start ``tick`` makes under the gate.

    ``refused`` is why the start was refused, ``""`` when it was not. ``note`` is set when
    the run goes on only because a cap is now larger than the one that stopped it.
    """

    run_id: str
    refused: str = ""
    note: str = ""


# The start ``tick`` is making under the gate, or None.
_PROBED: ContextVar[Probe | None] = ContextVar("keel_cap_probe", default=None)


class StillOverCap(BudgetExceeded):
    """The cap that stopped the run still has no room for its next call. Nothing was changed."""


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


def check_cap_moved(
    store: str,
    run_id: str,
    *,
    run_cap: float | None,
    tenant: str,
    tenant_cap: float | None,
    account_cap: float | None,
    schema: str | None = None,
) -> None:
    """Raise ``StillOverCap`` when ``tick`` is probing ``run_id`` and its cap check still fails.

    The caps are the ones this start holds the run to: a ``run()`` start's, or the ones a
    task function passed to a wrapped loop's or an SDK agent's wrapper. Does nothing for any
    other start, or when the run is no longer stopped by a cap.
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
        )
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
) -> None:
    store, schema = where
    run_id = probe.run_id
    with open_readonly(store, schema=schema) as reader:
        failed = view_run(reader, run_id).failed
        if not stopped_by_cap(failed):
            return
        assert failed is not None
        if stopped_by_provider_cap(failed):
            probe.refused = (
                f"run {run_id} was stopped by a provider cap, which tick cannot check. "
                "Nothing was started. Start it yourself once the cap has room."
            )
            raise StillOverCap(probe.refused)
        amount = refused_amount(failed)
        caps: tuple[tuple[str, float | None, Callable[[str | None], Spent]], ...] = (
            ("the account", account_cap, lambda since: _account_spend(reader, since)),
            (f"run {run_id}", run_cap, lambda _since: _run_spend(reader, run_id)),
            (
                f"tenant {tenant}",
                tenant_cap if tenant else None,
                lambda since: _tenant_spend(reader, tenant, since),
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
                full = (
                    exceeds_cap(spent, amount, cap) if amount is not None else _is_full(spent, cap)
                )
                if full:
                    needs = f" plus {usd(amount)}" if amount is not None else ""
                    words = window_words(cap)
                    probe.refused = (
                        f"run {run_id} is still stopped by a spend cap: {holder} has spent "
                        f"{usd(spent)}{needs} against a cap of {usd(float(cap))}{words}. "
                        "Nothing was started or charged. Raise the cap where the task sets "
                        "it, or start the run again yourself."
                    )
                    raise StillOverCap(probe.refused, holder=holder, cap=usd(float(cap)) + words)
        probe.note = _raised_note(
            run_id, failed, {"run": run_cap, "tenant": tenant_cap, "account": account_cap}
        )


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
