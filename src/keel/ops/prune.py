"""Delete the rows of runs that finished long ago (``keel runs prune``).

A store only grows: every run leaves checkpoints, spans, spend rows and events, and nothing
else removes them. ``prune_runs`` deletes every row of a finished run older than a cutoff. A
run and the runs below it go together or not at all, so no child is left pointing at a parent
that is gone and no run-tree cap loses part of its sum.

A run is left alone unless its status is one of the chosen finished ones, the mark that
finished it is older than the cutoff, and nothing about it is live: no lease or hold with time
left, no queued ``keel serve`` job. Each batch checks that again inside the transaction that
deletes, which holds the store's write lock, so a run that starts again meanwhile is skipped.

Spend caps stay correct. The account cap, a provider cap and a tenant cap are sums over the
whole ledger, so deleting a run's spend rows would lower them and let later runs spend past
the cap. Before a run's rows go, the dollars that count toward those sums are added to kept
rows, one per provider, tenant and UTC day the charges settled in, under the reserved run id
``keel|pruned`` (or ``keel|pruned|TENANT``, with a tenant mark so the tenant's sum finds it).
Each kept row is stamped with the start of its day, so a cap with a window (``Cap(per=)``)
counts pruned spend in the window it was charged in. The sums read the same after a prune as
before. The roll-up rows are not runs and no listing shows them.

Each pruned run id keeps a tombstone, ``keel|gone|RUN`` with its tenant and when it was pruned,
and a tenant run keeps its tenant mark. A call that outlived the cutoff and is billed late
under the old run id therefore still counts toward its tenant, and a start of that run id is
refused with ``RunPruned``. Tombstones are small and are kept: no prune removes them.

This is maintenance, not runtime work: on Postgres run it as the migrator, the role that may
delete from every table. The writer may delete only where a running step must.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Final

from keel._checks import as_utc, require_text
from keel._money import usd
from keel._units import Spent, units
from keel.ops.actions import open_existing
from keel.ops.readmodel import all_run_ids
from keel.runtime.control import RunView, done_fence_key, view_run
from keel.runtime.keys import QUEUED_HEAD, RESERVED_RUN_HEAD, pruned_key
from keel.runtime.loop_limits import tools_head
from keel.spend.caps import TENANT_HEAD, tenant_key
from keel.spend.ledger import HOLD_PROVIDER, subtree_sql
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.events import Event, EventLog
from keel.store.patience import rerun
from keel.store.types import Conn, Row

# The statuses a prune may remove. A waiting, queued, running or interrupted run can go on.
PRUNABLE: Final = ("done", "failed", "cancelled", "denied")

# The run id of the kept spend rows. ``|`` keeps it apart from a run's own keys, and
# ``check_run_id`` refuses a run id that starts with ``keel|``.
ROLLUP_RUN: Final = "keel|pruned"
# The entity of the audit event. Not a run, so no prune removes it.
AUDIT_ENTITY: Final = "keel|prune"

# Runs deleted in one transaction. The store's write lock is free between batches.
BATCH_RUNS: Final = 100
# Run ids listed in the audit event; the counts cover every run.
_LISTED: Final = 1000

_DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*([smhdw])")
_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}

# Deleted in this order. ``idempotency`` is last so the marks that say a run is finished are
# the last of it to go.
_TABLES: Final = ("events", "spans", "spend", "run_parent", "run_fence", "idempotency")


# How many run ids a dry run prints. ``PruneResult.runs`` has them all.
_NAMED: Final = 50


@dataclass
class PruneResult:
    """What a prune removed, or with ``dry_run`` what it would remove.

    ``runs`` are the run ids, each tree together. ``rows`` counts deleted rows by table.
    ``rolled_up_usd`` is the spend moved into the kept totals. ``skipped`` counts the runs
    left alone, by reason.
    """

    cutoff: datetime
    statuses: tuple[str, ...]
    dry_run: bool
    runs: list[str] = field(default_factory=list)
    trees: int = 0
    rows: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_TABLES, 0))
    rolled_up_usd: float = 0.0
    skipped: dict[str, int] = field(default_factory=dict)

    def lines(self) -> list[str]:
        """The report ``keel runs prune`` prints."""

        verb = "would prune" if self.dry_run else "pruned"
        out = [
            f"{verb} {len(self.runs)} runs in {self.trees} trees that finished before "
            f"{self.cutoff.isoformat()} ({', '.join(self.statuses)})"
        ]
        if self.dry_run and self.runs:
            more = len(self.runs) - _NAMED
            out.append(
                f"  runs: {', '.join(self.runs[:_NAMED])}"
                + (f" and {more} more" if more > 0 else "")
            )
        out += [f"  {table} {self.rows[table]} rows" for table in _TABLES]
        out.append(f"  {usd(self.rolled_up_usd)} of spend kept in the pruned-runs totals")
        for reason in sorted(self.skipped):
            out.append(f"left {self.skipped[reason]} runs: {reason}")
        if self.dry_run:
            out.append("dry run: nothing was deleted")
        return out


def parse_duration(text: str) -> timedelta:
    """``30d``, ``12h``, ``45m``, ``90s`` or ``2w`` as a length of time.

    Raises:
        ValueError: Anything else, or a length of zero.
    """

    found = _DURATION.fullmatch(text.strip().lower()) if isinstance(text, str) else None
    if found is None or float(found.group(1)) <= 0:
        raise ValueError(
            f"{text!r} is not a duration. Use a number and a unit: 30d, 12h, 45m, 90s or 2w."
        )
    return timedelta(seconds=float(found.group(1)) * _SECONDS[found.group(2)])


def prune_runs(
    store: str | os.PathLike[str],
    *,
    older_than: timedelta,
    statuses: tuple[str, ...] | list[str] = PRUNABLE,
    dry_run: bool = False,
    limit: int | None = None,
    by: str = "keel runs prune",
    now: datetime | None = None,
    schema: str | None = None,
) -> PruneResult:
    """Delete every row of the finished runs whose last mark is older than ``older_than``.

    A run is deleted with every run below it, and only when each of them has a status in
    ``statuses``, finished before the cutoff, and holds nothing live. ``limit`` is the most
    runs to delete in this call; a tree is never split, so one larger than what is left of
    the limit waits for a call with a higher one. Deletes run in batches of ``BATCH_RUNS``
    runs, one transaction each, so workers write between them. A call that is stopped has
    deleted whole trees only, and the next call goes on.

    The spend that counts toward the account, provider and tenant caps is kept in roll-up
    rows, so those caps read the same afterwards. After a prune ``run_status`` reads the run
    as unknown. Its tombstone stays: a late bill for it still counts toward its tenant, and
    starting the same run id again raises ``RunPruned``. Tombstones are never removed.

    One ``prune`` event under the entity ``keel|prune`` records who pruned, the cutoff, the
    row counts and the run ids (the first 1,000). ``dry_run`` deletes nothing, writes no
    event and returns what a real call would remove now.

    Args:
        now: The time the cutoff counts back from. Default: the store's clock. Whether a
            lease is live is always judged by the wall clock.

    Raises:
        ValueError: ``older_than`` is not positive, ``limit`` is negative, or a status is
            not one of ``PRUNABLE``.
        UnknownStore: ``store`` is a SQLite path with no file.
        SchemaMismatch: The store is not at this catalog version.
    """

    if not isinstance(older_than, timedelta) or older_than <= timedelta(0):
        raise ValueError("older_than must be a positive length of time")
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or more")
    wanted = tuple(dict.fromkeys(status.strip() for status in statuses))
    unknown = [status for status in wanted if status not in PRUNABLE]
    if unknown or not wanted:
        raise ValueError(
            f"status {unknown[0] if unknown else ''!r} cannot be pruned. "
            f"Choose from {', '.join(PRUNABLE)}."
        )
    who = require_text(by, "by")
    with open_existing(store, schema) as db:
        moment = now or db.clock()
        result = PruneResult(cutoff=moment - older_than, statuses=wanted, dry_run=dry_run)
        left = limit
        batch: list[_Tree] = []
        try:
            for tree in _trees(db):
                if left == 0:
                    break
                reason = _refusal(_Read(db), tree, result)
                if reason is None and left is not None and len(tree.runs) > left:
                    reason = "the run tree is larger than what is left of --limit"
                if reason is not None:
                    _skip(result, reason, len(tree.runs))
                    continue
                if left is not None:
                    left -= len(tree.runs)
                batch.append(tree)
                if sum(len(held.runs) for held in batch) >= BATCH_RUNS:
                    _remove(db, batch, result)
                    batch = []
            _remove(db, batch, result)
        finally:
            if result.runs and not dry_run:
                _record(db, result, who)
    return result


@dataclass(frozen=True)
class _Tree:
    """A root run and every run below it, the root included."""

    root: str
    runs: list[str]


@dataclass(frozen=True)
class _Read:
    """Reads for the checks: through the open transaction when there is one."""

    db: Store
    conn: Conn | None = None

    def rows(self, sql: str, params: tuple[object, ...]) -> list[Row]:
        if self.conn is not None:
            return list(self.conn.execute(sql, params).fetchall())
        return self.db.fetchall(sql, params)

    def view(self, run: str) -> RunView:
        return view_run(self.db, run, conn=self.conn)


def _skip(result: PruneResult, reason: str, runs: int) -> None:
    result.skipped[reason] = result.skipped.get(reason, 0) + runs


def _trees(db: Store) -> list[_Tree]:
    """Every run in the store, grouped with the runs above and below it, roots in order."""

    parent = {
        str(row["run_id"]): str(row["parent_run_id"])
        for row in db.fetchall("SELECT run_id, parent_run_id FROM run_parent")
    }
    runs = {run for run in all_run_ids(db) if not run.startswith(RESERVED_RUN_HEAD)}
    runs.update(parent)
    runs.update(parent.values())

    def root(run: str) -> str:
        seen = {run}
        while run in parent and parent[run] not in seen:
            run = parent[run]
            seen.add(run)
        return run

    grouped: dict[str, list[str]] = {}
    for run in sorted(runs):
        grouped.setdefault(root(run), []).append(run)
    return [_Tree(top, grouped[top]) for top in sorted(grouped)]


def _refusal(read: _Read, tree: _Tree, result: PruneResult) -> str | None:
    """Why this tree stays, or None when every run in it can go. Reads only."""

    below = read.rows(subtree_sql() + "SELECT run_id FROM subtree", (tree.root,))
    if {str(row["run_id"]) for row in below} != set(tree.runs):
        return "its run tree changed while it was read"
    wall = datetime.now(UTC)
    for run in tree.runs:
        reason = _run_refusal(read, run, result, wall)
        if reason is not None:
            return reason if len(tree.runs) == 1 else f"{reason}, in a run of its tree"
    return None


def _run_refusal(read: _Read, run: str, result: PruneResult, wall: datetime) -> str | None:
    view = read.view(run)
    if view.status not in result.statuses:
        return f"status is {view.status or 'unknown'}"
    if view.marked_at is None:
        return "no time recorded for when it finished"
    if view.marked_at >= result.cutoff:
        return "finished after the cutoff"
    marks = read.rows(
        f"SELECT lease_expires_at AS at FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(f"{run}:"),
    )
    for mark in marks:
        at = as_utc(mark["at"])
        if at is not None and at > wall:
            return "a lease or a deadline has time left"
    holds = read.rows(
        "SELECT lease_expires_at AS at FROM spend WHERE run_id = ? AND status = 'reserved' "
        "AND lease_expires_at IS NOT NULL",
        (run,),
    )
    for hold in holds:
        try:
            live = float(hold["at"]) > wall.timestamp()
        except (TypeError, ValueError):
            live = True
        if live:
            return "a spend hold has time left"
    if read.rows("SELECT 1 AS found FROM idempotency WHERE key = ?", (QUEUED_HEAD + run,)):
        return "a keel serve job is queued"
    return None


def _tenant_of(read: _Read, run: str) -> str:
    """The run's tenant, ``""`` for none, from its own marks with point lookups.

    The ``{run}:task`` mark names the tenant, and the tenant mark confirms it. Only a run with
    no task mark (started before task marks were stored) falls back to reading the tenant
    marks, and only its own.
    """

    task = read.rows("SELECT result FROM idempotency WHERE key = ?", (f"{run}:task",))
    if task:
        try:
            named = json.loads(str(task[0]["result"] or "{}")).get("tenant")
        except (ValueError, AttributeError):
            named = None
        if not isinstance(named, str) or not named:
            return ""
        found = read.rows(
            "SELECT 1 AS found FROM idempotency WHERE key = ?", (tenant_key(named, run),)
        )
        return named if found else ""
    tail = "|" + run
    rows = read.rows(f"SELECT key FROM idempotency WHERE {KEY_STARTS}", prefix_range(TENANT_HEAD))
    for row in rows:
        key = str(row["key"])
        if key.endswith(tail):
            return key[len(TENANT_HEAD) : -len(tail)]
    return ""


def _where(run: str) -> dict[str, tuple[str, tuple[object, ...]]]:
    """For each table, the condition that matches this run's rows and nothing else.

    The run's tenant mark is not among them: it stays with the tombstone, so a late bill for
    the run still counts toward its tenant.
    """

    # The run's own rows, and the rows that count its tool calls (``tools_head``).
    own = f"({KEY_STARTS} OR {KEY_STARTS})"
    return {
        "events": ("entity = ?", (run,)),
        "spans": ("trace_id = ?", (run,)),
        "spend": ("run_id = ?", (run,)),
        "run_parent": ("run_id = ?", (run,)),
        "run_fence": ("run_id IN (?, ?)", (run, done_fence_key(run))),
        "idempotency": (own, (*prefix_range(f"{run}:"), *prefix_range(tools_head(run)))),
    }


@rerun
def _remove(db: Store, batch: list[_Tree], result: PruneResult) -> None:
    """Delete one batch of trees in one transaction, or count its rows for a dry run.

    The result takes the batch only once its transaction has committed, so a batch that
    fails and rolls back is not reported as removed.
    """

    if not batch:
        return
    runs: list[str] = []
    rows = dict.fromkeys(_TABLES, 0)
    moved = 0.0
    skipped: list[tuple[str, int]] = []
    if result.dry_run:
        read = _Read(db)
        for tree in batch:
            for run in tree.runs:
                moved += sum(part.cost for part in _counted(read, run, ""))
                for table, (where, params) in _where(run).items():
                    counted = read.rows(f"SELECT COUNT(*) AS n FROM {table} WHERE {where}", params)
                    rows[table] += int(counted[0]["n"])
            runs += tree.runs
        kept = len(batch)
    else:
        kept = 0
        with db.transaction() as conn:
            read = _Read(db, conn)
            at = _now(db)
            for tree in batch:
                # The transaction holds the write lock, so what is true now stays true until
                # the rows are gone.
                reason = _refusal(read, tree, result)
                if reason is not None:
                    skipped.append((reason, len(tree.runs)))
                    continue
                for run in tree.runs:
                    tenant = _tenant_of(read, run)
                    moved += _roll_up(db, conn, run, tenant)
                    for table, (where, params) in _where(run).items():
                        done = conn.execute(f"DELETE FROM {table} WHERE {where}", params)
                        rows[table] += max(int(done.rowcount), 0)
                    _bury(conn, run, tenant, at)
                runs += tree.runs
                kept += 1
    result.runs += runs
    result.trees += kept
    result.rolled_up_usd += moved
    for table, count in rows.items():
        result.rows[table] += count
    for reason, count in skipped:
        _skip(result, reason, count)


@dataclass(frozen=True)
class _Counted:
    """Part of a run's spend that counts toward a cap, kept as one roll-up row.

    ``status`` is ``settled``, with ``at`` the start of the UTC day the charges settled in, or
    ``reserved`` for reservations with no lease, which count in every window.
    """

    provider: str
    status: str
    at: str
    tokens_in: int
    tokens_out: int
    cost: Spent


def _counted(read: _Read, run: str, now: str) -> list[_Counted]:
    """This run's spend that counts toward a cap, by provider and by the UTC day it settled.

    What counts is what ``SpendLedger`` sums for a cap: settled rows and reservations with no
    lease. A reservation whose lease ran out does not count there, and a prunable run has no
    live one. Holds are not spend. Charges are kept apart by the day they settled in, so a
    daily or monthly cap counts them in their own window after the prune, as before it. A
    reservation with no lease counts in every window, and its part is stamped ``now``.
    """

    rows = read.rows(
        "SELECT provider, status, at, cost_usd, input_tokens, output_tokens FROM spend "
        "WHERE run_id = ? AND provider <> ? AND status NOT IN ('released', 'abandoned') "
        "AND NOT (status = 'reserved' AND lease_expires_at IS NOT NULL)",
        (run, HOLD_PROVIDER),
    )
    parts: dict[tuple[str, str, str], list[int]] = {}
    for row in rows:
        status = str(row["status"])
        at = now if status == "reserved" else _day_of(row["at"])
        part = parts.setdefault((str(row["provider"]), status, at), [0, 0, 0])
        part[0] += int(row["input_tokens"] or 0)
        part[1] += int(row["output_tokens"] or 0)
        part[2] += units(float(row["cost_usd"] or 0.0))
    return [
        _Counted(provider, status, at, tokens_in, tokens_out, Spent(cost))
        for (provider, status, at), (tokens_in, tokens_out, cost) in sorted(parts.items())
    ]


# A settled row whose time does not parse counts in every window, before the prune
# (``keel.store.dialect.utc_time``) and after it.
_NO_DAY: Final = datetime(9999, 12, 31, tzinfo=UTC)


def _now(db: Store) -> str:
    """The store's clock as every time is stored: ISO text in UTC."""

    stamp = as_utc(db.clock().isoformat())
    assert stamp is not None
    return stamp.astimezone(UTC).isoformat()


def _day_of(raw: object) -> str:
    """The start of the UTC day ``raw``, an ISO time, falls in, as ISO text."""

    stamp = as_utc(raw) or _NO_DAY
    day = stamp.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return day.isoformat()


def _bury(conn: Conn, run: str, tenant: str, at: str) -> None:
    """Keep the run id's tombstone: its tenant, and when it was pruned."""

    key = pruned_key(run)
    conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
    conn.execute(
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES (?, '', 'completed', ?, ?)",
        (key, json.dumps({"kind": "pruned", "tenant": tenant, "pruned_at": at}), at),
    )


def _roll_up(db: Store, conn: Conn, run: str, tenant: str) -> float:
    """Add this run's counted spend to the kept rows, and return the dollars moved.

    One kept row per provider and UTC day the charges settled in, stamped with the start of
    that day, so a cap with a window counts pruned spend in the window it was charged in and
    a later prune never moves it into today's. Reservations with no lease go to a kept
    reservation per provider, which counts in every window as they did.
    """

    kept = f"{ROLLUP_RUN}|{tenant}" if tenant else ROLLUP_RUN
    moved = 0.0
    now = _now(db)
    for part in _counted(_Read(db, conn), run, now):
        if not part.cost.units and not part.tokens_in and not part.tokens_out:
            continue
        moved += part.cost
        if part.status == "reserved":
            found = conn.execute(
                "SELECT id, cost_usd FROM spend "
                "WHERE run_id = ? AND provider = ? AND status = 'reserved' "
                "AND lease_expires_at IS NULL ORDER BY id LIMIT 1",
                (kept, part.provider),
            ).fetchone()
        else:
            found = conn.execute(
                "SELECT id, cost_usd FROM spend "
                "WHERE run_id = ? AND provider = ? AND status = 'settled' "
                "AND at = ? ORDER BY id LIMIT 1",
                (kept, part.provider, part.at),
            ).fetchone()
        if found is None:
            conn.execute(
                "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
                "cost_usd, status) VALUES (?, ?, ?, 'pruned runs', ?, ?, ?, ?)",
                (
                    part.at,
                    kept,
                    part.provider,
                    part.tokens_in,
                    part.tokens_out,
                    float(part.cost),
                    part.status,
                ),
            )
        else:
            # Added in whole units, as the caps count: a sum of floats would drift.
            total = Spent(units(found["cost_usd"]) + part.cost.units)
            conn.execute(
                "UPDATE spend SET input_tokens = input_tokens + ?, "
                "output_tokens = output_tokens + ?, cost_usd = ? WHERE id = ?",
                (part.tokens_in, part.tokens_out, float(total), found["id"]),
            )
    if tenant and moved:
        key = tenant_key(tenant, kept)
        if conn.execute("SELECT 1 FROM idempotency WHERE key = ?", (key,)).fetchone() is None:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, '', 'completed', ?, ?)",
                (key, json.dumps({"kind": "tenant", "tenant": tenant}), now),
            )
    return moved


def _record(db: Store, result: PruneResult, by: str) -> None:
    now = db.clock()
    body = {
        "action": "prune",
        "by": by,
        "at": now.isoformat(),
        "cutoff": result.cutoff.isoformat(),
        "statuses": list(result.statuses),
        "runs": len(result.runs),
        "trees": result.trees,
        "rows": result.rows,
        "rolled_up_usd": result.rolled_up_usd,
        "run_ids": result.runs[:_LISTED],
        "run_ids_complete": len(result.runs) <= _LISTED,
    }
    EventLog(db).append(
        Event(
            event_id=f"{AUDIT_ENTITY}:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
            entity=AUDIT_ENTITY,
            field="prune",
            value=json.dumps(body),
            effective_at=now,
            recorded_at=now,
            source="operator",
        )
    )
