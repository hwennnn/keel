"""A spend file that outlives the process.

The path comes from ``KEEL_LEDGER_PATH``, defaulting to ``keel_spend.sqlite`` in
the working directory so a smoke run still leaves a receipt.

A reservation is written before the HTTP call and counts against the caps at once. Settling
replaces the estimate with the provider's token counts; releasing a failed call zeros it. A crash
between reservation and response leaves the estimate in place, spending the cap early rather
than forgetting the call.

``reserve_within`` reads the totals and inserts the row in one ``BEGIN IMMEDIATE`` transaction,
so a second caller waits for the first commit and sees its row instead of both passing the cap.
``settle``, ``release`` and their variants go through ``SpendLedger._transition``, one guarded
``UPDATE``; a reservation that replaces a row, and the takeover paths, run their own.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from keel._clock import epoch, utcnow
from keel._money import usd_over_cap
from keel._scope import local_table
from keel._units import Spent, require_countable
from keel.errors import BudgetExceeded, KeelError
from keel.errors import HoldLost as HoldLost
from keel.spend.caps import (
    TENANT_HEAD,
    account_cap_said,
    bound_tenant_cap,
    cap_name,
    cap_parts,
    cap_window,
    exceeds_cap,
    provider_cap_name,
    refused_for,
    usd,
    window_params,
    window_since,
    window_words,
)
from keel.spend.hold_beat import Hold, HoldBeat, HoldBeats
from keel.store.catalog import migrate_conn, totals_state
from keel.store.db import open_mode, refuse_missing
from keel.store.dialect import (
    KEY_STARTS,
    counted_since,
    is_postgres,
    prefix_range,
    redact_dsn,
    refuse_keyword_dsn,
    units_sql,
)
from keel.store.forks import StoreLock, keep_copied, refuse_fork_locked, working
from keel.store.idempotency import COMPLETED, WriteGuard, completed_result
from keel.store.names import (
    SqliteConnection,
    bind_sqlite,
    connect_sqlite,
    reopen_sqlite,
    resolve_schema,
    rollback,
    take_connection,
)
from keel.store.owned import OwnsConnection
from keel.store.patience import busy_wait_ms, rerun, store_wait
from keel.store.renewal import RENEW_MARGIN, lock_busy, lock_deadline, lock_wait_until
from keel.store.types import Conn, Cursor, Row
from keel.telemetry import hooks as telemetry

if TYPE_CHECKING:
    from keel.policy import Policy
    from keel.store.db import Store

    # psycopg is an optional extra, so the Postgres module is imported only when a URL asks.
    from keel.store.pgconn import PgConnection


def _unique_step(err: BaseException) -> bool:
    text = str(err).lower()
    return "unique" in text or "duplicate" in text


def _migrate_mode(policy: Policy | None) -> str:
    """``open_store``'s mode for ``policy``, refused here when the policy does not allow it."""

    mode = open_mode(policy)
    if policy is not None:
        policy.require_migrate(mode)
    return mode


class StepHeld(KeelError, RuntimeError):
    """This step already has a live reservation."""

    retryable = True


# A durable tool with no ``cost=`` still needs one live owner, so it takes a zero-cost row on the
# spend lease columns. Every spend total skips this provider.
HOLD_PROVIDER = "hold"
# A reservation an operator released by hand (``release_stuck_hold``). It counts toward no cap
# and no total, as ``released`` does, but its call may still answer: a settle that finds it
# records the charge anyway, marked ``late_billed``, and from then on it counts.
ABANDONED = "abandoned"
# How often a loose call's reservation (no step, so no lease) is marked as still live while
# its call runs, so it is never listed as stuck and counts in every cap window meanwhile.
LOOSE_RENEW_SECONDS = 600.0
# The longest a loose call's reservation is marked live, from its reservation. A call still
# running then is taken as hung: its reservation is renewed no more, counts as a stuck hold an
# hour after its last renewal (``UNLEASED_HOLD``), and ``keel runs release-hold`` takes it. So
# no loose reservation stays out of an operator's reach for more than about five hours.
LOOSE_MAX_SECONDS = 4 * 3600.0


@dataclass(frozen=True)
class SpendRow:
    """One ledger line; ``status`` is reserved, settled, released, or abandoned (released by an
    operator, ``release_stuck_hold``).

    ``late_billed`` marks a call that returned after its owner token was lost (an empty
    ``step_key`` is not that mark).
    """

    id: int
    run_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    status: str
    step_key: str | None = None
    late_billed: bool = False
    claims: int = 0


class Reserved(NamedTuple):
    """A step's reserved row, as ``SpendLedger.reserved`` reads it."""

    id: int
    provider: str
    cost_usd: float
    lease_expires_at: object


# (store path, run id) -> {owner token: fence} for holds this task took.
_HELD_HOLDS: ContextVar[dict[tuple[str, str], dict[str, int]] | None] = ContextVar(
    "keel_held_holds", default=None
)
_HELD_STAMP: ContextVar[object | None] = ContextVar("keel_held_holds_stamp", default=None)


# The tail of the key a provider's bill for a failed call is written under.
BILLED_TAIL = "#billed"


def billed_key(step_key: str | None) -> str | None:
    """The key of a provider's bill for a failed call made under ``step_key``.

    The step's try is charged for it, and ``step_charged`` still reads only the step's own
    key, so the bill does not pass for the step's paid reply. None without a step.
    """

    return step_key + BILLED_TAIL if step_key else None


# The tail of the key Keel's own estimate for a failed try is written under: a try that was
# sent and may have been billed, and did not say what it cost. It ends in ``BILLED_TAIL``, so it
# counts wherever a bill does; ``void_billed_charge`` voids only a row under this tail.
ESTIMATE_TAIL = "#est" + BILLED_TAIL


def estimate_key(step_key: str | None, row_id: int) -> str:
    """The key of Keel's estimate for a failed try of the call reserved on ``row_id``.

    Under the call's step, ``{step}#est#billed``; a call with no step (``SpendGuard.authorized``)
    is named by its reservation, ``loose:{row_id}#est#billed``. A provider's
    reported bill keeps ``billed_key``, so the two are told apart.
    """

    return (step_key or f"loose:{row_id}") + ESTIMATE_TAIL


def late_key(step_key: str) -> str:
    """The key of a late bill for a call that ran after another worker took ``step_key``'s row.

    The step's try is charged for it, and ``step_charged`` still reads only the step's own key,
    so the row stays with the worker that took the step over.
    """

    return step_key + "#late"


@dataclass(frozen=True)
class LateBill:
    """A bill for a call that returned after its row was lost, inserted already settled."""

    run_id: str
    provider: str
    model: str
    step_key: str
    cost_usd: float
    input_tokens: int = 0
    output_tokens: int = 0

    def insert(self, conn: Conn) -> None:
        """Insert the bill on ``conn``, inside the caller's transaction."""

        conn.execute(
            "INSERT INTO spend("
            "at, run_id, provider, model, input_tokens, output_tokens, cost_usd, status, "
            "late_billed, step_key"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, 'settled', 1, ?)",
            (
                utcnow().isoformat(),
                self.run_id,
                self.provider,
                self.model,
                self.input_tokens,
                self.output_tokens,
                self.cost_usd,
                self.step_key,
            ),
        )


# Writes a late bill in the transaction that records the try of the run() step it belongs to,
# so no process can die between the two and leave a bill no try lists.
RecordLate = Callable[[LateBill], None]


def bill_late(ledger: SpendLedger, bill: LateBill, record: RecordLate | None) -> None:
    """Insert ``bill`` settled: with its step's try through ``record``, or alone on ``ledger``.

    Either way it is one commit, so a process that dies right after leaves nothing reserved.
    """

    if record is not None:
        record(bill)
        return
    ledger.reserve(
        run_id=bill.run_id,
        provider=bill.provider,
        model=bill.model,
        input_tokens=bill.input_tokens,
        output_tokens=bill.output_tokens,
        cost_usd=bill.cost_usd,
        late=True,
        step_key=bill.step_key,
    )


def held_holds(path: str, run_id: str) -> list[tuple[str, int]]:
    """``(owner_token, fence)`` pairs this task still owns for ``run_id``."""

    found = local_table(_HELD_HOLDS, _HELD_STAMP).get((str(path), run_id))
    if not found:
        return []
    return list(found.items())


def forget_holds(path: str, run_id: str) -> None:
    local_table(_HELD_HOLDS, _HELD_STAMP).pop((str(path), run_id), None)


def _remember_hold(path: str, run_id: str, token: str | None, fence: int) -> None:
    if not token:
        return
    table = local_table(_HELD_HOLDS, _HELD_STAMP)
    key = (str(path), run_id)
    owned = table.get(key)
    if owned is None:
        owned = {}
        table[key] = owned
    owned[token] = int(fence)


# Stores this process already said have no totals (``SpendLedger._say_slow``).
_SAID_SLOW: set[tuple[str, str | None]] = set()


@dataclass
class OldStop:
    """The cap stop an earlier start stored on a run's failed mark, as this start found it.

    The first reservation that fits the caps drops it. It names the exact row, so a refusal
    stored since stays. ``gone`` is True once that has been done. ``amount`` is what the refused
    call asked for, None when the stop names none or a provider's cap refused it.
    """

    key: str
    result: str
    at: str
    amount: float | None = None
    gone: bool = False


class ModelCall(NamedTuple):
    """A model call about to be made, as its reservation says it."""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    provider_cap: float | None = None


def subtree_sql(mark: str = "?") -> str:
    """A ``WITH`` clause naming ``subtree``: the run bound to ``mark`` and every run below it.

    ``UNION`` drops a run already listed, so a cycle of corrupt ``run_parent`` rows ends the
    recursion. Follow it with the statement that reads ``subtree``.
    """

    return (
        f"WITH RECURSIVE subtree(run_id) AS (SELECT CAST({mark} AS TEXT) UNION "
        "SELECT p.run_id FROM run_parent AS p JOIN subtree AS s ON p.parent_run_id = s.run_id) "
    )


def _and_fence(sql: str, params: list[object], fence: int | None) -> tuple[str, list[object]]:
    if fence is None:
        return sql, params
    return sql + " AND fence = ?", [*params, int(fence)]


class SpendLedger(OwnsConnection):
    """Spend file with one connection and one lock, shaped like ``Store``.

    A file path opens SQLite; a ``postgresql://`` URL opens the database ``Store`` uses, so
    workers share the ledger rows.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        schema: str | None = None,
        # A ``sqlite3`` or psycopg connection, or a function that returns one; psycopg is an
        # optional extra, so its type cannot be named here.
        connection: Any = None,
        clock: Callable[[], float] | None = None,
        policy: Policy | None = None,
    ) -> None:
        raw = path if isinstance(path, str) else str(path)
        self._lock = StoreLock(raw)
        # Loose reservations (no lease) whose call is running: one thread marks them live.
        self._loose = HoldBeat(
            self._renew_loose,
            LOOSE_RENEW_SECONDS * 3,
            name="keel-loose-renewal",
            ended=_loose_ended,
        )
        self._loose_held: dict[int, Hold] = {}
        # A forked child has no renewal threads and none of the parent's calls.
        self._beats = HoldBeats(
            self.renew_holds, also=(self._loose,), forked=self._loose_held.clear
        )
        # The hold beat's own connection and lock (``renew_holds``), opened on its
        # first renewal, and the process that opened it.
        self._beat_conn: SqliteConnection | PgConnection | None = None
        self._beat_pid = 0
        self._beat_lock = threading.Lock()
        self._own_beat_conn = False
        # The run's store, when its connection is the caller's (``renew_over``).
        self._over: Store | None = None
        self._conn: SqliteConnection | PgConnection
        self.schema: str | None
        # What this ledger knows of each row it holds reserved, dropped once the row is
        # settled or released (``_forget``): the fence it took the row at, the account, run
        # and provider cap the row was reserved under, and the rows whose lease ran out and
        # was renewed during a call, which no cap was asked for.
        self._fences: dict[int, int] = {}
        self._caps: dict[int, tuple[float | None, float | None, float | None]] = {}
        self._revived: set[int] = set()
        # Whether the store keeps spend totals (``_kept_totals``), read once.
        self._totals: bool | None = None
        # SQL for what one row counts toward a cap, in whole units (``keel._units``).
        self._units = units_sql("cost_usd", is_postgres(raw))
        self.policy = policy
        migrate = _migrate_mode(policy)
        # Tests pass an epoch-seconds callable; production uses the database clock so two
        # processes agree.
        self._clock = clock
        postgres = is_postgres(raw)
        factory, connection, owned = take_connection(connection)
        # A caller's own SQLite connection is the only one there is: its beats renew on it. On
        # Postgres that could store what the caller's code then undoes (``open_beside``).
        self._own_beat_conn = postgres or (owned and raw != ":memory:")
        if postgres:
            from keel.store.pgconn import open_postgres  # imports psycopg

            self.path = raw
            self._conn = open_postgres(
                raw,
                migrate=migrate,
                schema=resolve_schema(schema),
                connection=connection,
                owned=owned,
                factory=factory,
            )
            self.schema = self._conn.schema
            self._owns_open = owned
            if owned:
                self._lock.reopen_with(self._reopen)
            return
        refuse_keyword_dsn(raw)
        if connection is None:
            refuse_missing(raw, migrate, policy)
        self.path = raw
        refuse_fork_locked(raw)
        # Held while the catalog is read or created, so a fork meanwhile refuses this file in
        # the child (``keel.store.forks``).
        with self._lock:
            if connection is None:
                connection = connect_sqlite(self.path)
            try:
                self._conn = bind_sqlite(connection, owned=owned)
                self.schema = None
                # Wait on another connection's reserved lock instead of failing (the race test
                # opens one connection per thread).
                self._conn.execute(f"PRAGMA busy_timeout = {busy_wait_ms(5000)}")
                migrate_conn(self._conn, mode=migrate, postgres=False)
            except Exception:
                if owned:
                    connection.close()
                raise
        self._owns_open = owned
        if owned and raw != ":memory:":
            self._lock.reopen_with(self._reopen)

    def _reopen(self) -> None:
        """Open a connection of this process's own in a child forked from a quiet parent.

        The parent's fences go with its holds, which the child does not renew either.
        """

        self._fences, self._caps, self._revived = {}, {}, set()
        if isinstance(self._conn, SqliteConnection):
            copied = self._conn
            self._conn = reopen_sqlite(self.path)
            keep_copied(copied)
        else:
            self._conn.reopen()

    def __repr__(self) -> str:
        return f"SpendLedger({redact_dsn(self.path)!r})"

    def __enter__(self) -> SpendLedger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _close_connection(self) -> None:
        self._beats.stop()
        self._loose.stop(1.0)
        self._loose_held.clear()
        with self._beat_lock:
            beat_conn, self._beat_conn = self._beat_conn, None
            if beat_conn is not None and self._beat_pid == os.getpid():
                beat_conn.close()
        with self._lock:
            self._owns_open = False
            self._conn.close()

    def _require_write(self) -> None:
        if self.policy is not None:
            self.policy.require_write()

    def reserve(
        self,
        *,
        run_id: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        late: bool = False,
        settled: bool = False,
        step_key: str | None = None,
    ) -> int:
        """Insert a row with no cap check and return its id.

        A reader or migrator policy is refused before the insert. ``settled`` bills a call
        that already happened: the row is inserted settled, in the one statement, so a
        process that dies right after cannot leave it reserved with no lease, held for good.
        ``late`` is such a bill for a call that returned after its owner token was lost.
        ``step_key`` names the step the row is charged to.
        """

        self._require_write()
        settled = settled or late
        row = (run_id, provider, model, input_tokens, output_tokens, cost_usd)
        with self._lock:
            row_id = self._insert(row, "settled" if settled else "reserved", late, step_key)
        self._tell_reserved(
            row_id, run_id, provider, model, cost_usd, input_tokens, output_tokens, settled, late
        )
        return row_id

    def _insert(
        self,
        row: tuple[str, str, str, int, int, float],
        status: str,
        late: bool,
        step_key: str | None,
    ) -> int:
        """Insert ``(run_id, provider, model, input_tokens, output_tokens, cost_usd)`` and return
        its id. Caller holds the lock."""

        cursor = self._conn.execute(
            "INSERT INTO spend("
            "at, run_id, provider, model, input_tokens, output_tokens, cost_usd, status, "
            "late_billed, step_key"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (utcnow().isoformat(), *row, status, 1 if late else 0, step_key),
        )
        return _new_id(cursor)

    @rerun
    def release_billed(
        self,
        row_id: int,
        *,
        owner_token: str,
        run_id: str,
        provider: str,
        model: str,
        cost_usd: float,
        step_key: str | None,
    ) -> None:
        """Release a reserved row and bill what its call spent on a settled row under
        ``step_key``, in one transaction: no cap counts both, and no kill leaves one alone.

        A row ``owner_token`` no longer holds is another worker's and stays as it is. The call
        was made all the same, so it is billed.
        """

        self._require_write()
        self.stop_loose(row_id)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                billed = self._insert(
                    (run_id, provider, model, 0, 0, cost_usd), "settled", False, step_key
                )
                released = self._change(
                    row_id, cost=None, tokens=None, owner=owner_token, holds="drop"
                )
                self._conn.execute("COMMIT")
                if released:
                    self._forget(row_id)
            except BaseException:
                rollback(self._conn)
                raise
        self._tell_reserved(billed, run_id, provider, model, cost_usd, 0, 0, settled=True)

    @rerun
    def reserve_within(
        self,
        *,
        account_cap: float,
        spend_cap: float,
        run_id: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        provider_cap: float | None = None,
        step_key: str | None = None,
        owner_token: str | None = None,
        lease_seconds: float | None = None,
        refuse_settled: bool = False,
        settled: bool = False,
        unless_stored: bool = False,
        guard: WriteGuard | None = None,
        keep_alive: object = None,
        replacing: tuple[int, str] | None = None,
        old_stop: OldStop | None = None,
    ) -> int:
        """Insert a reservation only if the caps still have room. Every reservation goes here.

        Reads and insert share one ``BEGIN IMMEDIATE`` transaction, so a second connection
        blocks, then sums the row this one committed. ``provider_cap`` also caps rows of this
        ``provider``. A ``HOLD_PROVIDER`` row (a tool that does not spend) costs nothing and
        is checked against no cap: it only takes the step. ``settled`` bills a call that
        already happened, inserting the row settled. ``refuse_settled`` raises ``StepHeld``
        when the step has a settled charge, and ``unless_stored`` when its result is stored
        under ``step_key``: a row beside a stored result is taken for its charge, so none may
        be made there. ``replacing`` is ``(row_id, owner_token)`` of a
        claimed row with no outcome: it is released in the same transaction, so no other
        session can reserve the step between the two writes, and ``HoldLost`` is raised when
        that token no longer holds it. The insert carries ``guard`` in its own statement:
        when it does not hold, nothing is written and ``guard.refuse`` raises. ``keep_alive``
        is for a loose reservation (no step, no lease): an object the call holds while it
        runs, which ``keep_loose`` ties the reservation's renewal to. ``old_stop`` is dropped in
        the same transaction: the run got past the cap that stopped it.
        """

        self._require_write()
        if not settled:
            require_countable(cost_usd, "a reservation")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if replacing is not None:
                    released = self._conn.execute(
                        "UPDATE spend SET status = 'released' "
                        "WHERE id = ? AND owner_token = ? AND status = 'reserved'",
                        replacing,
                    )
                    if released.rowcount != 1:
                        raise HoldLost(replacing[0])
                if step_key and self._step_reserved(run_id, step_key):
                    # The unique index would reject the insert; say so before the cap check
                    # counts that row and reports a full cap.
                    raise StepHeld(step_key)
                if refuse_settled and self._step_settled(run_id, step_key):
                    raise StepHeld(step_key or "")
                if unless_stored:
                    done = self._conn.execute(COMPLETED, (step_key,)).fetchone()
                    if completed_result(done) is not None:
                        raise StepHeld(step_key or "")
                if provider != HOLD_PROVIDER:
                    self._check_caps(
                        run_id, provider, cost_usd, account_cap, spend_cap, provider_cap
                    )
                deadline_sql, deadline_params = _lease_deadline(
                    self.path, lease_seconds, self._now()
                )
                rows, guarded = _guarded_row(f"?, ?, ?, ?, ?, ?, ?, ?, ?, ?, {deadline_sql}", guard)
                try:
                    cursor = self._conn.execute(
                        "INSERT INTO spend("
                        "at, run_id, provider, model, input_tokens, output_tokens, "
                        "cost_usd, status, step_key, owner_token, lease_expires_at"
                        f") {rows}",
                        (
                            utcnow().isoformat(),
                            run_id,
                            provider,
                            model,
                            input_tokens,
                            output_tokens,
                            cost_usd,
                            "settled" if settled else "reserved",
                            step_key,
                            owner_token,
                            *deadline_params,
                            *guarded,
                        ),
                    )
                except Exception as err:
                    if _unique_step(err):
                        raise StepHeld(step_key or "") from err
                    raise
                if guard is not None and cursor.rowcount != 1:
                    guard.refuse()
                row_id = _new_id(cursor)
                _remember_hold(self.path, run_id, owner_token, 0)
                self._drop_stop(old_stop)
                self._conn.execute("COMMIT")
                if old_stop is not None:
                    old_stop.gone = True
                if replacing is not None:
                    self._forget(replacing[0])
                if not settled:
                    self._fences[row_id] = 0
                    self._caps[row_id] = account_cap, spend_cap, provider_cap
            except BaseException:
                rollback(self._conn)
                raise
        loose = not settled and step_key is None and owner_token is None and not lease_seconds
        if loose and keep_alive is not None:
            # No lease: this process marks it live while its call does.
            self.keep_loose(row_id, keep_alive)
        if provider != HOLD_PROVIDER:
            self._tell_reserved(
                row_id, run_id, provider, model, cost_usd, input_tokens, output_tokens, settled
            )
        return row_id

    def _drop_stop(self, stop: OldStop | None) -> None:
        """Delete ``stop``'s mark if it is still the one stored. Caller holds the lock."""

        if stop is not None and not stop.gone:
            self._conn.execute(
                "DELETE FROM idempotency WHERE key = ? AND result = ? AND lease_expires_at = ?",
                (stop.key, stop.result, stop.at),
            )

    def _check_caps(
        self,
        run_id: str,
        provider: str,
        cost_usd: float,
        account_cap: float,
        spend_cap: float,
        provider_cap: float | None,
    ) -> None:
        """Raise ``BudgetExceeded`` when ``cost_usd`` does not fit. Caller holds the lock."""

        with self._refusing(run_id):
            self._check_account(cost_usd, account_cap)
            root = self._root_id(run_id)
            self._check_run(root, self._sum_tree(root), cost_usd, spend_cap)
            self._check_tenant(cost_usd)
            self._check_provider(provider, cost_usd, provider_cap)

    @contextmanager
    def _refusing(self, run_id: str) -> Iterator[None]:
        """Note on a refusal raised in the block that the call was ``run_id``'s, and what the
        run's own calls held then. Caller holds the lock."""

        try:
            yield
        except BudgetExceeded as refused:
            refused_for(refused, self.path, self.schema, run_id)
            refused._keel_held = self._held_in_tree(self._root_id(run_id))
            raise

    def _check_provider(self, provider: str, cost_usd: float, provider_cap: float | None) -> None:
        if provider_cap is None:
            return
        scoped = self._sum(provider=provider)
        if exceeds_cap(scoped, cost_usd, provider_cap):
            shown = usd_over_cap(scoped, cost_usd, provider_cap)
            raise BudgetExceeded(
                f"{provider} spend {shown[0]} plus {shown[1]} exceeds "
                f"{provider_cap_name(provider)} {shown[2]}",
                holder=f"{provider} spend",
                cap=f"{provider_cap_name(provider)} ({usd(provider_cap)})",
                kind="provider",
                spent=scoped,
                amount=float(cost_usd),
                limit=float(provider_cap),
            )

    def _transition(
        self,
        row_id: int,
        *,
        cost: float | None,
        tokens: tuple[int, int] | None = None,
        owner: str | None = None,
        live: bool = False,
        left_behind: bool = False,
        late: bool | None = False,
        holds: str = "settle",
        was: str = "reserved",
        stored: str | None = None,
    ) -> bool:
        """Move one row out of ``was``: settled at ``cost``, or released (zeroed) when None.

        ``settle``, ``release`` and their variants are this one statement; True when it matched.
        ``owner`` must hold the row with this ledger's fence. ``left_behind`` matches a row a
        stored outcome left: one whose lease ran out, or one ``owner`` holds; a live row under
        another token is a call a second worker took over and is still making. ``live`` refuses
        a lease that ran out: the cap stopped counting it, so settling would charge twice.
        ``late`` True marks a late bill; None marks one once the lease ran out, since a
        reservation made meanwhile may have taken its room. ``holds`` is what a
        ``HOLD_PROVIDER`` row does: ``settle`` (a priced one becomes provider ``tool`` in the
        same update, so the charge cannot hide), ``skip``, or ``drop`` (deleted: a hold carries
        no charge). ``stored`` is a checkpoint key: the row moves only while a result is stored
        under it, read in the same statement.
        """

        self._require_write()
        with self._lock:
            changed = self._change(
                row_id,
                cost=cost,
                tokens=tokens,
                owner=owner,
                live=live,
                left_behind=left_behind,
                late=late,
                holds=holds,
                was=was,
                stored=stored,
            )
            if changed:
                self._forget(row_id)
        if changed and cost is not None:
            self._tell_settled(row_id, cost, *(tokens or (None, None)), late=late is True)
        return changed

    def _forget(self, row_id: int) -> None:
        """Drop what is remembered of a row that is no longer reserved. Caller holds the lock.

        Every statement that takes a fence also asks for a reserved row, so a row that was
        settled or released is refused without one.
        """

        self._fences.pop(row_id, None)
        self._caps.pop(row_id, None)
        self._revived.discard(row_id)

    def _change(
        self,
        row_id: int,
        *,
        cost: float | None,
        tokens: tuple[int, int] | None,
        owner: str | None,
        live: bool = False,
        left_behind: bool = False,
        late: bool | None = False,
        holds: str = "settle",
        was: str = "reserved",
        stored: str | None = None,
    ) -> bool:
        """``_transition``'s statement. Caller holds the lock."""

        due_sql, due_params = _lease_due(self.path, self._now())
        match = "id = ? AND status = ?"
        params: list[object] = [row_id, was]
        if left_behind:
            match += f" AND ({due_sql}" + ("" if owner is None else " OR owner_token = ?") + ")"
            params += [*due_params, *([] if owner is None else [owner])]
        elif owner is not None:
            match, params = _and_fence(
                match + " AND owner_token = ?", [*params, owner], self._fences.get(row_id)
            )
        if live:
            match += f" AND (lease_expires_at IS NULL OR NOT ({due_sql}))"
            params += due_params
        if stored is not None:
            match += " AND EXISTS (" + COMPLETED + " AND status = 'completed')"
            params.append(stored)
        values: list[object] = []
        if cost is None:
            sets = "cost_usd = 0, status = 'released'"
        else:
            sets = (
                "cost_usd = ?, status = 'settled', at = ?, "
                "provider = CASE WHEN provider = ? AND ? > 0 THEN 'tool' ELSE provider END"
            )
            values = [float(cost), _stamp(), HOLD_PROVIDER, float(cost)]
            if tokens is not None:
                sets += ", input_tokens = ?, output_tokens = ?"
                values += list(tokens)
            if late is True:
                sets += ", late_billed = 1"
            elif late is None:
                sets += (
                    ", late_billed = CASE WHEN lease_expires_at IS NOT NULL AND "
                    f"{due_sql} THEN 1 ELSE late_billed END"
                )
                values += due_params
        if holds == "drop":
            dropped = self._conn.execute(
                f"DELETE FROM spend WHERE provider = ? AND {match}", (HOLD_PROVIDER, *params)
            )
            if dropped.rowcount == 1:
                return True
        if holds != "settle":
            match += " AND provider <> ?"
            params.append(HOLD_PROVIDER)
        cursor = self._conn.execute(f"UPDATE spend SET {sets} WHERE {match}", (*values, *params))
        return cursor.rowcount == 1

    def finish(
        self,
        row_id: int,
        *,
        owner_token: str,
        lease_seconds: float,
        store: Callable[[Conn], bool],
        cost_usd: float | None,
        tokens: tuple[int, int] | None = None,
    ) -> bool:
        """Store a call's outcome and settle its row at ``cost_usd``, in one transaction.

        ``store`` writes the outcome on the connection it is given. It is Keel's own, since it
        may run twice (``rerun``), and returns False when the step has an outcome already: then
        nothing is written, and so is False here. None for ``cost_usd`` releases the row, for a
        failure, and a hold is deleted. ``HoldLost`` is raised, and nothing is written, when
        ``owner_token`` no longer holds the row: another worker's call is the step's then, and
        both the outcome and the row are its own to write.

        Only the row says whose the call is. A lease that ran out while nobody took the row
        over costs nothing, and a busy lock or a store that is away is waited for as long as
        the lease, or ``KEEL_STORE_WAIT_SECONDS`` when that is longer.
        """

        with _outlasting(lease_seconds):
            stored = self._finish(row_id, owner_token, store, cost_usd, tokens)
        if stored and cost_usd is not None:
            self._tell_settled(row_id, cost_usd, *(tokens or (None, None)))
        return stored

    @rerun
    def _finish(
        self,
        row_id: int,
        owner_token: str,
        store: Callable[[Conn], bool],
        cost_usd: float | None,
        tokens: tuple[int, int] | None,
    ) -> bool:
        self._require_write()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                holds = "settle" if cost_usd is not None else "drop"
                if not self._change(
                    row_id, cost=cost_usd, tokens=tokens, owner=owner_token, holds=holds
                ):
                    raise HoldLost(row_id)
                stored = store(self._conn)
                self._conn.execute("COMMIT" if stored else "ROLLBACK")
                if stored:
                    self._forget(row_id)
                return stored
            except BaseException:
                rollback(self._conn)
                raise

    @rerun
    def write_held(
        self, row_id: int, owner_token: str, lease_seconds: float, write: Callable[[Conn], object]
    ) -> None:
        """Renew the lease and run ``write``, Keel's own, in one transaction; ``HoldLost`` and
        nothing written when ``owner_token`` no longer holds the row.

        It is for the time between two attempts. A lease that ran out is left so: the renewal
        before the next attempt asks the caps first (``renew_hold``).
        """

        self._require_write()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if not self._renew(row_id, owner_token, lease_seconds, revive=False):
                    raise HoldLost(row_id)
                write(self._conn)
                self._conn.execute("COMMIT")
            except BaseException:
                rollback(self._conn)
                raise

    def settle(
        self,
        row_id: int,
        *,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        owner_token: str | None = None,
    ) -> None:
        """Replace the estimate with the provider's usage, while the lease is live.

        With ``owner_token``, a row this caller lost raises ``HoldLost`` instead of being
        cleared. Without one, a row an operator released while its call ran (``abandoned``)
        is settled anyway, marked late: the call answered and was paid for.
        """

        self.stop_loose(row_id)
        tokens = (input_tokens, output_tokens)
        if self._transition(row_id, cost=cost_usd, tokens=tokens, owner=owner_token, live=True):
            return
        if owner_token is not None:
            raise HoldLost(row_id)
        self._transition(row_id, cost=cost_usd, tokens=tokens, late=True, was=ABANDONED)

    def settle_late(
        self,
        row_id: int,
        *,
        cost_usd: float,
        owner_token: str,
        tokens: tuple[int, int] | None = None,
    ) -> bool:
        """Settle a reserved row as late-billed, even past its lease; False when ``owner_token``
        and this ledger's fence no longer hold it.

        A row ``owner_token`` settled already is billed, and stays as it is. Holds are left
        alone. ``tokens`` left as None keeps the counts on the row.
        """

        return self._transition(
            row_id, cost=cost_usd, tokens=tokens, owner=owner_token, late=True, holds="skip"
        ) or self.row_state(row_id)[:2] == ("settled", owner_token)

    def settle_stored(
        self,
        row_id: int,
        *,
        owner_token: str | None,
        cost_usd: float,
        tokens: tuple[int, int] | None = None,
        any_owner: bool = False,
        late: bool | None = None,
        stored: str | None = None,
    ) -> bool:
        """Settle a reserved row at ``cost_usd`` once its step stored the outcome; delete a hold.

        The stored outcome proves the call finished and was paid for, so a row whose lease
        ran out is settled too, billed late. Only a row it left behind (``_transition``),
        unless ``any_owner``: then any reserved row of the step is the stored call's, also a
        live one whose worker died after the checkpoint, and a hold is settled, not deleted.
        Of two racing updates, one matches. ``late`` False keeps a row whose lease ran out
        off the late bills. ``stored`` is the outcome's checkpoint key, for a caller that read
        the outcome in an earlier transaction: the row is settled only while the outcome is
        still stored. A retry may have dropped it since, and the row is then the new try's.
        """

        if any_owner:
            return self._transition(row_id, cost=cost_usd, tokens=tokens, late=late, stored=stored)
        return self._transition(
            row_id,
            cost=cost_usd,
            tokens=tokens,
            owner=owner_token,
            left_behind=True,
            late=late,
            holds="drop",
            stored=stored,
        )

    def release_failed(self, row_id: int, *, owner_token: str | None) -> bool:
        """Free a reserved row whose step stored a failure: delete a hold, zero a priced row.

        Only a row it left behind (``_transition``). The stored failure proves the failing call
        ended, and a cost it noted is billed on a row of its own, so the row holds no charge.
        """

        return self._transition(
            row_id, cost=None, owner=owner_token, left_behind=True, holds="drop"
        )

    def release(self, row_id: int, *, owner_token: str | None = None) -> None:
        """Zero the estimate of a call that never reached the provider; delete a hold.

        With ``owner_token``, a row this caller lost raises ``HoldLost``; its own settled row is
        left alone, since a settled charge is never zeroed.
        """

        self.stop_loose(row_id)
        if self._transition(row_id, cost=None, owner=owner_token, holds="drop"):
            return
        if owner_token is not None and self.row_state(row_id)[:2] != ("settled", owner_token):
            raise HoldLost(row_id)

    def row_state(self, row_id: int) -> tuple[str | None, str | None, bool]:
        """``(status, owner_token, late_billed)`` of a row; ``(None, None, False)`` when gone."""

        with self._lock:
            row = self._conn.execute(
                "SELECT status, owner_token, late_billed FROM spend WHERE id = ?", (row_id,)
            ).fetchone()
        if row is None:
            return None, None, False
        return str(row["status"]), row["owner_token"], bool(row["late_billed"])

    def _tell_reserved(
        self,
        row_id: int,
        run_id: str,
        provider: str,
        model: str,
        cost_usd: float,
        input_tokens: int,
        output_tokens: int,
        settled: bool = False,
        late: bool = False,
    ) -> None:
        telemetry.event(
            "spend.reserved",
            ledger=self,
            row_id=row_id,
            run_id=run_id,
            provider=provider,
            model=model,
            cost_usd=cost_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            settled=settled,
            late=late,
        )

    def _tell_settled(
        self,
        row_id: int,
        cost_usd: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        *,
        late: bool = False,
    ) -> None:
        """Report one row that became settled to telemetry. Called outside the lock."""

        telemetry.event(
            "spend.settled",
            ledger=self,
            row_id=row_id,
            cost_usd=cost_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            late=late,
        )

    @rerun
    def bill_unknown(self, row_id: int, *, owner_token: str | None) -> bool:
        """Charge a failed call that may have been billed at its estimate, and free its step.

        For a call that was sent and then timed out, lost its connection or was cancelled. Its
        reserved row is released and a settled row of the same cost is inserted under
        ``estimate_key`` (``{step}#est#billed``, or ``loose:{row_id}#est#billed`` for a row
        without a step): the money stays counted, the step is not charged with a reply, so it
        can be called again, and an operator can void the estimate (``void_billed_charge``)
        when the provider's usage shows no bill. One transaction, and
        only while ``owner_token`` holds the row: False when another worker took it, or it
        is no longer reserved.

        A row an operator released by hand (``abandoned``, ``release_stuck_hold``) is charged
        too, marked ``late_billed``, as a late settle of it is: releasing frees cap room but
        never loses a charge. The settled row is reported to telemetry (``spend.settled``),
        as every settle is.
        """

        self._require_write()
        self.stop_loose(row_id)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                sql = "SELECT * FROM spend WHERE id = ? AND status IN ('reserved', ?)"
                params: list[object] = [row_id, ABANDONED]
                if owner_token is not None:
                    sql += " AND owner_token = ?"
                    params.append(owner_token)
                    sql, params = _and_fence(sql, params, self._fences.get(row_id))
                row = self._conn.execute(sql, params).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return False
                late = 1 if row["status"] == ABANDONED or row["late_billed"] else 0
                self._conn.execute(
                    "UPDATE spend SET cost_usd = 0, status = 'released' WHERE id = ?",
                    (row_id,),
                )
                cursor = self._conn.execute(
                    "INSERT INTO spend(at, run_id, provider, model, input_tokens, "
                    "output_tokens, cost_usd, status, late_billed, step_key) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'settled', ?, ?)",
                    (
                        _stamp(),
                        row["run_id"],
                        row["provider"],
                        row["model"],
                        row["input_tokens"],
                        row["output_tokens"],
                        row["cost_usd"],
                        late,
                        estimate_key(row["step_key"], row_id),
                    ),
                )
                settled_id = _new_id(cursor)
                self._conn.execute("COMMIT")
                self._forget(row_id)
            except BaseException:
                rollback(self._conn)
                raise
        # The ``#billed`` row is new to telemetry, so it carries what its reservation told.
        telemetry.event(
            "spend.settled",
            ledger=self,
            row_id=settled_id,
            cost_usd=float(row["cost_usd"]),
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            late=bool(late),
            run_id=row["run_id"],
            provider=row["provider"],
            model=row["model"],
        )
        return True

    def _step_reserved(self, run_id: str, step_key: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM spend WHERE run_id = ? AND step_key = ? AND status = 'reserved'",
            (run_id, step_key),
        ).fetchone()
        return row is not None

    def step_charged(self, run_id: str, step_key: str) -> bool:
        """True when this step already has a settled charge, so resume must not settle it again.

        A late-billed row is the charge for a call that already returned, so it counts. A
        ``hold`` row does not: totals skip that provider, and a settled hold must not hide a
        later priced call.
        """

        if not run_id or not step_key:
            return False
        with self._lock:
            return self._step_settled(run_id, step_key)

    def _step_settled(self, run_id: str, step_key: str | None) -> bool:
        if not step_key:
            return False
        row = self._conn.execute(
            "SELECT 1 FROM spend WHERE run_id = ? AND step_key = ? "
            "AND status = 'settled' AND provider <> ?",
            (run_id, step_key, HOLD_PROVIDER),
        ).fetchone()
        return row is not None

    def _sum(
        self,
        run_id: str | None = None,
        *,
        provider: str | None = None,
        since: str | None = None,
    ) -> Spent:
        """Reserved plus settled dollars. Caller holds the connection.

        A reserved row with an expired lease is skipped, so a crash nobody resumes cannot block
        later calls; live and lease-less reservations count. ``since`` (an ISO time in UTC)
        is a cap's window (``window_since``): every live reservation counts in it, one with
        no lease for its first hour, and a settled row counts when it settled at or after
        ``since`` (``counted_since``).

        Without ``run_id`` it is a sum over the whole store, asked before every call, so it is
        read from the totals the store keeps when it has them (``_sum_kept``).
        """

        if run_id is None and self._kept_totals():
            return self._sum_kept(provider, since)
        due_sql, due_params = _lease_due(self.path, self._now())
        sql = (
            f"SELECT COALESCE(SUM({self._units}), 0) AS n FROM spend "
            "WHERE status NOT IN ('released', 'abandoned') "
            "AND NOT (status = 'reserved' AND lease_expires_at IS NOT NULL AND " + due_sql + ")"
        )
        params: list[object] = list(due_params)
        if provider != HOLD_PROVIDER:
            sql += " AND provider <> ?"
            params.append(HOLD_PROVIDER)
        if run_id is not None:
            sql += " AND run_id = ?"
            params.append(run_id)
        if provider is not None:
            sql += " AND provider = ?"
            params.append(provider)
        if since is not None:
            window, window_given = self._window(since)
            sql += " AND " + window
            params.extend(window_given)
        rows = self._conn.execute(sql, params).fetchall()
        return Spent(int(rows[0]["n"]))

    def _kept_totals(self) -> bool:
        """True when this store keeps spend totals this role can read. One without them (an
        older Keel made it, and its owner has not run ``keel migrate``) is summed row by row,
        which is as right but slower, and the log says so once in a process."""

        if self._totals is None:
            postgres = is_postgres(self.path)
            state = totals_state(self._conn, postgres=postgres, schema=self.schema or "keel")
            self._totals = state == "kept"
            if state != "kept":
                self._say_slow(state, postgres)
        return self._totals

    def _say_slow(self, state: str, postgres: bool) -> None:
        store = (self.path, self.schema)
        if store in _SAID_SLOW:
            return
        _SAID_SLOW.add(store)
        migrate = "`keel migrate` as the store's owner" if postgres else "`keel migrate`"
        steps = [migrate] * (state == "missing") + ["`keel grants --apply`"] * postgres
        if state == "newer":
            _log.warning(
                "a newer version of Keel keeps this store's spend totals, so each cap check "
                "reads the whole ledger; caps still count every row. Upgrade Keel here to make "
                "it fast"
            )
            return
        _log.warning(
            "this store has no spend totals this process can read, so each cap check reads the "
            "whole ledger; caps still count every row. To make it fast, run %s",
            " and then ".join(steps),
        )

    def _sum_kept(self, provider: str | None, since: str | None) -> Spent:
        """``_sum`` over the store without reading the ledger: the settled totals, one row for
        each provider and day, plus the reserved rows, which are the calls in flight.

        One statement, so both parts are read at the same moment: a call that settles
        meanwhile is counted once, reserved or settled, on Postgres too, where a settle does
        not wait for this read. A window starts at midnight UTC, so it is whole days.
        """

        settled = "SELECT COALESCE(SUM(units), 0) FROM spend_total WHERE provider <> ?"
        due_sql, due_params = _lease_due(self.path, self._now())
        reserved = (
            f"SELECT COALESCE(SUM({self._units}), 0) FROM spend WHERE status = 'reserved' "
            f"AND provider <> ? AND NOT (lease_expires_at IS NOT NULL AND {due_sql})"
        )
        settled_params: list[object] = [HOLD_PROVIDER]
        reserved_params: list[object] = [HOLD_PROVIDER, *due_params]
        if provider is not None:
            settled += " AND provider = ?"
            reserved += " AND provider = ?"
            settled_params.append(provider)
            reserved_params.append(provider)
        if since is not None:
            settled += " AND day COLLATE BINARY >= ?"
            settled_params.append(since[:10])
            window, window_given = self._window(since)
            reserved += " AND " + window
            reserved_params.extend(window_given)
        row = self._conn.execute(
            f"SELECT ({settled}) + ({reserved}) AS n", [*settled_params, *reserved_params]
        ).fetchone()
        return Spent(0 if row is None else int(row["n"]))

    def _window(self, since: str) -> tuple[str, list[object]]:
        """SQL true for a row that counts in the cap window from ``since``, and its parameters.

        ``counted_since``, and also every loose reservation this ledger marks live
        (``keep_loose``) while its call runs here: its money is in flight in every window, also
        between two of its renewals, and also after ``LOOSE_MAX_SECONDS`` stopped renewing a
        call that hangs, so a new day's window still counts it until it is settled or released.
        """

        sql = counted_since(is_postgres(self.path))
        params: list[object] = list(window_params(since))
        # A row another ledger settled or released, or whose call is gone, is counted by its
        # time like any other.
        live = sorted(row_id for row_id, hold in list(self._loose_held.items()) if hold.in_flight())
        if live:
            marks = ", ".join("?" for _ in live)
            sql = f"({sql} OR (id IN ({marks}) AND status = 'reserved'))"
            params.extend(live)
        return sql, params

    @rerun
    def link_parent(self, run_id: str, parent_run_id: str) -> None:
        """Record that ``run_id`` spends against ``parent_run_id``'s cap.

        Repeating the same parent is fine; a different parent or a cycle raises ``ValueError``.
        The caller must not hold a ledger transaction.
        """

        if not parent_run_id or parent_run_id == run_id:
            raise ValueError("a run cannot parent itself")
        self._require_write()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._link_parent(run_id, parent_run_id)
                self._conn.execute("COMMIT")
            except BaseException:
                rollback(self._conn)
                raise

    def _link_parent(self, run_id: str, parent_run_id: str) -> None:
        existing = self._conn.execute(
            "SELECT parent_run_id FROM run_parent WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if existing is not None:
            if str(existing["parent_run_id"]) != parent_run_id:
                raise ValueError(f"run {run_id} already has a parent")
            return
        seen: set[str] = set()
        cursor: str | None = parent_run_id
        while cursor and cursor not in seen:
            if cursor == run_id:
                raise ValueError(f"run {run_id} would cycle through {parent_run_id}")
            seen.add(cursor)
            row = self._conn.execute(
                "SELECT parent_run_id FROM run_parent WHERE run_id = ?",
                (cursor,),
            ).fetchone()
            cursor = None if row is None else str(row["parent_run_id"])
        self._conn.execute(
            "INSERT INTO run_parent(run_id, parent_run_id) VALUES (?, ?)",
            (run_id, parent_run_id),
        )

    def _root_id(self, run_id: str) -> str:
        """The run whose cap this id spends against. Caller holds the connection.

        A run on a cycle of corrupt ``run_parent`` rows has no root and spends against its own.
        """

        row = self._conn.execute(
            "WITH RECURSIVE above(run_id) AS (SELECT CAST(? AS TEXT) UNION "
            "SELECT p.parent_run_id FROM run_parent AS p JOIN above AS a ON p.run_id = a.run_id "
            "WHERE p.parent_run_id <> '') "
            "SELECT a.run_id FROM above AS a WHERE NOT EXISTS (SELECT 1 FROM run_parent AS p "
            "WHERE p.run_id = a.run_id AND p.parent_run_id <> '')",
            (run_id,),
        ).fetchone()
        return run_id if row is None else str(row["run_id"])

    def _sum_tree(self, root: str) -> Spent:
        """``_sum`` over ``root`` and every run below it. Caller holds the connection."""

        due_sql, due_params = _lease_due(self.path, self._now())
        sql = (
            subtree_sql() + f"SELECT COALESCE(SUM({self._units}), 0) AS n FROM spend "
            "WHERE status NOT IN ('released', 'abandoned') "
            "AND provider <> ? "
            "AND NOT (status = 'reserved' AND lease_expires_at IS NOT NULL AND " + due_sql + ") "
            "AND run_id IN (SELECT run_id FROM subtree)"
        )
        rows = self._conn.execute(sql, (root, HOLD_PROVIDER, *due_params)).fetchall()
        return Spent(int(rows[0]["n"]))

    def _held_in_tree(self, root: str) -> tuple[tuple[str, float], ...]:
        """``(step key, dollars)`` of each reservation of ``root`` and the runs below it."""

        rows = self._conn.execute(
            subtree_sql() + "SELECT step_key, cost_usd FROM spend WHERE status = 'reserved' "
            "AND cost_usd > 0 AND step_key IS NOT NULL AND provider <> ? "
            "AND run_id IN (SELECT run_id FROM subtree) ORDER BY id",
            (root, HOLD_PROVIDER),
        ).fetchall()
        return tuple((str(row["step_key"]), float(row["cost_usd"])) for row in rows)

    def _sum_tenant(self, tenant_id: str, since: str | None = None) -> Spent:
        """``_sum`` over every run marked with this tenant, in the window from ``since`` when
        given (``counted_since``). Caller holds the connection."""

        head = TENANT_HEAD + tenant_id + "|"
        due_sql, due_params = _lease_due(self.path, self._now())
        sql = (
            f"SELECT COALESCE(SUM({self._units}), 0) AS n FROM spend "
            "WHERE status NOT IN ('released', 'abandoned') "
            "AND provider <> ? "
            "AND NOT (status = 'reserved' AND lease_expires_at IS NOT NULL AND " + due_sql + ") "
            f"AND run_id IN (SELECT substr(key, ?) FROM idempotency WHERE {KEY_STARTS})"
        )
        params: tuple[object, ...] = (
            HOLD_PROVIDER,
            *due_params,
            len(head) + 1,
            *prefix_range(head),
        )
        if since is not None:
            window, window_given = self._window(since)
            sql += " AND " + window
            params = (*params, *window_given)
        rows = self._conn.execute(sql, params).fetchall()
        return Spent(int(rows[0]["n"]))

    def total(self, run_id: str | None = None, *, provider: str | None = None) -> float:
        """Reserved plus settled dollars, skipping released rows and expired leases."""

        with self._lock:
            return self._sum(run_id, provider=provider)

    def reserved(self, run_id: str, step_key: str) -> Reserved | None:
        """The step's reserved row, or None. The unique index allows one."""

        with self._lock:
            row = self._conn.execute(
                "SELECT id, provider, cost_usd, lease_expires_at FROM spend "
                "WHERE run_id = ? AND step_key = ? AND status = 'reserved' ORDER BY id",
                (run_id, step_key),
            ).fetchone()
        if row is None:
            return None
        return Reserved(
            int(row["id"]), str(row["provider"]), float(row["cost_usd"]), row["lease_expires_at"]
        )

    def step_is_held(self, run_id: str, step_key: str) -> bool:
        """True when this step has a reserved row whose lease is not due.

        A null deadline counts as held, since ``claim`` cannot take it.
        """

        with self._lock:
            due_sql, due_params = _lease_due(self.path, self._now())
            row = self._conn.execute(
                "SELECT 1 AS held FROM spend WHERE run_id = ? AND step_key = ? "
                "AND status = 'reserved' AND (lease_expires_at IS NULL OR NOT (" + due_sql + "))",
                (run_id, step_key, *due_params),
            ).fetchone()
        return row is not None

    @rerun
    def claim(
        self,
        row_id: int,
        step_key: str,
        token: str,
        lease_seconds: float,
        *,
        account_cap: float | None = None,
        spend_cap: float | None = None,
        run_id: str | None = None,
        tool_cost: float | None = None,
        call: ModelCall | None = None,
        replaced_at: float | None = None,
        old_stop: OldStop | None = None,
    ) -> bool:
        """Take a reserved row once the database clock says its lease expired.

        A claim increments ``claims`` (a retry of the step) and ``fence``, and the row stays
        reserved until settle. Claiming adds the expired estimate back to the caps, so with
        ``run_id`` the caps are checked first and ``BudgetExceeded`` leaves the row untouched.
        ``tool_cost`` is a priced tool's: a hold becomes a ``tool`` row at that cost in the
        same update. A tool row takes that cost too, and the caps are checked at it: the
        price may have changed since the crash. ``call`` is
        the model call about to be made, which may be on another model than the one that
        crashed: the caps are checked at its estimate, and the row takes its model and amounts.
        ``replaced_at`` is what the reservation that replaces this row will hold, when no reply
        is stored for it: the caps are checked at that, and the row keeps its own amount, which
        is the charge of a reply stored meanwhile. ``old_stop`` is as in ``reserve_within``.
        """

        self._require_write()
        for cost in (call.cost_usd if call else None, tool_cost, replaced_at):
            if cost is not None:
                require_countable(cost, "a reservation")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Whether the lease has run out is read once. A second reading could take a row
                # that the caps still counted as live, and so did not check, at the first.
                due_sql, due_params = _lease_due(self.path, self._now())
                due = self._conn.execute(
                    "SELECT provider, cost_usd FROM spend WHERE id = ? AND step_key = ? "
                    "AND status = 'reserved' AND lease_expires_at IS NOT NULL AND " + due_sql,
                    (row_id, step_key, *due_params),
                ).fetchone()
                if due is None:
                    self._conn.execute("COMMIT")
                    return False
                if run_id is not None:
                    self._check_reclaim(
                        due,
                        account_cap,
                        spend_cap,
                        run_id,
                        tool_cost if replaced_at is None else replaced_at,
                        call,
                    )
                deadline_sql, deadline_params = _lease_deadline(
                    self.path, lease_seconds, self._now()
                )
                new_sql = ""
                new_params: list[object] = []
                if call is not None:
                    new_sql = (
                        ", provider = ?, model = ?, input_tokens = ?, output_tokens = ?, "
                        "cost_usd = ?"
                    )
                    new_params = [
                        call.provider,
                        call.model,
                        call.input_tokens,
                        call.output_tokens,
                        float(call.cost_usd),
                    ]
                elif tool_cost is not None:
                    new_sql = (
                        ", provider = CASE WHEN provider = ? THEN 'tool' ELSE provider END, "
                        "cost_usd = ?"
                    )
                    new_params = [HOLD_PROVIDER, float(tool_cost)]
                self._conn.execute(
                    "UPDATE spend SET owner_token = ?, claims = COALESCE(claims, 0) + 1, "
                    f"fence = COALESCE(fence, 0) + 1, at = ?, lease_expires_at = {deadline_sql}"
                    f"{new_sql} WHERE id = ?",
                    (token, _stamp(), *deadline_params, *new_params, row_id),
                )
                self._remember_fence(row_id)
                self._note_claimed(row_id, token)
                self._drop_stop(old_stop)
                self._conn.execute("COMMIT")
                if old_stop is not None:
                    old_stop.gone = True
                self._caps[row_id] = account_cap, spend_cap, call.provider_cap if call else None
                self._revived.discard(row_id)
                return True
            except BaseException:
                rollback(self._conn)
                raise

    def _check_reclaim(
        self,
        row: Row,
        account_cap: float | None,
        spend_cap: float | None,
        run_id: str,
        new_cost: float | None,
        call: ModelCall | None,
    ) -> None:
        """Refuse a claim whose estimate does not fit now. Caller holds the lock.

        The lease of ``row``, the reservation claimed, has run out, so the sums leave it out.
        """

        if call is not None:
            amount = float(call.cost_usd)
        elif new_cost is not None:
            amount = new_cost
        elif str(row["provider"]) == HOLD_PROVIDER:
            return
        else:
            amount = float(row["cost_usd"])
        if amount <= 0:
            return
        with self._refusing(run_id):
            if account_cap is not None:
                self._check_account(amount, account_cap)
            if spend_cap is not None:
                root = self._root_id(run_id)
                self._check_run(root, self._sum_tree(root), amount, spend_cap)
            # The expired row left the tenant's sum, and its other runs may have spent since.
            self._check_tenant(amount)
            if call is not None:
                self._check_provider(call.provider, amount, call.provider_cap)

    def _check_account(self, amount: float, cap: float) -> None:
        """Raise when ``amount`` does not fit the account's cap. Caller holds the lock.

        Each part of ``cap`` counts its own window's rows. ``+inf`` is the cap of an account
        with none (``exceeds_cap``) and no sum can pass it, so nothing is read for it.
        """

        for part in cap_parts(cap):
            if part != math.inf:
                self._check_account_part(self._sum(since=window_since(part)), amount, part)

    def _check_account_part(self, spent: float, amount: float, cap: float) -> None:
        if exceeds_cap(spent, amount, cap):
            words = window_words(cap)
            shown = usd_over_cap(spent, amount, cap)
            name, change = account_cap_said(cap)
            raise BudgetExceeded(
                f"account spend{words} {shown[0]} plus {shown[1]} exceeds {name} {shown[2]}"
                f"{change}",
                holder="the account",
                cap=f"{name} ({usd(cap)}{words})",
                kind="account",
                window=cap_window(cap),
                spent=spent,
                amount=amount,
                limit=float(cap),
            )

    def _check_run(self, root: str, spent: float, amount: float, cap: float) -> None:
        if exceeds_cap(spent, amount, cap):
            shown = usd_over_cap(spent, amount, cap)
            raise BudgetExceeded(
                f"run {root} spend {shown[0]} plus {shown[1]} exceeds {cap_name(1)} {shown[2]}",
                holder=f"run {root}",
                cap=f"{cap_name(1)} ({usd(cap)})",
                kind="run",
                spent=spent,
                amount=amount,
                limit=float(cap),
            )

    def _check_tenant(self, amount: float) -> None:
        tenant = bound_tenant_cap()
        if tenant is None:
            return
        tenant_id, held = tenant
        for tenant_cap in cap_parts(held):
            words = window_words(tenant_cap)
            tenant_spent = self._sum_tenant(tenant_id, window_since(tenant_cap))
            if exceeds_cap(tenant_spent, amount, tenant_cap):
                shown = usd_over_cap(tenant_spent, amount, tenant_cap)
                raise BudgetExceeded(
                    f"tenant {tenant_id} spend{words} {shown[0]} plus {shown[1]} "
                    f"exceeds the tenant cap {shown[2]}",
                    holder=f"tenant {tenant_id}",
                    cap=f"the tenant cap ({usd(tenant_cap)}{words})",
                    kind="tenant",
                    window=cap_window(tenant_cap),
                    spent=tenant_spent,
                    amount=amount,
                    limit=float(tenant_cap),
                )

    def still_held(self, row_id: int, token: str, lease_seconds: float) -> bool:
        """``renew_hold`` for a call that has returned: True while ``token`` holds the row.

        Only the row says whether another worker took the step over. A renewal that failed
        while the call ran, or a lease that ran out behind a busy write lock, does not. So a
        busy lock is waited for as long as ``finish`` waits, and then its error is raised.
        """

        with _outlasting(lease_seconds):
            return self._renew_hold(row_id, token, lease_seconds)

    def renew_hold(self, row_id: int, token: str, lease_seconds: float) -> bool:
        """Extend the lease before a call, if ``token`` still owns the reserved row.

        A lease that ran out took the row out of the cap sums, and another call may have its
        room by now. So the caps are asked again as ``claim`` asks them, and ``BudgetExceeded``
        leaves the row as it is, for the caller to release: nothing was sent.

        A zero lease is the run reclaim seam: it clears the deadline so the owner can settle,
        and a crashed zero lease stays claimable. One statement compares the owner and any
        recorded fence; a takeover changes both, and this returns False.

        Its wait for the store's write lock is bounded by the lease it writes, less the
        renewal margin, as the hold beat's is, unless the caller set a bound already. A
        renewal that does not get the lock within its own bound returns False: the lease may
        have run out and a peer may own the row, so the caller starts no call under it.
        After a call, ``still_held`` asks instead.
        """

        self._require_write()
        bounded = lease_seconds > 0 and lock_deadline() is None
        bound = (
            lock_wait_until(time.monotonic() + lease_seconds * (1 - RENEW_MARGIN))
            if bounded
            else nullcontext()
        )
        try:
            with bound:
                return self._renew_to_call(row_id, token, lease_seconds)
        except Exception as exc:
            if bounded and lock_busy(exc):
                return False
            raise

    @rerun
    def _renew_to_call(self, row_id: int, token: str, lease_seconds: float) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                due_sql, due_params = _lease_due(self.path, self._now())
                owned, params = _and_fence(
                    "id = ? AND owner_token = ?", [row_id, token], self._fences.get(row_id)
                )
                row = self._conn.execute(
                    "SELECT run_id, provider, model, input_tokens, output_tokens, cost_usd, "
                    f"{due_sql} AS ran_out FROM spend WHERE status = 'reserved' AND {owned}",
                    (*due_params, *params),
                ).fetchone()
                if row is not None and (row["ran_out"] or row_id in self._revived):
                    if not row["ran_out"]:
                        # The sums count it again, so it is taken out of them for the check.
                        self._conn.execute(
                            "UPDATE spend SET lease_expires_at = 0 WHERE id = ?", (row_id,)
                        )
                    self._check_renewal(row_id, row)
                kept = row is not None and self._renew(row_id, token, lease_seconds)
                self._conn.execute("COMMIT")
            except BaseException:
                rollback(self._conn)
                raise
        self._revived.discard(row_id)
        return kept

    def _check_renewal(self, row_id: int, row: Row) -> None:
        """Refuse a renewal whose row does not fit the caps it was reserved under now."""

        account_cap, spend_cap, provider_cap = self._caps.get(row_id, (None, None, None))
        if str(row["provider"]) == HOLD_PROVIDER:
            return
        call = ModelCall(
            str(row["provider"]),
            str(row["model"]),
            int(row["input_tokens"]),
            int(row["output_tokens"]),
            float(row["cost_usd"]),
            provider_cap,
        )
        self._check_reclaim(row, account_cap, spend_cap, str(row["run_id"]), None, call)

    def _renew_hold(self, row_id: int, token: str, lease_seconds: float) -> bool:
        with self._lock:
            return self._renew(row_id, token, lease_seconds)

    def _renew(self, row_id: int, token: str, lease_seconds: float, *, revive: bool = True) -> bool:
        """Write the new deadline; True when ``token`` holds the row. Caller holds the lock.

        Without ``revive`` a deadline that has passed stays as it is.
        """

        if lease_seconds == 0:
            sql = (
                "UPDATE spend SET lease_expires_at = NULL "
                "WHERE id = ? AND owner_token = ? AND status = 'reserved'"
            )
            params: list[object] = [row_id, token]
        else:
            deadline_sql, deadline_params = _lease_deadline(self.path, lease_seconds, self._now())
            if not revive:
                due_sql, due_params = _lease_due(self.path, self._now())
                # The column is text, and both branches of a CASE have one type on Postgres.
                deadline_sql = (
                    f"CASE WHEN {due_sql} THEN lease_expires_at "
                    f"ELSE CAST({deadline_sql} AS TEXT) END"
                )
                deadline_params = [*due_params, *deadline_params]
            sql = (
                f"UPDATE spend SET lease_expires_at = {deadline_sql} WHERE id = ? "
                "AND owner_token = ? AND status = 'reserved' AND lease_expires_at IS NOT NULL"
            )
            params = [*deadline_params, row_id, token]
        sql, params = _and_fence(sql, params, self._fences.get(row_id))
        return self._conn.execute(sql, params).rowcount == 1

    def keep_loose(self, row_id: int, owner: object = None) -> None:
        """Mark the loose reservation ``row_id`` live while its call runs, until ``stop_loose``.

        A loose reservation (a wrapped client used with no step, ``SpendGuard.authorized``)
        has no lease. Every ``LOOSE_RENEW_SECONDS`` its reservation time moves to now, so it
        counts in every cap window while the call runs, also across midnight, and is never
        listed as a stuck hold.

        The renewal is bounded. ``owner`` is what the call holds while it runs (any object a
        weak reference can point to): once it is gone, because the call ended without settling
        or releasing, the renewal stops. Nor is the row renewed past ``LOOSE_MAX_SECONDS``
        after this call, so a hung call stops too. A row that stopped, like one a crash left
        behind, is a stuck hold an hour after its last renewal (``UNLEASED_HOLD``), and
        ``keel runs release-hold`` takes it.
        """

        ref = None if owner is None else weakref.ref(owner)
        with working():
            hold = self._loose.add(
                row_id, "", owner=ref, until=time.monotonic() + LOOSE_MAX_SECONDS
            )
        self._loose_held[row_id] = hold

    def stop_loose(self, row_id: int) -> None:
        """Stop marking ``row_id`` live (``keep_loose``); a row not kept is ignored."""

        hold = self._loose_held.pop(row_id, None)
        if hold is not None:
            self._loose.remove(hold)

    def _renew_loose(self, holds: list[tuple[int, str]]) -> set[tuple[int, str]]:
        self._require_write()
        if not holds:
            return set()
        marks = ", ".join("?" for _ in holds)
        match = (
            "status = 'reserved' AND lease_expires_at IS NULL AND step_key IS NULL "
            f"AND owner_token IS NULL AND id IN ({marks})"
        )
        ids = [row_id for row_id, _token in holds]

        @rerun
        def renew(conn: SqliteConnection | PgConnection) -> set[tuple[int, str]]:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(f"SELECT id FROM spend WHERE {match}", ids).fetchall()
                found = [int(row["id"]) for row in rows]
                if found:
                    conn.execute(
                        "UPDATE spend SET at = ? WHERE id IN ("
                        + ", ".join("?" for _ in found)
                        + ")",
                        [_stamp(), *found],
                    )
                conn.execute("COMMIT")
            except BaseException:
                rollback(conn)
                raise
            return {(row_id, "") for row_id in found}

        if not self._own_beat_conn:
            with self._lock:
                return renew(self._conn)
        with self._beat_lock:
            return renew(self._beat_connection())

    def renew_holds(
        self, holds: list[tuple[int, str]], lease_seconds: float
    ) -> set[tuple[int, str]]:
        """Extend the lease of every ``(row_id, owner_token)`` still held, in one transaction.

        Returns the pairs it renewed; a pair left out was taken over, settled or released. Like
        ``renew_hold``, it renews a lease that already ran out while the owner still has the row,
        but it asks no cap: the call is in flight and may owe the money already. A row it brings
        back so is remembered, and ``renew_hold`` asks for it before the next call.

        The hold beat calls this. It runs on a connection and lock of its own, not the
        ledger's: a reserve, settle or note holds the ledger's lock while it waits for the
        store's write lock, which on Postgres is the flat ``KEEL_PG_LOCK_WAIT_SECONDS``, and a
        beat queued behind it could not ask for the write lock until the lease had run out.
        The statement still matches owner and fence, so a takeover still wins. A ledger on a
        caller's own SQLite connection has no other, and renews on that one.
        """

        self._require_write()
        if self._over is not None:
            return self._renew_holds_over(self._over, holds, lease_seconds)
        if not self._own_beat_conn:
            with self._lock:
                return self._renew_holds_on(self._conn, holds, lease_seconds)
        with self._beat_lock:
            return self._renew_holds_on(self._beat_connection(), holds, lease_seconds)

    def renew_over(self, store: Store) -> None:
        """Renew holds over ``store.beside()`` when the caller gave this ledger its connection,
        so that the run and its ledger open one connection beside it, not two."""

        if not isinstance(self._conn, SqliteConnection) and self._conn.handed:
            self._over = store

    def _renew_holds_over(
        self, store: Store, holds: list[tuple[int, str]], lease_seconds: float
    ) -> set[tuple[int, str]]:
        beside = store.beside()
        with beside._lock:
            kept = self._renew_holds_on(beside._conn, holds, lease_seconds)
        lost = [row_id for row_id, token in holds if (row_id, token) not in kept]
        if lost:
            marks = ", ".join("?" for _ in lost)
            there = beside.fetchall(f"SELECT id FROM spend WHERE id IN ({marks})", lost)
            if len(there) < len(lost):
                # Not "the row is no longer yours": that store does not know the row.
                raise store.no_such_lease("a model call")
        return kept

    def _beat_connection(self) -> SqliteConnection | PgConnection:
        if self._beat_conn is not None and self._beat_pid == os.getpid():
            return self._beat_conn
        # In a child forked from this process the parent's beat connection is dropped, not
        # closed, as the ledger's own is (``keel.store.forks``).
        conn: SqliteConnection | PgConnection
        if is_postgres(self.path):
            from keel.store.pgconn import PgConnection, open_beside, open_postgres

            if isinstance(self._conn, PgConnection) and self._conn.handed:
                conn = open_beside(self._conn, self.path)
            else:
                conn = open_postgres(self.path, migrate="off", schema=self.schema or "keel")
        else:
            conn = reopen_sqlite(self.path)
        self._beat_conn, self._beat_pid = conn, os.getpid()
        return conn

    def _renew_holds_on(
        self,
        conn: SqliteConnection | PgConnection,
        holds: list[tuple[int, str]],
        lease_seconds: float,
    ) -> set[tuple[int, str]]:
        owned: list[str] = []
        owned_params: list[object] = []
        for row_id, token in holds:
            one, one_params = _and_fence(
                "id = ? AND owner_token = ?", [row_id, token], self._fences.get(row_id)
            )
            owned.append(f"({one})")
            owned_params.extend(one_params)

        @rerun
        def renew() -> list[Row]:
            conn.execute("BEGIN IMMEDIATE")
            try:
                due_sql, due_params = _lease_due(self.path, self._now())
                rows = conn.execute(
                    f"SELECT id, owner_token, {due_sql} AS ran_out FROM spend WHERE "
                    "status = 'reserved' AND lease_expires_at IS NOT NULL AND ("
                    + " OR ".join(owned)
                    + ")",
                    [*due_params, *owned_params],
                ).fetchall()
                if rows:
                    deadline_sql, deadline_params = _lease_deadline(
                        self.path, lease_seconds, self._now()
                    )
                    marks = ", ".join("?" for _ in rows)
                    conn.execute(
                        f"UPDATE spend SET lease_expires_at = {deadline_sql} WHERE id IN ({marks})",
                        [*deadline_params, *(int(row["id"]) for row in rows)],
                    )
                conn.execute("COMMIT")
            except BaseException:
                rollback(conn)
                raise
            return rows

        rows = renew()
        self._revived.update(int(row["id"]) for row in rows if row["ran_out"])
        return {(int(row["id"]), str(row["owner_token"])) for row in rows}

    @contextmanager
    def holding(self, row_id: int, token: str, lease_seconds: float) -> Iterator[threading.Event]:
        """Renew a hold whose lease was written just now while the block runs.

        Every hold of this ledger at the same lease is renewed in the same statement, every
        third of the lease, on one thread (``keel.spend.hold_beat``), so no hold's renewal
        waits behind another's. The yielded event is set once a renewal finds the row no
        longer this owner's; a renewal that fails is tried again. A zero lease renews nothing.
        """

        if lease_seconds <= 0:
            yield threading.Event()
            return
        beat = self._beats.at(lease_seconds)
        # A child forked while the hold is held gets no store of the parent's back.
        with working():
            hold = beat.add(row_id, token)
            try:
                yield hold.lost
            finally:
                beat.remove(hold)

    def _note_claimed(self, row_id: int, token: str) -> None:
        row = self._conn.execute(
            "SELECT run_id FROM spend WHERE id = ?",
            (row_id,),
        ).fetchone()
        if row is None:
            return
        _remember_hold(self.path, str(row["run_id"]), token, self._fences.get(row_id, 0))

    def _remember_fence(self, row_id: int) -> None:
        row = self._conn.execute(
            "SELECT fence FROM spend WHERE id = ?",
            (row_id,),
        ).fetchone()
        self._fences[row_id] = 0 if row is None else int(row["fence"] or 0)

    def _now(self) -> float | None:
        if self._clock is None:
            return epoch()
        return float(self._clock())

    def rows(self, run_id: str | None = None, *, row_id: int | None = None) -> list[SpendRow]:
        """Read spend rows, oldest first: all of them, the rows of ``run_id``, or the one
        ``row_id`` names."""

        params: list[object] = [HOLD_PROVIDER]
        where = " WHERE provider <> ?"
        if row_id is not None:
            where += " AND id = ?"
            params.append(row_id)
        if run_id is not None:
            where += " AND run_id = ?"
            params.append(run_id)
        with self._lock:
            sql = (
                "SELECT id, run_id, provider, model, input_tokens, output_tokens, "
                "cost_usd, status, step_key, late_billed, claims FROM spend"
                + where
                + " ORDER BY id"
            )
            found = self._conn.execute(sql, params).fetchall()
        return [
            SpendRow(
                id=int(row["id"]),
                run_id=row["run_id"],
                provider=row["provider"],
                model=row["model"],
                input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]),
                cost_usd=float(row["cost_usd"]),
                status=row["status"],
                step_key=row["step_key"],
                late_billed=bool(row["late_billed"]),
                claims=int(row["claims"] or 0),
            )
            for row in found
        ]


def _outlasting(lease_seconds: float) -> AbstractContextManager[None]:
    """Bound the waits of a write that keeps a call's result by its lease or
    ``KEEL_STORE_WAIT_SECONDS``, the longer: it has nothing to gain from giving up sooner."""

    wait = max(lease_seconds, store_wait())
    if wait <= 0 or lock_deadline() is not None:
        return nullcontext()
    return lock_wait_until(time.monotonic() + wait)


def _guarded_row(values: str, guard: WriteGuard | None) -> tuple[str, tuple[object, ...]]:
    """The row source for an insert of ``values``: plain, or kept only while ``guard`` holds."""

    if guard is None:
        return f"VALUES ({values})", ()
    return f"SELECT {values} WHERE {guard.clause}", guard.params


def _stamp() -> str:
    """The ``at`` a row gets each time it starts to count or settles: now, in UTC.

    A cap window counts a live reservation whenever it was written, and a settled row in the
    window it settled in (``counted_since``), so a claim of an expired row and every settle,
    late or not, write this.
    """

    return utcnow().isoformat()


def _new_id(cursor: Cursor) -> int:
    row_id = cursor.lastrowid
    # Both backends report the id of the row an INSERT wrote.
    assert row_id is not None
    return int(row_id)


def _now_expr(path: str, now: float | None) -> tuple[str, list[object]]:
    """Epoch seconds as SQL, and its parameters.

    SQLite ``strftime('%s','now')`` is whole seconds, so a sub-second lease would come due before
    a renewal could run; ``julianday`` is fractional. Postgres ``now()`` is when the transaction
    began, before its wait for the write lock, so a lease counted from it would be written with
    the wait already spent; ``statement_timestamp()`` is read once the lock is held.
    """

    if now is not None:
        return "?", [float(now)]
    if is_postgres(path):
        return "extract(epoch from statement_timestamp())", []
    return "((julianday('now') - 2440587.5) * 86400.0)", []


def _lease_deadline(
    path: str, lease_seconds: float | None, now: float | None
) -> tuple[str, list[object]]:
    """SQL for the lease deadline, and its parameters.

    A zero lease (the run reclaim seam) makes the row claimable at once and drops it from the
    cap. Rounding the stored text can put ``now + 0`` microseconds in the future, so it is written
    one second in the past, which stays due on both clocks.
    """

    if lease_seconds is None:
        return "?", [None]
    expr, params = _now_expr(path, now)
    if lease_seconds == 0:
        return f"({expr} - 1)", params
    return f"({expr} + ?)", [*params, float(lease_seconds)]


def _lease_due(path: str, now: float | None) -> tuple[str, list[object]]:
    """SQL that is true when the stored deadline is at or before now.

    Postgres ``REAL`` is float4, too narrow for a fractional epoch (``1700000000.8`` would look due
    at once), so it casts to ``double precision``; SQLite ``REAL`` is already float8.
    """

    expr, params = _now_expr(path, now)
    if is_postgres(path):
        return f"lease_expires_at::double precision <= {expr}", params
    return f"CAST(lease_expires_at AS REAL) <= {expr}", params


_log = logging.getLogger(__name__)


def _loose_ended(hold: Hold) -> None:
    """Log a loose reservation whose renewal stopped while it was still reserved."""

    why = (
        "its call ran past LOOSE_MAX_SECONDS"
        if hold.owner is None or hold.owner() is not None
        else "its call ended without settling or releasing it"
    )
    _log.warning(
        "spend row %s is no longer marked live: %s. It counts as a stuck hold an hour after "
        "its last renewal, and keel runs release-hold takes it then.",
        hold.row_id,
        why,
    )
