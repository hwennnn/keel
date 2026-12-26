"""Helpers that several test files share. Fixtures live in ``conftest.py``."""

from __future__ import annotations

import os
import re
import signal
import sqlite3
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from keel.store.db import Store
from keel.store.dialect import is_postgres


class FakeClock:
    """The wall clock moved forward by as much as a test asks, for the ``clock`` fixture.

    It still ticks, so times written a moment apart stay in order. ``advance`` moves it at once
    where a test would otherwise sleep until a lease ran out. After ``freeze`` it moves only
    when the test moves it, so a lease shorter than a second cannot run out on a slow machine.
    """

    def __init__(self) -> None:
        self._ahead = timedelta(0)
        self._stopped: datetime | None = None

    def now(self) -> datetime:
        return (self._stopped or datetime.now(UTC)) + self._ahead

    def freeze(self) -> FakeClock:
        self._stopped, self._ahead = self.now(), timedelta(0)
        return self

    def advance(self, seconds: float) -> datetime:
        self._ahead += timedelta(seconds=seconds)
        return self.now()

    def move_past(self, expires: datetime | float | str, margin: float = 60.0) -> datetime:
        """Move to ``margin`` seconds after a lease's stored deadline (ISO text or epoch)."""

        if isinstance(expires, str):
            expires = datetime.fromisoformat(expires)
        elif not isinstance(expires, datetime):
            expires = datetime.fromtimestamp(float(expires), UTC)
        behind = (expires - self.now()).total_seconds() + margin
        return self.advance(max(behind, 0.0))


def empty_store(path: str | Path) -> str:
    """Create the store at ``path`` with its tables and no rows, as ``keel migrate`` does."""

    Store(path).close()
    return str(path)


def outlive_lease(clock: FakeClock, lease: float, deadline) -> None:
    """Move a frozen ``clock`` past a lease's first deadline, with one renewal on the way.

    ``deadline()`` reads the stored deadline as epoch seconds. The clock moves 0.6 of a lease,
    waits for a renewal written after that move, then moves 0.6 again: it is now past the
    first deadline, and the lease is live only because it was renewed.
    """

    first = deadline()
    clock.advance(lease * 0.6)
    wait_until(lambda: deadline() > first + lease * 0.5)
    clock.advance(lease * 0.6)
    assert clock.now().timestamp() > first


def hold_deadline(store: str, run_id: str) -> float:
    """The epoch second the run's one reserved spend row is leased until."""

    db = Store(store, policy=None)
    try:
        rows = db.fetchall(
            "SELECT lease_expires_at FROM spend WHERE run_id = ? AND status = 'reserved'",
            (run_id,),
        )
    finally:
        db.close()
    assert len(rows) == 1, rows
    return float(rows[0]["lease_expires_at"])


def wait_until(check, timeout: float = 30.0, step: float = 0.01) -> None:
    """Poll ``check`` until it is true; fail after ``timeout`` real seconds."""

    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "the condition did not become true"
        time.sleep(step)


def stop_between_writes(pid: int, store: str) -> None:
    """Stop the child process ``pid`` (``SIGSTOP``) at a moment it holds no lock on ``store``.

    One stopped in the middle of a SQLite transaction, such as a lease renewal, keeps the lock, and
    nobody else can write until it goes on or dies. On Postgres the server ends such a transaction
    by itself (``KEEL_PG_IDLE_TRANSACTION_SECONDS``).
    """

    for _ in range(100):
        os.kill(pid, signal.SIGSTOP)
        os.waitpid(pid, os.WUNTRACED)  # the signal is sent; this waits until it has stopped
        if is_postgres(store):
            return
        probe = sqlite3.connect(store, timeout=0, isolation_level=None)
        try:
            probe.execute("BEGIN EXCLUSIVE")  # refused while a writer or a reader has a lock
            probe.execute("ROLLBACK")
            return
        except sqlite3.OperationalError:
            os.kill(pid, signal.SIGCONT)
            time.sleep(0.01)
        finally:
            probe.close()
    raise AssertionError(f"process {pid} held a lock on the store at every stop")


def store_case(tmp_path: Path, backend: str, name: str) -> tuple[str, str]:
    """A store and run id for ``backend``; Postgres runs get a unique id in the shared database."""

    if backend == "postgres":
        from postgres_dsn import require_postgres

        return require_postgres(), f"{name}-{uuid.uuid4().hex[:8]}"
    return str(tmp_path / f"{name}.sqlite"), name


def expire_spend(store: str, run_id: str) -> None:
    """Make every reserved spend row of ``run_id`` look like its lease ran out long ago."""

    db = Store(store, policy=None)
    try:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE spend SET lease_expires_at = ? WHERE run_id = ? AND status = 'reserved'",
                (1.0, run_id),
            )
    finally:
        db.close()


def at_catalog(store: str, schema: str | None, *versions: int) -> None:
    """Make the store record ``versions`` as its catalog, as a store another Keel wrote would.

    Only ``schema_migrations`` changes. A pre-release Keel recorded ``1, 18``.
    """

    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        conn.execute("DELETE FROM schema_migrations")
        for version in versions:
            conn.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (?, 't')", (version,)
            )


_TABLES = ("schema_migrations", "idempotency", "events", "spend", "spans", "run_fence")


def store_rows(store: str, schema: str | None = None) -> dict[str, list[tuple[str, ...]]]:
    """Every row of every catalog table, sorted, read without touching the catalog."""

    from keel.store.readonly import open_readonly

    with open_readonly(store, schema=schema, any_catalog=True) as reader:
        return {
            table: sorted(
                tuple(str(row[name]) for name in row.keys())
                for row in reader.fetchall(f"SELECT * FROM {table}")
            )
            for table in _TABLES
        }


def asked_request(store: str, run_id: str, *, schema: str | None = None) -> str:
    """The id of the approval request ``run_id`` waits on now (``waiting_on.request``)."""

    from keel.ops.readmodel import waiting_on
    from keel.store.readonly import open_readonly

    with open_readonly(store, schema=schema) as reader:
        on = waiting_on(reader, run_id)
    assert on is not None and on.get("request"), on
    return str(on["request"])


# The id ``request_of`` gives when nothing was ever asked: no request has it, so a decision with
# it reaches the refusal a test means ("not waiting"), not the one for a missing id.
NO_REQUEST = "000000000000"


def request_of(
    store: object,
    run_id: str,
    step: str | None = None,
    *,
    schema: str | None = None,
) -> str:
    """The id of the request ``run_id`` asks under ``step``, as a person reads it before deciding.

    ``step`` is the approval's full name or its label (``review`` for ``review.send.0``); with
    none, the first approval. A request that waits comes first, then the latest one asked under
    that name whatever its status, so a test of a repeat or an already decided approval still
    reaches that answer. ``NO_REQUEST`` when nothing was asked or there is no store.
    """

    import os

    from keel.errors import UnknownStore
    from keel.ops.approval import _approval_rows, pending_approvals
    from keel.runtime.waits import request_id
    from keel.store.readonly import open_readonly

    def named(full: str) -> bool:
        return step is None or full == step or full.startswith(f"{step}.")

    path = os.fspath(store) if isinstance(store, os.PathLike) else store
    try:
        for asked in pending_approvals(path, run_id, schema=schema):  # type: ignore[arg-type]
            if named(asked["step"]):
                return asked["request"]
        with open_readonly(path, schema=schema) as db:  # type: ignore[arg-type]
            rows = _approval_rows(db, run_id)
    except UnknownStore:
        return NO_REQUEST
    found = [request_id(row) for full, row in rows if named(full)]
    return next((one for one in reversed(found) if one), NO_REQUEST)


def reserve_hold(
    ledger, *, run_id: str, model: str, step_key: str, owner_token: str, lease_seconds: float
) -> int:
    """A zero-cost hold on one step, as a tool without ``cost=`` takes it."""

    from keel.spend.ledger import HOLD_PROVIDER

    return ledger.reserve_within(
        account_cap=float("inf"),
        spend_cap=float("inf"),
        run_id=run_id,
        provider=HOLD_PROVIDER,
        model=model,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        step_key=step_key,
        owner_token=owner_token,
        lease_seconds=lease_seconds,
    )


def without_hash(key: object) -> str:
    """A live call's key ``{step}:live:{hash}:{n}`` as ``{step}:live:{n}``: the hash is of what
    the call asked. Any other key as it is."""

    return re.sub(r":live:[0-9a-f]{12}:", ":live:", str(key))
