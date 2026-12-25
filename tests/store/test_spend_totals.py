"""The kept spend totals: what an account cap reads instead of the whole ledger.

They must say what the ledger's own rows say after every kind of write, whichever Keel version
wrote it, and a store from before them must keep counting what it already spent.
"""

import json
import logging
import math
import multiprocessing
import random
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from typing import Any

import pytest
from tests.store.test_catalog_migrate import _as, pg_db, roles  # noqa: F401

import keel.spend.ledger as ledger_module
import keel.store.catalog as catalog
from keel import Cap, Policy
from keel._units import units
from keel.errors import BudgetExceeded
from keel.ops.prune import prune_runs
from keel.spend.caps import window_since
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.grants import grant_statements
from keel.store.migrate import main
from keel.testing import fake_clock

DAY = datetime(2027, 3, 10, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _forget_what_was_said(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger_module, "_SAID_SLOW", set())


def _reserve(ledger: SpendLedger, cost: float, *, cap: float = math.inf, **more: Any) -> int:
    return ledger.reserve_within(
        account_cap=cap,
        spend_cap=math.inf,
        **{
            "run_id": "r",
            "provider": "anthropic",
            "model": "m",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost_usd": cost,
            **more,
        },
    )


def _settle(ledger: SpendLedger, row: int, cost: float) -> None:
    ledger.settle(row, input_tokens=1, output_tokens=1, cost_usd=cost)


def _run_sql(store: str, schema: str | None, *statements: str) -> None:
    with Store(store, policy=None, schema=schema, migrate="off") as db, db.transaction() as conn:
        for statement in statements:
            # The Postgres driver reads ``%`` as the start of a parameter.
            conn.execute(statement if schema is None else statement.replace("%", "%%"))


def _one(store: str, schema: str | None, query: str) -> float:
    with Store(store, policy=None, schema=schema, migrate="off") as db:
        with db.transaction() as conn:
            return float(conn.execute(query).fetchone()["n"])


_SETTLED = "status NOT IN ('reserved', 'released', 'abandoned')"


def _from_rows(store: str, schema: str | None, more: str = "") -> float:
    return _one(
        store,
        schema,
        "SELECT COALESCE(SUM(cost_usd), 0) AS n FROM spend "
        f"WHERE status NOT IN ('released', 'abandoned') AND provider <> 'hold'{more}",
    )


def _triggers(store: str, schema: str | None) -> list[str]:
    if schema is None:
        query = "SELECT name AS n FROM sqlite_master WHERE type = 'trigger' ORDER BY name"
    else:
        query = (
            "SELECT tgname AS n FROM pg_trigger WHERE NOT tgisinternal "
            f"AND tgrelid = '{schema}.spend'::regclass ORDER BY tgname"
        )
    with Store(store, policy=None, schema=schema, migrate="off") as db:
        with db.transaction() as conn:
            return [str(row["n"]) for row in conn.execute(query).fetchall()]


def _kept_and_full(ledger: SpendLedger, **asked: Any) -> tuple[float, float]:
    """The account's spend from the totals, and from every row of the ledger."""

    with ledger._lock:
        assert ledger._kept_totals()
        kept = ledger._sum(**asked)
        ledger._totals = False
        try:
            return kept, ledger._sum(**asked)
        finally:
            ledger._totals = None


def _charge(cost: float, at: str, provider: str = "anthropic", row_id: int | None = None) -> str:
    """A settled row as another program writes one."""

    named, value = ("id, ", f"{row_id}, ") if row_id is not None else ("", "")
    return (
        f"INSERT INTO spend({named}at, run_id, provider, model, input_tokens, output_tokens, "
        f"cost_usd, status) VALUES ({value}'{at}', 'by-hand', '{provider}', 'm', 1, 1, {cost!r}, "
        "'settled')"
    )


def _as_0_1_x(store: str, schema: str | None) -> None:
    """Take the totals out of a store, which leaves exactly what 0.1.x creates."""

    drops = ["DROP TABLE spend_total", "DROP INDEX spend_reserved"]
    if schema is None:
        names = [name for name in _triggers(store, schema) if name.startswith("spend_total")]
        drops.append("DROP TABLE IF EXISTS spend_total_replaced")
        _run_sql(store, schema, *(f"DROP TRIGGER {name}" for name in names), *drops)
    else:
        _run_sql(store, schema, "DROP FUNCTION spend_total_count() CASCADE", *drops)


def _has_totals(store: str, schema: str | None) -> bool:
    if schema is None:
        query = "SELECT COUNT(*) AS n FROM sqlite_master WHERE name = 'spend_total'"
    else:
        query = f"SELECT COUNT(*) AS n FROM pg_tables WHERE schemaname = '{schema}' " + (
            "AND tablename = 'spend_total'"
        )
    return _one(store, schema, query) == 1


@pytest.fixture
def old_store(layout: tuple[str, str | None]) -> tuple[str, str | None]:
    """A store as 0.1.x left it, with $6 settled and $1 reserved in its ledger."""

    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        for provider, cost in (("anthropic", 4.0), ("openai", 2.0)):
            _settle(ledger, _reserve(ledger, cost, provider=provider), cost)
        _reserve(ledger, 1.0)
    _as_0_1_x(store, schema)
    assert not _has_totals(store, schema)
    return layout


# --- the totals and the rows say the same


def test_every_kind_of_write_keeps_the_totals_equal_to_the_rows(layout) -> None:
    store, schema = layout
    rng = random.Random(20261223)
    held: list[int] = []
    with fake_clock(DAY) as clock, SpendLedger(store, schema=schema) as ledger:
        assert ledger._kept_totals()
        for n in range(120):
            clock.advance(timedelta(hours=rng.choice([0, 1, 7])).total_seconds())
            provider = rng.choice(["anthropic", "openai", "tool"])
            act = rng.choice(["reserve", "reserve", "settle", "release", "bill"])
            if act == "reserve" or not held:
                held.append(
                    _reserve(ledger, rng.uniform(0.01, 2), run_id=f"r{n}", provider=provider)
                )
            elif act == "settle":
                _settle(ledger, held.pop(), rng.uniform(0.01, 2))
            elif act == "release":
                ledger.release(held.pop())
            else:
                _reserve(ledger, rng.uniform(0.01, 2), run_id=f"r{n}", settled=True)
        # By hand, as an operator or an older Keel would: a new cost, provider and day.
        _run_sql(
            store,
            schema,
            f"UPDATE spend SET cost_usd = cost_usd + 0.5 WHERE {_SETTLED} AND id % 3 = 0",
            f"UPDATE spend SET provider = 'openai' WHERE {_SETTLED} AND id % 5 = 0",
            f"UPDATE spend SET at = '2027-03-01T00:00:00+00:00' WHERE {_SETTLED} AND id % 7 = 0",
            f"DELETE FROM spend WHERE {_SETTLED} AND id % 11 = 0",
        )
        with ledger._lock:
            assert ledger._sum() == pytest.approx(_from_rows(store, schema))
            for provider in ("anthropic", "openai", "tool"):
                only = f" AND provider = '{provider}'"
                assert ledger._sum(provider=provider) == pytest.approx(
                    _from_rows(store, schema, only)
                )
            for since in ("2027-03-01T00:00:00+00:00", "2027-03-14T00:00:00+00:00"):
                kept = ledger._sum(since=since)
                ledger._totals = False
                assert kept == pytest.approx(ledger._sum(since=since))
                ledger._totals = True


def test_a_prune_leaves_the_account_total_as_it_was(layout) -> None:
    from keel import Step, run

    store, schema = layout
    for n in range(3):
        run(
            name="note",
            goal="g",
            steps=(Step("answer"),),
            model=lambda step: "hi",
            store=store,
            schema=schema,
            run_id=f"r{n}",
            call_cost=0.1 + n / 10**9,
        )
    later = datetime.now(UTC) + timedelta(days=40)
    pruned = prune_runs(store, older_than=timedelta(days=30), now=later, schema=schema)
    assert len(pruned.runs) == 3
    with SpendLedger(store, schema=schema) as ledger:
        kept, full = _kept_and_full(ledger)
        assert kept.units == full.units == 300_000_003


# --- what one call reads


def _seed(store: str, schema: str | None, rows: int, each: float = 0.0001, days: int = 28) -> None:
    """``rows`` settled charges of ``each`` dollars over ``days`` days, in one statement."""

    numbers = (
        f"WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < {rows}) "
        if schema is None
        else ""
    )
    source = "n" if schema is None else f"generate_series(1, {rows}) AS n(i)"
    day = (
        f"printf('2027-02-%02dT08:00:00+00:00', 1 + i % {days})"
        if schema is None
        else f"'2027-02-' || lpad((1 + i % {days})::text, 2, '0') || 'T08:00:00+00:00'"
    )
    _run_sql(
        store,
        schema,
        "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, cost_usd, "
        f"status) {numbers}SELECT {day}, 'old-' || i, 'anthropic', 'm', 1, 1, {each!r}, 'settled' "
        f"FROM {source}",
    )
    if schema is not None:
        import psycopg

        # What autovacuum does within a minute. One transaction updated each total thousands
        # of times, and the versions it left are not reused before that.
        with psycopg.connect(store, autocommit=True) as conn:
            conn.execute(f'VACUUM ANALYZE "{schema}".spend')  # type: ignore[arg-type]
            conn.execute(f'VACUUM ANALYZE "{schema}".spend_total')  # type: ignore[arg-type]


def _sqlite_steps(ledger: SpendLedger, work: Any) -> int:
    """How many instructions SQLite ran for ``work``: every row it visits is some."""

    seen = [0]

    def count() -> int:
        seen[0] += 1
        return 0

    raw = ledger._conn._raw  # type: ignore[union-attr]
    raw.set_progress_handler(count, 1)
    try:
        work()
    finally:
        raw.set_progress_handler(None, 0)
    return seen[0]


def _postgres_rows(store: str, schema: str, ledger: SpendLedger, work: Any) -> int:
    """How many rows Postgres visited for every read ``work`` made, by its own account."""

    import psycopg
    from psycopg import sql

    asked: list[tuple[str, tuple]] = []
    execute = psycopg.Connection.execute

    def traced(self: Any, query: Any, params: Any = None, **more: Any) -> Any:
        if isinstance(query, str) and query.lstrip().upper().startswith(("SELECT", "WITH")):
            asked.append((query, tuple(params or ())))
        return execute(self, query, params, **more)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(psycopg.Connection, "execute", traced)
        work()
    assert any("spend_total" in query for query, _ in asked)

    def visited(node: dict[str, Any]) -> float:
        below = node.get("Plans", [])
        here = 0.0
        if "Scan" in node["Node Type"] and node["Node Type"] != "Bitmap Heap Scan":
            here = (node["Actual Rows"] + node.get("Rows Removed by Filter", 0)) * (
                node["Actual Loops"]
            )
        return here + sum(visited(child) for child in below)

    total = 0.0
    with psycopg.connect(store, autocommit=True, cursor_factory=psycopg.ClientCursor) as conn:
        conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        for query, params in asked:
            if "spend" not in query:
                continue
            found = conn.execute(
                "EXPLAIN (ANALYZE, FORMAT JSON) " + query, params or None
            ).fetchone()
            plan = found[0] if isinstance(found[0], list) else json.loads(found[0])
            total += visited(plan[0]["Plan"])
    return int(total)


def test_a_call_reads_no_more_of_a_large_ledger_than_of_a_small_one(layout) -> None:
    store, schema = layout
    cap = Cap(50.0, per="month")
    calls = iter(range(100))

    def one_call(ledger: SpendLedger) -> None:
        n = next(calls)
        row = _reserve(ledger, 0.01, cap=cap, run_id=f"new-{n}", provider_cap=40.0)
        _settle(ledger, row, 0.01)

    def cost(ledger: SpendLedger) -> int:
        def work() -> None:
            one_call(ledger)

        if schema is None:
            return _sqlite_steps(ledger, work)
        return _postgres_rows(store, schema, ledger, work)

    with SpendLedger(store, schema=schema) as ledger:
        _seed(store, schema, 4_000)
        one_call(ledger)
        small = cost(ledger)
        _seed(store, schema, 40_000)
        large = cost(ledger)
        assert ledger.total() == pytest.approx(44_000 * 0.0001 + 0.03)
        # The same read without the totals visits every row: the measure does see a scan.
        ledger._totals = False
        if schema is None:
            assert _sqlite_steps(ledger, ledger.total) > 40_000
    assert large <= small * 1.2 + 20, (small, large)


# --- spenders at once


def _spend_until_refused(store: str, schema: str | None, start: Any, out: Any, name: str) -> None:
    """One process: open the store, wait for the others, then spend $1 at a time."""

    start.wait(60)
    landed = 0
    with SpendLedger(store, schema=schema) as ledger:
        for n in range(20):
            try:
                row = _reserve(ledger, 1.0, cap=12.0, run_id=f"{name}-{n}")
            except BudgetExceeded:
                break
            if n % 2:
                _settle(ledger, row, 1.0)
            landed += 1
    out.put(landed)


def _together(store: str, schema: str | None, count: int = 2) -> int:
    spawn = multiprocessing.get_context("spawn")
    start, out = spawn.Barrier(count), spawn.Queue()
    workers = [
        spawn.Process(target=_spend_until_refused, args=(store, schema, start, out, f"p{n}"))
        for n in range(count)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
        assert worker.exitcode == 0
    return sum(out.get(timeout=5) for _ in workers)


def test_two_processes_cannot_pass_the_account_cap_together(layout) -> None:
    store, schema = layout
    SpendLedger(store, schema=schema).close()
    assert _together(store, schema) == 12
    assert _from_rows(store, schema) == pytest.approx(12.0)


# --- a store 0.1.x wrote


def test_a_cap_counts_what_an_older_keel_already_spent(old_store) -> None:
    store, schema = old_store
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger._kept_totals()
        assert ledger.total() == pytest.approx(7.0)
        assert ledger.total(provider="openai") == pytest.approx(2.0)
        with pytest.raises(BudgetExceeded, match=r"account spend \$7\.00"):
            _reserve(ledger, 3.5, cap=10.0)
        _reserve(ledger, 3.0, cap=10.0)


def test_two_processes_upgrading_one_store_count_the_old_spend_once(old_store) -> None:
    store, schema = old_store
    # $7 of the $12 is gone, so the two get $5 between them.
    assert _together(store, schema) == 5
    assert _has_totals(store, schema)
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger.total() == pytest.approx(12.0) == _from_rows(store, schema)


_DIES = """
    import os, sys
    import keel.store.catalog as catalog
    from keel.spend.ledger import SpendLedger

    store, schema, after = sys.argv[1], sys.argv[2] or None, int(sys.argv[3])
    whole = catalog.totals_ddl

    class Dies(tuple):
        def __iter__(self):
            for n, statement in enumerate(tuple.__iter__(self)):
                if n == after:
                    os._exit(9)
                yield statement
            os._exit(9)

    catalog.totals_ddl = lambda **kind: Dies(whole(**kind))
    SpendLedger(store, schema=schema)
"""


@pytest.mark.parametrize("after", [1, 5, 99])
def test_an_upgrade_killed_midway_leaves_the_old_store_and_the_next_open_finishes(
    old_store, after: int
) -> None:
    store, schema = old_store
    died = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_DIES), store, schema or "", str(after)],
        capture_output=True,
        timeout=60,
    )
    assert died.returncode == 9, died.stderr
    assert not _has_totals(store, schema)
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger._kept_totals()
        assert ledger.total() == pytest.approx(7.0)


def test_an_older_keel_writing_an_upgraded_store_is_still_counted(old_store) -> None:
    """0.1.x opens an upgraded store, since the catalog version is the same, and knows nothing
    of the totals: its plain writes to ``spend`` move them all the same."""

    store, schema = old_store
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger.total() == pytest.approx(7.0)
        _run_sql(
            store,
            schema,
            "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
            "cost_usd, status) VALUES ('2027-03-10T09:00:00+00:00', 'old', 'openai', 'm', 1, 1, "
            "9.0, 'reserved')",
        )
        assert ledger.total() == pytest.approx(16.0)
        _run_sql(
            store,
            schema,
            "UPDATE spend SET status = 'settled', cost_usd = 2.5 WHERE run_id = 'old'",
        )
        assert ledger.total() == pytest.approx(9.5) == _from_rows(store, schema)
        with pytest.raises(BudgetExceeded):
            _reserve(ledger, 1.0, cap=10.0)


def test_keel_migrate_upgrades_a_store_and_says_so_once(old_store, capsys) -> None:
    store, schema = old_store
    where = ["--store", store, *(["--schema", schema] if schema else [])]
    # As for a missing index: what ``keel migrate`` would build fails the check, and is named.
    with pytest.raises(SystemExit) as missing:
        main(["migrate", *where, "--mode", "verify"])
    assert "spend totals are missing" in str(missing.value) and "`keel migrate`" in str(
        missing.value
    )
    assert not _has_totals(store, schema)
    assert "verified" not in capsys.readouterr().out
    main(["migrate", *where])
    assert "added spend totals" in capsys.readouterr().out
    main(["migrate", *where])
    assert "totals" not in capsys.readouterr().out
    main(["migrate", *where, "--mode", "verify"])
    assert capsys.readouterr().out.endswith("verified, nothing changed\n")
    with SpendLedger(store, schema=schema) as ledger:
        assert ledger.total() == pytest.approx(7.0)


def test_a_store_only_verified_counts_every_row_and_names_the_command_once(
    old_store, caplog: pytest.LogCaptureFixture
) -> None:
    """A writer's policy only verifies the store, so it adds no totals. Its caps are right,
    and one line says what makes them fast."""

    store, schema = old_store
    policy = Policy(role="writer", spend_cap=100.0)
    with caplog.at_level(logging.WARNING, logger="keel"):
        for _ in range(2):
            with SpendLedger(store, schema=schema, policy=policy) as ledger:
                with pytest.raises(BudgetExceeded, match=r"account spend \$7\.00"):
                    _reserve(ledger, 3.5, cap=10.0)
    assert not _has_totals(store, schema)
    said = [record.getMessage() for record in caplog.records]
    assert len(said) == 1 and "\n" not in said[0]
    assert "run `keel migrate`" in said[0]
    assert ("keel grants --apply" in said[0]) == (schema is not None)


def test_a_postgres_worker_that_cannot_create_tables_is_told_the_command(
    pg_db: str,  # noqa: F811
    roles,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real roles, from the 0.1.x store to the finished upgrade."""

    with SpendLedger(pg_db) as ledger:
        _settle(ledger, _reserve(ledger, 7.0), 7.0)
    _as_0_1_x(pg_db, "keel")
    (writer,) = roles("writer")
    old_tables = [
        statement.replace(', "keel"."spend_total"', "")
        for statement in grant_statements(writer=writer, roles=frozenset({"writer"}))
    ]
    for statement in old_tables:
        roles.admin.execute(statement)
    as_writer = _as(pg_db, writer)

    def refused_by_the_cap() -> str:
        ledger_module._SAID_SLOW.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="keel"):
            # No policy: the worker would build the totals if it could.
            with SpendLedger(as_writer) as ledger:
                with pytest.raises(BudgetExceeded, match=r"account spend \$7\.00"):
                    _reserve(ledger, 3.5, cap=10.0)
                ledger.release(_reserve(ledger, 1.0, cap=10.0))
        assert len(caplog.records) <= 1
        return "".join(record.getMessage() for record in caplog.records)

    said = refused_by_the_cap()
    assert said.endswith("run `keel migrate` as the store's owner and then `keel grants --apply`")
    main(["migrate", "--store", pg_db])
    # Upgraded, with the grants 0.1.x gave: the worker's writes move totals it cannot read.
    said = refused_by_the_cap()
    assert said.endswith("run `keel grants --apply`") and "migrate" not in said
    for statement in grant_statements(writer=writer, roles=frozenset({"writer"})):
        roles.admin.execute(statement)
    assert refused_by_the_cap() == ""
    with SpendLedger(as_writer) as ledger:
        assert ledger._kept_totals()
        _settle(ledger, _reserve(ledger, 1.0), 1.0)
        assert ledger.total() == pytest.approx(8.0)
    assert _one(pg_db, "keel", "SELECT SUM(units) AS n FROM spend_total") == 8 * 10**9


# --- the UTC day of a charge


# When a charge settled, and whether that is on or after 1 December 2026 in UTC.
_TIMES = {
    "2026-12-01T09:00:00.123456+00:00": True,
    "2026-11-30T23:59:59.999999+00:00": False,
    "2026-12-01T00:00:00+00:00": True,
    "2026-11-30T23:30:00-01:00": True,
    "2026-12-01T00:30:00+01:00": False,
    "2026-12-01T00:30:00.999999+01:00": False,
    "2026-11-30T19:00:00.000001-05:00": True,
    "2026-12-01T05:29:59+05:30": False,
    "2026-12-01T05:30:00+05:30": True,
    "2026-12-01T00:00:00Z": True,
    "2026-11-30T23:59:59.9999Z": False,
    "2026-12-01T00:00:00": True,
    "2026-11-30 23:59:59": False,
    "2026-12-01 00:00:00+00:00": True,
    "2026-12-01T05:29:59+0530": False,
    "2026-12-01T05:30:00.25+0530": True,
    "2026-11-30T19:00-05": True,
    "2026-12-01": True,
    "2026-11-30": False,
    # To the minute or the hour, and finer than a database keeps.
    "2026-12-01T00:00+00:00": True,
    "2026-12-01T00:00": True,
    "2026-12-01T00:00Z": True,
    "2026-11-30T23:59+00:00": False,
    "2026-12-01T00+00:00": True,
    "2026-12-01T00": True,
    "2026-12-01T05+0530": False,
    "2026-11-30T23Z": False,
    "2026-11-30T23:59:59.9999999Z": False,
    "2026-11-30T23:59:59.999999999+00:00": False,
    "2026-12-01T00:59:59.9999999+01:00": False,
}
# Text that names no moment. It counts in every window, so a cap never misses it.
_NO_TIMES = [
    "t",
    "",
    "now",
    "0000-12-01T00:00:00+00:00",
    "2026-13-45T00:00:00+00:00",
    "2026-02-31T00:00:00+00:00",
    "2025-02-29T00:00:00+00:00",
    "2026-11-01T25:00:00+00:00",
    "2026-11-01T00:00:00+01:00:30",
    "2026-11-01T00:00:00+19:00",
    "2026-11-01T00:00:00 PST",
]


@pytest.mark.parametrize("written", ["before the upgrade", "after it"])
@pytest.mark.parametrize("per", ["day", "month"])
def test_a_charge_counts_in_its_utc_day_whatever_offset_it_was_written_with(
    layout, written: str, per: str
) -> None:
    store, schema = layout
    SpendLedger(store, schema=schema).close()
    if written == "before the upgrade":
        _as_0_1_x(store, schema)
    # Powers of two, so a sum says which rows are in it.
    costs = {at: float(2**n) for n, at in enumerate(_TIMES)}
    with fake_clock(datetime(2026, 12, 1, 12, 0, tzinfo=UTC)):
        _run_sql(store, schema, *(_charge(cost, at) for at, cost in costs.items()))
        with SpendLedger(store, schema=schema) as ledger:
            counted = sum(cost for at, cost in costs.items() if _TIMES[at])
            since = window_since(Cap(1.0, per=per))
            assert _kept_and_full(ledger, since=since) == (counted, counted)
            # Taken out of the day they were put into: a delete, then a move to another time.
            first, *rest = costs
            _run_sql(store, schema, f"DELETE FROM spend WHERE at = '{first}'")
            assert _kept_and_full(ledger, since=since) == (counted - 1, counted - 1)
            _run_sql(store, schema, "UPDATE spend SET at = '2026-12-01T00:30:00+01:00'")
            assert _kept_and_full(ledger, since=since) == (0, 0)
            everything = sum(costs[at] for at in rest)
            assert _kept_and_full(ledger) == (everything, everything)


def test_a_charge_at_midnight_to_the_minute_leaves_no_room_in_a_full_read(layout) -> None:
    store, schema = layout
    with (
        fake_clock(datetime(2026, 12, 1, 15, 0, tzinfo=UTC)),
        SpendLedger(store, schema=schema) as ledger,
    ):
        _run_sql(store, schema, _charge(10.0, "2026-12-01T00:00+00:00"))
        for kept in (True, False):
            ledger._totals = kept
            with pytest.raises(BudgetExceeded):
                _reserve(ledger, 1.0, cap=Cap(10.0, per="day"))


def test_a_time_that_is_none_counts_in_every_window_and_breaks_no_write(layout) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        _run_sql(store, schema, *(_charge(2.0**n, at) for n, at in enumerate(_NO_TIMES)))
        _run_sql(store, schema, _charge(5000.0, "2024-02-29T00:00:00+00:00"))
        every = 2.0 ** len(_NO_TIMES) - 1
        assert _kept_and_full(ledger, since="2027-01-01T00:00:00+00:00") == (every, every)


def test_keel_writes_every_time_in_utc_even_on_a_test_clock_that_is_not(layout) -> None:
    store, schema = layout
    west = datetime(2026, 11, 30, 23, 30, tzinfo=timezone(timedelta(hours=-1)))
    with fake_clock(west), SpendLedger(store, schema=schema) as ledger:
        _settle(ledger, _reserve(ledger, 1.0), 1.0)
        found = "SELECT COUNT(*) AS n FROM spend "
        found += "WHERE at > '2026-12-01T00:30:00' AND at < '2026-12-01T00:31'"
        assert _one(store, schema, found) == 1


# --- exact amounts


# 4,000 of these added as floats come to a few billionths of a dollar under, and over, the
# exact total.
@pytest.mark.parametrize("each, cap, too_much", [(10.1, 40401.0, 1.000000002), (33.3, 133201.0, 2)])
def test_many_charges_neither_let_too_much_through_nor_refuse_a_fit(
    layout, each: float, cap: float, too_much: float
) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        _seed(store, schema, 4_000, each, days=1)
        for kept in (True, False):
            ledger._totals = kept
            with pytest.raises(BudgetExceeded):
                _reserve(ledger, too_much, cap=cap)
            ledger.release(_reserve(ledger, 1.0, cap=cap))


@pytest.mark.parametrize(
    "cost, cap",
    [(1e10, 9.1e9), (1.0, 9.1e9), (1e10, 9e9), (1e10, math.inf), (1.0, Cap(1e12, per="day"))],
)
def test_an_amount_too_large_to_count_is_refused_before_it_is_reserved(
    layout, cost: float, cap: float
) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        with pytest.raises(ValueError, match=r"more than Keel can count \(\$9,000,000,000"):
            _reserve(ledger, cost, cap=cap)
        with pytest.raises(ValueError, match="more than Keel can count"):
            ledger.reserve_within(
                account_cap=math.inf,
                spend_cap=max(cap, 1e11) if math.isfinite(cap) else 1e11,
                run_id="r",
                provider="p",
                model="m",
                input_tokens=1,
                output_tokens=1,
                cost_usd=cost,
            )
        assert ledger.rows() == []
        # The most there is still counts to the unit.
        _reserve(ledger, 9e9, cap=9e9)
        with pytest.raises(BudgetExceeded):
            _reserve(ledger, 1e-9, cap=9e9)


def test_the_database_and_python_round_an_amount_to_the_same_units(layout) -> None:
    store, schema = layout
    rng = random.Random(7)
    costs = [0.0, 0.07, 0.1, 0.1 + 0.2, 1e-10, 1e-9, 1.25e-8, 5000.07, 7000.000000001, 3e6 + 0.07]
    costs += [rng.uniform(0, 10 ** rng.randint(-9, 6)) for _ in range(300)]
    # Whole units as a float come back as the same units.
    whole = [rng.randrange(10 ** rng.randint(1, 15)) for _ in range(300)]
    assert [units(n / 1e9) for n in whole] == whole
    # Never under the price, but for the last digits a float cannot hold.
    for cost in costs:
        exact = Fraction(cost) * 10**9
        assert -exact / 10**15 <= units(cost) - exact < 1 + exact / 10**15
    with SpendLedger(store, schema=schema) as ledger:
        _run_sql(store, schema, *(_charge(cost, "2026-12-01T00:00:00+00:00") for cost in costs))
        kept, full = _kept_and_full(ledger)
        assert kept.units == full.units == sum(units(cost) for cost in costs)


# --- writers that are not Keel


def test_two_transactions_in_opposite_order_do_not_deadlock(layout) -> None:
    store, schema = layout
    if schema is None:
        pytest.skip("SQLite has one writer at a time")
    import psycopg

    at = "2026-12-01T00:00:00+00:00"
    with SpendLedger(store, schema=schema) as ledger:
        rows = [_charge(1.0, at, provider, n + 1) for n, provider in enumerate(("a", "b") * 2)]
        _run_sql(store, schema, *rows)
        started, failed = threading.Barrier(2), []

        def write(first: int, second: int) -> None:
            try:
                with psycopg.connect(store, options=f"-c search_path={schema}") as conn:
                    started.wait(10)
                    conn.execute("UPDATE spend SET cost_usd = 2 WHERE id = %s", (first,))
                    time.sleep(0.4)
                    conn.execute("UPDATE spend SET cost_usd = 2 WHERE id = %s", (second,))
            except psycopg.Error as err:
                failed.append(err)

        # Rows 1 and 3 are provider a, 2 and 4 provider b: different rows, the same two totals.
        both = [threading.Thread(target=write, args=args) for args in ((1, 2), (4, 3))]
        for thread in both:
            thread.start()
        for thread in both:
            thread.join(30)
        assert failed == []
        assert _kept_and_full(ledger) == (8.0, 8.0)


def test_another_programs_write_waits_for_keels_write_lock_before_it_locks_a_row(layout) -> None:
    store, schema = layout
    if schema is None:
        pytest.skip("SQLite has one writer at a time")
    import psycopg

    SpendLedger(store, schema=schema).close()
    _run_sql(store, schema, _charge(1.0, "2026-12-01T00:00:00+00:00", row_id=1))
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        with psycopg.connect(store, options=f"-c search_path={schema}") as other:
            other.execute("SET lock_timeout = '300ms'")
            with pytest.raises(psycopg.errors.LockNotAvailable):
                other.execute("UPDATE spend SET cost_usd = 2 WHERE id = 1")
        conn.execute("UPDATE spend SET cost_usd = 3 WHERE id = 1")


_AT = "2026-12-01T00:00:00+00:00"
_COPY = (
    "SELECT id, at, run_id, provider, model, input_tokens, output_tokens, cost_usd + 1, status "
    "FROM spend"
)
_COLUMNS = "id, at, run_id, provider, model, input_tokens, output_tokens, cost_usd, status"
_REPLACES = {
    "the same row": [_charge(1.0, _AT, row_id=7).replace("INSERT", "INSERT OR REPLACE")],
    "another provider and day": [
        _charge(4.0, "2026-11-02T00:00:00+00:00", "openai", 7).replace("INSERT", "REPLACE")
    ],
    "a settled row by a reserved one": [
        _charge(4.0, _AT, row_id=7).replace("INSERT", "REPLACE").replace("settled", "reserved")
    ],
    "every row at once": [f"INSERT OR REPLACE INTO spend({_COLUMNS}) {_COPY}"],
    "an update that takes another row's id": [
        "UPDATE OR REPLACE spend SET id = 7 WHERE id = 8",
        "UPDATE OR REPLACE spend SET id = 9, cost_usd = 5, provider = 'openai' WHERE id = 7",
    ],
    "an ignored insert, then a replace": [
        _charge(9.0, _AT, row_id=7).replace("INSERT", "INSERT OR IGNORE"),
        "UPDATE spend SET cost_usd = 3 WHERE id = 7",
        "UPDATE spend SET id = 700 WHERE id = 7",
        _charge(2.0, _AT, row_id=7),
        _charge(2.5, _AT, row_id=7).replace("INSERT", "INSERT OR REPLACE"),
    ],
    "an upsert": [
        _charge(9.0, _AT, row_id=7) + " ON CONFLICT(id) DO UPDATE SET cost_usd = 6",
        _charge(9.0, _AT, row_id=7) + " ON CONFLICT(id) DO NOTHING",
        _charge(9.0, _AT),
    ],
}


@pytest.mark.parametrize("recursive", ["ON", "OFF"])
@pytest.mark.parametrize("how", _REPLACES)
def test_a_replaced_row_on_sqlite_is_counted_once(tmp_path, how: str, recursive: str) -> None:
    store = str(tmp_path / "s.sqlite")
    with SpendLedger(store) as ledger:
        _run_sql(store, None, *(_charge(1.0, _AT, row_id=n) for n in range(1, 31)))
        other = sqlite3.connect(store, isolation_level=None)
        other.execute(f"PRAGMA recursive_triggers = {recursive}")
        for statement in _REPLACES[how]:
            other.execute(statement)
            _matches_the_rows(ledger)
        other.close()


def test_the_postgres_function_is_nobodys_to_run_and_works_for_spend_only(
    pg_db: str,  # noqa: F811
    roles,  # noqa: F811
) -> None:
    import psycopg

    with SpendLedger(pg_db) as ledger:
        _settle(ledger, _reserve(ledger, 7.0), 7.0)
    (reader, stranger) = roles("reader", "stranger")
    roles.admin.execute(f'GRANT USAGE, CREATE ON SCHEMA keel TO "{stranger}"')
    for role in (reader, stranger):
        may = "SELECT has_function_privilege(%s, 'keel.spend_total_count()', 'EXECUTE')"
        assert roles.admin.execute(may, (role,)).fetchone() == (False,)
    columns = "(provider text, at text, cost_usd float8, status text)"
    attach = (
        "CREATE TRIGGER mine AFTER INSERT ON {table} FOR EACH ROW "
        "EXECUTE FUNCTION keel.spend_total_count()"
    )
    with psycopg.connect(_as(pg_db, stranger), autocommit=True) as conn:
        conn.execute(f"CREATE TABLE keel.mine {columns}")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(attach.format(table="keel.mine"))
    # Even its owner cannot make it count another table, or a "spend" of another schema.
    roles.admin.execute("CREATE SCHEMA elsewhere")
    try:
        for table in ("keel.mine", "elsewhere.spend"):
            roles.admin.execute(f"CREATE TABLE IF NOT EXISTS {table} {columns}")
            roles.admin.execute(attach.format(table=table))
            with pytest.raises(psycopg.Error, match="only.* spend"):
                roles.admin.execute(f"INSERT INTO {table} VALUES ('a', '{_AT}', 1, 'settled')")
    finally:
        roles.admin.execute("DROP SCHEMA elsewhere CASCADE")
        roles.admin.execute("DROP TABLE keel.mine")
    with SpendLedger(pg_db) as ledger:
        assert _kept_and_full(ledger) == (7.0, 7.0)


# --- the version of the triggers


def test_triggers_of_another_version_are_rebuilt_when_older_and_left_when_newer(
    layout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        _settle(ledger, _reserve(ledger, 7.0), 7.0)
    now = catalog.TOTALS_VERSION
    mine = _triggers(store, schema)
    assert mine and all(name.startswith(f"spend_total_v{now}_") for name in mine)
    # A later release opens the store: its own triggers take the place of these.
    shape = catalog._SHAPE
    monkeypatch.setattr(catalog, "TOTALS_VERSION", now + 1)
    monkeypatch.setattr(catalog, "_SHAPE", "the hash of its catalog")
    with SpendLedger(store, schema=schema) as ledger:
        assert _kept_and_full(ledger) == (7.0, 7.0)
    later = _triggers(store, schema)
    assert later and all(name.startswith(f"spend_total_v{now + 1}_") for name in later)
    # This release opens it again: it changes nothing, and reads the rows themselves.
    monkeypatch.setattr(catalog, "TOTALS_VERSION", now)
    monkeypatch.setattr(catalog, "_SHAPE", shape)
    with caplog.at_level(logging.WARNING, logger="keel"):
        with SpendLedger(store, schema=schema) as ledger:
            assert not ledger._kept_totals()
            assert ledger.total() == 7.0
    assert _triggers(store, schema) == later
    said = [record.getMessage() for record in caplog.records]
    assert len(said) == 1 and "newer version of Keel" in said[0]


def test_a_missing_trigger_is_noticed_and_the_totals_built_again(layout) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        _settle(ledger, _reserve(ledger, 7.0), 7.0)
    for name in _triggers(store, schema):
        on = "" if schema is None else " ON spend"
        _run_sql(store, schema, f"DROP TRIGGER {name}{on}", _charge(1.0, _AT))
        with SpendLedger(store, schema=schema) as ledger:
            kept, full = _kept_and_full(ledger)
            assert kept == full
    assert full == 7.0 + len(_triggers(store, schema))


# --- anything, in any order, from two writers


def _matches_the_rows(ledger: SpendLedger) -> None:
    """The totals are, to the unit, what the rows add up to, worked out here in Python."""

    with ledger._lock:
        rows = ledger._conn.execute("SELECT provider, at, cost_usd, status FROM spend").fetchall()
        kept = ledger._conn.execute("SELECT provider, day, units FROM spend_total").fetchall()
    expected: dict[tuple[str, str], int] = {}
    for row in rows:
        if row["status"] in ("reserved", "released", "abandoned"):
            continue
        at = datetime.fromisoformat(str(row["at"]))
        at = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
        key = (str(row["provider"]), at.date().isoformat())
        expected[key] = expected.get(key, 0) + units(row["cost_usd"])
    found = {(str(row["provider"]), str(row["day"])): int(row["units"]) for row in kept}
    assert {key: n for key, n in found.items() if n} == {k: n for k, n in expected.items() if n}


def _random_time(rng: random.Random) -> str:
    at = datetime(2026, 11, 29, tzinfo=UTC) + timedelta(seconds=rng.uniform(0, 4 * 86400))
    zone = timezone(timedelta(minutes=rng.choice([0, 0, 0, 60, -60, 330, -480, 840])))
    text = at.astimezone(zone).isoformat(timespec=rng.choice(["seconds", "microseconds"]))
    return rng.choice([text, text.replace("+00:00", "Z"), text.replace("+00:00", "")])


def _write_at_random(store: str, schema: str | None, seed: int, start: Any) -> None:
    """One writer: 60 transactions of one to four changes, a third of them rolled back."""

    rng = random.Random(seed)
    providers = ("anthropic", "openai", "tool", "hold")
    states = ("settled", "settled", "reserved", "released", "abandoned")
    if start is not None:
        start.wait(60)
    with SpendLedger(store, schema=schema) as ledger:
        for _ in range(60):
            with ledger._lock:
                conn = ledger._conn
                conn.execute("BEGIN IMMEDIATE")
                for _ in range(rng.randint(1, 4)):
                    found = conn.execute("SELECT id FROM spend ORDER BY id").fetchall()
                    one = rng.choice(found)["id"] if found else 0
                    cost = rng.choice([0.07, 0.1, rng.uniform(0, 3), rng.uniform(0, 1e-6)])
                    acts = ["add", "add", "add", "change", "move", "state", "delete"]
                    # SQLite's REPLACE takes a row out without a delete trigger.
                    act = rng.choice(acts + ["replace"] * 2 * (schema is None))
                    if act == "add":
                        conn.execute(
                            "INSERT INTO spend(at, run_id, provider, model, input_tokens, "
                            "output_tokens, cost_usd, status) VALUES (?, 'r', ?, 'm', 1, 1, ?, ?)",
                            (_random_time(rng), rng.choice(providers), cost, rng.choice(states)),
                        )
                    elif act == "replace":
                        put = _charge(cost, _random_time(rng), rng.choice(providers), one)
                        conn.execute(put.replace("INSERT", "INSERT OR REPLACE", 1))
                    elif act == "change":
                        conn.execute("UPDATE spend SET cost_usd = ? WHERE id = ?", (cost, one))
                    elif act == "move":
                        conn.execute(
                            "UPDATE spend SET at = ?, provider = ? WHERE id = ?",
                            (_random_time(rng), rng.choice(providers), one),
                        )
                    elif act == "state":
                        conn.execute(
                            "UPDATE spend SET status = ? WHERE id = ?", (rng.choice(states), one)
                        )
                    else:
                        conn.execute("DELETE FROM spend WHERE id = ?", (one,))
                conn.execute(rng.choice(["COMMIT", "COMMIT", "ROLLBACK"]))


def _agree(store: str, schema: str | None) -> None:
    with (
        fake_clock(datetime(2026, 12, 2, 6, 0, tzinfo=UTC)),
        SpendLedger(store, schema=schema) as ledger,
    ):
        _matches_the_rows(ledger)
        for provider in (None, "anthropic", "openai", "tool"):
            for per in ("lifetime", "day", "month"):
                since = window_since(Cap(1.0, per=per))
                kept, full = _kept_and_full(ledger, provider=provider, since=since)
                assert kept.units == full.units


@pytest.mark.parametrize("seed", range(6))
def test_random_changes_and_rollbacks_keep_the_totals_exact(layout, seed: int) -> None:
    store, schema = layout
    _write_at_random(store, schema, seed, None)
    _agree(store, schema)
    # And built from those rows, as an upgrade does.
    _as_0_1_x(store, schema)
    _agree(store, schema)


def test_two_writers_at_once_keep_the_totals_exact(layout) -> None:
    store, schema = layout
    SpendLedger(store, schema=schema).close()
    spawn = multiprocessing.get_context("spawn")
    start = spawn.Barrier(2)
    writers = [
        spawn.Process(target=_write_at_random, args=(store, schema, seed, start))
        for seed in (101, 102)
    ]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(90)
        assert writer.exitcode == 0
    _agree(store, schema)
