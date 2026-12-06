"""Store basics: events, transactions, statement counts, query plans and the WAL file."""

import json
import math
import os
import re
import sqlite3
import stat
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.support import request_of, store_case

from keel import (
    Policy,
    Step,
    Tool,
    approve,
    cancel_run,
    label,
    recording,
    run,
    run_report,
    run_status,
)
from keel.errors import BudgetExceeded
from keel.llm.fake import FakeLLM
from keel.ops.cli import main as runs_main
from keel.ops.readmodel import load_graph
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.events import Event, EventLog
from keel.store.names import SqliteConnection
from keel.store.pgconn import PgConnection
from keel.store.readonly import ReadStore, open_readonly

MON = datetime(2026, 11, 2, tzinfo=UTC)


def _event(event_id: str, value: str, effective: datetime) -> Event:
    return Event(
        event_id=event_id,
        entity="run-1",
        field="approval",
        value=value,
        effective_at=effective,
        recorded_at=MON,
        source="test",
    )


def test_an_event_is_stored_once_in_arrival_order_with_its_effective_time() -> None:
    late = MON - timedelta(days=3)
    with Store() as store:
        log = EventLog(store)
        assert log.append(_event("a", "first", MON)) is True
        assert log.append(_event("a", "again", MON)) is False
        assert store.fetchone("SELECT MAX(seq) AS head FROM events")["head"] == 1
        assert log.append(_event("b", "late", late)) is True
        rows = store.fetchall("SELECT event_id, value, effective_at FROM events ORDER BY seq")
        assert [(row["event_id"], row["value"]) for row in rows] == [("a", "first"), ("b", "late")]
        assert rows[1]["effective_at"] == late.isoformat()


def test_append_joins_the_callers_transaction() -> None:
    with Store() as store:
        log = EventLog(store)
        try:
            with store.transaction() as conn:
                log.append(_event("gone", "yes", MON), conn=conn)
                raise RuntimeError("rolled back")
        except RuntimeError:
            pass
        assert store.fetchone("SELECT COUNT(*) AS n FROM events")["n"] == 0


# The tables that grow with every run. ``jobs`` and ``schema_migrations`` are read whole by
# design: one row per plan, and one row per catalog version.
HOT = ("idempotency", "spend", "spans", "events", "run_parent", "run_fence")
_READS = ("SELECT", "WITH", "UPDATE", "DELETE")
STEPS = (
    Step("lookup", tool="lookup", args={"name": "Dana"}, system="directory"),
    Step("outline", prompt="List."),
    Step("draft", prompt="Write."),
    Step("ok", approval=True),
)


def _work(store: str, schema: str | None) -> None:
    """Runs to an approval and on to done, a replay, a tenant under a cap, a child run, and
    the reads and actions an operator makes."""

    def start(run_id: str, steps=STEPS, **more):
        return run(
            name="note",
            goal="Follow up",
            steps=steps,
            tools=(Tool("lookup", lambda name: {"name": name}),),
            store=store,
            schema=schema,
            model=lambda step: f"reply for {step.step}",
            run_id=run_id,
            spend_cap=0.5,
            call_cost=0.01,
            tool_allow={"directory"},
            **more,
        )

    assert start("parent").status == "waiting"
    assert start("parent").status == "waiting"
    assert start("child").status == "waiting"
    capped = Policy(spend_cap=1, tenant_caps={"tenant-a": 0.5}, tools=frozenset({"directory"}))
    assert start("rented", tenant_id="tenant-a", policy=capped).status == "waiting"
    assert start("rented", tenant_id="tenant-a", policy=capped).status == "waiting"
    assert start("child").status == "waiting"
    with SpendLedger(store, schema=schema) as ledger:
        ledger.link_parent("child", "parent")
        assert ledger.total("parent") == pytest.approx(0.02)
    assert run_status(store, "parent", schema=schema).status == "waiting"
    assert run_status(store, "child", schema=schema).status == "waiting"
    assert run_report(store, "parent", schema=schema)
    tables = ["--store", store] + (["--schema", schema] if schema else [])
    assert runs_main(["show", "parent", *tables]) == 0
    with open_readonly(store, schema=schema) as reader:
        assert load_graph(reader, "parent").node("run:parent") is not None
    assert recording(store, "parent", schema=schema).run_id == "parent"
    approve(
        store,
        "parent",
        "ok",
        by="lead",
        schema=schema,
        request=request_of(store, "parent", "ok", schema=schema),
    )
    assert start("parent").status == "done"
    label(store, "parent", "hit", by="lead", schema=schema)
    cancel_run(store, "child", by="me", schema=schema)


def _sqlite_plans(store: str, monkeypatch) -> dict[str, list[str]]:
    seen: dict[str, tuple] = {}
    connect = sqlite3.connect

    class Traced(sqlite3.Connection):
        def execute(self, sql, params=()):
            if sql.lstrip().upper().startswith(_READS):
                seen.setdefault(" ".join(sql.split()), tuple(params))
            return super().execute(sql, params)

    def traced(*args, **kwargs):
        kwargs.setdefault("factory", Traced)
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", traced)
    _work(store, None)
    monkeypatch.undo()
    conn = connect(store)
    try:
        return {
            sql: [str(row[3]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]
            for sql, params in seen.items()
        }
    finally:
        conn.close()


def _postgres_plans(store: str, schema: str, monkeypatch) -> dict[str, list[str]]:
    import psycopg
    from psycopg import sql as pgsql

    seen: dict[str, tuple] = {}
    execute = psycopg.Connection.execute

    def traced(self, query, params=None, **kwargs):
        if isinstance(query, str) and query.lstrip().upper().startswith(_READS):
            seen.setdefault(" ".join(query.split()), tuple(params or ()))
        return execute(self, query, params, **kwargs)

    monkeypatch.setattr(psycopg.Connection, "execute", traced)
    _work(store, schema)
    monkeypatch.undo()
    plans: dict[str, list[str]] = {}
    # A client-side cursor binds the values into the text: EXPLAIN takes no parameters.
    with psycopg.connect(store, autocommit=True, cursor_factory=psycopg.ClientCursor) as conn:
        conn.execute(pgsql.SQL("SET search_path TO {}").format(pgsql.Identifier(schema)))
        # A table this small is always read whole. With that plan priced out, the planner
        # shows an index wherever one can answer the statement.
        conn.execute("SET enable_seqscan = off")
        for text, params in seen.items():
            if "pg_" in text or "information_schema" in text:
                continue
            rows = conn.execute("EXPLAIN " + text, params or None).fetchall()
            plans[text] = [str(row[0]) for row in rows]
    return plans


def _scans(plans: dict[str, list[str]], pattern: str) -> dict[str, list[str]]:
    scan = re.compile(pattern)
    return {sql: plan for sql, plan in plans.items() if any(scan.search(line) for line in plan)}


def test_the_statements_of_a_run_and_its_reads_scan_no_table(layout, monkeypatch) -> None:
    store, schema = layout
    if schema is None:
        plans = _sqlite_plans(store, monkeypatch)
        tables = "|".join(f"keel_{name}" for name in HOT)
        assert _scans(plans, rf"^SCAN ({tables})\b") == {}
        # SQLite builds a throwaway index for a join it has none for; ``run_parent`` had that.
        assert _scans(plans, "AUTOMATIC") == {}
    else:
        plans = _postgres_plans(store, schema, monkeypatch)
        assert _scans(plans, rf"Seq Scan on ({'|'.join(HOT)})\b") == {}
    assert len(plans) > 40


def test_prefix_range_names_the_next_text_after_a_prefix() -> None:
    assert prefix_range("run:") == ("run:", "run;")
    assert prefix_range("keel|tenant|") == ("keel|tenant|", "keel|tenant}")
    assert prefix_range("100%_:") == ("100%_:", "100%_;")
    assert prefix_range("é") == ("é", "ê")
    # The last code point has no next one, so the character before it moves on.
    assert prefix_range("a\U0010ffff") == ("a\U0010ffff", "b")
    assert prefix_range("a\U0010ffff\U0010ffff") == ("a\U0010ffff\U0010ffff", "b")
    # UTF-8 has no surrogates, so the text after U+D7FF starts at U+E000.
    assert prefix_range("\ud7ff") == ("\ud7ff", "\ue000")
    for nothing_after in ("", "\U0010ffff", "\U0010ffff\U0010ffff"):
        with pytest.raises(ValueError, match="key prefix"):
            prefix_range(nothing_after)


# Keys chosen to break a prefix match that is not by bytes: LIKE wildcards, punctuation and
# case that a language collation ignores or folds, text past ASCII, and the last code point.
_KEYS = tuple(
    "r|r:|r:a|r:%|r:_|r:é|r:\U0010ffff|r:\U0010ffff:x|r;|r-:a|r :a|R:a|ra:b|r%:a|r_:a|rx:a"
    "|100%:a|100%:b|100x:a|é:1|é:2|ê:1|e:1|a\U0010ffff|a\U0010ffffx|a\U0010fffe|b"
    "|\ud7ff:1|\ue000:1".split("|")
)
_PREFIXES = ("r:", "r", "r:\U0010ffff", "r%:", "r_:", "100%:", "é:", "a\U0010ffff", "\ud7ff:", "R:")


def test_a_key_range_finds_exactly_the_keys_with_the_prefix(layout) -> None:
    store, schema = layout
    with Store(store, policy=None, schema=schema) as db, db.transaction() as conn:
        for key in _KEYS:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, '', 'completed', NULL, '')",
                (key,),
            )

    with open_readonly(store, schema=schema) as reader:
        for prefix in _PREFIXES:
            rows = reader.fetchall(
                f"SELECT key FROM idempotency WHERE {KEY_STARTS}", prefix_range(prefix)
            )
            assert sorted(str(row["key"]) for row in rows) == sorted(
                key for key in _KEYS if key.startswith(prefix)
            ), prefix


def test_no_account_cap_skips_the_sum_of_the_whole_ledger(layout, monkeypatch) -> None:
    store, schema = layout
    with SpendLedger(store, schema=schema) as ledger:
        summed: list[str | None] = []
        whole = ledger._sum

        def noted(run_id=None, *, provider=None, since=None):
            summed.append(run_id)
            return whole(run_id, provider=provider, since=since)

        monkeypatch.setattr(ledger, "_sum", noted)
        charge = dict(provider="fake", model="m", input_tokens=1, output_tokens=1, cost_usd=0.4)

        ledger.reserve_within(account_cap=math.inf, spend_cap=1.0, run_id="a", **charge)
        assert summed == []

        # With a cap the sum is read, and it still refuses what does not fit.
        ledger.reserve_within(account_cap=1.0, spend_cap=1.0, run_id="b", **charge)
        assert summed == [None]
        with pytest.raises(BudgetExceeded, match=r"account spend \$0\.80"):
            ledger.reserve_within(account_cap=1.0, spend_cap=1.0, run_id="c", **charge)


_SPEND = (
    "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, cost_usd, "
    "status, step_key) VALUES ('2026-01-01', ?, 'fake', 'm', 0, 0, ?, 'settled', ?)"
)
_CAP = (
    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
    "VALUES (?, 't', 'completed', ?, '')"
)


def _family(store: str, root: str, links: list[tuple[str, str]]) -> None:
    """``root`` with $1 settled and a cap, and a $0.01 run for each ``(child, parent)`` link."""

    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(_SPEND, (root, 1.0, f"{root}:plan"))
        conn.execute(_CAP, (f"{root}:wrap_cap", json.dumps({"kind": "wrap_cap", "cap": 99})))
        for child, parent in links:
            conn.execute(
                "INSERT INTO run_parent(run_id, parent_run_id) VALUES (?, ?)", (child, parent)
            )
            if child != root:
                conn.execute(_SPEND, (child, 0.01, f"{child}:plan"))


def _wide(root: str, width: int) -> list[tuple[str, str]]:
    return [(f"{root}-c{n}", root) for n in range(width)]


def _deep(root: str, depth: int) -> list[tuple[str, str]]:
    names = [root, *(f"{root}-d{n}" for n in range(depth))]
    return list(zip(names[1:], names[:-1], strict=True))


class _Counted:
    """Count the statements every ``ReadStore`` runs while the test reads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.n = 0
        fetchall, fetchone = ReadStore.fetchall, ReadStore.fetchone

        def counted_all(reader: ReadStore, sql: str, params: Any = ()) -> Any:
            self.n += 1
            return fetchall(reader, sql, params)

        def counted_one(reader: ReadStore, sql: str, params: Any = ()) -> Any:
            self.n += 1
            return fetchone(reader, sql, params)

        monkeypatch.setattr(ReadStore, "fetchall", counted_all)
        monkeypatch.setattr(ReadStore, "fetchone", counted_one)

    def reads(self, call: Any) -> int:
        self.n = 0
        call()
        return self.n


def _views(store: str, run_id: str, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    def show() -> None:
        assert runs_main(["show", run_id, "--store", store, "--json"]) == 0
        capsys.readouterr()

    return {
        "run_status": lambda: run_status(store, run_id),
        "run_report": lambda: run_report(store, run_id),
        "keel runs show": show,
    }


def test_a_parents_views_read_the_same_number_of_statements_for_any_number_of_child_runs(
    tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    store, few = store_case(tmp_path, backend, "few")
    many = f"{few}-many"
    _family(store, few, _wide(few, 2))
    _family(store, many, _wide(many, 2000))
    counted = _Counted(monkeypatch)

    small = {name: counted.reads(call) for name, call in _views(store, few, capsys).items()}
    large = {name: counted.reads(call) for name, call in _views(store, many, capsys).items()}

    assert large == small
    status = run_status(store, many)
    assert status.child_runs == 2000
    assert round(status.with_children.settled_usd, 6) == 21.0


def test_a_tree_a_thousand_runs_deep_reads_whole(tmp_path: Path, backend: str) -> None:
    store, root = store_case(tmp_path, backend, "deep")
    _family(store, root, _deep(root, 1000))

    status = run_status(store, root)
    report = run_report(store, root)

    assert status.child_runs == report["spend"]["child_runs"] == 1000
    assert round(status.with_children.settled_usd, 6) == 11.0
    assert round(report["spend"]["with_children"]["settled_usd"], 6) == 11.0
    # The deepest run counts only itself.
    assert run_status(store, f"{root}-d999").child_runs == 0


@pytest.mark.parametrize("shape", ["two runs", "itself"])
def test_a_run_that_is_its_own_ancestor_reads_each_run_once(
    tmp_path: Path, backend: str, shape: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "loop")
    other = f"{run_id}-b"
    if shape == "itself":
        _family(store, run_id, [(run_id, run_id)])
    else:
        _family(store, run_id, [(other, run_id), (run_id, other)])

    status = run_status(store, run_id)
    report = run_report(store, run_id)

    runs = 1 if shape == "itself" else 2
    assert status.child_runs == report["spend"]["child_runs"] == runs - 1
    assert round(report["spend"]["with_children"]["settled_usd"], 6) == round(
        1.0 + 0.01 * (runs - 1), 6
    )


def _reserve(ledger: SpendLedger, run_id: str, cap: float) -> int:
    return ledger.reserve_within(
        account_cap=math.inf,
        spend_cap=cap,
        run_id=run_id,
        provider="fake",
        model="m",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.5,
    )


class _CountingConn:
    """A ledger connection that counts its statements."""

    def __init__(self, conn: Any) -> None:
        self.conn = conn
        self.n = 0

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        self.n += 1
        return self.conn.execute(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.conn, name)


def test_a_child_runs_reservation_reads_its_tree_in_fixed_statements(
    tmp_path: Path, backend: str
) -> None:
    store, few = store_case(tmp_path, backend, "capped")
    deep = f"{few}-deep"
    _family(store, few, _deep(few, 2))
    _family(store, deep, _deep(deep, 1000))
    ledger = SpendLedger(store, policy=None)
    counting = _CountingConn(ledger._conn)
    ledger._conn = counting
    try:
        _reserve(ledger, f"{few}-d1", 99.0)
        small = counting.n
        # The whole tree has $11 settled, so $0.50 more is refused below $11.50.
        with pytest.raises(BudgetExceeded, match=f"run {deep} spend"):
            _reserve(ledger, f"{deep}-d999", 11.4)
        counting.n = 0
        _reserve(ledger, f"{deep}-d999", 11.6)
        assert counting.n == small
    finally:
        ledger._conn = counting.conn
        ledger.close()


def test_a_run_on_a_cycle_spends_against_its_own_cap_and_the_cycle_counts_once(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "cyclecap")
    other = f"{run_id}-b"
    _family(store, run_id, [(other, run_id), (run_id, other)])
    with SpendLedger(store, policy=None) as ledger:
        # $1.01 is held across the two runs, so $0.50 more fits under $1.60 only.
        with pytest.raises(BudgetExceeded, match=f"run {run_id} spend"):
            _reserve(ledger, run_id, 1.5)
        _reserve(ledger, run_id, 1.6)


def test_a_child_whose_parent_has_no_rows_spends_and_reads_against_that_parent(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "noparent")
    child = f"{run_id}-child"
    with SpendLedger(store, policy=None) as ledger:
        # The parent never reserved, settled or stored anything: only the link names it.
        ledger.link_parent(child, run_id)
        with ledger._lock:
            ledger._conn.execute(_SPEND, (child, 0.3, f"{child}:a"))
        with pytest.raises(BudgetExceeded, match=f"run {run_id} spend"):
            _reserve(ledger, child, 0.7)
        _reserve(ledger, child, 0.9)
    assert run_status(store, child).settled_usd == pytest.approx(0.3)
    parent = run_status(store, run_id)
    assert parent.settled_usd == pytest.approx(0.3)
    assert parent.reserved_usd == pytest.approx(0.5)


def _journal(path: Path, mode: str | None = None) -> str:
    raw = sqlite3.connect(path)
    try:
        sql = "PRAGMA journal_mode" if mode is None else f"PRAGMA journal_mode={mode}"
        return str(raw.execute(sql).fetchone()[0])
    finally:
        raw.close()


def _run(path: Path) -> str:
    return run(
        name="note",
        goal="Write a note",
        steps=[Step("plan"), Step("draft")],
        store=str(path),
        run_id="r",
        model=FakeLLM({"plan": "a plan", "draft": "a draft"}, call_cost=0.01),
    ).status


@pytest.mark.parametrize("when", ["before the catalog", "after the catalog"])
def test_a_store_already_in_wal_mode_runs_replays_and_reads(
    tmp_path: Path, when: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "wal.sqlite"
    if when == "before the catalog":
        assert _journal(path, "WAL") == "wal"
        Store(str(path)).close()
    else:
        Store(str(path)).close()
        assert _journal(path, "WAL") == "wal"

    assert _run(path) == "done"
    assert _run(path) == "done"

    status = run_status(str(path), "r")
    assert (status.status, round(status.settled_usd, 6)) == ("done", 0.02)
    assert [step["status"] for step in run_report(str(path), "r")["steps"]] == ["done", "done"]
    assert runs_main(["show", "r", "--store", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"
    # Keel leaves the file's mode as it found it.
    assert _journal(path) == "wal"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only directory")
@pytest.mark.parametrize("mode", ["delete", "wal"])
def test_a_reader_that_cannot_write_the_directory_reads_a_rollback_file_and_names_wal(
    tmp_path: Path, mode: str
) -> None:
    home = tmp_path / "store"
    home.mkdir()
    path = home / "s.sqlite"
    Store(str(path)).close()
    _journal(path, mode)
    assert _run(path) == "done"
    # A checkpointed WAL file with its -wal and -shm files gone, as after a clean close.
    for tail in ("-wal", "-shm"):
        Path(f"{path}{tail}").unlink(missing_ok=True)
    path.chmod(stat.S_IRUSR)
    home.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if mode == "delete":
            assert run_status(str(path), "r").status == "done"
        else:
            with pytest.raises(sqlite3.OperationalError) as raised:
                run_status(str(path), "r")
            said = str(raised.value)
            assert "WAL journal mode, which Keel does not support" in said
            assert f"{path}-shm" in said
            assert "PRAGMA journal_mode=DELETE" in said
    finally:
        home.chmod(stat.S_IRWXU)
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)


# This run's 38 tool steps and 12 model steps sent 32.0 statements a step on SQLite and 32.1
# on Postgres, as many as before the fence (31.9 and 32.1). A separate fence read per claim,
# checkpoint and boundary sent 36.7 and 36.8. Each try now opens its span when it begins, so
# the trace can time a step from its start. A first try's span opens with one insert in the
# transaction that reads whether the step is done (a retry, or a tool a person must approve
# first, opens its own), and the close reads the span and its parent in one: 32.2 a step.
_PER_STEP = 33
_STEPS = 50


@pytest.fixture
def statements(monkeypatch: pytest.MonkeyPatch) -> Iterator[Counter[str]]:
    """Count each statement a store connection sends, by the wrapper class that sent it."""

    sent: Counter[str] = Counter()
    for cls in (SqliteConnection, PgConnection):
        real = cls.execute

        def counted(
            self: object, sql: str, params: object = (), _real: Callable[..., object] = real
        ) -> object:
            sent[type(self).__name__] += 1
            return _real(self, sql, params)

        monkeypatch.setattr(cls, "execute", counted)
    yield sent


def test_a_fifty_step_run_sends_a_bounded_number_of_statements(
    tmp_path: Path, backend: str, statements: Counter[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "count")
    steps = tuple(
        Step(f"m{i}") if i % 4 == 3 else Step(f"s{i}", tool="t", system="x") for i in range(_STEPS)
    )

    def start(run_id: str) -> str:
        return run(
            name="count",
            goal="g",
            steps=steps,
            tools=(Tool("t", lambda: {"ok": True}),),
            store=store,
            run_id=run_id,
            model=lambda step: "ok",
            call_cost=0.0001,
            spend_cap=10.0,
            tool_allow={"x"},
        ).status

    # A first run creates the store, so the counted run sends no migration statements.
    assert start(f"{run_id}-warm") == "done"
    statements.clear()

    assert start(run_id) == "done"

    sent = sum(statements.values())
    assert sent <= _PER_STEP * _STEPS, f"{sent} statements for {_STEPS} steps"


_BIG = "x" * 200_000


def _cap_pages(conn: object) -> None:
    pages = conn.execute("PRAGMA page_count").fetchone()[0]  # type: ignore[attr-defined]
    conn.execute(f"PRAGMA max_page_count = {pages + 2}")  # type: ignore[attr-defined]


def test_a_full_disk_inside_a_store_transaction_or_a_ledger_write_raises_the_full_disk(
    tmp_path: Path,
) -> None:
    # SQLite ends the transaction itself on a full disk, so a ROLLBACK after it raised "cannot
    # rollback - no transaction is active" in place of the error that happened.
    store = Store(str(tmp_path / "store.sqlite"), policy=None)
    _cap_pages(store._conn)
    with pytest.raises(sqlite3.OperationalError, match="full"), store.transaction() as conn:
        conn.execute(
            "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
            "cost_usd, status) VALUES ('t', 'r', 'p', ?, 0, 0, 0, 'settled')",
            (_BIG,),
        )
    with store.transaction() as conn:
        conn.execute("UPDATE spend SET status = status WHERE 1 = 0")
    store.close()
    with SpendLedger(str(tmp_path / "ledger.sqlite"), policy=None) as ledger:
        _cap_pages(ledger._conn)
        with pytest.raises(sqlite3.OperationalError, match="full"):
            ledger.reserve_within(
                account_cap=10.0,
                spend_cap=10.0,
                run_id="r",
                provider="p",
                model=_BIG,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.1,
            )


@pytest.mark.parametrize(
    ("statement", "expected", "identity"),
    [
        pytest.param(
            "INSERT OR IGNORE INTO events(event_id, entity, field, value, effective_at,"
            " recorded_at, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ["ON CONFLICT DO NOTHING RETURNING seq", "%s, %s, %s, %s, %s, %s, %s"],
            "seq",
            id="insert-or-ignore",
        ),
        pytest.param(
            "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
            "cost_usd, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved')",
            ["RETURNING id"],
            "id",
            id="plain-insert",
        ),
        pytest.param(
            "INSERT OR IGNORE INTO jobs(id, body) VALUES (?, ?)",
            ["ON CONFLICT DO NOTHING"],
            None,
            id="insert-without-identity",
        ),
        pytest.param(
            "SELECT 1 FROM spend WHERE CAST(lease_expires_at as real) <= ?",
            ["CAST(lease_expires_at AS DOUBLE PRECISION) <= %s"],
            None,
            id="real-cast",
        ),
        pytest.param(
            "SELECT 1 FROM spend WHERE CAST(lease_expires_at AS REAL) <= "
            "((julianday('now') - 2440587.5) * 86400.0) AND run_id = ?",
            ["((extract(epoch from now()) / 86400.0 + 2440587.5) - 2440587.5)", "run_id = %s"],
            None,
            id="julianday-now",
        ),
        pytest.param(
            "SELECT '?' AS mark, \"a?b\", note FROM t WHERE id = ? AND note = 'a?b' -- ?\n"
            "AND extra = $$ ? $$ /* ? */ AND tagged = $q$ ? $q$",
            ["'?'", "'a?b'", '"a?b"', "-- ?", "$$ ? $$", "/* ? */", "$q$ ? $q$", "id = %s"],
            None,
            id="quoted-question-marks",
        ),
    ],
)
def test_a_statement_keeps_its_meaning_on_postgres(
    statement: str, expected: list[str], identity: str | None
) -> None:
    from keel.store.dialect import adapt_sql

    sql, returned = adapt_sql(statement)
    for part in expected:
        assert part in sql
    assert returned == identity
    for gone in ("INSERT OR IGNORE", "julianday", " real)"):
        assert gone not in sql
    if identity is None and statement.startswith("INSERT"):
        assert "RETURNING" not in sql
    assert sql.count("%s") == statement.count("?") - (7 if "'?'" in statement else 0)
