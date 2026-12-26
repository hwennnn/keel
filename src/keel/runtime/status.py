"""Read one run's spend and status without reserving, settling or migrating.

``run_status`` opens the store read-only, once. It sums the run's spend rows (and its child
runs'), counts fenced spans, and reads the status, the pending wait and the cancel and failed
marks. ``measure_spend``, ``spend_rows``, ``fenced_count`` and ``spend_totals`` are the pieces
the dashboard, ``keel runs`` and the report reuse on a connection they already hold.
"""

import math
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from keel._clock import epoch
from keel._money import usd
from keel.api import RunStatus, SpendMeasure, SpendTotal
from keel.runtime.control import (
    Reader,
    pruned_at,
    stopped_by_cap,
    stopped_by_limit,
    stored_cap,
    view_run,
)
from keel.runtime.keys import check_run_id
from keel.spend.ledger import HOLD_PROVIDER, subtree_sql
from keel.store.db import Store
from keel.store.dialect import existing_store, is_postgres
from keel.store.readonly import ReadStore, open_readonly
from keel.store.types import Params, Query, Row, Rows


def run_status(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    spend_cap: float | None = None,
    schema: str | None = None,
) -> RunStatus:
    """Read one run without reserving, settling or migrating.

    Omit ``spend_cap`` to compare against the stored cap: the ``wrap_cap`` row, the run's own
    ``spend_cap`` row, the cap a plain ``wrap`` reserved against when ``run()`` never started
    the run. ``charged_usd`` matches ``SpendLedger.total``: an
    expired reservation is not a charge, a live lease still is. ``status``, ``failed``,
    ``waiting``, ``wait_name`` and ``cancelled`` come from one statement, so they describe the
    run at one moment; the spend figures are read beside it. ``status`` is None when the store
    has no evidence that the run started, and ``pruned_at`` tells a run that was pruned from one
    that never ran. Raises ``UnknownStore`` for a missing SQLite file.
    """

    store = existing_store(store, "run_status")
    run_id = check_run_id(run_id)
    with open_readonly(store, schema=schema) as reader:
        query = ReaderQuery(reader)
        counted, rows = _counted(query, _columns(reader, "spend"), run_id)
        fenced = _fenced(query, _columns(reader, "spans"), "?", counted)
        view = view_run(reader, run_id)
        pruned = pruned_at(reader, run_id)
        if spend_cap is None:
            spend_cap = stored_cap(reader, run_id)
    measured = measure_spend(
        [row for one in counted for row in rows[one]], fenced=fenced, spend_cap=spend_cap
    )
    totals = _totals(run_id, rows)
    return RunStatus(
        run_id=run_id,
        spend_cap=spend_cap,
        reserved=measured.reserved,
        reserved_usd=measured.reserved_usd,
        settled=measured.settled,
        settled_usd=measured.settled_usd,
        released=measured.released,
        charged_usd=measured.charged_usd,
        fenced=measured.fenced,
        late_billed=measured.late_billed,
        late_billed_usd=measured.late_billed_usd,
        over_cap=measured.over_cap,
        waiting=bool(view.wait_name),
        wait_name=view.wait_name,
        wait_deadline=view.wait_deadline,
        paused=bool(view.paused),
        pause_reason=view.paused,
        cancelled=view.cancelled,
        failed=view.status == "failed",
        ready=view.ready,
        status=view.status,
        own=totals.own,
        with_children=totals.with_children,
        child_runs=totals.child_runs,
        stopped_by_cap=stopped_by_cap(view.failed),
        stopped_by_limit=stopped_by_limit(view.failed),
        pruned_at=pruned,
    )


@dataclass(frozen=True)
class RunTotals:
    """A run's own spend, its spend with every run below it, and how many runs those are."""

    own: SpendTotal
    with_children: SpendTotal
    child_runs: int


def spend_totals(conn: Query, columns: set[str], mark: str, run_id: str) -> RunTotals:
    """``run_id``'s ``RunTotals`` from its spend rows and those of the runs below it.

    ``columns``, ``mark`` and the rows counted are as in ``spend_rows``. A store with no
    ``run_parent`` table has no child runs.
    """

    tree = _tree(conn, run_id, mark)
    return _totals(run_id, _rows_by_run(conn, columns, mark, tree))


def run_spend(reader: ReadStore, run_id: str) -> tuple[SpendMeasure, RunTotals]:
    """The spend ``run_status`` counts for ``run_id``, and its ``RunTotals``, from the same rows."""

    counted, rows = _counted(ReaderQuery(reader), _columns(reader, "spend"), run_id)
    return measure_spend([row for one in counted for row in rows[one]]), _totals(run_id, rows)


def _counted(
    query: Query, columns: set[str], run_id: str
) -> tuple[list[str], dict[str, list[tuple[str, float, bool]]]]:
    """The runs whose rows ``run_status`` counts for ``run_id``, and the spend rows of it and
    every run below it. A child counts only its own rows; a root's include every run below."""

    tree = _tree(query, run_id, "?")
    rows = _rows_by_run(query, columns, "?", tree)
    return [run_id] if len(tree) > 1 and _has_parent(query, run_id, "?") else tree, rows


def totals_of(reader: ReadStore, runs: Sequence[str]) -> dict[str, tuple[SpendMeasure, RunTotals]]:
    """The own spend of each of ``runs`` and its ``RunTotals``, read together. Only a run that
    has child runs takes statements of its own."""

    conn, columns = ReaderQuery(reader), _columns(reader, "spend")
    marks = ", ".join("?" for _ in runs)
    rows: dict[str, list[tuple[str, float, bool]]] = {run: [] for run in runs}
    for run, status, cost, late in _spend(
        conn, columns, "?", "", f"run_id IN ({marks})", tuple(runs)
    ):
        rows[run].append((status, cost, late))
    try:
        found = reader.fetchall(
            f"SELECT DISTINCT parent_run_id AS id FROM run_parent WHERE parent_run_id IN ({marks})",
            tuple(runs),
        )
    except Exception as err:
        if not _missing_run_parent(err):
            raise
        found = []
    parents = {str(row["id"]) for row in found}
    return {
        run: (
            measure_spend(rows[run]),
            spend_totals(conn, columns, "?", run)
            if run in parents
            else _totals(run, {run: rows[run]}),
        )
        for run in runs
    }


def child_runs_words(own_usd: float, with_children_usd: float, child_runs: int) -> str:
    """How every view labels a parent's spend: ``$0.12 own, $0.40 with 3 child runs``.

    Dollars as the dashboard prints them (``keel._money.usd``), so a sub-cent sum keeps its
    digits and never reads ``$0.00``.
    """

    runs = "child run" if child_runs == 1 else "child runs"
    return f"{usd(own_usd)} own, {usd(with_children_usd)} with {child_runs} {runs}"


def _totals(run_id: str, rows: dict[str, list[tuple[str, float, bool]]]) -> RunTotals:
    every = [row for found in rows.values() for row in found]
    return RunTotals(_total(rows[run_id]), _total(every), len(rows) - 1)


def _total(rows: list[tuple[str, float, bool]]) -> SpendTotal:
    measured = measure_spend(rows)
    return SpendTotal(settled_usd=measured.settled_usd, charged_usd=measured.charged_usd)


def _rows_by_run(
    conn: Query, columns: set[str], mark: str, tree: list[str]
) -> dict[str, list[tuple[str, float, bool]]]:
    """The spend rows of every run in ``tree`` (``_tree``'s list), read in one statement."""

    found: dict[str, list[tuple[str, float, bool]]] = {one: [] for one in tree}
    if len(tree) == 1:
        # Also a store with no ``run_parent`` table, which the subtree query would name.
        rows = _spend(conn, columns, mark, "", f"run_id = {mark}", (tree[0],))
    else:
        rows = _spend(conn, columns, mark, subtree_sql(mark), _IN_SUBTREE, (tree[0],))
    for run, status, cost, late in rows:
        found.setdefault(run, []).append((status, cost, late))
    return found


class ReaderQuery:
    """Adapt a reader's ``fetchone`` and ``fetchall`` to the ``execute`` that ``spend_rows`` and
    ``fenced_count`` call."""

    def __init__(self, reader: Reader) -> None:
        self._reader = reader

    def execute(self, sql: str, params: Params = ()) -> Rows:
        return _Result(self._reader, sql, params)


class _Result:
    def __init__(self, reader: Reader, sql: str, params: Params) -> None:
        self._reader = reader
        self._sql = sql
        self._params = params

    def fetchall(self) -> list[Row]:
        return self._reader.fetchall(self._sql, self._params)

    def fetchone(self) -> Row | None:
        return self._reader.fetchone(self._sql, self._params)


def measure_spend(
    rows: list[tuple[str, float, bool]],
    *,
    fenced: int = 0,
    spend_cap: float | None = None,
) -> SpendMeasure:
    """Measure spend from rows the caller already read, without opening a store."""

    reserved = [row for row in rows if row[0] == "reserved"]
    settled = [row for row in rows if row[0] == "settled"]
    late = [row for row in settled if row[2]]
    reserved_usd = _dollars(reserved)
    settled_usd = _dollars(settled)
    charged = reserved_usd + settled_usd
    over = False
    if spend_cap is not None:
        over = charged > spend_cap and not math.isclose(charged, spend_cap)
    return SpendMeasure(
        reserved=len(reserved),
        reserved_usd=reserved_usd,
        settled=len(settled),
        settled_usd=settled_usd,
        released=sum(row[0] in ("released", "abandoned") for row in rows),
        charged_usd=charged,
        fenced=fenced,
        late_billed=len(late),
        late_billed_usd=_dollars(late),
        spend_cap=spend_cap,
        over_cap=over,
    )


def _dollars(rows: list[tuple[str, float, bool]]) -> float:
    return float(sum(row[1] for row in rows))


def _columns(reader: ReadStore | Store, table: str) -> set[str]:
    """The stored table's column names; empty when the table is missing."""

    if is_postgres(reader.path):
        rows = reader.fetchall(
            "SELECT column_name AS name FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ?",
            (reader.schema, table),
        )
    else:
        rows = reader.fetchall(f"PRAGMA table_info({table})")
    return {str(row["name"]) for row in rows}


def _has_parent(conn: Query, run_id: str, mark: str) -> bool:
    try:
        return _parent_of(conn, run_id, mark) is not None
    except Exception as err:
        if _missing_run_parent(err):
            return False
        raise


def _tree(conn: Query, run_id: str, mark: str) -> list[str]:
    """``run_id`` and every run below it, ``run_id`` first, from one statement."""

    try:
        rows = conn.execute(subtree_sql(mark) + "SELECT run_id FROM subtree", (run_id,)).fetchall()
    except Exception as err:
        if _missing_run_parent(err):
            return [run_id]
        raise
    return [run_id, *(str(row["run_id"]) for row in rows if str(row["run_id"]) != run_id)]


def _missing_run_parent(err: BaseException) -> bool:
    """True only when ``run_parent`` itself is not in this database."""

    if isinstance(err, sqlite3.OperationalError):
        text = str(err).lower()
        return "no such table" in text and "run_parent" in text
    try:
        import psycopg
    except ImportError:
        return False
    return isinstance(err, psycopg.errors.UndefinedTable) and "run_parent" in str(err).lower()


def _parent_of(conn: Query, run_id: str, mark: str) -> str | None:
    row = conn.execute(
        f"SELECT parent_run_id FROM run_parent WHERE run_id = {mark}",
        (run_id,),
    ).fetchone()
    if row is None or not row["parent_run_id"]:
        return None
    return str(row["parent_run_id"])


def spend_rows(
    conn: Query, columns: set[str], mark: str, params: Params
) -> list[tuple[str, float, bool]]:
    """Read one run's spend as ``(status, cost_usd, late)`` without writing anything.

    ``columns`` are the spend table's columns; empty means the table is missing and the run
    reads empty. ``mark`` is the placeholder (``?`` or ``%s``) and ``params`` is ``(run_id,)``.
    """

    found = _spend(conn, columns, mark, "", f"run_id = {mark}", params)
    return [(row[1], row[2], row[3]) for row in found]


def expired_reservation(mark: str) -> tuple[str, Params]:
    """SQL true for a reserved spend row whose lease ran out, and its parameters.

    Every view leaves such a row out of its sums, as ``SpendLedger.total`` does, so none
    disagrees with the cap: a reservation counts while its lease is live.
    """

    now = epoch()
    if mark == "?":
        clock = "((julianday('now') - 2440587.5) * 86400.0)" if now is None else mark
        due = f"CAST(lease_expires_at AS REAL) <= {clock}"
    else:
        clock = "extract(epoch from now())" if now is None else mark
        due = f"lease_expires_at::double precision <= {clock}"
    sql = f"status = 'reserved' AND lease_expires_at IS NOT NULL AND {due}"
    return sql, () if now is None else (now,)


_IN_SUBTREE = "run_id IN (SELECT run_id FROM subtree)"


def _spend(
    conn: Query, columns: set[str], mark: str, head: str, runs: str, params: Params
) -> list[tuple[str, str, float, bool]]:
    """``(run_id, status, cost_usd, late)`` for the rows ``runs`` picks; ``head`` is a ``WITH``."""

    if not columns:
        return []
    expired, clock = expired_reservation(mark)
    found = conn.execute(
        f"{head}SELECT run_id, status, cost_usd, late_billed FROM spend "
        f"WHERE {runs} AND NOT ({expired}) AND provider <> {mark}",
        (*params, *clock, HOLD_PROVIDER),
    ).fetchall()
    return [
        (
            str(row["run_id"]),
            str(row["status"]),
            float(row["cost_usd"]),
            int(row["late_billed"] or 0) == 1,
        )
        for row in found
    ]


def fenced_count(conn: Query, columns: set[str], mark: str, params: Params) -> int:
    """Count one run's ``fenced`` spans; ``columns``, ``mark`` and ``params`` as in
    ``spend_rows``."""

    return _count_fenced(conn, columns, "", f"trace_id = {mark}", params)


def _fenced(conn: Query, columns: set[str], mark: str, runs: list[str]) -> int:
    """Count the ``fenced`` spans of ``runs``: one run, or a ``_tree`` list, in one statement."""

    if len(runs) == 1:
        return fenced_count(conn, columns, mark, (runs[0],))
    return _count_fenced(
        conn, columns, subtree_sql(mark), "trace_id IN (SELECT run_id FROM subtree)", (runs[0],)
    )


def _count_fenced(conn: Query, columns: set[str], head: str, runs: str, params: Params) -> int:
    if not columns:
        return 0
    # COUNT(*) always answers with one row.
    rows = conn.execute(
        f"{head}SELECT COUNT(*) AS n FROM spans WHERE {runs} AND status = 'fenced'",
        params,
    ).fetchall()
    return int(rows[0]["n"])
