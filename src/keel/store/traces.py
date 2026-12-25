"""Persist one run's span tree (the run, each model turn and tool call) and print it
(``keel traces RUN_ID --store PATH``).

Writing a span id again updates its row, so a retry does not grow a second copy of a finished
step. Temporal workflow code never writes spans, because replay must stay free of the
database; the runtime writes the row once the step has a result.
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from keel._cli import add_store, need_store
from keel._money import usd
from keel._printed import one_line, printable
from keel.policy import Policy
from keel.runtime.keys import CONTROL_SUFFIXES
from keel.runtime.secret_names import mask_secrets
from keel.store.catalog import SchemaMismatch, refuse_unreadable
from keel.store.db import Store
from keel.store.dialect import existing_store, is_postgres, shown_store
from keel.store.patience import rerun
from keel.store.types import Conn, Row


@dataclass(frozen=True)
class Span:
    """One node in the tree. ``parent_id`` empty means a root."""

    span_id: str
    trace_id: str
    parent_id: str
    kind: str
    name: str
    status: str
    detail: str
    ordinal: int
    # Unix nanoseconds. ``ended_ns`` is None while the span is open, never before the start.
    started_ns: int
    ended_ns: int | None = None


class TraceLog:
    """Spans for every run in one store. The id is chosen by the caller."""

    def __init__(self, store: Store) -> None:
        self.store = store

    @rerun
    def record(
        self,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str,
        kind: str,
        name: str,
        status: str = "ok",
        detail: str = "",
        conn: Conn | None = None,
    ) -> Span:
        """Insert ``span_id``, or refresh its status if the row is already there.

        A row ``open`` wrote keeps its start and is closed now. ``conn`` is an open
        transaction on this store to write in; without one the span gets
        a transaction of its own.
        """

        now = _unix_nano(self.store.clock())
        own = self.store.transaction() if conn is None else nullcontext(conn)
        with own as conn:
            # The parent's row comes with it, for the first step of ``_extend_ancestors``.
            existing = conn.execute(
                "SELECT s.ordinal, s.started_ns, p.parent_id AS up_parent, "
                "p.ended_ns AS up_ended, p.span_id AS up_id FROM spans s "
                "LEFT JOIN spans p ON p.span_id = ? WHERE s.span_id = ?",
                (parent_id, span_id),
            ).fetchone()
            if existing is None:
                ordinal = int(
                    conn.execute(
                        "SELECT COALESCE(MAX(ordinal), -1) + 1 AS n FROM spans WHERE trace_id = ?",
                        (trace_id,),
                    ).fetchall()[0]["n"]
                )
                conn.execute(
                    "INSERT INTO spans("
                    "span_id, trace_id, parent_id, kind, name, status, detail, ordinal, "
                    "started_ns, ended_ns"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (span_id, trace_id, parent_id, kind, name, status, detail, ordinal, now, now),
                )
                started, ended = now, now
            else:
                ordinal = int(existing["ordinal"])
                started = int(existing["started_ns"])
                ended = max(started, now)
                conn.execute(
                    "UPDATE spans SET status = ?, detail = ?, ended_ns = ? WHERE span_id = ?",
                    (status, detail, ended, span_id),
                )
                # A parent with no row has no end to move, and no ancestors to read.
                if existing["up_id"] is not None:
                    parent = (existing["up_parent"], existing["up_ended"])
                    self._extend_ancestors(conn, parent_id, ended, first=parent)
        return Span(
            span_id,
            trace_id,
            parent_id,
            kind,
            name,
            status,
            detail,
            ordinal,
            started,
            ended,
        )

    @rerun
    def open(
        self,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str,
        kind: str,
        name: str,
        detail: str = "",
    ) -> Span:
        """Mark ``span_id`` started. A second open keeps the original start."""

        now = _unix_nano(self.store.clock())
        with self.store.transaction() as conn:
            # One statement for a new span, which is every try's first open: the ordinal is
            # read in the insert, and a span already there is left as it is.
            inserted = conn.execute(
                "INSERT OR IGNORE INTO spans("
                "span_id, trace_id, parent_id, kind, name, status, detail, ordinal, "
                "started_ns, ended_ns"
                ") SELECT ?, ?, ?, ?, ?, ?, ?, COALESCE(MAX(ordinal), -1) + 1, ?, NULL "
                "FROM spans WHERE trace_id = ?",
                (span_id, trace_id, parent_id, kind, name, "running", detail, now, trace_id),
            )
            existing = conn.execute(
                "SELECT ordinal, started_ns, ended_ns, detail FROM spans WHERE span_id = ?",
                (span_id,),
            ).fetchone()
            if existing is None:  # pragma: no cover - the insert or the row before it is there
                raise RuntimeError(f"span {span_id} was neither inserted nor found")
            if inserted.rowcount == 1:
                return self._span_from(
                    span_id,
                    trace_id,
                    parent_id,
                    kind,
                    name,
                    "running",
                    detail,
                    int(existing["ordinal"]),
                    now,
                    None,
                )
            ordinal = int(existing["ordinal"])
            started = int(existing["started_ns"])
            ended = None if existing["ended_ns"] is None else int(existing["ended_ns"])
            kept = existing["detail"] if existing["detail"] else detail
            if not existing["detail"] and detail:
                conn.execute(
                    "UPDATE spans SET detail = ? WHERE span_id = ?",
                    (detail, span_id),
                )
            return self._span_from(
                span_id, trace_id, parent_id, kind, name, "running", kept, ordinal, started, ended
            )

    def begin(
        self,
        conn: Conn,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str,
        kind: str,
        name: str,
    ) -> None:
        """``open`` in ``conn``, a transaction the caller holds, and without reading back.

        One statement: a step opens its first try's span in the transaction that read whether
        the step was already done, so timing a step from its start costs one insert.
        """

        conn.execute(
            "INSERT OR IGNORE INTO spans("
            "span_id, trace_id, parent_id, kind, name, status, detail, ordinal, "
            "started_ns, ended_ns"
            ") SELECT ?, ?, ?, ?, ?, ?, ?, COALESCE(MAX(ordinal), -1) + 1, ?, NULL "
            "FROM spans WHERE trace_id = ?",
            (
                span_id,
                trace_id,
                parent_id,
                kind,
                name,
                "running",
                "",
                _unix_nano(self.store.clock()),
                trace_id,
            ),
        )

    @rerun
    def close(
        self,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str = "",
        status: str = "ok",
        detail: str = "",
        move_parents: bool = True,
    ) -> Span:
        """Set ``ended_ns``, moving an already-ended parent forward to cover it.

        A cancel passes ``move_parents=False`` so finished ancestors keep their end.
        """

        now = _unix_nano(self.store.clock())
        with self.store.transaction() as conn:
            existing = conn.execute(
                "SELECT ordinal, trace_id, parent_id, kind, name, detail, started_ns "
                "FROM spans WHERE span_id = ?",
                (span_id,),
            ).fetchone()
            if existing is None:
                ordinal = self._next_ordinal(conn, trace_id)
                ended = now
                conn.execute(
                    "INSERT INTO spans("
                    "span_id, trace_id, parent_id, kind, name, status, detail, ordinal, "
                    "started_ns, ended_ns"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        span_id,
                        trace_id,
                        parent_id,
                        "span",
                        span_id,
                        status,
                        detail,
                        ordinal,
                        now,
                        ended,
                    ),
                )
                if move_parents:
                    self._extend_ancestors(conn, parent_id, ended)
                return self._span_from(
                    span_id,
                    trace_id,
                    parent_id,
                    "span",
                    span_id,
                    status,
                    detail,
                    ordinal,
                    now,
                    ended,
                )
            ordinal = int(existing["ordinal"])
            started = int(existing["started_ns"])
            ended = max(started + 1, now)
            child_end = conn.execute(
                "SELECT MAX(ended_ns) AS n FROM spans WHERE parent_id = ?",
                (span_id,),
            ).fetchall()[0]["n"]
            if child_end is not None:
                ended = max(ended, int(child_end))
            stored_detail = detail if detail else existing["detail"]
            conn.execute(
                "UPDATE spans SET status = ?, detail = ?, started_ns = ?, ended_ns = ? "
                "WHERE span_id = ?",
                (status, stored_detail, started, ended, span_id),
            )
            # The stored parent is the ancestry. A close argument cannot retarget it.
            parent = existing["parent_id"]
            if move_parents:
                self._extend_ancestors(conn, parent, ended)
            return self._span_from(
                span_id,
                existing["trace_id"],
                parent,
                existing["kind"],
                existing["name"],
                status,
                stored_detail,
                ordinal,
                started,
                ended,
            )

    def open_spans(self, trace_id: str) -> list[Span]:
        """Spans that have a start and no end."""

        return [span for span in self.spans(trace_id) if span.ended_ns is None]

    @contextmanager
    def span(
        self,
        *,
        trace_id: str,
        span_id: str,
        parent_id: str,
        kind: str,
        name: str,
        detail: str = "",
    ) -> Iterator[None]:
        """Open a span for the block and close it when the block ends.

        A child ``os.fork`` made inside the block leaves the span to the parent: it closes
        nothing, and an error it raises comes out as it is.
        """

        self.open(
            trace_id=trace_id,
            span_id=span_id,
            parent_id=parent_id,
            kind=kind,
            name=name,
            detail=detail,
        )
        pid = os.getpid()
        try:
            yield
        except BaseException as err:
            if os.getpid() == pid:
                status = "cancelled" if _is_cancel(err) else "error"
                self.close(trace_id=trace_id, span_id=span_id, status=status, detail=detail)
            raise
        else:
            if os.getpid() == pid:
                self.close(trace_id=trace_id, span_id=span_id, status="ok", detail=detail)

    def cancel_run(self, trace_id: str) -> None:
        """Close still-open spans as ``cancelled``; ended spans keep their status and end.

        A tool activity can still be inside its ``span`` block when the workflow records the
        cancel, so its row ends here while this worker is alive.
        """

        for span in self.open_spans(trace_id):
            self.close(
                trace_id=trace_id,
                span_id=span.span_id,
                status="cancelled",
                move_parents=False,
            )

    def _next_ordinal(self, conn: Conn, trace_id: str) -> int:
        return int(
            conn.execute(
                "SELECT COALESCE(MAX(ordinal), -1) + 1 AS n FROM spans WHERE trace_id = ?",
                (trace_id,),
            ).fetchall()[0]["n"]
        )

    def _extend_ancestors(
        self,
        conn: Conn,
        parent_id: str,
        ended: int,
        *,
        first: tuple[object, object] | None = None,
    ) -> None:
        """Move each ended ancestor's end to ``ended`` when it ends sooner.

        ``first`` is the parent's ``(parent_id, ended_ns)`` when the caller read it already.
        """

        seen: set[str] = set()
        while parent_id and parent_id not in seen:
            seen.add(parent_id)
            if first is not None:
                up, current = first
                first = None
            else:
                row = conn.execute(
                    "SELECT parent_id, ended_ns FROM spans WHERE span_id = ?",
                    (parent_id,),
                ).fetchone()
                if row is None:
                    return
                up, current = row["parent_id"], row["ended_ns"]
            if current is not None and int(str(current)) < ended:
                conn.execute(
                    "UPDATE spans SET ended_ns = ? WHERE span_id = ?",
                    (ended, parent_id),
                )
            parent_id = str(up) if up else ""

    def _span_from(
        self,
        span_id: str,
        trace_id: str,
        parent_id: str,
        kind: str,
        name: str,
        status: str,
        detail: str,
        ordinal: int,
        started: int,
        ended: int | None,
    ) -> Span:
        return Span(
            span_id,
            trace_id,
            parent_id,
            kind,
            name,
            status,
            detail,
            ordinal,
            started,
            ended,
        )

    def spans(self, trace_id: str) -> list[Span]:
        """Every span in ``trace_id``, in the order they were first written."""

        rows = self.store.fetchall(
            "SELECT span_id, trace_id, parent_id, kind, name, status, detail, ordinal, "
            "started_ns, ended_ns "
            "FROM spans WHERE trace_id = ? ORDER BY ordinal",
            (trace_id,),
        )
        return [
            Span(
                span_id=row["span_id"],
                trace_id=row["trace_id"],
                parent_id=row["parent_id"],
                kind=row["kind"],
                name=row["name"],
                status=row["status"],
                detail=row["detail"],
                ordinal=int(row["ordinal"]),
                started_ns=int(row["started_ns"]),
                ended_ns=None if row["ended_ns"] is None else int(row["ended_ns"]),
            )
            for row in rows
        ]

    def tries(self, trace_id: str) -> dict[str, list[dict[str, Any]]]:
        """Every try of each step of the run, oldest first, keyed by step name.

        A later try of a step writes over the span of an earlier one, so the spans alone
        do not say how often a step ran. The run appends one event per try. A
        ``durable_tool`` called between two starts is not on the next step's try: its cost is
        on its own (``_loop_tries``).
        """

        from keel.runtime.loop_tries import outside_call, own_charge

        rows = self.store.fetchall(
            "SELECT value FROM events WHERE entity = ? AND field = 'step_attempt' ORDER BY seq",
            (trace_id,),
        )
        calls = {
            int(row["id"]): float(row["cost_usd"])
            for row in self.store.fetchall(
                "SELECT id, step_key, cost_usd FROM spend WHERE run_id = ? AND status = 'settled'",
                (trace_id,),
            )
            if outside_call(trace_id, row["step_key"]) is not None
        }
        found: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            body = own_charge(json.loads(row["value"]), calls)
            found.setdefault(str(body.get("step")), []).append(body)
        return found

    def _loop_tries(self, trace_id: str) -> dict[str, list[dict[str, Any]]]:
        """The tries of a wrapped loop's model turns and tool calls, oldest step first.

        Such a run appends no try events: its tries are read from its checkpoints, its tool
        rows and its spend rows (``keel.runtime.loop_tries``). A run with a step list has only
        the ``durable_tool`` calls its own code made between two starts.
        """

        from keel.runtime.control import task_view
        from keel.runtime.loop_tries import call_tries, loop_tries
        from keel.store.dialect import KEY_STARTS, prefix_range

        try:
            rows = self.store.fetchall(
                "SELECT key, status, result, lease_expires_at FROM idempotency "
                f"WHERE {KEY_STARTS} ORDER BY key",
                prefix_range(trace_id + ":"),
            )
        except ValueError:
            return {}
        task = next((row for row in rows if row["key"] == f"{trace_id}:task"), None)
        step_list = task_view(json.loads(task["result"]) if task is not None else None)["steps"]
        paid = self.store.fetchall(
            "SELECT id, step_key, cost_usd, at, model FROM spend "
            "WHERE run_id = ? AND status = 'settled' ORDER BY id",
            (trace_id,),
        )
        if step_list:
            found = call_tries(trace_id, rows, paid)
        else:
            found = loop_tries(trace_id, rows, paid, marks=CONTROL_SUFFIXES)
        return dict(sorted(found.items(), key=lambda item: str(item[1][-1].get("at") or "")))

    def render(self, trace_id: str) -> str:
        """An indented tree with one line per try under each step.

        A missing parent is shown at the root, not dropped. The run's span lists each
        ``run_reopened`` event under it (the step that made a done run run again).
        """

        spans = self.spans(trace_id)
        tries = self.tries(trace_id)
        # A wrapped loop's steps have no span of their own: they are listed after the spans.
        loop = {
            step: found for step, found in self._loop_tries(trace_id).items() if step not in tries
        }
        notes = self.store.fetchall(
            "SELECT field, value, recorded_at FROM events WHERE entity = ? "
            "AND field = 'run_reopened' ORDER BY seq",
            (trace_id,),
        )
        head = len(trace_id) + 1
        if loop:
            # The model client's own span for each call (``{run}:wrap:{n}``, "attempt n"):
            # each turn's tries below say the same, under the turn they belong to.
            spans = [span for span in spans if not span.span_id[head:].startswith("wrap:")]
        known = {span.span_id for span in spans}
        plain = {span.span_id[head:] for span in spans}
        children: dict[str, list[Span]] = {}
        roots: list[Span] = []
        for span in spans:
            if span.parent_id in known:
                children.setdefault(span.parent_id, []).append(span)
            else:
                roots.append(span)
        lines: list[str] = []

        def walk(span: Span, depth: int) -> None:
            mark = "ok" if span.status == "ok" else span.status
            step = span.span_id[head:]
            name, _, tail = step.partition(":")
            said = [span.detail] if span.detail else []
            if tail in _TAIL_WORDS:
                said.append(_TAIL_WORDS[tail])
            suffix = "".join(f" {word}" for word in said)
            # The run's span is named for the goal; the tree is headed by the run id.
            title = trace_id if step == "run" else span.name
            lines.append(f"{'  ' * depth}{span.kind} {title} [{mark}]{suffix}")
            if step == "run":
                for row in notes:
                    lines.append(f"{'  ' * (depth + 1)}{_note_line(row)}")
            if tail == "when" and name not in plain:
                # A step its ``when`` passed over has only this span: its tries go here.
                step = name
            for number, body in enumerate(tries.pop(step, []), start=1):
                lines.append(f"{'  ' * (depth + 1)}{_try_line(number, body)}")
            for child in children.get(span.span_id, []):
                walk(child, depth + 1)

        for root in roots:
            walk(root, 0)
        # A step whose first span is gone still shows its tries.
        for step, bodies in tries.items():
            lines.append(f"step {step}")
            for number, body in enumerate(bodies, start=1):
                lines.append(f"  {_try_line(number, body)}")
        for step, bodies in loop.items():
            model = bodies[-1].get("model")
            lines.append(f"step {step}" + (f" (model {model})" if model else ""))
            for number, body in enumerate(bodies, start=1):
                lines.append(f"  {_try_line(number, body)}")
        # A try's message and a span's detail are text the run stored: each stays on its line.
        return "\n".join(one_line(line) for line in lines)


# What a span's key suffix says about it, shown after its status.
_TAIL_WORDS = {"replay": "replayed", "retry": "retried", "reconciled": "reconciled"}


def _note_line(row: Row) -> str:
    body = json.loads(row["value"])
    return f"reopened by {body.get('step')} at {row['recorded_at']}"


def _try_line(number: int, body: dict[str, Any]) -> str:
    """``try 2 (retry): error ConnectionError: down``, with the charge when there is one."""

    line = f"try {number} ({body.get('cause')}): {body.get('outcome')}"
    if body.get("error"):
        line += f" {body['error']}"
        if body.get("message"):
            line += f": {body['message']}"
    for reason in body.get("reasons") or ():
        line += f" [{reason}]"
    if body.get("charge_usd"):
        line += f" {usd(body['charge_usd'])}"
        # Keel's estimate for a failed call, by the id ``keel runs void-charge`` takes.
        for row_id in body.get("estimate_rows") or ():
            line += f" spend:{row_id}"
    return line


def _is_cancel(err: BaseException) -> bool:
    """True for ``CancelledError`` or an error caused by one, as a wrapped activity failure is."""

    current: BaseException | None = err
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        cancelled = isinstance(current, asyncio.CancelledError)
        if cancelled or type(current).__name__ == "CancelledError":
            return True
        cause = current.__cause__
        current = cause if isinstance(cause, BaseException) else None
    return False


def _unix_nano(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000_000)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keel traces",
        description="Print one run's span tree, with every try of each step.",
    )
    parser.add_argument("run_id", metavar="RUN_ID", help="The run. Its trace id is the run id.")
    add_store(parser)
    parser.add_argument("--schema", default=None, help="Postgres schema the run was stored in.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    store = need_store(parser, args)
    try:
        existing_store(store, "keel traces")
    except FileNotFoundError:
        print(printable(f"no such store: {shown_store(store)}"), file=sys.stderr)
        return 1
    try:
        with Store(store, migrate="off", policy=Policy.dashboard(), schema=args.schema) as db:
            refuse_unreadable(db, postgres=is_postgres(db.path), schema=db.schema)
            rendered = TraceLog(db).render(args.run_id)
    except SchemaMismatch as err:
        print(printable(err), file=sys.stderr)
        return 1
    if not rendered:
        print(printable(f"no spans for {args.run_id}"), file=sys.stderr)
        return 1
    # As every surface shows a value: a try's message is free text.
    print(mask_secrets(rendered))
    return 0
