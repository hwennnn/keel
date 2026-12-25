"""Turn one durable store into a run graph and per-run figures, read-only.

The dashboard, the ``runs`` CLI, the HTTP service and the run report all read through here.
A missing table reads as empty, so a store that has not written every table yet loads.
Spend figures use the same queries as ``run_status``.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, NamedTuple

from keel.api import OperatorState, SpendMeasure
from keel.ops.approval import decision_stored
from keel.ops.approval_view import approval_call
from keel.runtime.control import (
    OPERATOR_STATUSES,
    START_REFUSED,
    WRAPPED_CAP,
    FailedView,
    in_task_order,
    operator_status,
    refusal_stands,
    stored_cap,
    stored_task,
    view_run,
)
from keel.runtime.keys import RESERVED_RUN_HEAD, signal_key
from keel.runtime.keys import body as _row_body
from keel.runtime.secret_names import mask_secrets
from keel.runtime.status import (
    ReaderQuery,
    expired_reservation,
    fenced_count,
    measure_spend,
    spend_rows,
    spend_totals,
)
from keel.runtime.waits import request_id
from keel.spend.ledger import HOLD_PROVIDER
from keel.store.db import Store
from keel.store.dialect import KEY_STARTS, is_postgres, missing_relation, prefix_range
from keel.store.readonly import ReadStore
from keel.store.types import Row

_STEP_KINDS = {"turn", "phase", "node", "activity", "step"}
_NODE_CAP = 400
# A read-only connection or a ``Store``: both have ``path``, ``fetchone`` and ``fetchall``.
Reader = ReadStore | Store


# One row as a dict. A column holds whatever type the driver decoded, so the value is ``Any``.
_Record = dict[str, Any]
_SPAN_COLUMNS = (
    "span_id",
    "parent_id",
    "kind",
    "name",
    "status",
    "detail",
    "ordinal",
    "started_ns",
    "ended_ns",
)
_SPEND_COLUMNS = (
    "id",
    "provider",
    "model",
    "cost_usd",
    "status",
    "input_tokens",
    "output_tokens",
    "at",
)
_CHECK_COLUMNS = ("key", "status", "result")


@dataclass(frozen=True)
class GraphNode:
    """One block on the canvas."""

    id: str
    run_id: str
    kind: str
    name: str
    status: str
    cost_usd: float | None
    started_ns: int | None
    ended_ns: int | None
    detail: str

    def duration_ms(self) -> float | None:
        if self.started_ns is None or self.ended_ns is None:
            return None
        return (self.ended_ns - self.started_ns) / 1_000_000


@dataclass(frozen=True)
class GraphEdge:
    """``kind`` is ``retry`` only on the line from an earlier failed attempt; a parent's line
    into the same block stays ``flow``."""

    source: str
    target: str
    kind: str = "flow"


@dataclass(frozen=True)
class RunGraph:
    run_id: str
    title: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    node_total: int = 0
    spend: SpendMeasure = field(default_factory=SpendMeasure)

    def node(self, node_id: str) -> GraphNode | None:
        return next((item for item in self.nodes if item.id == node_id), None)

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["nodes"] = [
            {**asdict(item), "duration_ms": item.duration_ms()} for item in self.nodes
        ]
        return payload


def all_run_ids(store: Reader) -> list[str]:
    """List every run id the dashboard would show, without the page cap."""

    return _run_ids(store)


def load_graph(store: Reader, run_id: str) -> RunGraph:
    tables = _table_names(store)
    spend_columns = _table_columns(store, tables, "spend")
    span_columns = _table_columns(store, tables, "spans")
    spans, spends, checks, title = _collect(store, run_id, tables)
    nodes, edges = _build(run_id, title, spans, spends, checks)
    rolled = _run_status(RunGraph(run_id, title, tuple(nodes), tuple(edges)))
    status = operator_status(store, run_id, fallback=rolled) or rolled
    total = len(nodes)
    if len(nodes) > _NODE_CAP:
        nodes = nodes[:_NODE_CAP]
        kept = {node.id for node in nodes}
        edges = [edge for edge in edges if edge.source in kept and edge.target in kept]
    root = f"run:{run_id}"
    waiting = ""
    for node in nodes:
        if node.kind == "checkpoint" and node.status == "waiting":
            waiting = node.detail
            break
    nodes[0] = replace(
        nodes[0],
        id=root,
        name=title,
        status=status or "",
        cost_usd=_sum_cost(spends),
        detail=waiting,
    )
    nodes = [_scrub(node) for node in nodes]
    return RunGraph(
        run_id,
        mask_secrets(title),
        tuple(nodes),
        tuple(edges),
        total,
        _measure(store, run_id, spend_columns, span_columns),
    )


class RunMoney(NamedTuple):
    """Live reservations, settled spend, and the stored cap (``None`` when unknown)."""

    reserved_usd: float
    settled_usd: float
    spend_cap: float | None


def run_money(store: Reader, run_id: str) -> RunMoney:
    """Sum one run's own spend rows by status, as ``run_status`` counts them.

    Account holds are left out, and so is a reservation whose lease ran out.
    """

    expired, clock = expired_reservation("?")
    try:
        rows = store.fetchall(
            "SELECT status, cost_usd FROM spend "
            f"WHERE run_id = ? AND provider <> ? AND NOT ({expired})",
            (run_id, HOLD_PROVIDER, *clock),
        )
    except Exception as err:
        if not missing_relation(err):
            raise
        rows = []
    reserved = 0.0
    settled = 0.0
    for row in rows:
        amount = float(row["cost_usd"])
        if row["status"] == "reserved":
            reserved += amount
        elif row["status"] == "settled":
            settled += amount
    return RunMoney(reserved, settled, stored_cap(store, run_id))


class Outcome(NamedTuple):
    """A run's state, its stored failure and whether a start now would move it on."""

    status: OperatorState | None
    failed: FailedView | None
    ready: bool = False


def run_outcome(store: Reader, run_id: str) -> Outcome:
    """One ``OPERATOR_STATUSES`` word from the control marks, else from the graph, with the
    stored failure and ``ready``, all from one statement. The status is None when the store
    has no evidence that the run started.

    The failure is ``failed_view`` of the ``{run}:failed`` mark and is None unless the state
    is ``failed``, so a report never pairs ``failed`` with a mark a later attempt removed.
    """

    view = view_run(store, run_id)
    if view.status in OPERATOR_STATUSES:
        return Outcome(view.status, view.failed, view.ready)
    status = load_graph(store, run_id).nodes[0].status
    if not status:
        return Outcome(None, None)
    if status.startswith("waiting"):
        return Outcome("waiting", None)
    if status in OPERATOR_STATUSES:
        return Outcome(status, None)
    return Outcome("failed", None)


def waiting_on(store: Reader, run_id: str) -> dict[str, object] | None:
    """What a ``waiting`` run waits on, as ``RunResult.waiting_on`` puts it in JSON, for the
    person who decides it: ``keel runs show`` and ``GET /runs/<id>``.

    ``{step, kind, deadline}``: the step wait or approval the run reached and that has no
    outcome yet, the first in task order when there are more, ``kind`` ``approval`` or
    ``wait``, ``deadline`` an ISO time or None, and for an approval its ``request`` id. The
    tool call an approval decides on is ``call``, as the approver sees it
    (``keel.ops.approval_view``), with ``masked`` when that view hid part of an argument. Once
    a decision is stored and waits for the next start, no one decides the request: ``call`` is
    masked broadly, as ``waiting_on_listed`` masks it.
    None for a run in any other state.
    """

    found = _waiting(store, run_id)
    if found is None:
        return None
    on, call = found
    if call is None:
        return on
    asked = on.get("step")
    if on["kind"] == "approval" and decision_stored(store, signal_key(run_id, str(asked), 0)):
        return waiting_on_listed(store, run_id)
    on["call"] = approval_call(call)
    return on


def waiting_step(store: Reader, run_id: str) -> dict[str, object] | None:
    """``waiting_on`` with no call: ``{step, kind, deadline}`` and an approval's ``request``.

    For a ``RunResult``, which ``keel runs start`` and ``POST /runs`` print; a call is shown
    only by ``waiting_on``. A wait with no wait row of its own (a loop's ``wait_for``) is read
    from the run's status. None for a run that does not wait.
    """

    found = _waiting(store, run_id)
    if found is not None:
        return found[0]
    view = view_run(store, run_id)
    if view.status != "waiting" or not view.wait_name:
        return None
    deadline = view.wait_deadline.isoformat() if view.wait_deadline is not None else None
    return {"step": view.wait_name, "kind": "wait", "deadline": deadline}


def waiting_on_listed(store: Reader, run_id: str) -> dict[str, object] | None:
    """``waiting_on`` as a list of runs shows it (``keel runs list``): the call masked broadly
    (``mask_secrets``), as every way out but the approval view masks a value."""

    return _listed(_waiting(store, run_id))


def _listed(found: tuple[dict[str, object], Any] | None) -> dict[str, object] | None:
    if found is None:
        return None
    on, call = found
    if call is not None:
        on["call"] = mask_secrets(call)
    return on


def approval_calls(store: Reader, run_id: str) -> dict[str, Any]:
    """Each approval request the run waits on for a decision now, with a tool call, by its
    step's name: the call (``tool``, ``arguments``, ``reads``, ``shows``) as the approver sees
    it (``keel.ops.approval_view``). The run page's waiting banner, its approval panel and the
    request's Input tab show these. A request that was decided, or whose decision waits for
    the next start, has no one deciding it: it is not here, and the page shows it as the
    report does, masked broadly. Empty for a run that does not wait."""

    return {
        name: approval_call(body["call"])
        for name, body in _undecided(store, run_id)
        if isinstance(body.get("call"), dict)
    }


def decision_targets(store: Reader, run_id: str) -> list[tuple[str, str]]:
    """``(step, request)`` for each approval request the run waits on for a decision now, as
    stored: the run page's Approve and Deny buttons send these, never the step name the page
    shows, which broad masking may have changed."""

    found = []
    for name, body in _undecided(store, run_id):
        asked = request_id(body)
        if asked is not None:
            found.append((name, asked))
    return found


def _undecided(store: Reader, run_id: str) -> list[tuple[str, dict[str, Any]]]:
    """``(full name, stored body)`` of each approval request the run waits on with no decision
    stored, in key order. Empty for a run that does not wait."""

    if run_outcome(store, run_id).status != "waiting":
        return []
    stem = f"{run_id}:wait:"
    try:
        rows = store.fetchall(
            f"SELECT key, result FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
            prefix_range(stem),
        )
    except Exception as err:
        if missing_relation(err):
            return []
        raise
    found: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        try:
            body = json.loads(row["result"] or "")
        except ValueError:
            continue
        if not (
            isinstance(body, dict) and body.get("approval") and body.get("status") == "pending"
        ):
            continue
        name = str(body.get("name") or str(row["key"])[len(stem) :].rsplit(":", 1)[0])
        if not decision_stored(store, signal_key(run_id, name, 0)):
            found.append((name, body))
    return found


def _waiting(store: Reader, run_id: str) -> tuple[dict[str, object], Any] | None:
    """``waiting_on`` less its call, and the call as stored (or None)."""

    if run_outcome(store, run_id).status != "waiting":
        return None
    stem = f"{run_id}:wait:"
    try:
        rows = store.fetchall(
            f"SELECT key, result FROM idempotency WHERE {KEY_STARTS}",
            prefix_range(stem),
        )
    except Exception as err:
        if missing_relation(err):
            return None
        raise
    waits = {str(row["key"]): _row_body(row["result"]) or {} for row in rows}
    return _first_open(waits, lambda: stored_task(store, run_id)["steps"])


def first_listed(
    waits: Mapping[str, dict[str, Any]], steps: Sequence[str]
) -> dict[str, object] | None:
    """``waiting_on_listed`` of a waiting run, from the body of each of its wait rows by key
    and its task's ``steps``."""

    return _listed(_first_open(waits, lambda: steps))


def _first_open(
    waits: Mapping[str, dict[str, Any]], steps: Callable[[], Sequence[str]]
) -> tuple[dict[str, object], Any] | None:
    """What ``_waiting`` says of a run that waits, from its wait rows."""

    # A step's wait row carries on_timeout; a wait_for loop's does not.
    pending = [
        (key, body)
        for key, body in waits.items()
        if body.get("status") == "pending" and "on_timeout" in body
    ]
    if not pending:
        return None
    _key, body = in_task_order(pending, steps())[0]
    on: dict[str, object] = {
        "step": str(body.get("name") or ""),
        "kind": "approval" if body.get("approval") else "wait",
        "deadline": body.get("deadline"),
    }
    if body.get("approval"):
        # The id a decision names (``approve(request=...)``), so it holds for this request.
        on["request"] = request_id(body)
    # The approval of one tool call names the tool and its arguments: each view masks them.
    call = body.get("call")
    return on, call if isinstance(call, dict) else None


def pending_wait(store: Reader, run_id: str) -> dict[str, object] | None:
    """The wait a ``waiting`` run stopped at, as its row stores it: ``{name, kind,
    occurrence, step}``, ``step`` the row's key (what ``keel runs signal --step`` takes) and
    for an approval its ``request``. A ``wait_for`` inside a loop counts too, as it has a row
    of its own. The first in task order when more are open; None for no open wait."""

    try:
        rows = store.fetchall(
            f"SELECT key, result FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
            prefix_range(f"{run_id}:wait:"),
        )
    except Exception as err:
        if missing_relation(err):
            return None
        raise
    pending = []
    for row in rows:
        try:
            body = json.loads(row["result"] or "")
        except ValueError:
            continue
        if isinstance(body, dict) and body.get("status") == "pending":
            pending.append((str(row["key"]), body))
    if not pending:
        return None
    key, body = in_task_order(pending, stored_task(store, run_id)["steps"])[0]
    tail = key.rsplit(":", 1)[-1]
    found: dict[str, object] = {
        "name": str(body.get("name") or ""),
        "kind": "approval" if body.get("approval") else "wait",
        "occurrence": int(tail) if tail.isdigit() else 0,
        "step": key,
    }
    asked = request_id(body)
    if asked is not None:
        found["request"] = asked
    return found


def last_refusal(store: Reader, run_id: str) -> dict[str, str] | None:
    """The latest start a queue worker took for this run and the run refused, or None.

    ``{error, message, at}``: the error type, its scrubbed message and when it was refused. A
    refusal changes nothing in the run, so its status does not show it. None once a later
    start was admitted (``refusal_stands``), since that start went on.
    """

    try:
        rows = store.fetchall(
            "SELECT seq, value, recorded_at FROM events WHERE entity = ? AND field = ? "
            "ORDER BY seq DESC LIMIT 1",
            (run_id, START_REFUSED),
        )
    except Exception as err:
        if missing_relation(err):
            return None
        raise
    if not rows:
        return None
    try:
        body = json.loads(rows[0]["value"] or "")
    except ValueError:
        body = {}
    body = body if isinstance(body, dict) else {}
    if not refusal_stands(store, run_id, int(rows[0]["seq"]), body):
        return None
    return {
        "error": str(body.get("error") or ""),
        "message": str(body.get("message") or ""),
        "at": str(rows[0]["recorded_at"]),
    }


def _collect(
    store: Reader, run_id: str, tables: set[str]
) -> tuple[list[_Record], list[_Record], list[_Record], str]:
    spans = _spans(store, tables, run_id)
    spends = _spends(store, tables, run_id)
    checks = _checkpoints(store, tables, run_id)
    return spans, spends, checks, _title(run_id, spans)


def _build(
    run_id: str,
    title: str,
    spans: list[_Record],
    spends: list[_Record],
    checks: list[_Record],
) -> tuple[list[GraphNode], list[GraphEdge]]:
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    root = f"run:{run_id}"
    nodes.append(
        GraphNode(
            root,
            run_id,
            "run",
            title,
            "ok",
            None,
            _bound(spans, "started_ns", min),
            _bound(spans, "ended_ns", max),
            "",
        )
    )
    _add_spans(nodes, edges, run_id, root, spans)
    _add_checks(nodes, edges, run_id, root, checks)
    _add_spend(nodes, edges, run_id, root, spends)
    return nodes, edges


def _run_ids(
    store: Reader,
    tables: set[str] | None = None,
) -> list[str]:
    if tables is None:
        tables = _table_names(store)
    found: set[str] = set()
    if "spans" in tables:
        for row in store.fetchall("SELECT DISTINCT trace_id AS id FROM spans"):
            found.add(str(row["id"]))
    if "spend" in tables:
        for row in store.fetchall(
            "SELECT DISTINCT run_id AS id FROM spend WHERE provider <> ?",
            (HOLD_PROVIDER,),
        ):
            found.add(str(row["id"]))
    if "idempotency" in tables:
        for row in store.fetchall("SELECT key FROM idempotency"):
            run, sep, tail = str(row["key"]).partition(":")
            # A signal stored ahead of a run is not the run: it is listed once it starts.
            if sep and not tail.startswith("signal:"):
                found.add(run)
    # Keel's own rows, such as the spend totals a prune keeps, are not runs.
    return sorted(run for run in found if not run.startswith(RESERVED_RUN_HEAD))


def _table_names(store: Reader) -> set[str]:
    if is_postgres(str(store.path)):
        schema = getattr(store, "schema", None) or "keel"
        rows = store.fetchall(
            "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = ?",
            (schema,),
        )
    else:
        rows = store.fetchall("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {str(row["name"]) for row in rows}


def _spans(store: Reader, tables: set[str], run_id: str) -> list[_Record]:
    if "spans" not in tables:
        return []
    rows = store.fetchall(
        f"SELECT {', '.join(_SPAN_COLUMNS)} FROM spans WHERE trace_id = ? ORDER BY ordinal",
        (run_id,),
    )
    return [_mapping(row, _SPAN_COLUMNS) for row in rows]


def _spends(store: Reader, tables: set[str], run_id: str) -> list[_Record]:
    """The run's spend rows; ``expired`` is 1 on a reservation whose lease ran out."""

    if "spend" not in tables:
        return []
    expired, clock = expired_reservation("?")
    rows = store.fetchall(
        f"SELECT {', '.join(_SPEND_COLUMNS)}, CASE WHEN {expired} THEN 1 ELSE 0 END AS expired "
        "FROM spend WHERE run_id = ? AND provider <> ? ORDER BY id",
        (*clock, run_id, HOLD_PROVIDER),
    )
    return [_mapping(row, (*_SPEND_COLUMNS, "expired")) for row in rows]


def _checkpoints(store: Reader, tables: set[str], run_id: str) -> list[_Record]:
    if "idempotency" not in tables:
        return []
    prefix = run_id + ":"
    rows = store.fetchall(
        # Two reads of the primary key: SQLite walks the whole table for ``key = ? OR`` a range.
        "SELECT key, status, result FROM idempotency WHERE key = ? "
        f"UNION ALL SELECT key, status, result FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
        (run_id, *prefix_range(prefix)),
    )
    return [_mapping(row, _CHECK_COLUMNS) for row in rows]


def _add_spans(
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    run_id: str,
    root: str,
    spans: list[_Record],
) -> None:
    run_span_ids = {str(row["span_id"]) for row in spans if str(row["kind"]) == "run"}
    ids = {str(row["span_id"]) for row in spans} - run_span_ids
    seen: dict[tuple[str, str], tuple[str, str]] = {}
    for row in spans:
        if str(row["kind"]) == "run":
            continue
        span_id = str(row["span_id"])
        parent = str(row["parent_id"] or "")
        if parent in run_span_ids:
            parent = ""
        name = str(row["name"])
        status = str(row["status"])
        key = (parent, name)
        kind = _span_kind(str(row["kind"]))
        prior = seen.get(key)
        failed_before = prior is not None and prior[1] in {"error", "failed"}
        if failed_before:
            kind = "retry"
        node_id = f"span:{span_id}"
        nodes.append(
            GraphNode(
                node_id,
                run_id,
                kind,
                name,
                status,
                None,
                _int_or_none(row.get("started_ns")),
                _int_or_none(row.get("ended_ns")),
                mask_secrets(str(row["detail"] or "")),
            )
        )
        edges.append(GraphEdge(f"span:{parent}" if parent in ids else root, node_id))
        if failed_before and prior is not None:
            edges.append(GraphEdge(prior[0], node_id, "retry"))
        seen[key] = (node_id, status)


def _add_checks(
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    run_id: str,
    root: str,
    checks: list[_Record],
) -> None:
    for row in checks:
        key = str(row["key"])
        node_id = f"check:{key}"
        label, status, detail = _check_view(row)
        kind = "retry" if detail.startswith("attempt ") and detail != "attempt 1" else "checkpoint"
        nodes.append(
            GraphNode(
                node_id,
                run_id,
                kind,
                label,
                status,
                None,
                None,
                None,
                detail,
            )
        )
        edges.append(GraphEdge(root, node_id))


def _check_view(row: _Record) -> tuple[str, str, str]:
    key = str(row["key"])
    label = key.split(":", 1)[1] if ":" in key else key
    status = str(row["status"])
    detail = mask_secrets(str(row.get("result") or ""))
    try:
        payload = json.loads(str(row.get("result") or ""))
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        return label, status, detail
    name = str(payload.get("name") or label)
    if payload.get("kind") == "cancel":
        return "cancel", "cancelled", "cancelled"
    if payload.get("kind") == "failed":
        label = str(payload.get("error_type") or "failed")
        return "failed", "failed", label
    if payload.get("kind") == "done":
        return "done", "ok", "done"
    if payload.get("kind") in ("wrap_cap", WRAPPED_CAP):
        return str(payload["kind"]), "ok", f"cap {payload.get('cap')}"
    if payload.get("kind") == "drain":
        return "drain", "ok", "queued"
    if payload.get("kind") == "draining":
        return "draining", "running", "draining"
    if payload.get("kind") == "open":
        return "open", "running", "running"
    if payload.get("kind") == "fence":
        return "fence", "ok", ""
    if payload.get("kind") == "task":
        return "task", "ok", str(payload.get("name") or "")
    if payload.get("kind") == "wait" and payload.get("status") == "pending":
        return name, "waiting", f"waiting on {name}"
    if payload.get("kind") == "wait" and payload.get("status") == "timed_out":
        return name, "error", f"wait {name} timed out"
    if payload.get("kind") == "wait" and payload.get("status") == "signaled":
        return name, "ok", f"wait {name} signaled"
    if payload.get("kind") == "signal":
        return name, "ok", f"signal {name}"
    if payload.get("kind") == "tool_attempts":
        count = int(payload.get("attempts") or 0)
        state = payload.get("status")
        if state == "done":
            view = "ok"
        elif state == "error":
            view = "error"
        else:
            view = "running"
        return str(payload.get("name") or name), view, f"attempt {count}"
    if payload.get("ok") is False and payload.get("error_type"):
        tries = payload.get("attempts")
        detail = str(payload["error_type"])
        if tries:
            detail = f"attempt {tries} {detail}"
        return name, "error", detail
    if payload.get("ok") is True and payload.get("attempts"):
        return name, "ok", f"attempt {payload['attempts']}"
    return label, status, detail


def _add_spend(
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    run_id: str,
    root: str,
    spends: list[_Record],
) -> None:
    for row in spends:
        node_id = f"spend:{row['id']}"
        if str(row["provider"]) == "tool":
            label = f"tool {row['model']}"
            detail = f"tool spend at {row['at']}"
        else:
            label = f"{row['provider']} {row['model']}"
            detail = f"{row['input_tokens']} in / {row['output_tokens']} out at {row['at']}"
        status = str(row["status"])
        if row["expired"]:
            # Listed apart from a live reservation, since no total counts it.
            status = "expired"
            detail += ", expired, not counted"
        nodes.append(
            GraphNode(
                node_id,
                run_id,
                "spend",
                label,
                status,
                float(row["cost_usd"]),
                None,
                None,
                detail,
            )
        )
        edges.append(GraphEdge(root, node_id))


def _scrub(node: GraphNode) -> GraphNode:
    """``node`` with its name and detail masked broadly (``mask_secrets``)."""

    return replace(node, name=mask_secrets(node.name), detail=mask_secrets(node.detail))


def redact_shown(value: Any) -> Any:
    """``value`` as the run page, the report and the HTTP API show it: masked broadly
    (``mask_secrets``). A part that is the approver's view (``mask_for_approval``) is kept as
    it is."""

    return mask_secrets(value)


def _span_kind(kind: str) -> str:
    if kind in {"run", "tool", "retry", "checkpoint", "spend"}:
        return kind
    if kind in _STEP_KINDS:
        return "step"
    return "step"


def _title(run_id: str, spans: list[_Record]) -> str:
    for row in spans:
        if str(row["kind"]) == "run" and row["name"]:
            return str(row["name"])
    return run_id


def _run_status(graph: RunGraph) -> OperatorState | None:
    """Roll the blocks up to one ``OPERATOR_STATUSES`` word, for a run with no control mark.

    None when the run has no block of its own. A signal stored ahead of the run is not one.
    """

    superseded = {edge.source for edge in graph.edges if edge.kind == "retry"}
    early = f"check:{graph.run_id}:signal:"
    statuses = {
        node.status
        for node in graph.nodes
        if node.kind != "run" and node.id not in superseded and not node.id.startswith(early)
    }
    if not statuses:
        return None
    if "cancelled" in statuses:
        return "cancelled"
    if "waiting" in statuses:
        return "waiting"
    if "failed" in statuses or "error" in statuses:
        return "failed"
    if "running" in statuses or "pending" in statuses or "reserved" in statuses:
        return "running"
    return "done"


def _sum_cost(spends: list[_Record]) -> float:
    return sum(float(row["cost_usd"]) for row in spends if not row["expired"])


def _measure(
    store: Reader,
    run_id: str,
    spend_columns: set[str],
    span_columns: set[str],
) -> SpendMeasure:
    """Compute ``run_status`` figures on the already open connection."""

    reader = ReaderQuery(store)
    rows = spend_rows(reader, spend_columns, "?", (run_id,))
    fenced = fenced_count(reader, span_columns, "?", (run_id,))
    measured = measure_spend(rows, fenced=fenced, spend_cap=stored_cap(store, run_id))
    totals = spend_totals(reader, spend_columns, "?", run_id)
    return replace(
        measured, own=totals.own, with_children=totals.with_children, child_runs=totals.child_runs
    )


def _table_columns(store: Reader, tables: set[str], table: str) -> set[str]:
    if table not in {"spend", "spans"} or table not in tables:
        return set()
    if is_postgres(str(store.path)):
        schema = getattr(store, "schema", None) or "keel"
        rows = store.fetchall(
            "SELECT column_name AS name FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ?",
            (schema, table),
        )
        return {str(row["name"]) for row in rows}
    rows = store.fetchall(f"PRAGMA table_info({table})")
    return {str(row["name"]) for row in rows}


def _bound(spans: list[_Record], field: str, pick: Callable[[list[int]], int]) -> int | None:
    values = [_int_or_none(row.get(field)) for row in spans]
    present = [value for value in values if value is not None]
    if not present:
        return None
    return pick(present)


def _int_or_none(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(str(value))


def _mapping(row: Row, columns: tuple[str, ...]) -> _Record:
    return {key: row[key] for key in columns}
