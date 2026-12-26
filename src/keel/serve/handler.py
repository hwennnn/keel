"""The HTTP routes of ``keel serve``, and ``bind``, which opens the listening socket.

``_ROUTES`` is the one route table: each request is matched against it, and ``_dispatch``
answers every error a route raises the same way.

``Service._handler`` subclasses ``Handler`` with the service bound, so every request thread
reads the same store, task table and token.
"""

from __future__ import annotations

import dataclasses
import errno
import functools
import hmac
import io
import json
import math
import os
import socket
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn
from urllib.parse import parse_qs, unquote, urlparse

from keel.api import RunResult
from keel.errors import (
    ApprovalRefused,
    BudgetExceeded,
    CancelRefused,
    Fenced,
    InputMismatch,
    LeaseHeld,
    LoopLimit,
    PauseRefused,
    PermissionDenied,
    PolicyError,
    RetryRefused,
    StaleApproval,
    TaskChanged,
    UnknownRun,
    UnknownStep,
    UnknownStore,
    WrapError,
)
from keel.ops.actions import cancel_run, retry_from
from keel.ops.approval import approve, deny
from keel.ops.health import (
    DEFAULT_STALE_MINUTES,
    Health,
    check_health,
    last_tick,
    stale_minutes,
)
from keel.ops.holds import release_stuck_hold
from keel.ops.learning import label as label_step
from keel.ops.overview import (
    RunLine,
    Scan,
    detail,
    detailed,
    opened_at,
    recorded_tenant_caps,
    run_lines,
    scan,
    tenant_rows,
    window_spend,
)
from keel.ops.overview import search as search_runs
from keel.ops.pause import pause_run, resume_run
from keel.ops.readmodel import (
    all_run_ids,
    approval_calls,
    decision_targets,
    load_graph,
    redact_shown,
)
from keel.ops.report import RunReport, page_report, run_report, run_view
from keel.policy import operator_tenant_caps
from keel.runtime.cap_gate import _tenant_spend
from keel.runtime.control import (
    pruned_at,
    run_known,
    stored_task,
    unknown_run,
    view_run,
)
from keel.runtime.credentials import public_message
from keel.runtime.drain import Drained, drain_seconds, draining, grace_expired
from keel.runtime.keys import check_name, check_run_id, refuse_dots
from keel.runtime.permissions import resolve_tenant_cap
from keel.runtime.queue import enqueue, job_view, queued_in
from keel.runtime.run import App
from keel.runtime.tasks import Call, Task, call_task, result_body
from keel.serve.options import ServeError, log_internal, log_store_error
from keel.serve.page import (
    LIST_LIMIT,
    bare_failures,
    overview_lines,
    render_overview,
    render_runs,
    tenant_filter,
)
from keel.serve.ui.layout import page_headers
from keel.serve.ui.reads import run_cursor, spend_rows
from keel.serve.ui.run import RunPage, failed_words, render_page
from keel.serve.ui.trace import build_trace
from keel.spend.caps import tightest, window_since
from keel.store.catalog import NoCatalog, SchemaMismatch
from keel.store.dialect import is_postgres, missing_relation, store_failure
from keel.store.names import SqliteRefused
from keel.store.readonly import ReadStore, open_readonly
from keel.store.renewal import lock_busy

if TYPE_CHECKING:
    from keel.serve.app import Service


MAX_BODY = 64 * 1024


# How deep the lists and objects of a request body may nest. A body within the size limit can
# nest tens of thousands deep, which overflows the stack of whatever reads it next.
MAX_DEPTH = 64


_IDLE_TIMEOUT = 2


# How long a connection over the unsent half of ``--max-requests`` has to send its request.
_OVER_SHARE_SECONDS = 1.0


_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


class Handler(BaseHTTPRequestHandler):
    """The HTTP routes. ``Service._handler`` makes a subclass bound to one service."""

    service: Service
    _reader: _RequestReader
    _replied = False
    # True until the connection's first request has been handled.
    _first = True
    # True once a route has read the whole request body.
    _body_read = False
    protocol_version = "HTTP/1.1"
    # The Server header names Keel and no version, and not the Python that runs it.
    server_version = "keel"
    sys_version = ""
    # An idle keep-alive read must not block process exit.
    timeout = _IDLE_TIMEOUT

    def setup(self) -> None:
        super().setup()
        # Every read of the request goes through the reader, which holds the deadline.
        self._reader = _RequestReader(self.connection, _IDLE_TIMEOUT)
        self.rfile.close()
        self.rfile = io.BufferedReader(self._reader)

    def handle_one_request(self) -> None:
        """Serve one request, which the client has ``request_seconds`` to send in full.

        The idle timeout alone does not bound a request: a client that sends one byte each
        second never trips it. A request that stops arriving, or passes the deadline, gets
        ``408`` and the connection closes. A keep-alive connection that sent nothing closes
        without a reply.
        """

        # The base class sets these while parsing; a reply to a request that never parsed
        # needs them too.
        self.requestline = ""
        self.request_version = self.protocol_version
        self.command = ""
        self._replied = False
        self._body_read = False
        # Until its request has arrived, the connection counts in the half of the cap that
        # unsent requests may use; an idle keep-alive connection is one of those. Over that
        # half, it must send its request at once or get 503.
        over = self.service._requests.waiting(self.connection)
        seconds = self.service.request_seconds
        self._reader.begin(min(seconds, _OVER_SHARE_SECONDS) if over else seconds)
        first = self._first
        self._first = False
        super().handle_one_request()
        if self._replied:
            return
        if over and self._reader.timed_out and (first or self._reader.cut_short):
            self.close_connection = True
            self._json(503, {"error": "Busy"}, retry_after=1)
        elif self._reader.cut_short:
            self._json(408, {"error": "Request Timeout"})

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch(write=False)

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch(write=True)

    def _other_method(self) -> None:
        self._dispatch(write=False, served=False)

    do_HEAD = do_OPTIONS = do_PUT = do_PATCH = do_DELETE = _other_method  # noqa: N815

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """A request the base class refuses before any route sees it (a malformed request
        line, a header block or line that is too long) is answered as every other error is:
        JSON, with the headers every reply carries, and not the stock HTML page, which
        quotes the request line back."""

        del message, explain
        # A request line with no version parses as HTTP/0.9, whose replies have no headers.
        if self.request_version == "HTTP/0.9":
            self.request_version = self.protocol_version
        try:
            said = HTTPStatus(code).phrase
        except ValueError:
            said = "error"
        self._json(code, {"error": said})

    def _dispatch(self, *, write: bool, served: bool = True) -> None:
        """Check the Host, the origin and the token, then route. ``served`` is False for a
        method no route takes: it gets the same checks and then ``405`` with ``Allow``.

        Every error a route raises is answered here: a ``ServeError`` with its status, an
        unknown store, run or step ``404``, a refusal ``409``, any other ``ValueError`` ``400``.
        """

        self.service._requests.ready(self.connection)
        try:
            raw = urlparse(self.path).path
            odd = _odd_framing(self.headers)
            if odd:
                self._json(400, {"error": odd})
                return
            # A health probe needs no Host, origin or token check: a load balancer or a pod
            # probe cannot always name the host, and the reply says nothing but ``ok``: the
            # server answers and its store can be read.
            if self.command in ("GET", "HEAD") and unquote(raw) == "/healthz":
                alive = _store_answers(self.service)
                self._json(200 if alive else 503, {"ok": alive})
                return
            hosts = self.headers.get_all("Host") or []
            if len(hosts) > 1 or (hosts and _malformed_host(hosts[0])):
                self._json(400, {"error": "bad Host header"})
                return
            if not _allowed_host(self.headers.get("Host"), self.service.allowed_hosts):
                self._json(403, {"error": "host is not allowed"})
                return
            # Before the token, which a browser does not need on a tokenless loopback server.
            if write and _cross_site(self.headers):
                self._json(403, {"error": "cross-site request refused"})
                return
            # Every 401 goes out before the body is read.
            if not self._allow():
                return
            found, allow, given = _route(self.command if served else "", raw)
            if found is None and served:
                self._json(404, {"error": "not found"})
                return
            if found is None:
                self._json(405, {"error": "method not allowed"}, allow=allow or "GET")
                return
            found(self, *given)
        except ServeError as exc:
            body = {"error": exc.message}
            if exc.detail is not None:
                body["detail"] = exc.detail
            self._json(exc.status, body)
        except SchemaMismatch as exc:
            # The store is at another catalog version. Nothing was written.
            self._json(503, {"error": "SchemaMismatch", "detail": public_message(str(exc))})
        except UnknownStep:
            self._json(404, {"error": "unknown step"})
        except UnknownStore:
            self._json(404, {"error": "not found"})
        except UnknownRun as gone:
            self._json(404, _unknown(gone))
        except CancelRefused as refused:
            if refused.finished:
                self._json(409, {"error": "Finished", "detail": public_message(str(refused))})
            else:
                self._json(*_NOT_FOUND)
        except StaleApproval as stale:
            self._json(409, {"error": "StaleRequest", "detail": public_message(str(stale))})
        except (ApprovalRefused, RetryRefused) as refused:
            self._json(409, {"error": "Refused", "detail": public_message(str(refused))})
        except PauseRefused as refused:
            self._json(409, {"error": "PauseRefused", "detail": public_message(str(refused))})
        except ValueError as bad:
            self._json(400, {"error": public_message(str(bad))})
        except Exception as exc:
            # The type and traceback stay on stderr. A failure of the store is 503, so a
            # client or a proxy tries again; any other is a generic 500.
            log_internal(exc, self.service.store)
            down = _store_down(exc)
            if down is not None:
                self._json(503, down, retry_after=_STORE_RETRY_AFTER)
            else:
                self._json(500, {"error": "InternalError"})

    def _allow(self) -> bool:
        if self.service.token is None:
            return True
        if _bearer_ok(self.headers.get("Authorization"), self.service.token):
            return True
        self._json(401, {"error": "Unauthorized"}, challenge=True)
        return False

    def _pool(self) -> None:
        self._json(200, self.service.pool_view())

    def _start_run(self) -> None:
        service = self.service
        if draining():
            self._json(503, _busy(_DRAINING), retry_after=1)
            return
        call = _parse_run(_read_body(self))
        task = service.tasks.get(call.task)
        if task is None and not service.tasks:
            raise ServeError(
                404,
                "unknown task",
                "this server has no task table, so it starts no run: it serves the dashboard, "
                "the run reads and the decisions. Start the run from your code, or start "
                "keel serve with --app MODULE:ATTR.",
            )
        if task is None:
            raise ServeError(404, "unknown task")
        if isinstance(task, App) and call.tenant and call.tenant != (task.tenant_id or ""):
            # An App runs for the tenant it was built with; the body cannot name another.
            raise ServeError(
                400,
                "tenant does not match the task",
                f"task {call.task!r} is an App built for "
                + (f"tenant {task.tenant_id!r}" if task.tenant_id else "no tenant")
                + ". Leave tenant out, or post to a task function that passes "
                "tenant_id=call.tenant to run().",
            )
        if _cancelled(service, call.run_id):
            raise ServeError(409, "Conflict", _CANCELLED.format(run=call.run_id))
        if service.queue:
            self._enqueue(call, task)
            return
        # From here the thread may be inside a step: a drain waits for it and keeps its socket.
        with service._requests.in_task(self.connection):
            self._run_here(call, task)

    def _run_here(self, call: _Request, task: Task) -> None:
        service = self.service
        if not service._try_lock(call.run_id):
            raise ServeError(409, "LeaseHeld", _HELD_HERE.format(run=call.run_id))
        slot = False
        unlocked = False
        crashed = False
        down: dict[str, str] | None = None
        drained = False
        try:
            # A drain that began after the check above runs this request without a slot.
            if not draining():
                if not service._acquire_slot():
                    service._unlock(call.run_id)
                    unlocked = True
                    self._json(503, _busy(_NO_WORKER), retry_after=1)
                    return
                slot = True
            try:
                result = _in_parent(task, service._call(call.run_id, call.payload, call.tenant))
            except _RUN_ERRORS as exc:
                raise _run_error(exc, task, service, call.run_id) from None
            except Drained:
                # A durable_tool the task called outside run() gave its step back to the drain.
                drained = True
            except Exception as exc:
                # The type and traceback stay on stderr; the body says where to look.
                log_internal(
                    exc,
                    service.store,
                    service.tenant_of(task, call.run_id),
                    run_id=call.run_id,
                )
                crashed = True
                down = _store_down(exc)
        finally:
            if slot:
                service._release_slot()
            if not unlocked:
                service._unlock(call.run_id)
        # Every reply goes out after the slot is back, so a caller that reads `/pool` next
        # sees it free.
        if down is not None:
            # The store failed, not the task: the run goes on from its checkpoints at its
            # next start.
            self._json(503, {**down, "run_id": call.run_id}, retry_after=_STORE_RETRY_AFTER)
            return
        if crashed:
            self._json(500, _internal_error(call.run_id))
            return
        if drained:
            body = {"run_id": call.run_id, "status": "interrupted"}
            self._json(_RESULT_CODES["interrupted"], body, retry_after=1)
            return
        word = status_of(result)
        retry_after = 1 if word == "interrupted" else None
        self._json(_RESULT_CODES[word], result_body(result), retry_after=retry_after)

    def _enqueue(self, call: _Request, task: Task) -> None:
        service = self.service
        # A worker here may run it now. The same body again is accepted then too, so a client
        # that posts its request once more, after a timeout, is not answered with an error:
        # the job is kept (``again``) and the run is started once more after this start. So it
        # is for a start that ended here while its job could not be dropped, and for a job that
        # another server has claimed.
        held = service._held(call.run_id)
        try:
            outcome = enqueue(
                service.store,
                task=call.task,
                run_id=call.run_id,
                data=call.payload,
                schema=service.schema,
                limit=service.queue_size,
                tenant=call.tenant,
                again=held or service.ended(call.run_id),
                token=service._claims.token,
            )
        except InputMismatch as exc:
            raise _run_error(exc, task, service, call.run_id) from exc
        if outcome in ("accepted", "claimed"):
            service._queue_wake.set()
            status = "running" if held or outcome == "claimed" else "queued"
            self._json(202, {"run_id": call.run_id, "status": status})
        elif outcome == "conflict":
            cancelled = _cancelled(service, call.run_id)
            said = (_CANCELLED if cancelled else _OTHER_JOB).format(run=call.run_id)
            raise ServeError(409, "Conflict", said)
        else:
            self._json(503, _busy(_QUEUE_FULL.format(size=service.queue_size)), retry_after=1)

    def _pause(self, run_id: str, verb: str = "pause") -> None:
        body = _operator_body(self)
        _known(body, ("by", "note"), f"/runs/<id>/{verb}")
        by, note = _operator_fields(body)
        act = pause_run if verb == "pause" else resume_run
        _require_run(self.service, run_id)
        stored = act(self.service.store, run_id, by=by, note=note, schema=self.service.schema)
        if verb == "pause":
            self._json(200, {"run_id": run_id, "paused": True, "pause": dict(stored)})
        else:
            self._json(200, {"run_id": run_id, "paused": False})

    def _resume(self, run_id: str) -> None:
        self._pause(run_id, "resume")

    def _cancel(self, run_id: str) -> None:
        """``cancel_run``, the one cancel rule. A run the queue holds and has not opened is
        cancelled too, and taken off the queue."""

        service = self.service
        body = _operator_body(self)
        _known(body, ("by", "note"), "/runs/<id>/cancel")
        by, note = _operator_fields(body)
        queued = job_view(service.store, run_id, schema=service.schema)
        cancel_run(
            service.store,
            run_id,
            by=by,
            note=note,
            allow_unknown=bool(queued),
            schema=service.schema,
        )
        self._json(200, {"run_id": run_id, "status": "cancelled"})

    def _release_hold(self, raw: str) -> None:
        """``POST /holds/<id>/release`` with ``{by, note}``: ``release_stuck_hold``.

        ``404`` for an id that is no whole number or a store that does not exist, ``409``
        when the row is not a stuck hold (settled, released, leased or under an hour old).
        """

        service = self.service
        body = _operator_body(self)
        _known(body, ("by", "note"), "/holds/<id>/release")
        by, note = _operator_fields(body)
        if not raw.isascii() or not raw.isdigit() or len(raw) > 18 or _no_store(service.store):
            raise ServeError(404, "not found")
        try:
            hold = release_stuck_hold(
                service.store, int(raw), by=by, note=note, schema=service.schema
            )
        except ValueError as refused:
            raise ServeError(409, "Refused", public_message(str(refused))) from None
        self._json(200, {"released": True, "hold": hold.body()})

    def _approve(self, run_id: str) -> None:
        self._operate(run_id, approve, "approve", decision=True)

    def _deny(self, run_id: str) -> None:
        self._operate(run_id, deny, "deny", decision=True)

    def _retry(self, run_id: str) -> None:
        self._operate(run_id, retry_from, "retry")

    def _operate(
        self,
        run_id: str,
        action: Callable[..., Mapping[str, object]],
        verb: str,
        *,
        decision: bool = False,
    ) -> None:
        body = _operator_body(self)
        fields = ("by", "note", "request" if decision else "only", "step")
        _known(body, fields, f"/runs/<id>/{verb}")
        step = check_name(body.get("step"), "step")
        by, note = _operator_fields(body)
        if decision:
            named: dict[str, object] = {"request": _asked(body)}
        else:
            only = body.get("only")
            if only is not None and not (
                isinstance(only, list)
                and all(isinstance(name, str) and name.strip() for name in only)
            ):
                raise ServeError(400, "only must be a list of step names")
            named = {"only": only}
        _require_run(self.service, run_id)
        stored = action(
            self.service.store, run_id, step, by=by, note=note, schema=self.service.schema, **named
        )
        self._json(200, {"run_id": run_id, "step": step, **stored})

    def _label(self, run_id: str) -> None:
        body = _operator_body(self)
        _known(body, ("by", "note", "step", "verdict"), "/runs/<id>/label")
        # ``label`` checks the verdict, ``by``, the step and the note itself: its ValueError is
        # the 400, and a step the run does not have is ``UnknownStep``, the 404.
        verdict: Any = body.get("verdict")
        by: Any = body.get("by")
        stored = label_step(
            self.service.store,
            run_id,
            verdict,
            by=by,
            step=body.get("step"),
            note=body.get("note"),
            schema=self.service.schema,
        )
        self._json(200, {"run_id": run_id, **stored})

    def _report(self, run_id: str) -> None:
        body = run_report(self.service.store, run_id, schema=self.service.schema)
        self._json(200, json.loads(json.dumps(body, default=str)))

    def _trace(self, run_id: str) -> None:
        """``GET /runs/<id>/trace``: the tree and times the run page's Trace tab draws."""

        service = self.service
        with open_readonly(service.store, schema=service.schema) as reader:
            if not run_known(reader, run_id):
                raise unknown_run(reader, run_id)
            graph = load_graph(reader, run_id)
            task = stored_task(reader, run_id)
            opened = opened_at(reader, run_id)
            spend = spend_rows(reader, run_id)
        report = run_report(service.store, run_id, schema=service.schema)
        body = redact_shown(
            build_trace(report, graph, opened=opened, spend=spend, step_list=bool(task["steps"]))
        )
        self._json(200, json.loads(json.dumps(body, default=str)))

    def _cursor(self, run_id: str) -> None:
        """``GET /runs/<id>/cursor``: a short value that changes when the run does, for a
        live page to poll cheaply."""

        service = self.service
        with open_readonly(service.store, schema=service.schema) as reader:
            if not run_known(reader, run_id):
                raise unknown_run(reader, run_id)
            self._json(200, {"run_id": run_id, "cursor": run_cursor(reader, run_id)})

    def _status(self, run_id: str) -> None:
        """``GET /runs/<id>``: ``run_view``, the body ``keel runs show --json`` prints. A run
        the queue holds reads ``queued``, even over an older stopped start, until a worker
        of any server has it."""

        service = self.service
        # ``held`` is read before the job: a worker drops the job before it lets the run go,
        # so a run not held here whose job is still queued has not been started by this
        # server since.
        held = service._held(run_id)
        over = service.dropping(run_id) if held else None
        token = service._claims.token
        body = dict(
            run_view(
                service.store, run_id, schema=service.schema, held=held, over=over, token=token
            )
        )
        wait = service.store_wait(run_id) if body["status"] == "queued" else None
        if wait is not None:
            body["store_wait"] = {"why": _wait_words(wait[0]), "next_try": wait[1].isoformat()}
        self._json(200, body)

    def _page(self, run_id: str) -> None:
        """The dashboard: the run list from ``?offset=``, and the graph of one run.

        ``run_id`` is the run of ``GET /ui/runs/<id>``. A run id the store does not hold is
        the page with ``404``.
        """

        service = self.service
        if _no_store(service.store):
            self._html(render_page(RunPage(), None, missing=True), found=False)
            return
        with open_readonly(service.store, schema=service.schema) as reader:
            ids = all_run_ids(reader)
            offset = _offset(urlparse(self.path).query)
            runs = RunPage(
                tuple(run_lines(reader, ids[offset : offset + RunPage.limit])), len(ids), offset
            )
            missing = not run_known(reader, run_id)
            wait = None if service._held(run_id) else service.store_wait(run_id)
            queued = ""
            job = next((job for job in queued_in(reader) if job.run_id == run_id), None)
            if missing and job is not None:
                taken = job.claimed_by not in ("", service._claims.token) or service._held(run_id)
                word = "a worker has it" if taken else "is queued"
                queued = f"This run was accepted and {word}. No step of it has run yet."
            elif not missing and wait is not None:
                queued = "This run is queued to be started."
            if queued and wait is not None:
                at = wait[1].strftime("%H:%M:%S")
                queued += f" It waits because {_wait_words(wait[0])}. Next try at {at} UTC."
            pruned = pruned_at(reader, run_id) if missing else None
            graph = None if missing else load_graph(reader, run_id)
            if graph is not None and not graph.nodes:
                graph = None
            seen = None if graph is None else _run_reads(reader, graph.run_id, service)
        report: RunReport | None = None
        beside: list[dict[str, Any]] = []
        if graph is not None:
            try:
                report, beside = page_report(service.store, graph.run_id, schema=service.schema)
            except (UnknownRun, UnknownStore):
                # The run went, or never was more than a row: the page shows what is left.
                report = None
        page = render_page(
            runs,
            graph,
            missing=missing,
            pruned=pruned,
            queued=queued,
            report=report,
            beside=beside,
            **(seen or {}),
        )
        self._html(page, found=not missing or bool(queued))

    def _overview(self) -> None:
        """``GET /`` and ``GET /ui``: counts by status, approvals owed, spend per tenant, and
        what stopped."""

        service = self.service
        trouble = _store_trouble(service)
        if _no_store(service.store) or (trouble is not None and trouble.word == "no catalog"):
            notice = _notice(trouble)
            unread = "The store was not read." if notice else _NO_STORE_YET
            self._html(render_overview(Scan(), [], store_notice=notice, unread=unread))
            return
        with open_readonly(service.store, schema=service.schema) as reader:
            # Every run is read, briefly; the runs the page shows are then read in full.
            found = scan(reader, brief=True)
            found = detailed(reader, found, overview_lines(found))
            caps = _tenant_caps(service, found.tenant_caps)
            windows = window_spend(reader, caps)
        rows = tenant_rows(found.runs, caps, found.tenant_totals, windows, found.tenant_today)
        why = {line.run_id: self._why(line) for line in bare_failures(found)}
        self._html(
            render_overview(
                found, rows, stale_after=_stale_after(), why=why, store_notice=_notice(trouble)
            )
        )

    def _health(self) -> None:
        """``GET /health``: when tick last read the store, which runs are stuck and which
        queued runs nobody serves. ``200`` when healthy, ``503`` when ``keel runs health``
        would exit 1. It is for monitoring; ``GET /healthz`` is the probe."""

        service = self.service
        trouble = _store_trouble(service)
        if _no_store(service.store) or (trouble is not None and trouble.word == "no catalog"):
            word, detail, ok = ("missing", None, True) if trouble is None else trouble
            found = Health(ok, None, None, False, _stale_after(), store=word, store_detail=detail)
        else:
            with open_readonly(service.store, schema=service.schema) as reader:
                found = check_health(reader, stale_after=_stale_after())
            if trouble is not None:
                found = dataclasses.replace(
                    found,
                    ok=found.ok and trouble.ok,
                    store=trouble.word,
                    store_detail=trouble.detail,
                )
        self._json(200 if found.ok else 503, found.body())

    def _runs_page(self) -> None:
        """``GET /ui/runs``: the run list, filtered by ``?status=``, ``?tenant=`` and ``?q=``."""

        service = self.service
        query = parse_qs(urlparse(self.path).query)
        chosen = {
            name: query.get(name, [""])[-1].strip()[:200] for name in ("status", "tenant", "q")
        }
        show = functools.partial(
            render_runs,
            status=chosen["status"],
            tenant=tenant_filter(chosen["tenant"]),
            query=chosen["q"],
            offset=_offset(urlparse(self.path).query),
            limit=LIST_LIMIT,
            why=self._why,
        )
        if _no_store(service.store):
            self._html(show(Scan()))
            return
        with open_readonly(service.store, schema=service.schema) as reader:
            # Every run is read, briefly: the filters and the counts are those of the whole
            # store. Only a text search and the page shown read runs in full.
            found = scan(reader, brief=True)
            page = show(
                found,
                search=lambda lines, text: search_runs(reader, found, lines, text),
                detail=lambda lines: detail(reader, lines),
            )
        self._html(page)

    def _why(self, line: RunLine) -> str:
        """Why a failed run failed, from its report: a wrapped run's own error has its words
        on the failed try, not on the run a list reads."""

        report = run_report(self.service.store, line.run_id, schema=self.service.schema)
        return failed_words(report, step_list=bool(line.task))

    def _html(self, page: str, *, found: bool = True) -> None:
        self._send(
            200 if found else 404,
            "text/html; charset=utf-8",
            page.encode(),
            headers=page_headers(page),
        )

    def _json(
        self,
        status: int,
        payload: object,
        *,
        challenge: bool = False,
        retry_after: int | None = None,
        allow: str | None = None,
    ) -> None:
        # Every JSON body goes out masked broadly (``mask_secrets``), so a route added later
        # cannot send a secret the run page would have masked. The approver's view of a waiting
        # request (``waiting_on``, ``mask_for_approval``) is marked, and kept as it is.
        self._send(
            status,
            "application/json",
            json.dumps(redact_shown(payload)).encode(),
            close=status >= 400,
            challenge=challenge,
            retry_after=retry_after,
            headers=None if allow is None else {"Allow": allow},
        )

    def _send(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        close: bool = False,
        challenge: bool = False,
        retry_after: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        # Body bytes no route read would be parsed as the next request on this connection.
        if not close and self._body_left():
            close = True
        if close:
            self.close_connection = True
        self._replied = True
        try:
            # The last read may have left only what remained of the request's deadline.
            self.connection.settimeout(_IDLE_TIMEOUT)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            # A run's input, an approval's arguments: no browser or proxy keeps a copy.
            self.send_header("Cache-Control", "no-store")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            if challenge:
                self.send_header("WWW-Authenticate", "Bearer")
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            # A HEAD reply is its headers only.
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            print("keel serve: client disconnected", file=sys.stderr)

    def _body_left(self) -> bool:
        """True when the request may have body bytes that were not read."""

        headers = getattr(self, "headers", None)
        if headers is None:
            return False
        if headers.get("Transfer-Encoding") is not None:
            return True
        raw = headers.get("Content-Length")
        if raw is None or raw.strip() == "0":
            return False
        return not self._body_read


# Each route: its method, its path as segments ("*" takes one, its value passed to the
# function), and the function. A run id with ``/`` in it is one segment, sent as ``%2F``.
_VERBS = ("cancel", "approve", "deny", "retry", "label", "pause", "resume")
_ROUTES: tuple[tuple[str, tuple[str, ...], Callable[..., None]], ...] = (
    ("GET", (), Handler._overview),
    ("GET", ("ui",), Handler._overview),
    ("GET", ("ui", "runs"), Handler._runs_page),
    ("GET", ("ui", "runs", "*"), Handler._page),
    ("GET", ("pool",), Handler._pool),
    ("GET", ("health",), Handler._health),
    ("GET", ("runs", "*"), Handler._status),
    ("GET", ("runs", "*", "report"), Handler._report),
    ("GET", ("runs", "*", "trace"), Handler._trace),
    ("GET", ("runs", "*", "cursor"), Handler._cursor),
    ("POST", ("runs",), Handler._start_run),
    *(("POST", ("runs", "*", verb), getattr(Handler, f"_{verb}")) for verb in _VERBS),
    ("POST", ("holds", "*", "release"), Handler._release_hold),
)


def _route(method: str, raw: str) -> tuple[Callable[..., None] | None, str, list[str]]:
    """The route for ``method`` on the raw (still quoted) path: its function and the values
    its ``*`` segments took, with a run id checked (``check_run_id``, a ``ValueError`` and so
    ``400`` when bad); or None and the ``Allow`` of the routes the path has with other
    methods, ``""`` when it has none."""

    trimmed = raw.strip("/")
    segments = [unquote(part) for part in trimmed.split("/")] if trimmed else []
    allow: list[str] = []
    for verb, pattern, function in _ROUTES:
        if len(pattern) != len(segments) or any(
            want not in ("*", got) for want, got in zip(pattern, segments, strict=True)
        ):
            continue
        if verb != method:
            allow.append(verb)
            continue
        given = [got for want, got in zip(pattern, segments, strict=True) if want == "*"]
        if pattern[:2] in (("runs", "*"), ("ui", "runs")) and given:
            given[0] = check_run_id(given[0])
        return function, "", given
    return None, ", ".join(sorted(set(allow))), []


# What a direct POST /runs answers for each run status.
_RESULT_CODES = {
    "done": 200,
    "waiting": 202,
    "denied": 403,
    "failed": 409,
    "cancelled": 409,
    "interrupted": 503,
}


def _unknown(gone: UnknownRun) -> dict[str, str]:
    """The ``404`` body for a run the store does not hold: a pruned one says so and when."""

    body = {"error": "not found"}
    if gone.pruned_at is not None:
        body["detail"] = public_message(str(gone))
        body["pruned_at"] = gone.pruned_at.isoformat()
    return body


_NOT_FOUND: tuple[int, dict[str, str]] = (404, {"error": "not found"})

# The ``detail`` of an error that is a bare word otherwise.
_HELD_HERE = (
    "run {run} is running on this server. Post it again once it has stopped: "
    "GET /runs/{run} shows its status."
)
_OTHER_JOB = (
    "run {run} is queued or running with another task, input or tenant. Post the same body "
    "to be told it was accepted, or use a new run id."
)
_CANCELLED = "run {run} was cancelled. A cancelled run does not start again: use a new run id."
_DRAINING = "the server is shutting down and starts no run. Post to another server, or again later."
_NO_WORKER = "every worker is busy. Post again later, or start keel serve with --queue."
_QUEUE_FULL = "the queue holds {size} runs, which is --queue-size. Post again later."


def _busy(detail: str) -> dict[str, str]:
    return {"error": "Busy", "detail": detail}


# What a refusal raised by the task answers, checked in order.
_RUN_ERROR_STATUS: tuple[tuple[type[BaseException], int], ...] = (
    (LeaseHeld, 409),
    (Fenced, 409),
    (InputMismatch, 409),
    (TaskChanged, 409),
    (BudgetExceeded, 402),
    (LoopLimit, 429),
    (PermissionDenied, 403),
    (PolicyError, 422),
    # The task cannot run as it was started, such as a wrapped loop in a named schema.
    (WrapError, 422),
    # The store is at another catalog version, or a policy found no store.
    (SchemaMismatch, 503),
)


_RUN_ERRORS = tuple(cls for cls, _status in _RUN_ERROR_STATUS)


def _run_error(exc: BaseException, task: Task, service: Service, run_id: str) -> ServeError:
    """The refusal for ``exc``: its type as ``error`` and its scrubbed message as ``detail``.

    An ``App`` scrubs with its tenant's secrets, and a task function with those of the tenant
    the run recorded; a run not recorded yet gets only Keel's own patterns. The run id is
    the caller's and comes back as sent.
    """

    said = public_message(str(exc), service.tenant_of(task, run_id), echoed=(run_id,))
    return next(
        ServeError(status, cls.__name__, said)
        for cls, status in _RUN_ERROR_STATUS
        if isinstance(exc, cls)
    )


def status_of(result: object) -> str:
    if not isinstance(result, RunResult):
        raise TypeError(f"a task must return run()'s RunResult, not {type(result).__name__}")
    return result.status


def _internal_error(run_id: str) -> dict[str, object]:
    """The 500 body for a failure that belongs to one run: its id and where its record is."""

    return {
        "error": "InternalError",
        "run_id": run_id,
        "detail": (
            "The task raised an error, which is in the server log. "
            f"GET /runs/{run_id} shows what the run stored."
        ),
    }


def _run_reads(reader: ReadStore, run_id: str, service: Service) -> dict[str, Any]:
    """What the page of one run shows beside its graph and report: ``render_page``'s
    keyword arguments."""

    task = stored_task(reader, run_id)
    tenant = task["tenant"]
    held = _tenant_caps(service, recorded_tenant_caps(reader)).get(tenant) if tenant else None
    return {
        "tenant": tenant,
        "task": task["name"],
        "opened": opened_at(reader, run_id),
        # A cap with a window is shown against what was spent in that window.
        "tenant_spend": _tenant_spend(reader, tenant, window_since(held)) if tenant else None,
        "tenant_cap": held,
        "spend": spend_rows(reader, run_id),
        "step_list": bool(task["steps"]),
        "cursor": run_cursor(reader, run_id),
        # Each approval request's call as the approver sees it; the rest is masked broadly.
        "approvals": approval_calls(reader, run_id),
        # What the Approve and Deny buttons send: the step and request as stored.
        "targets": decision_targets(reader, run_id),
    }


def _tenant_caps(service: Service, recorded: Mapping[str, float] | None = None) -> dict[str, float]:
    """Each tenant's spend cap this server knows: the policy file's, and each served App's.

    ``recorded`` is the cap each tenant's latest wrapped or SDK run stored
    (``recorded_tenant_caps``). It is shown for a tenant neither of the other two names: a cap
    set in a ``Policy`` in code the server does not run.
    """

    caps: dict[str, float] = {}
    try:
        listed = operator_tenant_caps()
    except PolicyError:
        listed = None
    for tenant, cap in (listed or {}).items():
        caps[str(tenant)] = cap
    for task in service.tasks.values():
        if not isinstance(task, App) or not task.tenant_id:
            continue
        own = resolve_tenant_cap(task.policy, task.tenant_id)
        if own is not None:
            # A ``Cap`` keeps its window (``tightest``).
            caps[task.tenant_id] = tightest((caps.get(task.tenant_id, own), own)) or own
    for tenant, cap in (recorded or {}).items():
        caps.setdefault(str(tenant), cap)
    return caps


def _stale_after() -> float:
    """``KEEL_TICK_STALE_MINUTES``, or 10 when unset or not a positive number."""

    try:
        return stale_minutes()
    except ValueError:
        return DEFAULT_STALE_MINUTES


def _offset(query: str) -> int:
    """The ``offset`` of a page URL: how many runs to skip. Anything else is 0."""

    given = parse_qs(query).get("offset", [""])[-1]
    if given.isascii() and given.isdecimal() and len(given) <= 9:
        return int(given)
    return 0


def _no_store(store: str) -> bool:
    return not is_postgres(store) and not os.path.isfile(store)


# What the overview says in place of a count of runs when there is no store to count in.
_NO_STORE_YET = "No store yet: the first run creates it."

# Seconds a client waits before it asks again after a store failure.
_STORE_RETRY_AFTER = 5


def _wait_words(exc: BaseException) -> str:
    """Why a queued run waits for the store, with nothing of where the store is."""

    what = "is locked by another connection" if lock_busy(exc) else "could not be read or written"
    cause = exc.__cause__
    if cause is not None and lock_busy(cause):
        what = "is locked by another connection"
    return f"the store {what} ({type(exc).__name__}; the server log has the details)"


def _store_down(exc: BaseException) -> dict[str, str] | None:
    """The ``503`` body for a failure that is the store's, or None for any other error.

    A SQLite failure is worded in full (read-only, locked, not a database): its text names
    no host and no credential. For Postgres the body says only that the store did not
    answer; the driver's words stay in the server log.
    """

    if store_failure(None, exc) is None:
        return None
    if isinstance(exc, sqlite3.Error):
        # A client is not told where on the server the file is.
        if isinstance(exc, SqliteRefused):
            detail = exc.public or store_failure(None, exc.__cause__ or exc) or ""
        else:
            detail = store_failure(None, exc) or ""
    else:
        detail = (
            "The store did not answer or refused this request, so it was not completed. "
            "The reason is in the server log. Try again once the store is back."
        )
    return {"error": "StoreUnavailable", "detail": detail}


class _Trouble(NamedTuple):
    """A fault the server found with its store: the ``store`` word of ``GET /health``, what
    to do about it, and whether the server is still healthy with it."""

    word: str
    detail: str
    ok: bool


def _creates_store(service: Service) -> bool:
    """True when a run started here creates a store that is not there: no served App has a
    ``policy`` (with one, only ``keel migrate`` creates), and the store was never seen."""

    if service._store_seen:
        return False
    return not any(
        isinstance(task, App) and task.policy is not None for task in service.tasks.values()
    )


def _has_catalog(service: Service) -> bool:
    try:
        with open_readonly(service.store, schema=service.schema) as reader:
            reader.fetchone("SELECT 1 FROM schema_migrations LIMIT 1")
    except Exception as err:
        if missing_relation(err):
            return False
        raise
    return True


def _store_trouble(service: Service) -> _Trouble | None:
    """What is wrong with the store itself, or None.

    A store that is not there yet is no fault on a server whose first run creates it. It is
    one once this server has read the store (the file was moved or deleted under it), or
    under a policy, where nothing but ``keel migrate`` creates a store: every start would
    answer ``503``. The same holds for a store with no catalog. A SQLite file this user may
    not write is a fault on a server that runs tasks.
    """

    store = service.store
    migrate = "Put the store back, or run keel migrate --store on it and start again."
    if _no_store(store):
        if _creates_store(service):
            return None
        was = "is gone" if service._store_seen else "does not exist"
        return _Trouble(
            "missing", f"The store file {was}, and nothing here creates it. {migrate}", False
        )
    if not _has_catalog(service):
        if _creates_store(service):
            return _Trouble(
                "missing", "The store has no Keel tables yet; the first run creates them.", True
            )
        return _Trouble(
            "no catalog",
            f"The store has no Keel tables, and nothing here creates them. {migrate}",
            False,
        )
    service._store_seen = True
    if not is_postgres(store) and store != ":memory:":
        folder = os.path.dirname(os.path.abspath(store))
        if not (os.access(store, os.W_OK) and os.access(folder, os.W_OK)):
            return _Trouble(
                "read-only",
                "The store file or its folder is read-only for the user this server runs as: "
                "runs cannot start and decisions cannot be stored. Reads still work.",
                not service.tasks,
            )
    return None


def _notice(trouble: _Trouble | None) -> str | None:
    return None if trouble is None or trouble.ok else trouble.detail


def _store_answers(service: Service) -> bool:
    """True when the store can be read, which is what ``GET /healthz`` reports. A SQLite
    file that does not exist yet has nothing to read and counts as answering; a store that
    will not open, or is at another catalog version, does not."""

    if _no_store(service.store):
        return True
    try:
        with open_readonly(service.store, schema=service.schema) as reader:
            last_tick(reader)
    except Exception:
        return False
    return True


def _require_run(service: Service, run_id: str) -> None:
    """Raise ``UnknownRun``, the ``404``, for a run the store does not hold, so every
    route answers an unknown run the same way."""

    if _no_store(service.store):
        raise ServeError(404, "not found")
    with open_readonly(service.store, schema=service.schema) as reader:
        if not run_known(reader, run_id):
            raise unknown_run(reader, run_id)


def _cancelled(service: Service, run_id: str) -> bool:
    """True when a cancel is stored for the run. A store with no tables yet has none."""

    if _no_store(service.store):
        return False
    try:
        with open_readonly(service.store, schema=service.schema) as reader:
            return view_run(reader, run_id).cancelled
    except NoCatalog:
        return False
    except Exception as err:
        if missing_relation(err):
            return False
        raise


class _Request(NamedTuple):
    task: str
    run_id: str
    payload: dict[str, Any]
    tenant: str = ""


def _operator_fields(body: Mapping[str, Any]) -> tuple[str, str | None]:
    """The ``by`` and ``note`` of an operator action's body, checked: ``by`` non-empty text
    (stripped), ``note`` text or absent. Every operator route reads them here."""

    by, note = body.get("by"), body.get("note")
    if not isinstance(by, str) or not by.strip():
        raise ServeError(400, "by must be non-empty text")
    if note is not None and not isinstance(note, str):
        raise ServeError(400, "note must be text")
    return by.strip(), note


def _known(body: dict[str, Any], fields: tuple[str, ...], route: str) -> None:
    """Refuse a field the route does not take. A misspelt ``step`` or ``only`` would
    otherwise be dropped, and the request would act on more than it meant to."""

    unknown = sorted(set(body) - set(fields))
    if unknown:
        raise ServeError(
            400,
            f"unknown field {unknown[0]!r}",
            f"The body of POST {route} takes {', '.join(fields[:-1])} and {fields[-1]}.",
        )


def _operator_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    """An optional JSON object. No body is ``{}``. A non-object is 400."""

    if handler.headers.get("Transfer-Encoding"):
        raise ServeError(501, "Transfer-Encoding is not supported")
    raw = handler.headers.get("Content-Length")
    if raw is None or raw.strip() == "0":
        return {}
    body = _read_body(handler)
    if not body:
        return {}
    loaded = _load_json(body)
    if not isinstance(loaded, dict):
        raise ServeError(400, "request body must be a JSON object")
    return loaded


def _load_json(body: bytes) -> Any:
    """Parse a request body, or raise the ``400`` that says why it is refused.

    Refused here, before any route acts on it: text that is not JSON, ``NaN`` and ``Infinity``,
    a number too large to be a finite float, nesting deeper than ``MAX_DEPTH``, and a string
    that is not valid UTF-8 (a lone surrogate written as an escape). Each of them parses, or
    nearly does, and then fails wherever the value is next stored or compared, after a run
    was created.
    """

    try:
        loaded = json.loads(body.decode("utf-8"), parse_constant=_not_json)
    except RecursionError:
        raise ServeError(400, _TOO_DEEP) from None
    except (UnicodeDecodeError, ValueError) as err:
        raise ServeError(400, "request body is not JSON") from err
    todo: list[tuple[object, int]] = [(loaded, 1)]
    while todo:
        value, depth = todo.pop()
        if isinstance(value, str):
            _check_text(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ServeError(400, "request body holds a number that is not finite")
        elif isinstance(value, (dict, list)):
            if depth > MAX_DEPTH:
                raise ServeError(400, _TOO_DEEP)
            if isinstance(value, dict):
                for key in value:
                    _check_text(key)
                todo.extend((item, depth + 1) for item in value.values())
            else:
                todo.extend((item, depth + 1) for item in value)
    return loaded


_TOO_DEEP = f"request body is nested deeper than {MAX_DEPTH} levels"


def _not_json(name: str) -> object:
    raise ValueError(f"{name} is not JSON")


def _check_text(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ServeError(400, "request body holds text that is not valid UTF-8") from None


_RUN_FIELDS = frozenset({"task", "run_id", "input", "tenant"})


def _parse_run(body: bytes) -> _Request:
    loaded = _load_json(body)
    if not isinstance(loaded, dict):
        raise ServeError(400, "request body must be a JSON object")
    task = loaded.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ServeError(400, "task is required")
    try:
        run_id = check_run_id(loaded.get("run_id"))
        # No route can name such a run, so HTTP starts none, new or stored.
        refuse_dots(run_id)
    except ValueError as bad:
        raise ServeError(400, str(bad)) from None
    raw_input = loaded.get("input", {})
    if not isinstance(raw_input, dict):
        raise ServeError(400, "input must be a JSON object")
    tenant = loaded.get("tenant", "")
    if not isinstance(tenant, str) or (tenant and not tenant.strip()):
        raise ServeError(400, "tenant must be text: the tenant id the run is for")
    unknown = sorted(set(loaded) - _RUN_FIELDS)
    if unknown:
        # A misspelt field would otherwise start the run without what it meant to say.
        raise ServeError(
            400,
            f"unknown field {unknown[0]!r}",
            "The body of POST /runs takes task, run_id, input and tenant.",
        )
    return _Request(task.strip(), run_id, raw_input, tenant)


def _read_body(handler: BaseHTTPRequestHandler) -> bytes:
    if handler.headers.get("Transfer-Encoding"):
        raise ServeError(501, "Transfer-Encoding is not supported")
    raw = handler.headers.get("Content-Length")
    if raw is None:
        raise ServeError(411, "Content-Length is required")
    # Digits only: ``int`` would also take ``+5``, ``1_0`` and non-ASCII digits.
    digits = raw.strip()
    if not (digits.isascii() and digits.isdecimal()):
        raise ServeError(400, "Content-Length is not an integer")
    length = int(digits)
    if length > MAX_BODY:
        raise ServeError(413, "request body is larger than 65536 bytes")
    if length and not _is_json(handler.headers.get("Content-Type")):
        raise ServeError(415, "Content-Type must be application/json")
    try:
        data = handler.rfile.read(length)
    except TimeoutError as err:
        raise ServeError(408, "Request Timeout") from err
    if len(data) != length:
        raise ServeError(400, "request body ended early")
    handler._body_read = True  # type: ignore[attr-defined]
    return data


def _odd_framing(headers: Message) -> str:
    """Why the headers do not say plainly where this request ends, or ``""`` when they do.

    A proxy in front and this server must agree on that, or bytes one of them takes for a
    body are read by the other as the next request. So one ``Content-Length`` at most, in
    digits, under that exact name, no header folded over two lines, and no line the parser
    could not read as a header.
    """

    # What follows a line that is no header is kept as the message's payload.
    if headers.get_payload():
        return "a header line could not be read"
    lengths = 0
    for name, value in headers.items():
        if "\r" in value or "\n" in value:
            return f"header {name.strip()} is folded over two lines"
        plain = name.strip().lower().replace("_", "-")
        if plain in ("content-length", "transfer-encoding") and plain != name.lower():
            return f"bad header name {name!r}"
        if plain == "content-length":
            digits = value.strip()
            lengths += 1
            if lengths > 1:
                return "Content-Length is given twice"
            if not (digits.isascii() and digits.isdecimal()):
                return "Content-Length is not an integer"
    return ""


def _cross_site(headers: Message) -> bool:
    """True when a browser says another site's page sent this request.

    A browser adds ``Origin`` to a cross-origin POST and ``Sec-Fetch-Site`` to every request,
    and a page cannot change either. The ``Origin`` must be this server's own: the ``Host`` the
    request was sent to, over ``http`` or, behind a TLS proxy, ``https``. A client that sends
    neither header, such as curl or server-side code, is not a browser and passes.
    """

    if (headers.get("Sec-Fetch-Site") or "").strip().lower() in {"cross-site", "same-site"}:
        return True
    origin = headers.get("Origin")
    if origin is None:
        return False
    host = (headers.get("Host") or "").strip().lower()
    return origin.strip().lower() not in {f"http://{host}", f"https://{host}"}


def _is_json(content_type: str | None) -> bool:
    """True for ``application/json``, with or without a parameter such as ``charset``."""

    if content_type is None:
        return False
    return content_type.split(";", 1)[0].strip().lower() == "application/json"


class _RequestReader(io.RawIOBase):
    """Reads one connection's socket under the idle timeout and one deadline for each request.

    ``begin`` starts the deadline for the next request. A read that waits past the idle
    timeout or the deadline raises ``TimeoutError``, and ``cut_short`` is then True when part
    of a request had arrived.
    """

    def __init__(self, sock: socket.socket, idle: float) -> None:
        super().__init__()
        self._sock = sock
        self._idle = idle
        self._deadline = math.inf
        self._received = 0
        self._timed_out = False

    def readable(self) -> bool:
        return True

    def begin(self, seconds: float) -> None:
        self._deadline = time.monotonic() + seconds
        self._received = 0
        self._timed_out = False

    @property
    def cut_short(self) -> bool:
        return self._timed_out and self._received > 0

    @property
    def timed_out(self) -> bool:
        return self._timed_out

    def readinto(self, buffer: Any) -> int:
        left = self._deadline - time.monotonic()
        if left <= 0:
            self._timed_out = True
            raise TimeoutError("the request was not sent within its deadline")
        self._sock.settimeout(min(self._idle, left))
        try:
            count = self._sock.recv_into(buffer)
        except TimeoutError:
            self._timed_out = True
            raise
        self._received += count
        return count


class RequestTable:
    """The connections being served: how many, each one's thread, and which are in a task.

    ``admit`` holds the count under ``limit``, so slow clients cannot take an unbounded number
    of threads. Connections that have not sent a whole request yet may hold at most half of
    ``limit``, so a client with no token that never finishes a request cannot lock out the
    operators. A connection over that half has a second to send its request, and gives its
    place to a new connection when the table is full: reopening such sockets every second
    cannot keep the other half taken. ``finish`` is the bounded wait of a shutdown.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.unsent_limit = max(1, limit // 2)
        self._guard = threading.Lock()
        self._threads: dict[socket.socket, threading.Thread | None] = {}
        self._in_task: set[socket.socket] = set()
        self._unsent: set[socket.socket] = set()
        # Over the unsent share and still sending their request, oldest first.
        self._over: dict[socket.socket, None] = {}
        # Told to go by ``admit``; their threads are ending and no longer count.
        self._dropped: set[socket.socket] = set()

    def admit(self, sock: socket.socket) -> bool:
        """Count ``sock`` as served, or return False when ``limit`` connections already are.

        When the table is full and a connection over the unsent share has still not sent its
        request, the oldest such connection is answered ``503`` and closed, and ``sock``
        takes its place. A connection whose whole request has arrived is never dropped.
        """

        victim = None
        with self._guard:
            if len(self._threads) - len(self._dropped) >= self.limit:
                victim = next(iter(self._over), None)
                if victim is None:
                    return False
                del self._over[victim]
                self._dropped.add(victim)
            self._threads[sock] = None
        if victim is not None:
            _drop_unsent(victim)
        return True

    def waiting(self, sock: socket.socket) -> bool:
        """``sock`` is waiting for its next request. True when it is over the unsent share,
        and so must send its request at once."""

        with self._guard:
            if sock not in self._threads:
                return False
            self._unsent.discard(sock)
            over = len(self._unsent) >= self.unsent_limit
            if not over:
                self._unsent.add(sock)
            elif sock not in self._dropped:
                self._over[sock] = None
            return over

    def ready(self, sock: socket.socket) -> None:
        """``sock`` has sent a whole request."""

        with self._guard:
            self._unsent.discard(sock)
            self._over.pop(sock, None)

    def started(self, sock: socket.socket) -> None:
        with self._guard:
            if sock in self._threads:
                self._threads[sock] = threading.current_thread()

    def done(self, sock: socket.socket) -> None:
        with self._guard:
            self._threads.pop(sock, None)
            self._in_task.discard(sock)
            self._unsent.discard(sock)
            self._over.pop(sock, None)
            self._dropped.discard(sock)

    def count(self) -> int:
        with self._guard:
            return len(self._threads) - len(self._dropped)

    @contextmanager
    def in_task(self, sock: socket.socket) -> Iterator[None]:
        """Mark ``sock`` as running a task until its reply is written."""

        with self._guard:
            self._in_task.add(sock)
        try:
            yield
        finally:
            with self._guard:
                self._in_task.discard(sock)

    def _alive(self, *, in_task: bool) -> list[tuple[socket.socket, threading.Thread]]:
        with self._guard:
            return [
                (sock, thread)
                for sock, thread in self._threads.items()
                if thread is not None and thread.is_alive() and (sock in self._in_task) == in_task
            ]

    def finish(self, seconds: float) -> None:
        """Wait for the request threads once the listener is closed, for a bounded time.

        Every thread gets until the drain grace ends, or ``seconds`` when nothing is draining.
        After that a connection that is not running a task is closed: it is a client still
        sending its request, or reading its reply slowly, and holds nothing in flight. A thread
        inside a task is waited for, as before: its step settles or is fenced by the run's own
        drain rules, and its reply is then written.
        """

        limit = time.monotonic() + seconds
        while time.monotonic() < limit and not grace_expired():
            waiting = self._alive(in_task=False) + self._alive(in_task=True)
            if not waiting:
                return
            waiting[0][1].join(0.05)
        late = self._alive(in_task=False)
        for sock, _thread in late:
            try:
                # Wakes a thread blocked reading or writing; it then closes the socket itself.
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        limit = time.monotonic() + _CLOSE_SECONDS
        for _sock, thread in late:
            thread.join(max(0.0, limit - time.monotonic()))
        for _sock, thread in self._alive(in_task=True):
            thread.join()


# How long a shutdown waits for a thread whose socket it just closed.
_CLOSE_SECONDS = 2.0


def _malformed_host(value: str) -> bool:
    """True when a ``Host`` has text after its ``]`` or a port that is not all digits."""

    host = value.strip()
    if host.startswith("["):
        end = host.find("]")
        rest = host[end + 1 :] if end >= 0 else ""
        return end < 0 or (rest != "" and not _is_port(rest))
    if host.count(":") == 1:
        return not _is_port(host[host.index(":") :])
    return False


def _is_port(text: str) -> bool:
    digits = text.removeprefix(":")
    return text.startswith(":") and digits.isascii() and digits.isdecimal() and len(digits) <= 5


def _allowed_host(value: str | None, extra: frozenset[str] = frozenset()) -> bool:
    """True when the ``Host`` header, less its port, is a loopback name or one of ``extra``."""

    if not value:
        return False
    host = value.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        name = host[: end + 1] if end >= 0 else host
    elif host.count(":") == 1:
        name = host.rsplit(":", 1)[0]
    else:
        name = host
    return name in _HOSTS or name in extra


_DISCONNECT_ERRNOS = frozenset(
    {
        errno.EPIPE,
        errno.ECONNRESET,
        errno.ETIMEDOUT,
        errno.ECONNABORTED,
        errno.ESHUTDOWN,
        errno.ECONNREFUSED,
    }
)


def _client_gone(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError, BrokenPipeError)):
        return True
    return isinstance(exc, OSError) and exc.errno in _DISCONNECT_ERRNOS


def _in_parent(task: Task, call: Call) -> RunResult:
    """``call_task``, which only this process comes back from.

    A child ``os.fork`` made inside the task has a copy of the client's connection. Above here
    it would answer the client before its parent does, and close the connection. So it ends
    here: nothing but this server is above the task. It logs why, and touches no lock.
    """

    parent = os.getpid()
    try:
        result = call_task(task, call)
    except BaseException as exc:
        if os.getpid() != parent:
            _end_child(exc)
        raise
    if os.getpid() != parent:
        _end_child(None)
    return result


def _end_child(exc: BaseException | None) -> NoReturn:
    code: object = 1
    try:
        if isinstance(exc, SystemExit):
            code = exc.code or 0
        else:
            came = f"raised {type(exc).__name__}" if exc is not None else "returned"
            os.write(2, _CHILD_ENDED.format(came=came).encode())
    finally:
        os._exit(code if isinstance(code, int) else 1)


_CHILD_ENDED = (
    "keel serve: a process forked inside a task {came} there and was ended. The run and the "
    "reply are its parent's. End the child inside the task, with os._exit(), or start it with "
    'multiprocessing\'s "spawn" or "forkserver" method.\n'
)


def bind(
    host: str,
    port: int,
    handler: type[BaseHTTPRequestHandler],
    service: Service,
) -> ThreadingHTTPServer:
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET

    requests = service._requests

    class Bound(ThreadingHTTPServer):
        address_family = family
        daemon_threads = False
        # ``server_close`` below joins the request threads itself, for a bounded time.
        block_on_close = False
        allow_reuse_address = True
        # The stdlib default backlog is 5. A burst of more clients than that overflows the
        # accept queue, and Linux answers the extra connections with a reset instead of a 503.
        request_queue_size = socket.SOMAXCONN

        # The base class also takes a UDP request tuple. A TCP server only gets a socket.
        def shutdown_request(self, request: socket.socket) -> None:  # type: ignore[override]
            # Closing with unread bytes sends RST, which on macOS can discard a response the
            # client has not read yet (a 413 for a refused body). Send FIN, drain briefly, close.
            try:
                request.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            _drain(request)
            self.close_request(request)

        def process_request(  # type: ignore[override]
            self, request: socket.socket, client_address: object
        ) -> None:
            if not requests.admit(request):
                # Answered on the accept thread, so it must not wait on the client.
                _refuse_busy(request)
                self.close_request(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                requests.done(request)
                raise

        def process_request_thread(  # type: ignore[override]
            self, request: socket.socket, client_address: object
        ) -> None:
            requests.started(request)
            try:
                super().process_request_thread(request, client_address)
            finally:
                requests.done(request)

        def server_close(self) -> None:
            super().server_close()
            try:
                seconds = drain_seconds()
            except ValueError:
                seconds = 25.0
            requests.finish(seconds)

        def handle_error(self, request: object, client_address: object) -> None:
            del request, client_address
            exc = sys.exception()
            if exc is None or _client_gone(exc):
                print("keel serve: client disconnected", file=sys.stderr, flush=True)
                return
            log_store_error(
                exc,
                service.store,
                f"keel serve: {type(exc).__name__}: {exc}",
            )

    return Bound((host, port), handler)


_DRAIN_BYTES = 1 << 20


_DRAIN_SECONDS = 1.0


_BUSY = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Server: keel\r\n"
    b"Content-Type: application/json\r\n"
    b"Content-Length: 17\r\n"
    b"X-Content-Type-Options: nosniff\r\n"
    b"Cache-Control: no-store\r\n"
    b"Retry-After: 1\r\n"
    b"Connection: close\r\n"
    b"\r\n"
    b'{"error": "Busy"}'
)


def _drop_unsent(sock: socket.socket) -> None:
    """Answer ``503`` to a connection that has not sent its request and end it, from the
    accept thread: nothing here waits on the client, and its own thread then reads the end
    of the connection and finishes."""

    try:
        sock.send(_BUSY, getattr(socket, "MSG_DONTWAIT", 0))
    except OSError:
        pass
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


_HEALTHY_HEAD = (
    b"HTTP/1.1 200 OK\r\n"
    b"Server: keel\r\n"
    b"Content-Type: application/json\r\n"
    b"Content-Length: 12\r\n"
    b"X-Content-Type-Options: nosniff\r\n"
    b"Cache-Control: no-store\r\n"
    b"Connection: close\r\n"
    b"\r\n"
)


_HEALTHY = _HEALTHY_HEAD + b'{"ok": true}'


_REFUSE_SECONDS = 0.1


def _over_cap_reply(head: bytes) -> bytes:
    """The reply to a connection over the limit: ``200`` for a health probe, else ``503``."""

    for method, reply in ((b"GET /healthz", _HEALTHY), (b"HEAD /healthz", _HEALTHY_HEAD)):
        if head.startswith(method) and head[len(method) : len(method) + 1] in (b" ", b"?"):
            return reply
    return _BUSY


def _asked(body: dict[str, Any]) -> str:
    """The ``request`` an approve or deny names: the id of the request its person saw.

    It is required here, so a click or a script always says which request it decides
    (``waiting_on.request`` in ``GET /runs/<id>``, and the dashboard's buttons send it).
    """

    asked = body.get("request")
    if not isinstance(asked, str) or not asked.strip():
        raise ServeError(
            400,
            "request must be the id of the approval request you decided on: waiting_on.request "
            "in GET /runs/<id>",
        )
    return asked.strip()


def _refuse_busy(request: socket.socket) -> None:
    """Answer a connection over the limit: ``200`` to a health probe, else ``503``.

    It runs on the accept thread, so it reads only what the client sent at once. The read,
    the send and the short read that lets the client keep the reply each stop after
    ``_REFUSE_SECONDS``.
    """

    try:
        request.settimeout(_REFUSE_SECONDS)
        try:
            head = request.recv(64)
        except OSError:
            head = b""
        request.sendall(_over_cap_reply(head))
        request.shutdown(socket.SHUT_WR)
    except OSError:
        return
    _drain(request, _REFUSE_SECONDS)


def _drain(request: socket.socket, seconds: float = _DRAIN_SECONDS) -> None:
    """Read and drop what the client still sends, up to 1 MiB or ``seconds`` (default 1)."""

    deadline = time.monotonic() + seconds
    left = _DRAIN_BYTES
    try:
        while left > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            request.settimeout(remaining)
            piece = request.recv(min(65536, left))
            if not piece:
                return
            left -= len(piece)
    except OSError:
        return


def _bearer_ok(header: str | None, token: str) -> bool:
    """True when ``header`` is ``Bearer`` (any case) plus the configured token.

    Compared as bytes: headers arrive decoded as latin-1, and ``hmac.compare_digest`` on
    ``str`` raises for a non-ASCII value.
    """

    if header is None:
        return False
    parts = header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    try:
        presented = parts[1].encode("latin-1")
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(presented, token.encode("utf-8"))
