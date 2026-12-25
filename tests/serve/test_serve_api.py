"""The HTTP API: routes, bodies, cancel and the serve extra."""

from __future__ import annotations

import hashlib
import http.client
import json
import socket
import struct
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
from examples.serve_tasks import note_task
from tests.queue_refusal_tasks import onboard
from tests.serve_cases import _cancel, _job_row, _post_status, _settled, _step_named
from tests.serve_support import (
    _APP,
    _HELD,
    _TOKEN,
    _bearer,
    _call,
    _child,
    _exchange,
    _get,
    _hold_claims,
    _insert_row,
    _pool,
    _post,
    _raw,
    _serve_cli,
    _serve_env,
    _served,
    _stop_proc,
    _until,
)
from tests.serve_tasks import all_tasks
from tests.support import store_case

from keel import App, Policy, Step, Tool, render_report, run, run_report, signal
from keel.errors import BudgetExceeded
from keel.ops.cli import main as keel_main
from keel.runtime.drain import request_drain
from keel.runtime.status import run_status
from keel.runtime.tasks import Call, load_tasks
from keel.serve.app import Service as PlainService
from keel.serve.handler import MAX_BODY, MAX_DEPTH
from keel.serve.options import resolve_host
from keel.serve.queue import enqueue, job_key, job_view
from keel.store.db import Store


def _onboard(store: str, run_id: str) -> str:
    call = Call(store=store, run_id=run_id, input={}, spend_cap=1.0, account_cap=None)
    return onboard(call).status


def _refusal_server(store: str, tickets: Path, steps: str):
    return _child(
        store,
        app="tests.queue_refusal_tasks:TASKS",
        queue=True,
        workers=1,
        extra_env={"KEEL_TEST_STEPS": steps, "KEEL_TEST_TICKETS": str(tickets)},
    )


def _show(store: str, run_id: str, *flags: str) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "keel", "runs", "show", run_id, "--store", store, *flags],
        capture_output=True,
        text=True,
        env=_serve_env(),
        timeout=60,
        check=True,
    )
    return done.stdout


def _status(base: str, run_id: str) -> str:
    return str(_get(f"{base}/runs/{run_id}")[1].get("status"))


def _refusal(base: str, run_id: str) -> dict | None:
    return _get(f"{base}/runs/{run_id}")[1]["last_refusal"]


@pytest.mark.parametrize("signalled", [True, False], ids=["finishes", "parks-again"])
def test_a_queue_refusal_shows_on_the_run_until_a_later_start_goes_on(
    tmp_path: Path, backend: str, signalled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_case(tmp_path, backend, "stale")
    tickets = tmp_path / "tickets.txt"
    monkeypatch.setenv("KEEL_TEST_TICKETS", str(tickets))
    monkeypatch.setenv("KEEL_TEST_STEPS", "open_ticket,sign_off")
    assert _onboard(store, run_id) == "waiting"
    assert json.loads(_show(store, run_id, "--json"))["last_refusal"] is None
    assert "start refused" not in _show(store, run_id)

    # The next deploy renamed the write step.
    with _refusal_server(store, tickets, "create_ticket,sign_off") as child:
        assert _refusal(child.base, run_id) is None
        code, body = _post(child.base, {"task": "onboard", "run_id": run_id})
        assert code == 202, body
        assert _until(lambda: _refusal(child.base, run_id), 15)
        code, body = _get(f"{child.base}/runs/{run_id}")
        # The worker stores the refusal before it settles the refused job and lets the run
        # go: wait for the slot to come back before stopping the server.
        assert _until(lambda: _pool(child.base)[1]["busy"] == 0, 15)
    assert (code, body["status"]) == (200, "waiting")
    refusal = body["last_refusal"]
    assert refusal["error"] == "TaskChanged"
    assert "open_ticket" in refusal["message"] and refusal["at"]
    assert tickets.read_text(encoding="utf-8").splitlines() == ["ticket"]
    assert json.loads(_show(store, run_id, "--json"))["last_refusal"] == refusal
    assert f"start refused at {refusal['at']}: TaskChanged: " in _show(store, run_id)
    assert run_report(store, run_id)["last_refusal"]["error"] == "TaskChanged"

    # The deploy is rolled back to the step list the run started with.
    if signalled:
        signal(store, run_id, "sign_off", {"ok": True})
    with _refusal_server(store, tickets, "open_ticket,sign_off") as child:
        code, body = _post(child.base, {"task": "onboard", "run_id": run_id})
        assert code == 202, body
        # A start that parks again reads waiting before and after it, so wait for the
        # refusal to go too.
        expected = "done" if signalled else "waiting"
        assert _until(
            lambda: (
                _refusal(child.base, run_id) is None and _status(child.base, run_id) == expected
            ),
            15,
        )
    assert json.loads(_show(store, run_id, "--json"))["last_refusal"] is None
    assert "start refused" not in _show(store, run_id)
    report = run_report(store, run_id)
    assert report["last_refusal"] is None
    assert "Last start refused" not in render_report(report)
    # The refusal stays in the run's history.
    refused = [e["value"]["error"] for e in report["events"] if e["field"] == "start_refused"]
    assert refused == ["TaskChanged"]


def test_a_queued_run_that_stops_at_its_cap_partway_is_a_failure_not_a_refused_start(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "capped")
    with _refusal_server(store, tmp_path / "tickets.txt", "open_ticket,sign_off") as child:
        assert _post(child.base, {"task": "capped", "run_id": run_id})[0] == 202
        # One worker: once the second job is done, the first job's worker has finished too.
        assert _post(child.base, {"task": "capped", "run_id": run_id + "-next"})[0] == 202
        assert _until(lambda: _status(child.base, run_id + "-next") == "failed", 15)
        code, body = _get(f"{child.base}/runs/{run_id}")
    assert (code, body["status"]) == (200, "failed")
    assert body["failed"]["error"] == "BudgetExceeded"
    assert body["charged_usd"] == pytest.approx(0.6)
    assert body["last_refusal"] is None
    report = run_report(store, run_id)
    assert [e for e in report["events"] if e["field"] == "start_refused"] == []
    assert "refused" not in render_report(report)


def test_post_then_get_status_and_a_replay_does_not_bill_again(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        status, body = _post(base, {"task": "note", "run_id": "note-1", "input": {}})
        assert status == 200
        assert _settled(base, body) == 1
        assert body["outputs"]["answer"]["text"] == "Noted: Write a one-line note"
        assert len(service.models["note"].requests) == 1
        code, found = _get(base + "/runs/note-1")
        assert code == 200
        assert (found["run_id"], found["settled"], found["status"]) == ("note-1", 1, "done")
        assert found["charged_usd"] > 0
        assert [(item["name"], item["status"]) for item in found["steps"]] == [("answer", "done")]
        assert _get(base + "/healthz") == (200, {"ok": True})
        again, replay = _post(base, {"task": "note", "run_id": "note-1", "input": {}})
        assert (again, replay["replayed"]) == (200, ["answer"])
        assert len(service.models["note"].requests) == 1
        assert run_status(service.store, "note-1", spend_cap=1.0).settled == 1
        calendar, digest = _post(base, {"task": "calendar", "run_id": "cal-1", "input": {}})
        assert calendar == 200
        assert digest["outputs"]["summarise"]["text"] == "Digest: Standup"
        assert len(service.models["calendar"].requests) == 1
        # The dashboard page reads the store without changing it.
        digest_before = hashlib.sha256(Path(service.store).read_bytes()).hexdigest()
        code, page = _call(base + "/")
        assert code == 200 and b"note-1" in page
        assert hashlib.sha256(Path(service.store).read_bytes()).hexdigest() == digest_before


@pytest.mark.parametrize("token", [None, _TOKEN], ids=["open", "token"])
def test_the_same_run_id_at_once_executes_once(tmp_path: Path, token: str | None) -> None:
    started, release = threading.Event(), threading.Event()
    calls = {"n": 0}
    auth = _bearer() if token else None

    def model(step) -> str:
        calls["n"] += 1
        started.set()
        assert release.wait(5)
        return step.goal

    box: dict[str, tuple[int, dict]] = {}
    store = tmp_path / "serve.sqlite"
    with _served(store, token=token, tasks={"note": note_task(model)}) as (service, base):

        def first() -> None:
            box["first"] = _post(base, {"task": "note", "run_id": "once"}, headers=auth)

        thread = threading.Thread(target=first)
        thread.start()
        try:
            assert started.wait(5)
            status, body = _post(base, {"task": "note", "run_id": "once"}, headers=auth)
            assert (status, body["error"]) == (409, "LeaseHeld")
            release.set()
            thread.join(5)
            assert not thread.is_alive()
            assert box["first"][0] == 200
            assert calls["n"] == 1
            assert run_status(service.store, "once", spend_cap=1.0).settled == 1
        finally:
            release.set()


def test_bad_bodies_and_run_ids_are_refused(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        status, body = _post(base, {"task": "missing", "run_id": "note-1"})
        assert (status, body["error"]) == (404, "unknown task")
        for raw in (b"nope", b"[]", b"{}"):
            code, payload = _call(base + "/runs", raw)
            assert code == 400 and json.loads(payload)["error"]
        huge = b'{"task":"note","run_id":"note-1","input":{"pad":"' + (b"x" * (MAX_BODY + 8))
        code, payload = _call(base + "/runs", huge)
        assert code == 413 and "65536" in json.loads(payload)["error"]
        # The one run-id rule (``keel.runtime.keys.check_run_id``), as Python and the CLI take it.
        for run_id in ("", "  ", "a:b", "keel|x", "..", ".", 7):
            status, body = _post(base, {"task": "note", "run_id": run_id})
            assert status == 400 and "run id" in body["error"], run_id
        code, found = _get(base + "/runs/a%3Ab")
        assert code == 400 and "run id" in found["error"]


def test_a_run_id_python_takes_opens_over_http_too(tmp_path: Path) -> None:
    # A run started from code as ``a/b`` or ``ana 1`` is listed on the dashboard, so its page
    # and its status open as well: an id is one path segment, sent quoted.
    with _served(tmp_path / "serve.sqlite") as (service, base):
        for run_id in ("a/b", "has space", "...", "user@x", "_run1"):
            status, body = _post(base, {"task": "note", "run_id": run_id})
            assert (status, body["run_id"]) == (200, run_id), body
            quoted = urllib.parse.quote(run_id, safe="")
            code, found = _get(f"{base}/runs/{quoted}")
            assert (code, found["run_id"], found["settled"]) == (200, run_id, 1)
            assert _call(f"{base}/runs/{quoted}/report")[0] == 200
            assert _call(f"{base}/ui/runs/{quoted}")[0] == 200
        # The per-run locks are dropped once the runs finish.
        assert service._runs == {}


def test_the_loopback_default() -> None:
    assert resolve_host(None) == "127.0.0.1"
    assert resolve_host("::1") == "::1"
    assert resolve_host("localhost") == "127.0.0.1"


@pytest.mark.parametrize(
    "caps",
    [
        pytest.param({"account_cap": 0.001}, id="account-cap"),
        pytest.param({"account_cap": 0.001, "token": _TOKEN}, id="account-cap-with-token"),
        pytest.param({"spend_cap": 0.05}, id="spend-cap"),
    ],
)
def test_a_cap_refusal_is_not_a_500(tmp_path: Path, caps: dict) -> None:
    auth = _bearer() if "token" in caps else None
    with _served(tmp_path / "serve.sqlite", **caps) as (service, base):
        status, body = _post(base, {"task": "note", "run_id": "capped"}, headers=auth)
        assert (status, body["error"]) == (402, "BudgetExceeded")
        if "account_cap" in caps:
            assert service.models["note"].requests == []


def test_bad_caps_and_a_bad_bind_exit_cleanly(tmp_path: Path) -> None:
    store = str(tmp_path / "caps.sqlite")
    for flag, value in (("--spend-cap", "nan"), ("--spend-cap", "inf"), ("--account-cap", "-1")):
        proc = _serve_cli(*_APP, "--store", store, flag, value)
        assert proc.returncode != 0
        assert b"Traceback" not in proc.stderr
        assert b"finite number" in proc.stderr
    bind = ["--host", "192.0.2.1", "--port", "9", "--token", "bind-token"]
    proc = _serve_cli(*_APP, "--store", store, *bind, "--allowed-host", "192.0.2.1")
    assert proc.returncode == 1
    assert b"Traceback" not in proc.stderr
    assert b"cannot bind" in proc.stderr
    assert b"bind-token" not in proc.stderr + proc.stdout


def _smuggled_post() -> bytes:
    inner = b'{"task":"note","run_id":"smuggled","input":{}}'
    smuggled = (
        b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Length: " + str(len(inner)).encode() + b"\r\n\r\n" + inner
    )
    padding = b"x" * (70000 - len(smuggled))
    return (
        b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 70000\r\n"
        b"Connection: keep-alive\r\n\r\n" + smuggled + padding
    )


_SECOND = b"GET /pool HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"


def _with_body(head: bytes) -> bytes:
    return head % len(_SECOND) + _SECOND


@pytest.mark.parametrize(
    ("request_bytes", "first", "replies", "closes", "said"),
    [
        pytest.param(_smuggled_post(), b"HTTP/1.1 413", 1, True, b"", id="oversized-error-body"),
        pytest.param(
            b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
            b'{"task":"note","run_id":"nolen","input":{}}',
            b"HTTP/1.1 411",
            1,
            True,
            b"",
            id="no-length",
        ),
        pytest.param(
            b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"0\r\n\r\n",
            b"HTTP/1.1 501",
            1,
            True,
            b"",
            id="chunked",
        ),
        pytest.param(
            b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Content-Length: 20\r\n\r\n",
            b"HTTP/1.1 408",
            1,
            False,
            b"Request Timeout",
            id="stalled-body",
        ),
        pytest.param(
            _with_body(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n"),
            b"HTTP/1.1 200",
            1,
            True,
            b"",
            id="healthz-with-body",
        ),
        pytest.param(
            _with_body(b"GET /pool HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n"),
            b"HTTP/1.1 200",
            1,
            True,
            b"",
            id="pool-with-body",
        ),
        pytest.param(
            _with_body(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n"
                b"X-Len: %d\r\n\r\n"
            ),
            b"HTTP/1.1 ",
            1,
            True,
            b"",
            id="healthz-transfer-encoding",
        ),
        pytest.param(
            b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n" * 2,
            b"HTTP/1.1 200",
            2,
            False,
            b"",
            id="two-bodiless-gets",
        ),
    ],
)
def test_a_body_the_server_does_not_read_is_never_the_next_request(
    tmp_path: Path, request_bytes: bytes, first: bytes, replies: int, closes: bool, said: bytes
) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        reply = _raw(int(base.rsplit(":", 1)[1]), request_bytes, timeout=5 if replies == 1 else 1)
        assert reply.startswith(first), reply[:80]
        assert reply.count(b"HTTP/1.1 ") == replies, reply
        assert reply.count(first) == replies
        if closes:
            assert b"Connection: close" in reply.split(b"\r\n\r\n", 1)[0]
        assert said in reply and b"InternalError" not in reply
        # The bytes after the first request were not run as a second one.
        assert b'"workers"' not in reply or request_bytes.startswith(b"GET /pool")
        assert not Path(service.store).exists()


def test_a_raised_task_is_logged_and_the_body_names_the_run_not_the_error(tmp_path: Path) -> None:
    store = tmp_path / "boom.sqlite"
    with _child(store) as child:
        status, body = _post(child.base, {"task": "boom", "run_id": "boom-1"})
        assert status == 500
        assert body == {
            "error": "InternalError",
            "run_id": "boom-1",
            "detail": (
                "The task raised an error, which is in the server log. "
                "GET /runs/boom-1 shows what the run stored."
            ),
        }
        assert "RuntimeError" not in json.dumps(body) and "Traceback" not in json.dumps(body)
        _out, err = _stop_proc(child.proc)
    assert "keel serve: InternalError RuntimeError: test task failed" in err.decode()
    assert "Traceback (most recent call last):" in err.decode()
    with _child(store, app="examples.serve_tasks:TASKS") as plain:
        missing, payload = _post(plain.base, {"task": "boom", "run_id": "boom-2"})
    assert (missing, payload["error"]) == (404, "unknown task")


def test_a_reset_connection_logs_one_line(tmp_path: Path) -> None:
    with _child(tmp_path / "reset.sqlite") as child:
        sock = socket.create_connection(("127.0.0.1", int(child.base.rsplit(":", 1)[1])), 2)
        try:
            sock.settimeout(2)
            head = b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
            sock.sendall(head)
            assert b"200" in sock.recv(4096)
            time.sleep(0.2)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        finally:
            sock.close()
        time.sleep(0.3)
        _out, err = _stop_proc(child.proc)
    text = err.decode()
    assert "Traceback" not in text
    assert [line for line in text.splitlines() if line.strip()] == [
        "keel serve: client disconnected"
    ]


def test_handle_error_logs_a_traceback_unless_the_peer_left(tmp_path: Path, capsys) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, _base):
        assert service.httpd is not None
        try:
            raise RuntimeError("not a disconnect")
        except RuntimeError:
            service.httpd.handle_error(None, ("127.0.0.1", 1))
        err = capsys.readouterr().err
        assert "keel serve: RuntimeError: not a disconnect" in err
        assert "Traceback (most recent call last):" in err
        try:
            raise ConnectionResetError("reset")
        except ConnectionResetError:
            service.httpd.handle_error(None, ("127.0.0.1", 1))
        gone = capsys.readouterr().err
        assert gone.strip() == "keel serve: client disconnected"


def test_the_ipv6_banner_brackets_the_host(tmp_path: Path) -> None:
    with _child(tmp_path / "v6.sqlite", args=("--host", "::1")) as child:
        assert b"http://[::1]:" in child.banner


_APP_MODULE = """
from keel import Step, run


def hello(call):
    return run(
        name="hello",
        goal="greet",
        steps=(Step("answer"),),
        store=call.store,
        model=lambda goal: "hello from the app",
        run_id=call.run_id,
        spend_cap=call.spend_cap,
        account_cap=call.account_cap,
        schema=call.schema,
        call_cost=0.01,
        lease_seconds=call.lease_seconds,
    )


TASKS = {"hello": hello}
NOT_TASKS = ["hello"]
"""


def test_app_flag_serves_the_named_task_table(tmp_path: Path) -> None:
    (tmp_path / "greeter_app.py").write_text(_APP_MODULE, encoding="utf-8")
    with _child(tmp_path / "app.sqlite", app="greeter_app:TASKS", cwd=tmp_path) as child:
        status, body = _post(child.base, {"task": "hello", "run_id": "app-1"}, timeout=10)
        assert (status, body["outputs"]["answer"]["text"]) == (200, "hello from the app")
        missing, payload = _post(child.base, {"task": "note", "run_id": "app-2"})
        assert (missing, payload["error"]) == (404, "unknown task")
    proc = _serve_cli("--store", str(tmp_path / "app.sqlite"), "--app", "nope_here:T", cwd=tmp_path)
    err = proc.stderr.decode()
    assert proc.returncode == 1
    assert err.count("\n") == 1 and "cannot import 'nope_here'" in err


@pytest.mark.parametrize(
    ("spec", "needle"),
    [
        ("greeter_app", "must be MODULE:ATTR"),
        ("greeter_app:", "must be MODULE:ATTR"),
        ("no_such_module_here:TASKS", "cannot import"),
        ("greeter_app:MISSING", "has no attribute"),
        ("greeter_app:NOT_TASKS", "not a non-empty dict"),
    ],
)
def test_load_app_refuses_what_is_not_a_task_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: str, needle: str
) -> None:
    (tmp_path / "greeter_app.py").write_text(_APP_MODULE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "greeter_app", raising=False)
    with pytest.raises(ValueError, match=needle):
        load_tasks(spec)


def test_the_example_task_table_serves_note_and_calendar() -> None:
    from examples.serve_tasks import TASKS

    assert load_tasks("examples.serve_tasks:TASKS").keys() == TASKS.keys() == {"note", "calendar"}


def _send(base: str, path: str, body: bytes) -> tuple[int, dict]:
    status, raw, _headers = _exchange(base + path, body)
    return status, json.loads(raw)


def _nested(levels: int) -> str:
    return "[" * levels + "]" * levels


def _run_body(run_id: str, input_json: str) -> bytes:
    return ('{"task": "note", "run_id": "' + run_id + '", "input": ' + input_json + "}").encode()


def _n(value: str) -> str:
    """A JSON object whose one value is ``value``, written as given."""

    return '{"n": ' + value + "}"


def _nothing_ran(service, base: str, run_id: str) -> None:
    assert _call(f"{base}/runs/{run_id}")[0] == 404
    assert service.models["note"].requests == []
    status, pool = _get(base + "/pool")
    assert (status, pool["busy"]) == (200, 0)


def test_deep_nesting_is_400_on_every_post_route(tmp_path: Path, capfd) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        deep = _run_body("deep1", _n(_nested(30000)))
        assert len(deep) < MAX_BODY
        assert _send(base, "/runs", deep) == (
            400,
            {"error": f"request body is nested deeper than {MAX_DEPTH} levels"},
        )
        for verb in ("cancel", "approve", "deny", "retry", "label"):
            body = ('{"by": "dana", "step": "answer", "note": ' + _nested(30000) + "}").encode()
            assert _send(base, f"/runs/deep1/{verb}", body)[0] == 400, verb
        # Deeper than the limit but far from the interpreter's own: refused by the count.
        # The value of ``n`` is three levels down, so 63 lists there reach level 65.
        over = _run_body("deep1", _n(_nested(MAX_DEPTH - 1)))
        assert _send(base, "/runs", over)[0] == 400
        _nothing_ran(service, base, "deep1")
        assert "RecursionError" not in capfd.readouterr().err
        # One level less is a normal request.
        status, answer = _send(base, "/runs", _run_body("flat1", _n(_nested(MAX_DEPTH - 2))))
        assert (status, answer["status"]) == (200, "done")


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_a_number_that_is_not_finite_is_400_and_stores_no_run(tmp_path: Path, number: str) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        status, answer = _send(base, "/runs", _run_body("nan1", _n(number)))
        assert status == 400 and "detail" not in answer
        _nothing_ran(service, base, "nan1")


def test_a_lone_surrogate_is_400_and_leaves_no_run_and_no_charge(tmp_path: Path) -> None:
    surrogate = "\\ud800"
    with _served(tmp_path / "serve.sqlite") as (service, base):
        for body in (
            _run_body("u1", '{"goal": "' + surrogate + '"}'),
            _run_body("u1", '{"' + surrogate + '": 1}'),
        ):
            assert _send(base, "/runs", body) == (
                400,
                {"error": "request body holds text that is not valid UTF-8"},
            )
        _nothing_ran(service, base, "u1")
        # No lease is left either: the same id starts at once and is charged once.
        status, answer = _send(base, "/runs", _run_body("u1", '{"goal": "Welcome Dana"}'))
        assert (status, answer["status"]) == (200, "done")
        _status, stored = _get(base + "/runs/u1")
        assert (stored["status"], stored["settled"]) == ("done", 1)
        assert len(service.models["note"].requests) == 1
        assert _send(base, "/runs/u1/cancel", ('{"by": "' + surrogate + '"}').encode())[0] == 400
        assert run_report(service.store, "u1")["cancel"] is None


def test_a_label_for_a_step_the_run_does_not_have_is_404(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        assert _send(base, "/runs", _run_body("g1", "{}"))[0] == 200
        label = {"verdict": "miss", "by": "dana", "step": "nosuchstep"}
        assert _send(base, "/runs/g1/label", json.dumps(label).encode()) == (
            404,
            {"error": "unknown step"},
        )
        assert run_report(service.store, "g1")["labels"] == []
        assert _send(base, "/runs/nosuchrun/label", json.dumps(label).encode()) == (
            404,
            {"error": "not found"},
        )
        for body in ({**label, "step": " answer "}, {"verdict": "hit", "by": "dana"}):
            assert _send(base, "/runs/g1/label", json.dumps(body).encode())[0] == 200, body
        labels = run_report(service.store, "g1")["labels"]
        assert [item["step"] for item in labels] == ["answer", None]


def test_a_misspelt_field_in_a_label_or_a_retry_is_refused(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        assert _send(base, "/runs", _run_body("g1", "{}"))[0] == 200
        # Taken as it was, the first would label the whole run and the second run every
        # later step again.
        label = {"verdict": "miss", "by": "dana", "stpe": "answer"}
        assert _send(base, "/runs/g1/label", json.dumps(label).encode()) == (
            400,
            {
                "error": "unknown field 'stpe'",
                "detail": "The body of POST /runs/<id>/label takes by, note, step and verdict.",
            },
        )
        again = {"by": "dana", "step": "answer", "olny": ["answer"]}
        status, said = _send(base, "/runs/g1/retry", json.dumps(again).encode())
        assert (status, said["error"]) == (400, "unknown field 'olny'")
        report = run_report(service.store, "g1")
        assert report["labels"] == [] and report["status"] == "done"


def test_a_misspelt_field_in_a_cancel_a_pause_or_a_resume_is_refused(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        assert _send(base, "/runs", _run_body("g1", "{}"))[0] == 200
        for verb in ("cancel", "pause", "resume"):
            body = {"by": "dana", "noet": "wrong run"}
            assert _send(base, f"/runs/g1/{verb}", json.dumps(body).encode()) == (
                400,
                {
                    "error": "unknown field 'noet'",
                    "detail": f"The body of POST /runs/<id>/{verb} takes by and note.",
                },
            )
        report = run_report(service.store, "g1")
        assert report["status"] == "done" and not report["paused"]
        # Both fields pass the check: a finished run is refused for what it is.
        both = json.dumps({"by": "dana", "note": "on hold"}).encode()
        assert _send(base, "/runs/g1/pause", both)[0] == 409


def test_a_misspelt_field_in_a_decision_or_a_release_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_TEST_TICKETS", str(tmp_path / "tickets"))
    store = str(tmp_path / "serve.sqlite")
    _onboard(store, "g1")
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        asked = _status(base, "g1")
        body = {"step": "sign_off", "by": "dana", "request": "r", "noet": "wrong run"}
        for verb in ("approve", "deny"):
            assert _send(base, f"/runs/g1/{verb}", json.dumps(body).encode()) == (
                400,
                {
                    "error": "unknown field 'noet'",
                    "detail": f"The body of POST /runs/<id>/{verb} takes by, note, request "
                    "and step.",
                },
            )
        assert _status(base, "g1") == asked
        assert _send(base, "/holds/1/release", b'{"by": "dana", "noet": "x"}') == (
            400,
            {
                "error": "unknown field 'noet'",
                "detail": "The body of POST /holds/<id>/release takes by and note.",
            },
        )
        # The fields each takes pass the check: the request is then judged for what it is.
        body["note"] = body.pop("noet")
        assert _send(base, "/runs/g1/approve", json.dumps(body).encode())[0] == 409
        assert _send(base, "/holds/1/release", b'{"by": "dana", "note": "x"}')[0] == 409


def _method(
    port: int, method: str, path: str, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, headers=headers or {})
        reply = conn.getresponse()
        return reply.status, {k.lower(): v for k, v in reply.getheaders()}, reply.read()
    finally:
        conn.close()


def test_other_methods_get_405_with_allow_after_the_host_and_token_checks(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite", token=_TOKEN) as (_service, base):
        port = int(base.rsplit(":", 1)[1])
        for method, path, allow in (
            # HEAD /healthz is a health probe and gets 200.
            ("HEAD", "/", "GET"),
            ("OPTIONS", "/runs", "POST"),
            ("OPTIONS", "/runs/g1/approve", "POST"),
            ("OPTIONS", "/runs/g1", "GET"),
            ("PUT", "/runs/g1", "GET"),
            ("DELETE", "/runs/g1", "GET"),
        ):
            status, headers, body = _method(port, method, path, _bearer())
            assert (status, headers["allow"]) == (405, allow), (method, path)
            assert headers["content-type"] == "application/json"
            if method == "HEAD":
                assert body == b""
            else:
                assert json.loads(body) == {"error": "method not allowed"}
            # No token: the 401 comes first, and says nothing about the route.
            status, headers, _body = _method(port, method, path)
            assert status == 401 and "allow" not in headers, (method, path)
            assert _method(port, method, path, {"Host": "evil.example"})[0] == 403, (method, path)
        for method, path in (
            ("GET", "/healthz"),
            ("GET", "/nowhere"),
            ("HEAD", "/"),
            # A method the standard library answers itself.
            ("BREW", "/"),
        ):
            # No reply names the Python version.
            _status, headers, body = _method(port, method, path)
            assert headers["server"] == "keel", (method, path)
            assert b"Python" not in body and b"BaseHTTP" not in body


def test_default_mode_cancel_stops_at_the_step_boundary(tmp_path: Path) -> None:
    box: dict[str, tuple[int, dict]] = {}
    with _served(tmp_path / "serve.sqlite", tasks=all_tasks()) as (_service, base):

        def post() -> None:
            payload = {"task": "slow", "run_id": "two", "input": {"sleep": 1.5}}
            box["out"] = _post(base, payload, timeout=20)

        thread = threading.Thread(target=post)
        thread.start()
        assert _until(lambda: _answer_started(base, "two"), 8)
        status, body = _cancel(base, "two", json.dumps({"by": "ops", "note": "stop now"}).encode())
        assert (status, body) == (200, {"run_id": "two", "status": "cancelled"})
        assert _post_status(base, "/runs/two")[1]["status"] == "cancelled"
        thread.join(20)
        assert not thread.is_alive()
        code, result = box["out"]
        assert (code, result["status"]) == (409, "cancelled")
        final = _post_status(base, "/runs/two")[1]
        assert _step_named(final, "answer")["status"] == "done"
        assert _step_named(final, "next") is None
        assert set(_pool(base)[1]) == {"workers", "busy", "draining"}
        again, replay = _post(base, {"task": "note", "run_id": "plain", "input": {}})
        assert again == 200 and _settled(base, replay) == 1
        assert replay["status"] != "cancelled"
        status, conflict = _post(base, {"task": "slow", "run_id": "two", "input": {}})
        assert (status, conflict["error"]) == (409, "Conflict")
        assert "run two was cancelled" in conflict["detail"]


def test_cancel_paths_missing_file_and_finished(tmp_path: Path) -> None:
    path = tmp_path / "absent.sqlite"
    not_found = (404, {"error": "not found"})
    with _served(path, queue=True) as (_service, base):
        assert _cancel(base, "nope") == not_found
        assert _get(base + "/runs/missing") == not_found
        other, other_raw = _call(base + "/runs/nope", b"{}")
        assert (other, json.loads(other_raw)) == not_found
        assert _get(base + "/runs/nope/cancel") == not_found
        bad, bad_body = _cancel(base, "a%3Ab")
        assert bad == 400 and "must not contain ':'" in bad_body["error"]
        assert _cancel(base, "nope", b"[1]") == (
            400,
            {"error": "request body must be a JSON object"},
        )
        # The dashboard page of a missing store creates no file either.
        code, page = _call(base + "/")
        assert code == 200 and b"<html" in page.lower()
        assert not path.is_file()


def _queue(store: str, schema: str | None, **kwargs):
    kwargs.setdefault("tasks", all_tasks())
    return _served(store, queue=True, workers=1, queue_size=8, schema=schema, **kwargs)


def _cancel_note(store: str, run_id: str, schema: str | None) -> str | None:
    with Store(store, migrate="off", schema=schema, policy=None) as db:
        row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:cancel",))
    if row is None or not row["result"]:
        return None
    return str(json.loads(row["result"]).get("note"))


def _answer_started(base: str, run_id: str) -> bool:
    step = _step_named(_post_status(base, f"/runs/{run_id}")[1], "answer") or {}
    return step.get("status") == "started"


def _stays(base: str, run_id: str, *, empty_queue: bool = False, **expected) -> None:
    """For a second, GET /runs/<id> keeps every field in ``expected`` (and the queue empty)."""

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        current = _post_status(base, f"/runs/{run_id}")[1]
        assert {key: current.get(key) for key in expected} == expected
        assert not empty_queue or _pool(base)[1].get("queued") == 0
        time.sleep(0.05)


def _mark(store: str, run_id: str, suffix: str, payload: dict, schema: str | None) -> None:
    _insert_row(store, f"{run_id}:{suffix}", json.dumps(payload), schema=schema)


def test_queue_cancel_waiting_running_and_conflict(layout, tmp_path: Path) -> None:
    store, schema = layout
    hold, gate = tmp_path / "hold", tmp_path / "gate"
    _hold_claims(str(hold))
    gated = {"task": "gate", "run_id": "wait", "input": {"gate": str(gate)}}
    with _queue(store, schema) as (_service, base):
        assert _post(base, gated) == (202, {"run_id": "wait", "status": "queued"})
        assert _until(lambda: _pool(base)[1].get("queued") == 1, 8)
        drop = json.dumps({"by": "ops", "note": "drop"}).encode()
        assert _cancel(base, "wait", drop) == (200, {"run_id": "wait", "status": "cancelled"})
        assert _pool(base)[1].get("queued") == 0
        seen = _post_status(base, "/runs/wait")[1]
        assert (seen["status"], seen["settled"]) == ("cancelled", 0)
        later = json.dumps({"by": "ops", "note": "later"}).encode()
        assert _cancel(base, "wait", later) == (200, {"run_id": "wait", "status": "cancelled"})
        assert _cancel_note(store, "wait", schema) == "drop"
        gate.write_text("go", encoding="utf-8")
        hold.write_text("go", encoding="utf-8")
        _stays(base, "wait", empty_queue=True, status="cancelled", settled=0)
        status, conflict = _post(base, gated)
        assert (status, conflict["error"]) == (409, "Conflict")
        assert "run wait was cancelled" in conflict["detail"]

        _hold_claims(str(tmp_path / "closed"))
        running = _post(base, {"task": "slow", "run_id": "live", "input": {"sleep": 1.5}})
        assert (running[0], running[1]["status"]) == (202, "queued")
        _HELD["gate"].write_text("go", encoding="utf-8")
        assert _until(lambda: _answer_started(base, "live"), 8)
        assert _cancel(base, "live") == (200, {"run_id": "live", "status": "cancelled"})
        during = _post_status(base, "/runs/live")[1]
        assert during["status"] == "cancelled"
        assert (_step_named(during, "answer") or {}).get("status") == "started"
        # The cancel took the job off the queue; the worker stops the run at its next step.
        assert _job_row(store, "live", schema) is None

        def stopped() -> bool:
            view = _post_status(base, "/runs/live")[1]
            pool = _pool(base)[1]
            return (
                view.get("status") == "cancelled"
                and (_step_named(view, "answer") or {}).get("status") == "done"
                and _step_named(view, "next") is None
                and (pool.get("busy"), pool.get("queued")) == (0, 0)
            )

        assert _until(stopped, 8)
        assert _job_row(store, "live", schema) is None

        _mark(store, "done-id", "done", {"kind": "done"}, schema)
        status, finished = _cancel(base, "done-id")
        assert (status, finished["error"]) == (409, "Finished")
        assert _cancel_note(store, "done-id", schema) is None
        _mark(store, "fail-id", "failed", {"kind": "failed"}, schema)
        assert _cancel(base, "fail-id") == (200, {"run_id": "fail-id", "status": "cancelled"})
        _mark(store, "wait-id", "done", {"kind": "done"}, schema)
        waiting = {"kind": "wait", "status": "pending", "name": "reply"}
        _mark(store, "wait-id", "wait:reply:0", waiting, schema)
        suspended, suspended_body = _cancel(base, "wait-id")
        assert (suspended, suspended_body["status"]) == (200, "cancelled")
        assert _post_status(base, "/runs/wait-id")[1]["status"] == "cancelled"

        # A cancel stored behind the queue's back: the worker's start finds it, runs nothing
        # and drops the job, then starts the next one.
        last = tmp_path / "last"
        _hold_claims(str(last))
        for run_id in ("poisoned", "after"):
            enqueue(store, task="note", run_id=run_id, data={}, schema=schema, limit=8)
        _mark(store, "poisoned", "cancel", {"kind": "cancel", "reason": ""}, schema)
        last.write_text("go", encoding="utf-8")
        assert _until(
            lambda: (
                job_view(store, "poisoned", schema=schema) is None
                and _post_status(base, "/runs/after")[1].get("settled") == 1
            ),
            8,
        )
        assert _post_status(base, "/runs/poisoned")[1]["settled"] == 0
        # The spend row settles before the worker drops the finished job.
        assert _until(lambda: _job_row(store, "after", schema) is None, 8)


def test_queue_claims_oldest_job_first(layout, tmp_path: Path) -> None:
    store, schema = layout
    hold, first_gate, second_gate = tmp_path / "hold", tmp_path / "j1", tmp_path / "j2"
    _hold_claims(str(hold))
    with _queue(store, schema) as (_service, base):
        for run_id, gate in (("j1", first_gate), ("j2", second_gate)):
            payload = {"task": "gate", "run_id": run_id, "input": {"gate": str(gate)}}
            assert _post(base, payload)[0] == 202
        assert _until(
            lambda: _pool(base)[1].get("busy") == 0 and _pool(base)[1].get("queued") == 2, 8
        )
        # Move j1's row after j2's, keeping its earlier enqueue time, so a scan without that
        # sort sees j2 first.
        key = job_key("j1")
        with Store(store, migrate="off", schema=schema, policy=None) as db:
            with db.transaction() as conn:
                row = conn.execute(
                    "SELECT token, status, result, lease_expires_at FROM idempotency WHERE key = ?",
                    (key,),
                ).fetchone()
                conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
                conn.execute(
                    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (key, row["token"], row["status"], row["result"], row["lease_expires_at"]),
                )
        hold.write_text("go", encoding="utf-8")
        assert _until(
            lambda: (
                _post_status(base, "/runs/j1")[1].get("status") != "queued"
                and _post_status(base, "/runs/j2")[1].get("status") == "queued"
            ),
            8,
        )
        assert _pool(base)[1].get("busy") == 1
        first_gate.write_text("go", encoding="utf-8")
        second_gate.write_text("go", encoding="utf-8")
        assert _until(lambda: _post_status(base, "/runs/j1")[1].get("settled", 0) >= 1, 8)


def test_two_processes_cancel_on_a_shared_store(layout, tmp_path: Path) -> None:
    store, schema = layout
    hold, gate = tmp_path / "hold", tmp_path / "gate"
    queue = {"workers": 1, "queue": True, "schema": schema}
    with _child(store, hold=str(hold), **queue) as left, _child(store, **queue) as right:
        payload = {"task": "gate", "run_id": "queued", "input": {"gate": str(gate)}}
        assert _post(left.base, payload)[0] == 202
        assert _until(lambda: _pool(left.base)[1].get("queued") == 1, 8)
        assert _cancel(right.base, "queued") == (200, {"run_id": "queued", "status": "cancelled"})
        assert _post_status(left.base, "/runs/queued")[1]["status"] == "cancelled"
        hold.write_text("go", encoding="utf-8")
        gate.write_text("go", encoding="utf-8")
        _stays(right.base, "queued", status="cancelled", settled=0)

        # A run the other process is running stops at its next step.
        payload = {"task": "slow", "run_id": "running", "input": {"sleep": 1.5}}
        assert _post(right.base, payload)[0] == 202
        assert _until(lambda: _answer_started(right.base, "running"), 8)
        status, body = _cancel(left.base, "running")
        assert (status, body["status"]) == (200, "cancelled")

        def stopped() -> bool:
            view = _post_status(left.base, "/runs/running")[1]
            return (
                view.get("status") == "cancelled"
                and view.get("settled", 0) >= 1
                and _step_named(view, "next") is None
                and _pool(right.base)[1].get("busy") == 0
            )

        assert _until(stopped, 8)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            current = _post_status(left.base, "/runs/running")[1]
            assert current["status"] == "cancelled"
            assert _step_named(current, "next") is None
            time.sleep(0.05)


def test_cancel_during_drain_is_not_claimed_later(
    layout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(PlainService, "_stop_when_draining", lambda self: None)
    store, schema = layout
    _hold_claims(str(tmp_path / "hold"))
    with _queue(store, schema) as (_service, base):
        assert _post(base, {"task": "note", "run_id": "later", "input": {}})[0] == 202
        assert _until(lambda: _pool(base)[1].get("queued") == 1, 8)
        request_drain()
        status, body = _cancel(base, "later")
        assert (status, body["status"]) == (200, "cancelled")
        assert _pool(base)[1].get("queued") == 0
        assert _post(base, {"task": "note", "run_id": "late", "input": {}})[0] == 503
    with _child(store, workers=1, queue=True, schema=schema) as peer:
        _stays(peer.base, "later", empty_queue=True, status="cancelled", settled=0)
        refused = _post(peer.base, {"task": "note", "run_id": "later", "input": {}})
        assert (refused[0], refused[1]["error"]) == (409, "Conflict")
        assert "run later was cancelled" in refused[1]["detail"]


@pytest.mark.parametrize("queue", [pytest.param(False, id="sync"), pytest.param(True, id="queue")])
def test_a_finished_note_is_not_cancelled(layout, queue: bool) -> None:
    store, schema = layout
    with _served(store, queue=queue, workers=1, schema=schema) as (_service, base):

        def done_once() -> bool:
            view = _post_status(base, "/runs/r1")[1]
            return (view.get("status"), view.get("settled")) == ("done", 1)

        status, body = _post(base, {"task": "note", "run_id": "r1", "input": {}})
        if queue:
            assert status == 202 and _until(done_once, 8)
        else:
            assert (status, body["status"]) == (200, "done")
            assert _settled(base, body) == 1
        assert _cancel(base, "r1") == (
            409,
            {"error": "Finished", "detail": "run r1 is finished. It was not cancelled."},
        )
        assert _cancel_note(store, "r1", schema) is None
        assert done_once()
        again, replay = _post(base, {"task": "note", "run_id": "r1", "input": {}})
        if queue:
            assert again == 202
            assert _until(lambda: _job_row(store, "r1", schema) is None and done_once(), 8)
        else:
            assert again == 200 and _settled(base, replay) == 1
            assert "answer" in replay["replayed"]
            assert _post_status(base, "/runs/r1")[1]["settled"] == 1


def test_a_queued_resume_of_a_failure_can_be_cancelled(layout, tmp_path: Path) -> None:
    store, schema = layout
    with _queue(store, schema) as (_service, base):
        assert _post(base, {"task": "boom", "run_id": "bad", "input": {}})[0] == 202
        assert _until(lambda: _post_status(base, "/runs/bad")[1].get("status") == "failed", 8)
        settled = _post_status(base, "/runs/bad")[1].get("settled")
        hold = tmp_path / "hold"
        _hold_claims(str(hold))
        status, body = _post(base, {"task": "boom", "run_id": "bad", "input": {}})
        assert (status, body["status"]) == (202, "queued")
        assert _until(lambda: _pool(base)[1].get("queued") == 1, 8)
        assert _cancel(base, "bad") == (200, {"run_id": "bad", "status": "cancelled"})
        assert _job_row(store, "bad", schema) is None
        hold.write_text("go", encoding="utf-8")
        _stays(base, "bad", empty_queue=True, status="cancelled", settled=settled)


def test_a_missing_id_on_an_existing_store_is_404(layout) -> None:
    store, schema = layout
    with _queue(store, schema, tasks=None) as (_service, base):
        assert _post(base, {"task": "note", "run_id": "present", "input": {}})[0] == 202
        assert _until(lambda: _post_status(base, "/runs/present")[1].get("settled") == 1, 8)
        assert _cancel(base, "absent") == (404, {"error": "not found"})
        assert _cancel_note(store, "absent", schema) is None
        # The spend row settles before the run is marked done.
        assert _until(lambda: _post_status(base, "/runs/present")[1]["status"] == "done", 8)


def test_enqueue_refuses_a_cancel_mark_in_the_same_transaction(layout) -> None:
    store, schema = layout
    _mark(store, "direct", "cancel", {"kind": "cancel", "note": "keep"}, schema)
    queued = enqueue(store, task="note", run_id="direct", data={}, schema=schema, limit=8)
    assert queued == "conflict"
    assert _job_row(store, "direct", schema) is None
    assert _cancel_note(store, "direct", schema) == "keep"


def test_a_draining_cancelled_claim_is_finished(layout, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PlainService, "_stop_when_draining", lambda self: None)
    store, schema = layout
    with _queue(store, schema) as (_service, base):
        assert _post(base, {"task": "slow", "run_id": "held", "input": {"sleep": 1.5}})[0] == 202
        assert _until(lambda: _answer_started(base, "held"), 8)
        status, body = _cancel(base, "held")
        assert (status, body["status"]) == (200, "cancelled")
        request_drain()

        def finished() -> bool:
            view = _post_status(base, "/runs/held")[1]
            return (
                _pool(base)[1].get("busy") == 0
                and _job_row(store, "held", schema) is None
                and view.get("status") == "cancelled"
                and _step_named(view, "next") is None
                and view.get("settled", 0) >= 1
            )

        assert _until(finished, 8)


def test_cancel_requires_the_bearer_token(tmp_path: Path) -> None:
    _hold_claims(str(tmp_path / "auth-hold"))
    token = "cancel-token"
    auth = _bearer(token)
    quiet = {"error": "Unauthorized"}
    store = tmp_path / "auth.sqlite"
    with _served(store, queue=True, workers=1, token=token) as (_service, base):
        assert _post(base, {"task": "note", "run_id": "known", "input": {}}, headers=auth)[0] == 202
        assert _until(lambda: _pool(base, auth)[1].get("queued") == 1, 8)
        for run_id in ("known", "missing"):
            for headers in (None, _bearer("nope")):
                assert _cancel(base, run_id, b"[1]", headers=headers) == (401, quiet)
            url = base + "/runs/" + run_id + "/cancel?token=" + token
            query, query_raw, query_headers = _exchange(url, b"[1]")
            assert (query, json.loads(query_raw)) == (401, quiet)
            assert query_headers["WWW-Authenticate"] == "Bearer"
        kept, kept_raw, _kept_headers = _exchange(base + "/runs/known", headers=auth)
        assert (kept, json.loads(kept_raw)["status"]) == (200, "queued")
        allowed, allowed_body = _cancel(base, "known", headers=auth)
        assert (allowed, allowed_body) == (200, {"run_id": "known", "status": "cancelled"})
        assert _get(base + "/healthz") == (200, {"ok": True})
        assert token.encode() not in json.dumps(allowed_body).encode()


def test_a_name_with_a_control_character_is_refused(tmp_path: Path, capsys) -> None:
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        for verb in ("approve", "deny"):
            body = json.dumps({"by": "dana", "step": "ship\u0000ok"}).encode()
            status, answer = _send(base, f"/runs/r1/{verb}", body)
            assert status == 400 and "control characters" in answer["error"], verb
    store = str(tmp_path / "run.sqlite")
    app = App(name="n", goal="g", steps=(Step("go", wait=True),), store=store, model=str)
    assert app.run("r1").status == "waiting"
    capsys.readouterr()
    assert keel_main(["signal", "r1", "bad\x07name", "--payload", "{}", "--store", store]) == 1
    assert "control characters" in capsys.readouterr().err
    assert keel_main(["approve", "r1", "bad\x07name", "--by", "ana", "--store", store]) == 1
    assert "control characters" in capsys.readouterr().err


def test_a_task_on_a_store_nobody_migrated_answers_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"spend_cap": 1.0, "tools": ["crm"]}))
    monkeypatch.setenv("KEEL_POLICY", str(policy))
    store = str(tmp_path / "never-migrated.sqlite")

    def note(call: Any) -> Any:
        return run(
            name="note",
            goal="note",
            steps=[Step("note", tool="note", system="crm")],
            tools=[Tool("note", lambda: {"ok": True})],
            store=call.store,
            run_id=call.run_id,
            policy=Policy(spend_cap=1.0, tools=frozenset({"crm"})),
        )

    service = PlainService(store, tasks={"note": note})
    _host, port = service.start()
    try:
        body = json.dumps({"task": "note", "run_id": "n1", "input": {}}).encode()
        status, raw, _ = _exchange(f"http://127.0.0.1:{port}/runs", body, timeout=30)
    finally:
        service.stop()
    said = json.loads(raw)
    assert status == 503, said
    assert said["error"] == "SchemaMismatch" and "keel migrate" in said["detail"]


_BLOCK = """
import importlib.abc, sys

class _NoJinja(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "jinja2" or name.startswith("jinja2."):
            raise ModuleNotFoundError("No module named 'jinja2'", name="jinja2")
        return None

sys.meta_path.insert(0, _NoJinja())
"""


def _python(code: str, *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_BLOCK) + textwrap.dedent(code), *argv],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_wrapped_loop_runs_and_never_imports_jinja2(tmp_path: Path) -> None:
    done = _python(
        """
        import asyncio, sys
        import keel
        from keel import wrap
        from keel.llm.fake import FakeLLM
        from keel.llm.types import CompletionRequest, Message
        from keel.ops.cli import main

        async def loop():
            model = wrap(FakeLLM({"plan": "a plan", "draft": "a draft"}, call_cost=0.01),
                         spend_cap=0.5, store=sys.argv[1], run_id="loop-1")
            with model:
                for step in ("plan", "draft"):
                    request = CompletionRequest(messages=[Message(role="user", content="go")],
                                                step=step)
                    await model.complete(request)

        asyncio.run(loop())
        assert main(["show", "loop-1", "--store", sys.argv[1]]) == 0
        assert "jinja2" not in sys.modules, "the core imported jinja2"
        print("ok")
        """,
        str(tmp_path / "loop.sqlite"),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1] == "ok"
    assert "settled $0.02" in done.stdout


def test_keel_serve_without_the_extra_names_it(tmp_path: Path) -> None:
    done = _python(
        """
        import sys
        from keel.cli import main
        sys.exit(main(["serve", "--store", sys.argv[1]]))
        """,
        str(tmp_path / "s.sqlite"),
    )
    assert done.returncode == 1
    assert 'pip install "keel-runtime[serve]"' in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "s.sqlite").exists()
    helped = _python(
        """
        from keel.cli import main
        main(["serve", "--help"])
        """
    )
    assert helped.returncode == 0 and "--queue" in helped.stdout, helped.stderr


# --- probes, refusals and headers -----------------------------------------------------------


def _capped(store: Path, run_id: str) -> None:
    """A run its spend cap stopped before the first call: ``tick`` retries it once there is room."""

    with pytest.raises(BudgetExceeded):
        run(
            name="note",
            goal="Write a note",
            steps=(Step("answer"),),
            model=lambda step: "ok",
            store=str(store),
            run_id=run_id,
            call_cost=0.05,
            spend_cap=0.01,
            tenant_id="tiny",
        )


def test_a_capped_run_is_in_the_health_body_and_fails_no_probe(tmp_path: Path, capsys) -> None:
    store = tmp_path / "serve.sqlite"
    _capped(store, "c1")
    with _served(store, tasks=all_tasks()) as (_service, base):
        # Tick never ran and a tenant is at its cap: that is the tenant's state, not a fault.
        status, body = _get(base + "/health")
        assert (status, body["ok"], body["tick_stale"]) == (200, True, False)
        assert (body["capped_runs"], body["ready_runs"], body["store"]) == (1, 0, "ok")
        assert _get(base + "/healthz") == (200, {"ok": True})
    assert keel_main(["health", "--store", str(store)]) == 0
    said = capsys.readouterr().out
    assert "1 run(s) stopped by a spend cap wait for it to have room" in said
    assert said.splitlines()[-1] == "ok"


def test_healthz_says_whether_the_store_answers(tmp_path: Path) -> None:
    store = tmp_path / "serve.sqlite"
    with _served(store, tasks=all_tasks()) as (_service, base):
        # No file yet: nothing to read, and the detailed route says so.
        assert _get(base + "/healthz") == (200, {"ok": True})
        assert _get(base + "/health")[1]["store"] == "missing"
        assert _post(base, {"task": "note", "run_id": "n1", "input": {}})[0] == 200
        assert _get(base + "/healthz") == (200, {"ok": True})
        assert _get(base + "/health")[1]["store"] == "ok"
        store.write_bytes(b"not a database " * 100)
        assert _get(base + "/healthz") == (503, {"ok": False})


def test_every_reply_says_not_to_keep_it(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite", tasks=all_tasks()) as (_service, base):
        assert _post(base, {"task": "note", "run_id": "n1", "input": {}})[0] == 200
        for path in ("/runs/n1", "/runs/n1/report", "/health", "/healthz", "/", "/ui/runs/n1"):
            _status, _raw_body, headers = _exchange(base + path)
            assert headers["Cache-Control"] == "no-store", path
        _status, _raw_body, headers = _exchange(base + "/runs/nope")
        assert headers["Cache-Control"] == "no-store"


def test_an_unknown_run_is_404_on_every_route_and_a_refusal_says_why(tmp_path: Path) -> None:
    said = {"by": "ops", "step": "answer", "request": "abc", "verdict": "hit"}
    with _served(tmp_path / "serve.sqlite", tasks=all_tasks()) as (_service, base):
        assert _post(base, {"task": "note", "run_id": "n1", "input": {}})[0] == 200
        for verb in ("approve", "deny", "retry", "pause", "resume", "cancel", "label"):
            # Every route takes its own fields only.
            drop = {
                "approve": ("verdict",),
                "deny": ("verdict",),
                "label": ("request",),
                "retry": ("request", "verdict"),
            }.get(verb, ("step", "request", "verdict"))
            sent = json.dumps({k: v for k, v in said.items() if k not in drop}).encode()
            status, raw = _call(f"{base}/runs/nope/{verb}", sent)
            assert (status, json.loads(raw)) == (404, {"error": "not found"}), verb
        # A refusal carries ``detail``, as every other error body does.
        by = json.dumps({"by": "ops"}).encode()
        status, raw = _call(base + "/runs/n1/pause", by)
        refused = json.loads(raw)
        assert (status, refused["error"]) == (409, "PauseRefused")
        assert "n1" in refused["detail"] and "message" not in refused
        status, raw = _call(base + "/runs/n1/resume", by)
        assert (status, json.loads(raw)["error"]) == (409, "PauseRefused")
        assert "not paused" in json.loads(raw)["detail"]
