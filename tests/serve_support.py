"""What the ``keel serve`` test files share: HTTP calls, child servers and store readers.

Sockets stay on 127.0.0.1 and every request has a timeout.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from itertools import count
from pathlib import Path
from typing import NamedTuple

import pytest
from tests.serve_tasks import DemoService as Service

import keel.serve.app as serve
from keel.runtime.drain import clear_drain
from keel.serve.cli import main as serve_main

_APP = ("--app", "tests.serve_tasks:TASKS")


os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = os.environ["NO_PROXY"]

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _start(tmp_path: Path, **kwargs) -> tuple[Service, str]:
    service = Service(str(tmp_path / "serve.sqlite"), **kwargs)
    _host, port = service.start()
    return service, f"http://127.0.0.1:{port}"


def _call(
    url: str,
    body: bytes | None = None,
    timeout: float = 5,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    status, raw, _response_headers = _exchange(url, body, timeout=timeout, headers=headers)
    return status, raw


def _exchange(
    url: str,
    body: bytes | None = None,
    timeout: float = 5,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, object]:
    method = "GET" if body is None else "POST"
    request = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read(), exc.headers


def _post(
    base: str,
    payload: dict,
    timeout: float = 5,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    status, raw = _call(
        base + "/runs",
        json.dumps(payload).encode(),
        timeout=timeout,
        headers=headers,
    )
    return status, json.loads(raw)


def _get(url: str, timeout: float = 5) -> tuple[int, dict]:
    status, raw = _call(url, timeout=timeout)
    return status, json.loads(raw)


_TOKEN = "serve-token-7f3a"


def _bearer(token: str = _TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _closed_port(port: int) -> None:
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=1)
    except OSError:
        return
    sock.close()
    raise AssertionError("the process listened")


_HOOKED = Path(__file__).resolve().parent / "hooked.py"


_NOT_HELD = serve._claims_held


def _until_file(gate: Path | str):
    path = Path(gate)
    return lambda: not path.is_file()


def _hold_claims(gate: Path | str | None) -> None:
    """Hold queue claims in this process until ``gate`` is a file; ``None`` lets them run."""

    if gate is None:
        serve._claims_held = _NOT_HELD
        return
    serve._claims_held = _until_file(gate)


def _serve_env(
    *,
    token: str | None = None,
    hold: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    # --app tests.serve_tasks:TASKS must import from any working directory.
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = env["NO_PROXY"]
    env["HOME"] = os.environ.get("HOME", "/tmp/keel-home")
    env["KEEL_LEDGER_PATH"] = os.environ.get("KEEL_LEDGER_PATH", "/tmp/keel-ledger/spend.sqlite")
    env["KEEL_ACCOUNT_CAP"] = os.environ.get("KEEL_ACCOUNT_CAP", "1000000")
    env.pop("KEEL_TEST_POSTGRES", None)
    env.pop("KEEL_SERVE_TOKEN", None)
    if hold is not None:
        env["HOOK_HOLD_CLAIMS"] = hold
    if token is not None:
        env["KEEL_SERVE_TOKEN"] = token
    env.update(extra or {})
    return env


def _popen_serve(
    store: Path | str,
    port: int,
    *,
    token: str | None = None,
    workers: int | None = None,
    lease_seconds: float | None = None,
    account_cap: float | None = None,
    schema: str | None = None,
    queue: bool = False,
    queue_size: int | None = None,
    hold: str | None = None,
    app: str = "tests.serve_tasks:TASKS",
    extra_env: dict[str, str] | None = None,
    args: tuple[str, ...] = (),
    cwd: Path | None = None,
) -> subprocess.Popen:
    # tests/hooked.py patches the claim seam in the child from HOOK_HOLD_CLAIMS.
    command = [
        sys.executable,
        *([str(_HOOKED)] if hold is not None else []),
        "-m",
        "keel",
        "serve",
        "--app",
        app,
        "--store",
        str(store),
        "--port",
        str(port),
    ]
    if workers is not None:
        command.extend(["--workers", str(workers)])
    if lease_seconds is not None:
        command.extend(["--lease-seconds", str(lease_seconds)])
    if account_cap is not None:
        command.extend(["--account-cap", str(account_cap)])
    if schema is not None:
        command.extend(["--schema", schema])
    if queue:
        command.append("--queue")
    if queue_size is not None:
        command.extend(["--queue-size", str(queue_size)])
    return subprocess.Popen(
        [*command, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_serve_env(token=token, hold=hold, extra=extra_env),
        cwd=cwd,
    )


def _serve_cli(
    *args: str, env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[bytes]:
    """Run ``keel serve`` with ``args`` and wait for it to exit."""

    return subprocess.run(
        [sys.executable, "-m", "keel", "serve", *args],
        capture_output=True,
        timeout=10,
        check=False,
        env=env or _serve_env(),
        cwd=cwd,
    )


def _serve_refuses(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], *args: str
) -> str:
    """What ``keel serve`` with ``args`` says on stderr when it refuses to start, in this
    process. One that would go on to listen fails here instead of serving."""

    def bind(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(f"keel serve went on to listen: {args}")

    monkeypatch.setattr("keel.serve.handler.bind", bind)
    monkeypatch.delenv("KEEL_SERVE_TOKEN", raising=False)
    capfd.readouterr()
    assert serve_main(list(args)) == 1, args
    shown = capfd.readouterr()
    assert "keel serve http://" not in shown.out
    return shown.err


@contextlib.contextmanager
def _served(store: Path | str, **kwargs) -> Iterator[tuple[Service, str]]:
    """A ``DemoService`` on ``store``, stopped afterwards with the drain and claim hold cleared."""

    service = Service(str(store), **kwargs)
    _host, port = service.start()
    try:
        yield service, f"http://127.0.0.1:{port}"
    finally:
        service.stop()
        clear_drain()
        _hold_claims(None)


class _Child(NamedTuple):
    proc: subprocess.Popen
    base: str
    banner: bytes


@contextlib.contextmanager
def _child(store: Path | str, **kwargs) -> Iterator[_Child]:
    """``keel serve`` in a subprocess on a free port, ready to answer, and stopped afterwards."""

    port = _free_port()
    proc = _popen_serve(store, port, **kwargs)
    try:
        banner = _wait_ready(proc)
        assert banner, "keel serve did not start"
        yield _Child(proc, f"http://127.0.0.1:{port}", banner)
    finally:
        _stop_proc(proc)
        clear_drain()


_NEXT_PORT = count(os.getpid() * 101)


def _free_port() -> int:
    """A port for a server a test starts, below those the system gives out itself.

    One it gave out, for port 0, could go to any connection on the machine before the server
    took it. The process id keeps the workers of a run apart.
    """

    while True:
        port = 20_000 + next(_NEXT_PORT) % 12_000
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port


def _wait_ready(proc: subprocess.Popen) -> bytes | bool:
    assert proc.stdout is not None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if b"keel serve http://" in line:
            return line
        if proc.poll() is not None:
            return False
    return False


def _until(ready, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if ready():
            return True
        time.sleep(0.05)
    return False


def _reserved_count(path: Path) -> int:
    if not path.is_file():
        return 0
    conn = sqlite3.connect(path)
    try:
        found = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'spend'"
        ).fetchone()
        if found is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM spend WHERE status = 'reserved'").fetchone()
        return int(row[0])
    finally:
        conn.close()


def _has_reserved(path: Path) -> bool:
    if not path.is_file():
        return False
    conn = sqlite3.connect(path)
    try:
        found = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'spend'"
        ).fetchone()
        if found is None:
            return False
        return conn.execute("SELECT 1 FROM spend WHERE status = 'reserved'").fetchone() is not None
    finally:
        conn.close()


def _raw(port: int, payload: bytes, timeout: float) -> bytes:
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            try:
                piece = sock.recv(4096)
            except TimeoutError:
                break
            if not piece:
                break
            chunks.append(piece)
        return b"".join(chunks)
    finally:
        sock.close()


def _tables(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    finally:
        conn.close()
    return {row[0] for row in rows}


def _pool(base: str, headers: dict[str, str] | None = None) -> tuple[int, dict, object]:
    status, raw, response_headers = _exchange(base + "/pool", headers=headers)
    return status, json.loads(raw), response_headers


def _insert_row(
    store: Path | str, key: str, result: str, *, schema: str | None = None, token: str = "control"
) -> None:
    """Store a completed idempotency row ``key`` as Keel's own writers would."""

    from keel.store.db import Store

    with Store(store, migrate="create", schema=schema, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, ?, 'completed', ?, ?)",
            (key, token, result, "2020-01-01T00:00:00+00:00"),
        )


def _catalog_hash(path: Path, *, skip: str | None = None) -> str:
    digest = hashlib.sha256()
    conn = sqlite3.connect(path)
    try:
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        for name in names:
            digest.update(name.encode())
            rows = conn.execute(f'SELECT * FROM "{name}"').fetchall()
            for row in rows:
                text = repr(tuple(row))
                if skip is not None and skip in text:
                    continue
                digest.update(text.encode())
    finally:
        conn.close()
    return digest.hexdigest()


def _stop_proc(proc: subprocess.Popen) -> tuple[bytes, bytes]:
    """SIGTERM the child if it still runs, reap it, and return what is left on stdout and stderr."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    return _drain_pipes(proc)


def _kill_proc(proc: subprocess.Popen) -> tuple[bytes, bytes]:
    """SIGKILL the child if it still runs, reap it, and return what is left on stdout and stderr."""
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5)
    return _drain_pipes(proc)


def _drain_pipes(proc: subprocess.Popen) -> tuple[bytes, bytes]:
    # Read through the file objects, not communicate(): _wait_ready's readline may have buffered
    # output past the banner that a raw-fd read would drop.
    out = err = b""
    if proc.stdout is not None and not proc.stdout.closed:
        with proc.stdout:
            out = proc.stdout.read()
    if proc.stderr is not None and not proc.stderr.closed:
        with proc.stderr:
            err = proc.stderr.read()
    return out, err


def every_get(run_ids: tuple[str, ...]) -> list[str]:
    """Every GET path in the route table: the fixed ones, then each run's status, page and
    views."""

    from keel.serve.handler import _ROUTES

    routes = [(method, path) for method, path, _ in _ROUTES if method == "GET"]
    paths = ["/" + "/".join(path) for _method, path in routes if "*" not in path]
    views = [path[2] for _method, path in routes if path[:2] == ("runs", "*") and len(path) == 3]
    for run_id in run_ids:
        paths += [f"/runs/{run_id}", f"/ui/runs/{run_id}"]
        paths += [f"/runs/{run_id}/{view}" for view in views]
    return paths
