"""keel serve's token, Host, CSRF, headers and slow-client limits."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from pathlib import Path

import pytest
from tests.serve_support import (
    _APP,
    _TOKEN,
    _bearer,
    _call,
    _child,
    _closed_port,
    _exchange,
    _free_port,
    _popen_serve,
    _post,
    _raw,
    _serve_cli,
    _serve_env,
    _served,
    _stop_proc,
    _wait_ready,
)
from tests.serve_tasks import DemoService as Service
from tests.serve_tasks import all_tasks

from keel.ops.overview import RunLine
from keel.runtime.status import run_status
from keel.serve.cli import main as serve_main
from keel.serve.options import ServeError, allowed_hosts_value, max_requests_value
from keel.serve.ui.run import RunPage, _href, render_page

_HEAD = b"GET /pool HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: "
_BODY_HEAD = (
    b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
    b"Content-Length: 2000\r\n\r\n"
    b'{"task": "note", "run_id": "drip-1", "input": {"goal": "'
)
_NOTE = json.dumps({"task": "note", "run_id": "csrf1"}).encode()
_APPROVE = json.dumps({"step": "answer", "by": "it-lead"}).encode()
_REFUSED = (403, {"error": "cross-site request refused"})


def _port(base: str) -> int:
    return int(base.rsplit(":", 1)[1])


def _as(host: str, port: int, path: str, *, token: bool = True) -> tuple[int, dict]:
    """GET ``path`` over the loopback socket, sending ``host`` as the ``Host`` header."""

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers={"Host": host, **(_bearer() if token else {})})
        reply = conn.getresponse()
        return reply.status, json.loads(reply.read())
    finally:
        conn.close()


def _own_address() -> str | None:
    """This machine's address on its default route, or None when it has no network."""

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # A UDP connect sends nothing; it only picks the local address for that route.
        probe.connect(("192.0.2.1", 9))
        found = str(probe.getsockname()[0])
    except OSError:
        return None
    finally:
        probe.close()
    return None if found.startswith("127.") else found


def _count_is(service, count: int, within: float = 30.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if service._requests.count() == count:
            return True
        time.sleep(0.02)
    return False


def _slow_are(service, share: int, over: int, within: float = 30.0) -> bool:
    """True once ``share`` connections use the unsent half and ``over`` are over it. Each says so
    from its own thread, after it is counted as served, so a full count does not mean this."""

    table = service._requests
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if (len(table._unsent), len(table._over)) == (share, over):
            return True
        time.sleep(0.02)
    return False


def _connect(base: str, head: bytes) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", _port(base)), timeout=5)
    sock.sendall(head)
    return sock


def _assert_unauthorized(result: tuple[int, bytes, object]) -> None:
    status, raw, headers = result
    assert status == 401
    assert json.loads(raw) == {"error": "Unauthorized"}
    assert _TOKEN.encode() not in raw
    assert "Traceback" not in raw.decode()
    assert headers["WWW-Authenticate"] == "Bearer"
    assert headers["Connection"] == "close"


def test_a_public_server_answers_the_host_names_it_was_given(tmp_path: Path) -> None:
    address = _own_address()
    names = ["Keel.Internal", "192.0.2.10", "[fd00::10]", *([address] if address else [])]
    store = tmp_path / "serve.sqlite"
    with _served(store, host="0.0.0.0", token=_TOKEN, allowed_hosts=names) as (_service, base):
        port = _port(base)
        for host in (
            f"keel.internal:{port}",
            "keel.internal",
            f"KEEL.internal:{port}",
            f"192.0.2.10:{port}",
            f"[fd00::10]:{port}",
            # A health probe on the machine itself still works.
            f"127.0.0.1:{port}",
        ):
            assert _as(host, port, "/healthz", token=False) == (200, {"ok": True}), host
            status, pool = _as(host, port, "/pool")
            assert (status, pool["workers"]) == (200, 8), host
        # The token is still needed under an allowed name.
        assert _as(f"keel.internal:{port}", port, "/pool", token=False)[0] == 401
        for host in (
            f"other.internal:{port}",
            f"keel.internal.evil.example:{port}",
            f"192.0.2.11:{port}",
            "keel.internal:1:2",
        ):
            # The Host check comes before the token, and only /healthz skips it.
            refused = (403, {"error": "host is not allowed"})
            assert _as(host, port, "/pool", token=False) == refused, host
        if address is not None:
            # The whole path for real: connect to the machine's address, which is the Host.
            conn = http.client.HTTPConnection(address, port, timeout=5)
            try:
                conn.request("GET", "/pool", headers=_bearer())
                assert conn.getresponse().status == 200
            finally:
                conn.close()


def test_a_loopback_server_answers_only_loopback_names_by_default(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        port = _port(base)
        assert _as(f"localhost:{port}", port, "/healthz", token=False)[0] == 200
        assert _as(f"keel.internal:{port}", port, "/pool", token=False)[0] == 403
        # A health probe is answered whatever Host it sends; other routes need one.
        assert _as(f"keel.internal:{port}", port, "/healthz", token=False)[0] == 200
        reply = _raw(port, b"GET /pool HTTP/1.0\r\n\r\n", timeout=3)
        assert reply.startswith(b"HTTP/1.1 403"), reply[:80]


def test_a_public_host_does_not_start_without_an_allowed_host(tmp_path: Path) -> None:
    store = str(tmp_path / "serve.sqlite")
    for kwargs, said in (
        ({"token": _TOKEN}, r"\Aa non-loopback host requires --allowed-host"),
        ({}, r"\Aa non-loopback host requires a token, and --allowed-host"),
        ({"allowed_hosts": ["keel.internal"]}, r"\Aa non-loopback host requires a token\Z"),
    ):
        service = Service(store, host="0.0.0.0", **kwargs)
        with pytest.raises(ServeError, match=said):
            service.start()
        assert service.httpd is None


def test_the_command_says_to_pass_allowed_host_and_does_not_listen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KEEL_SERVE_TOKEN", _TOKEN)
    monkeypatch.delenv("KEEL_SERVE_ALLOWED_HOSTS", raising=False)
    port = _free_port()
    argv = [*_APP, "--store", str(tmp_path / "serve.sqlite"), "--host", "0.0.0.0"]
    argv += ["--port", str(port)]
    assert serve_main(argv) == 1
    shown = capsys.readouterr()
    assert "a non-loopback host requires --allowed-host" in shown.err
    assert "keel serve http://" not in shown.out
    _closed_port(port)
    assert serve_main([*argv, "--allowed-host", "keel.internal:8000"]) == 1
    assert "must not include a port" in capsys.readouterr().err


def test_the_flag_and_the_variable_both_name_hosts() -> None:
    assert allowed_hosts_value(["Keel.Internal", "10.0.0.5"], " b.internal , keel.internal,") == (
        "keel.internal",
        "10.0.0.5",
        "b.internal",
    )
    assert allowed_hosts_value(None, None) == ()
    assert allowed_hosts_value(["fd00::10"], None) == ("[fd00::10]",)
    for bad in ("", "  ", "keel.internal:8000", "http://keel.internal", "a b", "*", "-x"):
        with pytest.raises(ServeError):
            allowed_hosts_value([bad], None)


def test_a_bearer_token_gates_every_route_except_healthz(tmp_path: Path, capsys) -> None:
    note = json.dumps({"task": "note", "run_id": "note-1", "input": {}}).encode()
    from_query = json.dumps({"task": "note", "run_id": "from-query", "input": {}}).encode()
    from_cookie = json.dumps({"task": "note", "run_id": "from-cookie", "token": _TOKEN}).encode()
    with _served(tmp_path / "serve.sqlite", token=_TOKEN) as (service, base):
        assert _call(base + "/healthz") == (200, b'{"ok": true}')
        for path, body, headers in (
            ("/runs", note, None),
            ("/runs/note-1", None, None),
            ("/", None, None),
            ("/runs", note, _bearer("nope")),
            ("/runs", note, {"Authorization": "Bearer"}),
            ("/runs", note, {"Authorization": f"Basic {_TOKEN}"}),
            ("/runs?token=" + _TOKEN, from_query, None),
            ("/runs", from_cookie, {"Cookie": f"token={_TOKEN}"}),
            # A near miss either way.
            ("/", None, _bearer(_TOKEN[:-1])),
            ("/", None, _bearer(_TOKEN + "x")),
        ):
            _assert_unauthorized(_exchange(base + path, body, headers=headers))
        assert not Path(service.store).exists()
        # A header that is not ASCII is a 401 too, not an internal error.
        for presented in (b"t\xc3\xb6ken", b"t\xf6ken"):
            head = b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer " + presented
            raw = _raw(_port(base), head + b"\r\n\r\n", timeout=2)
            top, _, body = raw.partition(b"\r\n\r\n")
            assert raw.startswith(b"HTTP/1.1 401")
            assert b"WWW-Authenticate: Bearer" in top and b"Connection: close" in top
            assert b"Unauthorized" in body and b"InternalError" not in raw
        logged = capsys.readouterr().err
        assert "InternalError" not in logged and "Traceback" not in logged

        status, body = _post(base, {"task": "note", "run_id": "note-1"}, headers=_bearer())
        assert status == 200
        assert body["outputs"]["answer"]["text"] == "Noted: Write a one-line note"
        code, raw = _call(base + "/runs/note-1", headers=_bearer())
        assert (code, json.loads(raw)["settled"]) == (200, 1)
        again, replay = _post(base, {"task": "note", "run_id": "note-1"}, headers=_bearer())
        assert (again, replay["replayed"]) == (200, ["answer"])
        assert run_status(service.store, "note-1", spend_cap=1.0).settled == 1
        calendar, digest = _post(base, {"task": "calendar", "run_id": "cal-1"}, headers=_bearer())
        assert calendar == 200
        assert digest["outputs"]["summarise"]["text"] == "Digest: Standup"
        # The scheme is read without regard to case.
        for scheme in ("Bearer", "bearer", "BEARER"):
            code, page = _call(base + "/", headers={"Authorization": f"{scheme} {_TOKEN}"})
            assert code == 200 and _TOKEN.encode() not in page
        huge = _raw(
            _port(base),
            b"POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 70000\r\n\r\n",
            timeout=2,
        )
        assert huge.startswith(b"HTTP/1.1 401")
        top, _, payload = huge.partition(b"\r\n\r\n")
        assert b"WWW-Authenticate: Bearer" in top and b"Connection: close" in top
        assert b"Unauthorized" in payload and _TOKEN.encode() not in huge


def test_a_public_host_requires_a_token_and_the_secret_stays_off_the_wire(tmp_path: Path) -> None:
    store = tmp_path / "public.sqlite"
    port = _free_port()
    public = ["--store", str(store), "--host", "0.0.0.0", "--port", str(port)]
    refused = _serve_cli(*_APP, *public)
    assert refused.returncode == 1
    assert b"Traceback" not in refused.stderr
    assert b"requires a token" in refused.stderr
    assert b"keel serve http://" not in refused.stdout
    _closed_port(port)
    token_file = tmp_path / "token.txt"
    token_file.write_text(f"  {_TOKEN}\n", encoding="utf-8")
    more = ("--host", "0.0.0.0", "--token-file", str(token_file), "--allowed-host", "keel.internal")
    proc = _popen_serve(store, port, args=more)
    try:
        banner = _wait_ready(proc)
        assert banner and _TOKEN.encode() not in banner
        base = f"http://127.0.0.1:{port}"
        status, raw, headers = _exchange(base + "/runs", b'{"task":"note","run_id":"open"}')
        assert (status, json.loads(raw)) == (401, {"error": "Unauthorized"})
        assert headers["WWW-Authenticate"] == "Bearer"
        assert _TOKEN.encode() not in raw
        assert _call(base + "/healthz")[0] == 200
        page_code, page = _call(base + "/", headers=_bearer())
        assert page_code == 200 and _TOKEN.encode() not in page
    finally:
        out, err = _stop_proc(proc)
    assert _TOKEN.encode() not in out and _TOKEN.encode() not in err
    assert b"no authentication" not in err
    assert b"bearer token" in err and b"no TLS" in err
    assert not store.exists() or run_status(str(store), "open", spend_cap=1.0).settled == 0


@pytest.mark.parametrize(
    ("args", "env_token", "said"),
    [
        pytest.param(["--token", ""], None, "token is empty", id="empty"),
        pytest.param(["--token", "   "], None, "token is empty", id="blank"),
        pytest.param(["--token-file", "{empty}"], None, "token is empty", id="empty-file"),
        pytest.param(
            ["--token-file", "{missing}"], None, "cannot read the token file", id="missing-file"
        ),
        pytest.param(
            ["--token", "alpha-token", "--token-file", "{other}"],
            None,
            "--token, --token-file and KEEL_SERVE_TOKEN give different tokens; set one",
            id="flag-and-file",
        ),
        pytest.param(
            ["--token", "alpha-token"],
            "beta-token",
            "--token, --token-file and KEEL_SERVE_TOKEN give different tokens; set one",
            id="flag-and-env",
        ),
        pytest.param(["--token", "tök"], None, "token must be ASCII", id="not-ascii"),
        pytest.param(
            ["--token", "a\x01b"], None, "token contains a control character", id="control"
        ),
        pytest.param(["--token-file", "{binary}"], None, "token file is not UTF-8", id="binary"),
        pytest.param(["--token-file", "{spaced}"], None, "token contains whitespace", id="space"),
    ],
)
def test_a_bad_or_disagreeing_token_exits_with_one_line_before_listening(
    tmp_path: Path, args: list[str], env_token: str | None, said: str
) -> None:
    files = {name: tmp_path / f"{name}.txt" for name in ("empty", "other", "binary", "spaced")}
    files["empty"].write_text(" \n", encoding="utf-8")
    files["other"].write_text("beta-token\n", encoding="utf-8")
    files["binary"].write_bytes(b"\xff\xfe\x00")
    files["spaced"].write_bytes(b"a b\n")
    files["missing"] = tmp_path / "missing.txt"
    port = _free_port()
    filled = [arg.format(**files) for arg in args]
    proc = _serve_cli(
        *_APP,
        "--store",
        str(tmp_path / "token.sqlite"),
        "--port",
        str(port),
        *filled,
        env=_serve_env(token=env_token),
    )
    assert proc.returncode == 1
    assert [line for line in proc.stderr.decode().splitlines() if line.strip()] == [
        f"keel serve: {said}"
    ]
    blob = proc.stdout + proc.stderr
    for secret in ("alpha-token", "beta-token", "tök", "a\x01b", "a b"):
        assert secret.encode() not in blob
    assert b"\xff\xfe\x00" not in blob
    _closed_port(port)


def test_an_env_token_with_a_trailing_newline_authenticates(tmp_path: Path) -> None:
    with _child(tmp_path / "env.sqlite", token=_TOKEN + "\n") as child:
        code, page = _call(child.base + "/", headers=_bearer())
        assert code == 200 and _TOKEN.encode() not in page


def test_unsent_requests_use_at_most_half_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import keel.serve.handler as handler

    # Long waits: on a stalled machine a held connection must not time out mid-test.
    monkeypatch.setattr(handler, "_IDLE_TIMEOUT", 60)
    store = tmp_path / "serve.sqlite"
    held: list[socket.socket] = []
    with _served(store, workers=2, max_requests=6, request_seconds=60) as (service, base):
        try:
            held += [_connect(base, _HEAD) for _ in range(3)]
            assert _slow_are(service, 3, 0)
            # A fourth slow client gets 503 at once, though the cap has room.
            extra = _connect(base, _HEAD)
            held.append(extra)
            # Well inside the 60 seconds a client the server waited for would get.
            extra.settimeout(30)
            assert extra.recv(64).startswith(b"HTTP/1.1 503")
            # A client that sends its whole request at once is still served: operators get in.
            assert _call(base + "/pool")[0] == 200
        finally:
            for sock in held:
                sock.close()


def test_sockets_that_never_finish_a_request_cannot_fill_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Six sockets that each send half a header, on a cap of six. Three are the unsent half.
    The other three are over it and have a moment to finish; an attacker reopens them as
    they time out, which kept every slot taken and answered the token holder ``503``."""

    import keel.serve.handler as handler

    # The moment is made long, so the sockets over the half stay and no reopening is needed.
    monkeypatch.setattr(handler, "_OVER_SHARE_SECONDS", 120.0)
    monkeypatch.setattr(handler, "_IDLE_TIMEOUT", 120)
    store = tmp_path / "serve.sqlite"
    held: list[socket.socket] = []
    with _served(store, workers=2, max_requests=6, request_seconds=120, token=_TOKEN) as (
        service,
        base,
    ):
        try:
            held += [_connect(base, _HEAD) for _ in range(6)]
            assert _slow_are(service, 3, 3)
            # The operator gets in each time: a socket over the half gives up its place.
            for _ in range(5):
                assert _call(base + "/pool", headers=_bearer(), timeout=30)[0] == 200
            # A socket that was dropped was told why.
            for sock in held:
                sock.settimeout(0.5)
                try:
                    assert sock.recv(64)[:12] in (b"HTTP/1.1 503", b"")
                except TimeoutError:
                    pass
        finally:
            for sock in held:
                sock.close()


def test_healthz_is_answered_over_the_cap(tmp_path: Path) -> None:
    store = tmp_path / "serve.sqlite"
    held: list[socket.socket] = []
    with _served(store, workers=1, max_requests=3, request_seconds=60) as (service, base):
        try:
            # Two requests whose bodies are still arriving, and one whose headers are.
            for head in (_BODY_HEAD, _BODY_HEAD, _HEAD):
                held.append(_connect(base, head))
                time.sleep(0.1)
            # Connections are accepted in order, so the fourth finds every thread taken.
            assert _count_is(service, 3)
            status, raw, headers = _exchange(base + "/pool")
            assert (status, json.loads(raw)) == (503, {"error": "Busy"})
            assert headers["Retry-After"] == "1" and headers["Server"] == "keel"
            port = _port(base)
            reply = _raw(port, b"GET /healthz HTTP/1.1\r\n\r\n", timeout=20)
            assert reply.startswith(b"HTTP/1.1 200") and reply.endswith(b'{"ok": true}'), reply
            reply = _raw(port, b"HEAD /healthz HTTP/1.1\r\n\r\n", timeout=20)
            assert reply.startswith(b"HTTP/1.1 200") and reply.endswith(b"\r\n\r\n"), reply
            missed = _raw(port, b"GET /healthzz HTTP/1.1\r\n\r\n", timeout=20)
            assert missed.startswith(b"HTTP/1.1 503")
            assert service._requests.count() == 3
            for sock in held:
                sock.close()
            held.clear()
            assert _count_is(service, 0)
            assert _call(base + "/pool")[0] == 200
        finally:
            for sock in held:
                sock.close()


def test_an_idle_keep_alive_connection_is_closed(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite", request_seconds=1) as (service, base):
        sock = _connect(base, b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        try:
            # A connection the server kept open would run into this timeout.
            sock.settimeout(30)
            reply = b""
            while piece := sock.recv(4096):
                reply += piece
            assert reply.startswith(b"HTTP/1.1 200")
        finally:
            sock.close()
        assert _count_is(service, 0)


@pytest.mark.parametrize(
    ("value", "workers", "expected"),
    [
        pytest.param(10, 8, 10, id="workers-plus-two"),
        pytest.param(None, 8, 32, id="default"),
        pytest.param(None, 64, 72, id="default-beside-many-workers"),
        pytest.param(8, 8, None, id="equal"),
        pytest.param(9, 8, None, id="plus-one"),
        pytest.param("3", 2, None, id="text"),
        pytest.param(2, 1, None, id="one-worker"),
    ],
)
def test_the_connection_cap_is_at_least_workers_plus_two(
    tmp_path: Path, value: object, workers: int, expected: int | None
) -> None:
    if expected is None:
        with pytest.raises(ValueError, match="at least workers plus 2"):
            max_requests_value(value, workers)
        return
    assert max_requests_value(value, workers) == expected
    if value is None:
        service = Service(str(tmp_path / "serve.sqlite"), workers=workers)
        assert (service.max_requests, service.request_seconds) == (expected, 10.0)


@pytest.mark.parametrize("token", [None, _TOKEN])
def test_a_post_from_another_sites_page_is_refused_and_starts_nothing(
    tmp_path: Path, token: str | None
) -> None:
    # A form-style POST that needs no preflight.
    page = {"Origin": "http://evil.example", "Content-Type": "text/plain"}
    page["Sec-Fetch-Site"] = "cross-site"
    auth = _bearer() if token else {}
    with _served(tmp_path / "serve.sqlite", token=token) as (service, base):
        for path, body in (
            ("/runs", _NOTE),
            ("/runs/csrf1/approve", _APPROVE),
            ("/runs/csrf1/cancel", json.dumps({"by": "it-lead"}).encode()),
        ):
            assert _answer(base, path, body, {**page, **auth}) == _REFUSED, path
        assert not Path(service.store).exists() or run_status(service.store, "csrf1").status is None
        assert service.models["note"].requests == []


def _answer(base: str, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, dict]:
    status, raw, _headers = _exchange(base + path, body, headers=headers)
    return status, json.loads(raw)


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1.evil.example"},
        {"Sec-Fetch-Site": "cross-site"},
        # Another port on the same machine is another site's page too.
        {"Sec-Fetch-Site": "same-site"},
    ],
)
def test_each_browser_header_alone_refuses_a_json_post(
    tmp_path: Path, headers: dict[str, str]
) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        assert _answer(base, "/runs", _NOTE, headers) == _REFUSED
        assert service.models["note"].requests == []


def test_a_body_that_is_not_sent_as_json_is_415(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (service, base):
        for sent in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
            for path, body in (("/runs", _NOTE), ("/runs/csrf1/approve", _APPROVE)):
                assert _answer(base, path, body, {"Content-Type": sent}) == (
                    415,
                    {"error": "Content-Type must be application/json"},
                ), (sent, path)
        assert service.models["note"].requests == []


def test_curl_and_the_servers_own_page_still_post(tmp_path: Path) -> None:
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        # curl -H 'Content-Type: application/json' -d ...: no Origin, no Sec-Fetch-Site.
        status, answer = _answer(base, "/runs", _NOTE, {})
        assert (status, answer["status"]) == (200, "done")
        own = {
            "Origin": base,
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json; charset=utf-8",
        }
        again = json.dumps({"task": "note", "run_id": "own-1"}).encode()
        status, answer = _answer(base, "/runs", again, own)
        assert (status, answer["status"]) == (200, "done")
        # An operator route with no body needs no content type; it is refused for its body.
        status, answer = _answer(base, "/runs/own-1/cancel", b"", {"Content-Type": "text/plain"})
        assert (status, answer) == (400, {"error": "by must be non-empty text"})


@pytest.mark.parametrize(
    ("request_head", "ending"),
    [
        pytest.param(b"GET /healthz HTTP/1.0\r\n\r\n", b'{"ok": true}', id="no-host"),
        pytest.param(
            b"GET /healthz HTTP/1.1\r\nHost: 10.1.2.3:8080\r\nConnection: close\r\n\r\n",
            b'{"ok": true}',
            id="pod-ip",
        ),
        pytest.param(
            b"GET /healthz HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
            b'{"ok": true}',
            id="other-name",
        ),
        pytest.param(
            b"HEAD /healthz HTTP/1.1\r\nConnection: close\r\n\r\n", b"\r\n\r\n", id="head"
        ),
    ],
)
def test_healthz_answers_without_an_allowed_host_or_token(
    tmp_path: Path, request_head: bytes, ending: bytes
) -> None:
    store = tmp_path / "serve.sqlite"
    with _served(store, token="t" * 32, allowed_hosts=["keel.internal"]) as (_service, base):
        reply = _raw(_port(base), request_head, timeout=3)
        assert reply.split(b"\r\n", 1)[0].endswith(b"200 OK"), reply[:80]
        assert reply.endswith(ending)


def _drip(
    port: int, head: bytes, *, every: float = 0.1, limit: float = 30.0
) -> tuple[bytes, float]:
    """Send ``head``, then one byte every ``every`` seconds until the server answers or closes.

    Returns what the server sent and how long the connection lasted. ``every`` is far inside
    the 2 second idle timeout, so only a deadline for the whole request can end this.
    """

    # Before the server can start its own clock, so what lasted here is never less than there.
    started = time.monotonic()
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    reply = b""
    try:
        sock.sendall(head)
        sock.settimeout(every)
        while time.monotonic() - started < limit:
            try:
                piece = sock.recv(4096)
            except TimeoutError:
                try:
                    sock.sendall(b"a")
                except OSError:
                    break
                continue
            except OSError:
                break
            if not piece:
                break
            reply += piece
        return reply, time.monotonic() - started
    finally:
        sock.close()


@pytest.mark.parametrize("head", [_HEAD, _BODY_HEAD], ids=["headers", "body"])
def test_a_dripped_request_is_408_at_the_deadline(tmp_path: Path, head: bytes) -> None:
    with _served(tmp_path / "serve.sqlite", request_seconds=0.6) as (service, base):
        reply, lasted = _drip(_port(base), head)
        assert reply.startswith(b"HTTP/1.1 408"), reply[:80]
        assert reply.endswith(b'{"error": "Request Timeout"}')
        assert lasted >= 0.6, lasted
        assert _count_is(service, 0)
        if Path(service.store).exists():
            assert run_status(service.store, "drip-1").status is None
        assert service.models["note"].requests == []
        # The server still answers.
        assert _call(base + "/healthz")[0] == 200


def test_the_deadline_is_for_sending_the_request_not_for_the_run(tmp_path: Path) -> None:
    store = tmp_path / "serve.sqlite"
    with _served(store, request_seconds=1.5, tasks=all_tasks()) as (_service, base):
        # The model sleeps longer than the deadline. The request was sent at once, so it runs.
        status, body = _post(base, {"task": "slow", "run_id": "s1", "input": {"sleep": 1.0}})
        assert (status, body["status"]) == (200, "done")


def test_shutdown_waits_the_drain_grace_for_a_dripping_client_and_then_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "0.5")
    seen: dict[str, object] = {}
    # The request deadline is far away, so only the shutdown can end the connection.
    with _served(tmp_path / "serve.sqlite", request_seconds=60) as (service, base):

        def client() -> None:
            seen["reply"], seen["lasted"] = _drip(_port(base), _HEAD)

        dripper = threading.Thread(target=client, daemon=True)
        dripper.start()
        assert _count_is(service, 1)
        started = time.monotonic()
        service.stop()
        took = time.monotonic() - started
        # It waited the grace for the request, and no longer.
        assert 0.4 <= took < 30.0, took
        dripper.join(30)
        assert not dripper.is_alive()
        assert seen["reply"] == b""
        assert service._requests.count() == 0


def test_shutdown_does_not_wait_when_no_request_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_DRAIN_SECONDS", "20")
    with _served(tmp_path / "serve.sqlite") as (service, base):
        assert _call(base + "/healthz")[0] == 200
        started = time.monotonic()
        service.stop()
        assert time.monotonic() - started < 15.0


def _pool_with(hosts: bytes) -> bytes:
    return b"GET /pool HTTP/1.1\r\n" + hosts + b"Connection: close\r\n\r\n"


def _post_with_length(length: str) -> bytes:
    head = (
        "POST /runs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {length}\r\nConnection: close\r\n\r\n{{}}"
    )
    return head.encode("utf-8")


@pytest.mark.parametrize(
    ("head", "status", "said"),
    [
        pytest.param(_pool_with(b"Host: [::1]evil.com\r\n"), 400, b"", id="after-bracket"),
        pytest.param(_pool_with(b"Host: localhost:abc@evil\r\n"), 400, b"", id="port-not-digits"),
        pytest.param(
            _pool_with(b"Host: 127.0.0.1\r\nHost: evil.example\r\n"), 400, b"", id="two-hosts"
        ),
        pytest.param(_pool_with(b"Host: 127.0.0.1:8080\r\n"), 200, b"", id="ipv4-port"),
        pytest.param(_pool_with(b"Host: [::1]:8080\r\n"), 200, b"", id="ipv6-port"),
        pytest.param(_pool_with(b"Host: [::1]\r\n"), 200, b"", id="ipv6"),
        pytest.param(_pool_with(b"Host: localhost\r\n"), 200, b"", id="localhost"),
        *(
            pytest.param(
                _post_with_length(length),
                400,
                b"Content-Length is not an integer",
                id=f"length-{name}",
            )
            for length, name in (
                ("+2", "plus"),
                ("1_0", "underscore"),
                ("٢", "arabic-digit"),
                ("0x2", "hex"),
                ("-1", "negative"),
            )
        ),
    ],
)
def test_the_host_and_length_headers_are_checked(
    tmp_path: Path, head: bytes, status: int, said: bytes
) -> None:
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        reply = _raw(_port(base), head, 3)
    assert reply.startswith(b"HTTP/1.1 %d" % status), reply[:120]
    assert said in reply


@pytest.mark.parametrize(
    ("offset", "previous"),
    [(5000, 200), (300, 200), (250, 150), (100, 0), (40, 0)],
)
def test_previous_never_points_past_the_last_page(offset: int, previous: int) -> None:
    total, limit = 214, RunPage.limit
    shown = max(0, min(limit, total - offset))
    lines = tuple(RunLine(f"r{index}") for index in range(shown))

    html = render_page(RunPage(lines, total, offset), None)

    assert "<a href='" + _href("", previous) + "'>Previous</a>" in html, html


@pytest.mark.parametrize(
    ("head", "status"),
    [
        pytest.param(b"GARBAGE\r\n\r\n", 400, id="no-method"),
        pytest.param(b"GET /healthz\t/x HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", 400, id="tab"),
        pytest.param(b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\n\r\n", 414, id="long-line"),
    ],
)
def test_a_request_that_does_not_parse_is_answered_as_json_with_the_same_headers(
    tmp_path: Path, head: bytes, status: int
) -> None:
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        reply = _raw(_port(base), head, 3)
    top, _, body = reply.partition(b"\r\n\r\n")
    assert top.startswith(b"HTTP/1.1 %d" % status), reply[:120]
    assert b"X-Content-Type-Options: nosniff" in top
    assert b"Content-Type: application/json" in top
    assert b"Cache-Control: no-store" in top
    # The stock page quoted the request line back; the JSON names the status only.
    assert set(json.loads(body)) == {"error"}
    assert b"GARBAGE" not in body and b"<html" not in body.lower()


def _replies(port: int, sent: bytes) -> bytes:
    """Everything the server sends for ``sent`` until it closes or falls silent."""

    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    got = b""
    try:
        sock.sendall(sent)
        while True:
            try:
                piece = sock.recv(65536)
            except OSError:
                break
            if not piece:
                break
            got += piece
            # The first answer has five seconds, and a second one a second after it.
            sock.settimeout(1.0)
        return got
    finally:
        sock.close()


_HIDDEN = b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"


@pytest.mark.parametrize(
    ("length", "said"),
    [
        (b"Content-Length : %d\r\n", b"a header line could not be read"),
        (b"Content_Length: %d\r\n", b"bad header name 'Content_Length'"),
        (b"X-Note: a\r\n Content-Length: %d\r\n", b"header X-Note is folded over two lines"),
        (b"Content-Length: 0\r\nContent-Length: %d\r\n", b"Content-Length is given twice"),
        (b"Content-Length: %d\r\nContent-Length: %d\r\n", b"Content-Length is given twice"),
        (b"Content-Length: +%d\r\n", b"Content-Length is not an integer"),
    ],
    ids=["space", "underscore", "folded", "zero-then-n", "twice", "sign"],
)
def test_a_body_whose_length_is_spelled_oddly_is_never_read_as_a_second_request(
    tmp_path: Path, length: bytes, said: bytes
) -> None:
    size = len(_HIDDEN)
    head = b"GET /pool HTTP/1.1\r\nHost: 127.0.0.1\r\n" + length.replace(b"%d", str(size).encode())
    with _served(tmp_path / "serve.sqlite") as (_service, base):
        got = _replies(_port(base), head + b"\r\n" + _HIDDEN)
        # A folded header that is no length is refused the same way, and named.
        folded = b"GET /pool HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Note: a\r\n b\r\n\r\n"
        other = _replies(_port(base), folded)
    assert got.count(b"HTTP/1.1 ") == 1, got
    assert got.startswith(b"HTTP/1.1 400 ") and b"Connection: close" in got
    # The answer names what was wrong with the request.
    assert said in got, got
    assert other.startswith(b"HTTP/1.1 400 ") and b"header X-Note is folded" in other, other
