"""R7: every way out shows run data without a secret.

The report, the run page, HTTP answers, the CLI, ``keel serve``'s log, telemetry and Temporal
payloads show text through broad masking, which masks the exact values Keel knows in every
form first. Store URLs, settings and reprs print without a password or a key.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import functools
import importlib
import json
import pkgutil
import re
import subprocess
import sys
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from temporalio.converter import DataConverter
from temporalio.exceptions import ApplicationError
from tests.secret_cases import (
    cli,
    forget_all,
    opaque,
    page,
    provider_key,
    resolve,
    serving,
    store_text,
)
from tests.serve_support import (
    _APP,
    _closed_port,
    _free_port,
    _post,
    _serve_env,
    _start,
    _until,
    every_get,
)
from tests.serve_tasks import DemoService
from tests.support import store_case

import keel
from keel import (
    App,
    PolicyError,
    Step,
    StepInput,
    Tool,
    approve,
    current_credential,
    pending_approvals,
    run,
    run_status,
    signal,
    tick,
)
from keel import cli as keel_cli
from keel.errors import MissingExtra
from keel.llm.factory import provider_client
from keel.ops import cli as runs_cli
from keel.ops.pause import pause_run
from keel.ops.report import render_report, run_report
from keel.runtime.credentials import REDACTED, remember_key
from keel.runtime.drain import clear_drain
from keel.runtime.tasks import Call
from keel.serve import handler as served
from keel.serve.options import ServeError, _connect_message, log_internal, print_stderr
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.store.dialect import redact_dsn
from keel.temporal import worker
from keel.temporal.workflow import RunOutcome


@pytest.fixture(autouse=True)
def _own_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with no remembered secret or key and none of the machine's settings,
    and gives the process's own back after."""

    forget_all(monkeypatch)
    for name in ("KEEL_SECRET_NAMES", "KEEL_SECRET_ENV", "KEEL_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEEL_OPERATORS", "")


def _every_way_out(store: str, base: str, run_id: str) -> dict[str, str]:
    """What the report, the CLI and each run page show of ``run_id``, by name."""

    report = run_report(store, run_id)
    shown = {
        "run_report()": json.dumps(report, default=str),
        "render_report()": render_report(report),
        "keel runs show": cli("show", run_id, "--store", store),
        "keel runs show --json": cli("show", run_id, "--store", store, "--json"),
        "keel runs report": cli("report", run_id, "--store", store),
        "keel runs report --json": cli("report", run_id, "--store", store, "--json"),
    }
    for path in ("/ui/runs/{r}", "/runs/{r}", "/runs/{r}/report", "/runs/{r}/trace"):
        shown[path] = page(base + path.format(r=run_id))
    return shown


# --- An error Keel hands out over HTTP or on the command line ---------------------------------
# A tool turns an upstream refusal into a ``PolicyError`` and quotes the request it sent, with an
# ``Authorization`` header and a webhook token in the URL. The HTTP ``detail``, a ``keel runs
# tick --json`` line and the ``keel runs start`` message lose both, and any credential the
# tenant's tools resolved.

HEADER = "sk-live-SECRET123456"
HOOK = "tok_SECRET987654"
PLAIN_TOKEN = "plainsecretvalue42"
UPSTREAM = (
    f"crm refused the push: Authorization: Bearer {HEADER} "
    f"for https://hooks.example.com/notify?token={HOOK}"
)


def _push() -> None:
    raise PolicyError(UPSTREAM)


def _clean(text: str) -> None:
    for secret in (HEADER, HOOK, PLAIN_TOKEN):
        assert secret not in text


def test_the_http_detail_loses_what_reads_as_a_secret(tmp_path: Path) -> None:
    store = str(tmp_path / "serve.sqlite")
    sync = App(
        name="sync",
        goal="Sync the hire to the CRM",
        steps=(Step("push", tool="push", system="crm"),),
        tools=(Tool("push", _push),),
        store=store,
        tool_allow={"crm"},
    )
    with serving(store, {"sync": sync}) as base:
        status, body = _post(base, {"task": "sync", "run_id": "s-1"})

    assert (status, body["error"]) == (422, "PolicyError")
    _clean(body["detail"])
    assert body["detail"] == run_report(store, "s-1")["failed"]["message"]


def _resolve_then_refuse(call: Call):
    """A function task that runs a step reading the tenant's token, then quotes the token."""

    def read() -> dict:
        current_credential()
        return {"read": True}

    run(
        name="sync",
        goal="Sync the hire to the CRM",
        steps=(Step("read", tool="read", system="crm", access="read"),),
        tools=(Tool("read", read),),
        store=call.store,
        run_id=call.run_id,
        tenant_id="tenant-b",
        credentials=lambda tenant, system: PLAIN_TOKEN,
        tool_allow={"crm"},
    )
    raise PolicyError(f"the CRM refused key {PLAIN_TOKEN} for this hire")


def test_the_http_detail_loses_a_credential_a_function_task_quotes(tmp_path: Path) -> None:
    store = str(tmp_path / "serve.sqlite")
    with serving(store, {"sync": _resolve_then_refuse}) as base:
        status, body = _post(base, {"task": "sync", "run_id": "s-2"})

    assert (status, body["error"]) == (422, "PolicyError")
    _clean(body["detail"])
    assert "the CRM refused key [redacted]" in body["detail"]


def _ready(store: str, run_id: str) -> None:
    """A run of task ``sync`` that waits, with its signal stored, so ``tick`` starts it."""

    waiting = run(
        name="sync",
        goal="Sync the hire to the CRM",
        steps=(Step("ready", wait=True),),
        store=store,
        run_id=run_id,
        model=lambda step: "x",
    )
    assert waiting.status == "waiting"
    signal(store, run_id, "ready", {"ok": True})


def _refuse(call: Call):
    raise RuntimeError(UPSTREAM)


def test_a_tick_error_loses_what_reads_as_a_secret(tmp_path: Path) -> None:
    store = str(tmp_path / "runs.sqlite")
    _ready(store, "s-3")

    [ticked] = tick({"sync": _refuse}, store)

    assert ticked.outcome == "error"
    _clean(ticked.detail)
    assert "Bearer [redacted]" in ticked.detail


SCRUB_TASKS = f"""
from keel import PolicyError

def sync(call):
    raise PolicyError({UPSTREAM!r})

TASKS = {{"sync": sync}}
"""


def _project(path: Path, monkeypatch: pytest.MonkeyPatch, module: str, source: str) -> None:
    """A task module ``module`` the CLI can import with ``--app``."""

    (path / f"{module}.py").write_text(source, encoding="utf-8")
    monkeypatch.chdir(path)
    monkeypatch.syspath_prepend(str(path))
    monkeypatch.delitem(sys.modules, module, raising=False)


def test_keel_runs_tick_and_start_print_no_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _project(tmp_path, monkeypatch, "scrub_tasks", SCRUB_TASKS)
    store = str(tmp_path / "runs.sqlite")
    _ready(store, "s-4")

    app = ["--app", "scrub_tasks:TASKS", "--store", store]
    assert runs_cli.main(["tick", *app, "--json"]) == 1
    line = json.loads(capsys.readouterr().out.strip())
    assert runs_cli.main(["start", "sync", "s-5", *app]) == 1
    said = capsys.readouterr().err

    _clean(line["detail"])
    _clean(said)
    # A secret Keel knows is redacted before it is stored ([redacted]); any other is masked
    # on the way out (***). Either way the header is shown and the value is not.
    assert re.search(r"Bearer (\*\*\*|\[redacted\])", line["detail"])
    assert re.search(r"Bearer (\*\*\*|\[redacted\])", said)


def _bravo(secret: str):
    """Tenant bravo's task: its tool resolves ``secret`` in the server process."""

    def task(call: Call):
        def read() -> dict:
            current_credential()
            return {"read": True}

        return run(
            name="bravo",
            goal="Read bravo's CRM",
            steps=(Step("read", tool="read", system="crm", access="read"),),
            tools=(Tool("read", read),),
            store=call.store,
            run_id=call.run_id,
            tenant_id="bravo",
            credentials=lambda tenant, system: secret,
            tool_allow={"crm"},
        )

    return task


def _alpha(call: Call):
    """Tenant alpha's task, a function: its run is stored under alpha."""

    return run(
        name="alpha",
        goal="Draft alpha's note",
        steps=(Step("draft"),),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        tenant_id="alpha",
        model=lambda step: "x",
    )


def _refuses_before_any_run(call: Call):
    raise PolicyError(f"run {call.run_id} names no CRM account")


def test_a_run_id_equal_to_another_tenants_secret_comes_back_unchanged(
    tmp_path: Path, backend: str
) -> None:
    store, base_id = store_case(tmp_path, backend, "oracle")
    secret = f"bravo-live-{uuid.uuid4().hex[:12]}"
    tasks = {"bravo": _bravo(secret), "alpha": _alpha, "early": _refuses_before_any_run}
    with serving(store, tasks) as url:
        assert _post(url, {"task": "bravo", "run_id": f"{base_id}-b"})[0] == 200
        assert _post(url, {"task": "alpha", "run_id": secret, "input": {"n": 1}})[0] == 200
        # Alpha's run is stored under alpha, so only alpha's secrets apply.
        mismatch = _post(url, {"task": "alpha", "run_id": secret, "input": {"n": 2}})
        # No run is stored for this id, so no tenant is known: only Keel's own patterns apply.
        early = _post(url, {"task": "early", "run_id": f"{secret}-x"})

    assert (mismatch[0], mismatch[1]["error"]) == (409, "InputMismatch")
    assert mismatch[1]["detail"].startswith(f"run {secret} was started with a different input")
    assert (early[0], early[1]["error"]) == (422, "PolicyError")
    assert early[1]["detail"] == f"run {secret}-x names no CRM account"


# --- keel serve's log ---------------------------------------------------------------------------
# A worker's log is read outside the store: the headline and every traceback line lose the
# provider key and the tenant's credential, in queue mode or when the POST runs the task. A log
# call names the run's tenant; where no tenant is known it redacts every tenant's secrets.


def _logged(capsys: pytest.CaptureFixture[str], seen: list[str], needle: str):
    def has() -> bool:
        seen.append(capsys.readouterr().err)
        return needle in "".join(seen)

    return has


def test_a_queue_task_that_raises_with_the_key_logs_it_redacted(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    key = "sk-ant-api03-" + "L0g" * 15
    remember_key(key)
    store, run_id = store_case(tmp_path, backend, "serve-log")

    def boom() -> dict[str, str]:
        raise RuntimeError(f"provider said: invalid x-api-key {key}")

    def task(call):
        return run(
            name="t",
            goal="g",
            steps=(Step("a", tool="boom", system="x"),),
            tools=(Tool("boom", boom),),
            store=call.store,
            run_id=call.run_id,
            tool_allow={"x"},
        )

    seen: list[str] = []
    with serving(store, {"t": task}, queue=True, workers=1) as base:
        _post(base, {"task": "t", "run_id": run_id, "input": {}})
        assert _until(lambda: run_status(store, run_id).status == "failed", 15)
        assert _until(_logged(capsys, seen, "provider said: invalid x-api-key"), 15)

    log = "".join(seen) + capsys.readouterr().err
    assert f"provider said: invalid x-api-key {REDACTED}" in log
    assert "Traceback" in log
    assert key not in log


def _tenant_task(token: str, kind: str):
    def task(call):
        def read() -> dict[str, bool]:
            current_credential()
            return {"read": True}

        def read_group() -> dict[str, bool]:
            held = current_credential()
            member = ValueError("sub")
            member.__cause__ = OSError(f"deep {held}")
            raise ExceptionGroup("several", [member])

        result = run(
            name="sync",
            goal="g",
            steps=(Step("read", tool="read", system="crm", access="read"),),
            tools=(Tool("read", read_group if kind == "group" else read),),
            store=call.store,
            run_id=call.run_id,
            tenant_id="tenant-b",
            credentials=lambda tenant, system: token,
            tool_allow={"crm"},
        )
        if kind == "after":
            raise RuntimeError(f"the CRM refused key {token} for this hire")
        return result

    return task


@pytest.mark.parametrize("kind", ["after", "group"])
@pytest.mark.parametrize("queue", [False, True], ids=["direct", "queue"])
def test_a_task_that_raises_with_the_tenant_secret_logs_it_redacted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str, queue: bool
) -> None:
    token = opaque("srv")
    store = str(tmp_path / "log.sqlite")
    seen: list[str] = []
    with serving(store, {"sync": _tenant_task(token, kind)}, queue=queue, workers=1) as base:
        _status, body = _post(base, {"task": "sync", "run_id": "s-1", "input": {}})
        assert _until(_logged(capsys, seen, "Traceback"), 15)
        shown = page(f"{base}/runs/s-1", status=None)

    log = "".join(seen) + capsys.readouterr().err
    assert "keel serve: InternalError" in log
    assert REDACTED in log
    for text in (log, str(body), shown, store_text(store)):
        assert token not in text


def test_a_log_call_with_no_tenant_redacts_every_tenants_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = opaque("one"), opaque("two")
    resolve("tenant-a", first)
    resolve("tenant-b", second)

    log_internal(RuntimeError(f"refused {first} and {second}"), str(tmp_path / "s.sqlite"))

    log = capsys.readouterr().err
    assert f"refused {REDACTED} and {REDACTED}" in log
    assert first not in log and second not in log


def test_a_log_call_with_a_tenant_redacts_that_tenants_secret_in_every_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    token = opaque("multi")
    resolve("tenant-a", token)
    try:
        try:
            raise OSError(f"deep {token}")
        except OSError as inner:
            raise RuntimeError(f"outer {token}") from inner
    except RuntimeError as exc:
        log_internal(exc, str(tmp_path / "s.sqlite"), "tenant-a")

    log = capsys.readouterr().err
    assert f"InternalError RuntimeError: outer {REDACTED}" in log
    assert f"OSError: deep {REDACTED}" in log
    assert token not in log


# --- Temporal payloads --------------------------------------------------------------------------
# The test finds Keel's Temporal payloads by enumeration: it parses ``keel/temporal``, lists
# every ``ApplicationError(...)`` and ``RunOutcome(...)`` built there and every return of the
# ``attempt`` activity, and asks each message to be ``public_message(...)`` or one of the few
# named below that carry a text an activity masked already. A new site that is neither fails.
# Then it runs a failing check, a raising tool and an ``ApplicationError`` with details through
# Temporal's payload converter. Signal and start arguments are written into the history by the
# caller who sends them: Keel does not write them, so it cannot mask them.

TEMPORAL = Path(worker.__file__).parent
SECRET = "LEAKt5mpZq81"
QUOTES = (
    f"login failed with DB_PASSWORD={SECRET}",
    f"config was {{'password': '{SECRET}'}}",
    f'body={{"api_key": "{SECRET}"}}',
    f"Authorization: SSWS {SECRET}",
)

# Messages that are not ``public_message(...)`` and why each is already masked.
ALREADY_MASKED = {
    # The workflow fails with the reason of an outcome ``attempt`` returned, which
    # ``_numbered`` masked.
    ("workflow.py", "outcome.reason or f'run {req.run_id} is {outcome.status}'"),
    # The workflow raises an activity's ``ApplicationError`` again: its message and details
    # were masked in the activity (``_attempt``).
    ("workflow.py", "cause.message"),
    # The local ``failure`` helper in ``_deliver`` builds it with ``public_message``.
    ("worker.py", "public_message(str(exc), tenant)"),
    # Masked a line above: ``said`` and ``reason`` are ``public_message(...)``.
    ("worker.py", "said"),
    ("worker.py", "reason"),
}


def _message(call: ast.Call) -> ast.expr | None:
    for word in call.keywords:
        if word.arg in ("message", "reason"):
            return word.value
    if call.args and getattr(call.func, "id", "") == "ApplicationError":
        return call.args[0]
    return None


def _literal(text: str) -> bool:
    try:
        return isinstance(ast.literal_eval(text), str)
    except ValueError:
        return False


def _sites() -> list[tuple[str, int, str, str]]:
    found = []
    for path in sorted(TEMPORAL.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", "")
            if name not in ("ApplicationError", "RunOutcome"):
                continue
            message = _message(node)
            text = "" if message is None else ast.unparse(message)
            found.append((path.name, node.lineno, name, text))
    return found


def test_every_temporal_payload_message_is_masked() -> None:
    sites = _sites()
    # The enumeration finds the sites it should: a drop here means the parse missed some.
    assert len([s for s in sites if s[2] == "ApplicationError"]) >= 9
    assert len([s for s in sites if s[2] == "RunOutcome"]) >= 4
    unmasked = []
    for file, line, name, text in sites:
        # A ``RunOutcome`` with no reason carries step names only, which ``_numbered`` masks;
        # a literal is Keel's own words.
        if not text or _literal(text):
            continue
        if text.startswith("public_message(") or (file, text) in ALREADY_MASKED:
            continue
        unmasked.append(f"{file}:{line} {name}({text})")
    assert unmasked == []


def _async_function(tree: ast.AST, name: str) -> ast.AsyncFunctionDef:
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name
    )


def test_every_attempt_return_goes_through_numbered() -> None:
    tree = ast.parse((TEMPORAL / "worker.py").read_text())
    attempt = _async_function(tree, "attempt")
    returns = [
        ast.unparse(node.value) for node in ast.walk(attempt) if isinstance(node, ast.Return)
    ]
    assert returns
    for said in returns:
        assert said.startswith(("_numbered(", "await self._cancelled(")), said
    for node in ast.walk(_async_function(tree, "_cancelled")):
        if isinstance(node, ast.Return) and node.value is not None:
            assert ast.unparse(node.value).startswith("_numbered("), ast.unparse(node.value)


def _payload(value: Any) -> str:
    return DataConverter.default.payload_converter.to_payloads([value])[0].data.decode()


def _one_step_app(store: Path, fn: Any, check: bool = False) -> App:
    return App(
        name="t",
        goal="g",
        steps=(Step(fn.__name__, tool=fn.__name__, system="hr", access="read", check=check),),
        tools=(Tool(fn.__name__, fn),),
        store=str(store),
        model=lambda step: "ok",
        tool_allow=frozenset({"hr"}),
    )


def test_a_check_reason_reaches_the_history_masked(tmp_path: Path) -> None:
    def verify() -> list[str]:
        return list(QUOTES)

    out = worker._attempt(_one_step_app(tmp_path / "k.sqlite", verify, check=True), "r1", None)

    assert out.status == "failed"
    history = _payload(worker._public_outcome(out, None))
    assert "verify failed" in history
    assert SECRET not in history and SECRET not in out.reason


def test_a_tool_error_reaches_the_history_masked(tmp_path: Path) -> None:
    def fetch() -> None:
        raise ApplicationError(
            QUOTES[1],
            {"env": {"DB_PASSWORD": SECRET}},
            {"token": SECRET, "Authorization": f"Bot {SECRET}"},
            type="Refused",
            non_retryable=True,
        )

    with pytest.raises(ApplicationError) as raised:
        worker._attempt(_one_step_app(tmp_path / "k.sqlite", fetch), "r1", None)

    failure = raised.value
    shown = json.dumps([failure.message, *failure.details, failure.type])
    assert SECRET not in shown
    assert "DB_PASSWORD" in shown


def test_a_plain_error_reaches_the_history_masked(tmp_path: Path) -> None:
    def fetch() -> None:
        raise ValueError(" ".join(QUOTES))

    try:
        out = worker._attempt(_one_step_app(tmp_path / "k.sqlite", fetch), "r1", None)
    except ApplicationError as failure:
        shown = json.dumps([failure.message, *failure.details])
    else:
        shown = _payload(worker._public_outcome(out, None))
    assert SECRET not in shown


def test_public_outcome_masks_every_text_field() -> None:
    raw = RunOutcome(
        "r1",
        "failed",
        steps=[f"password={SECRET}"],
        replayed=[f"token: sk-live-{SECRET}abcdefghijkl"],
        skipped=[f"api_key={SECRET}"],
        reason=" ".join(QUOTES),
    )
    assert SECRET not in _payload(worker._public_outcome(raw, None))


# --- One secret-laden run on every surface ------------------------------------------------------
# Every way out but the approval view masks broadly, with ``mask_secrets``. This walks the
# overview and run list, each run's page, trace, report and status (Python, HTTP and CLI),
# ``pending_approvals`` and telemetry with content capture on. The approval here reads no
# earlier output and asks for no secret; test_approval_view.py covers what an approver sees.

LONG_PAD = "x " * 105_000

S = {
    # names that hold a secret, beyond the whole names
    "db_password": "LEAKA-db-password-111",
    "secret_key": "LEAKB-secret-key-222",
    "private_key": "LEAKC-private-key-333",
    "aws_secret_access_key": "LEAKD-aws-secret-444",
    "x-auth-token": "LEAKE-x-auth-token-555",
    "cookie": "LEAKF-cookie-666",
    # shapes masking by structure alone misses
    "log_prefix": "LEAKG-prefixed-json-777",
    "long": "LEAKH7q9ZlongX888",
    "deep": "LEAKI-deep-999",
    "exc": "LEAKK-exc-args-bbb",
    "repr_dc": "LEAKL-dataclass-repr-ccc",
    "reads": "LEAKM-reads-ddd",
    "assign": "LEAKO-assign-fff",
    "reply": "LEAKP-model-reply-ggg",
    # what the run list and the overview show
    "input_env": "LEAKQ-input-env-hhh",
    "list_error": "LEAKR-list-error-iii",
    "okta": "LEAKS-okta-ssws-jjj",
}

# Ordinary fields that hold a secret word but must stay visible.
PLAIN = {
    "token_count": 1234,
    "max_tokens": 4321,
    "author": "Ana Example",
    "token_type": "Bearer",
    "sessionId": "sess-plain-42",
    "auth_amount": 7777,
}


@dataclass
class Creds:
    user: str
    password: str


def _deep(value: object, levels: int) -> object:
    for _ in range(levels):
        value = {"a": value}
    return value


def _seed_every_surface(store: str) -> None:
    def keys() -> dict:
        return {
            "db_password": S["db_password"],
            "secret_key": S["secret_key"],
            "private_key": S["private_key"],
            "aws_secret_access_key": S["aws_secret_access_key"],
            "x-auth-token": S["x-auth-token"],
            "cookie": S["cookie"],
            "log": 'body={"password": "' + S["log_prefix"] + '"}',
            "long": LONG_PAD + ' {"token": "' + S["long"] + '"}',
            "deep": _deep({"password": {"v": S["deep"]}}, 70),
            "obj": repr(Creds("u", S["repr_dc"])),
            "said": "connecting with password=" + S["assign"],
            **PLAIN,
        }

    def fetch() -> dict:
        return {"db_password": S["reads"], "note": "cookie: " + S["reads"]}

    def draft(step: StepInput) -> str:
        return f'Done. config was {{"api_key": "{S["reply"]}"}}'

    def send(to: str) -> dict:
        return {"ok": True}

    def boom() -> dict:
        raise RuntimeError("login failed", {"password": S["exc"]})

    def deploy(env: list) -> dict:
        raise RuntimeError({"DB_PASSWORD": S["list_error"]})

    run(
        name="k",
        goal="g",
        steps=(
            Step("keys", tool="keys", system="crm", access="read"),
            Step("fetch", tool="fetch", system="crm", access="read"),
            Step("draft", prompt="Write it."),
            Step("send", tool="send", args={"to": "bob"}, system="crm", access="read"),
        ),
        tools=(Tool("keys", keys), Tool("fetch", fetch), Tool("send", send, approval="rv")),
        model=draft,
        store=store,
        run_id="r1",
        tool_allow={"crm:read"},
    )
    with contextlib.suppress(Exception):
        run(
            name="e",
            goal="g",
            steps=(Step("boom", tool="boom", system="crm", access="read"),),
            tools=(Tool("boom", boom),),
            store=store,
            run_id="r2",
            tool_allow={"crm:read"},
        )
    with contextlib.suppress(Exception):
        run(
            name="deploy",
            goal="Deploy billing",
            steps=(Step("deploy", tool="deploy", system="crm", access="read", args={"env": []}),),
            tools=(Tool("deploy", deploy),),
            store=store,
            run_id="r3",
            input={
                "env": {"DB_PASSWORD": S["input_env"]},
                "headers": {"Authorization": "SSWS " + S["okta"]},
            },
            tool_allow={"crm:read"},
        )


def _found(text: str, markers: dict[str, str]) -> list[str]:
    return sorted(name for name, marker in markers.items() if marker in text)


def test_no_secret_shows_on_any_surface(tmp_path: Path) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from tests.telemetry_support import provide

    store = str(tmp_path / "s.sqlite")
    seen_gen = provide()
    seen = next(seen_gen)
    try:
        seen.instrument(capture_content=True)
        _seed_every_surface(store)
        # Every attribute of every span and of every span event.
        spans = [
            json.dumps({k: str(v) for k, v in (span.attributes or {}).items()})
            + json.dumps(
                [{k: str(v) for k, v in (event.attributes or {}).items()} for event in span.events]
            )
            for span in seen.spans()
        ]
    finally:
        with contextlib.suppress(StopIteration):
            next(seen_gen)
    assert spans, "content capture recorded nothing"
    surfaces = {"telemetry": " ".join(spans)}
    with serving(store) as base:
        for path in ("/ui", "/ui/runs", "/ui/runs?status=failed"):
            surfaces[path] = page(base + path)
        for run_id in ("r1", "r2", "r3"):
            for name, text in _every_way_out(store, base, run_id).items():
                surfaces[f"{run_id} {name}"] = text
    surfaces["pending_approvals"] = json.dumps(pending_approvals(store, "r1"))

    leaks = {name: _found(text, S) for name, text in surfaces.items() if _found(text, S)}
    assert leaks == {}
    # The list pages did show the run's input and its problem, masked.
    assert "DB_PASSWORD" in surfaces["/ui/runs"]
    # The approval did reach these surfaces.
    assert '"waiting_on"' in surfaces["r1 /runs/{r}"]
    keys = next(step for step in run_report(store, "r1")["steps"] if step["name"] == "keys")
    for name, value in PLAIN.items():
        assert keys["result"][name] == value, name


PAYMENT = {
    "auth_amount": 7777,
    "authorised_amount": 5000,
    "token_address": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
    "token_symbol": "USDC",
    "session_id": "sess-visible-42",
}
PAY_KEY = "LEAK-pay-api-key-913"


def test_a_payment_approval_shows_its_amount_on_every_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PAY_API_KEY", PAY_KEY)
    monkeypatch.setenv("KEEL_SECRET_ENV", "PAY_API_KEY")
    store = str(tmp_path / "s.sqlite")

    def pay(
        to: str,
        auth_amount: int,
        authorised_amount: int,
        token_address: str,
        token_symbol: str,
        session_id: str,
        api_key: str,
    ) -> dict:
        return {"ok": True}

    result = run(
        name="pay",
        goal="g",
        steps=(
            Step(
                "pay",
                tool="pay",
                args={"to": "bob", **PAYMENT, "api_key": PAY_KEY},
                system="bank",
                access="write",
            ),
        ),
        tools=(Tool("pay", pay, approval="rv"),),
        store=store,
        run_id="p1",
        tool_allow={"bank:write"},
    )
    assert result.status == "waiting"
    asked = pending_approvals(store, "p1")
    assert len(asked) == 1
    arguments = asked[0]["arguments"]
    assert {name: arguments[name] for name in PAYMENT} == PAYMENT
    assert arguments["api_key"] != PAY_KEY
    with serving(store) as base:
        surfaces = _every_way_out(store, base, "p1")
    surfaces["pending_approvals"] = json.dumps(asked)

    for name, text in surfaces.items():
        assert PAY_KEY not in text, f"{name} shows the api key"
        if name.endswith(("/trace", "report --json")):
            continue
        for argument, value in PAYMENT.items():
            assert str(value) in text, f"{name} hides {argument}"


# --- Every HTTP route and every CLI command that prints run data ------------------------------
# The routes and commands are found by enumeration: the dashboard's route tables and ``keel``'s
# and ``keel runs``' command tables. A route or command added later fails here until it is run
# below. The tasks fail, check and raise with a text that quotes a secret's name
# (``{'DB_PASSWORD': ...}``), and every command, the ones that only confirm included, is run.

ROUTE_S = {
    "k8s_env": "LEAK1k8senv",
    "ssm": "LEAK2ssmparam",
    "hdr_pairs": "LEAK3hdrpairs",
    "passphrase": "LEAK4passphrase",
    "jwt": "LEAK5jwt",
    "signing_key": "LEAK6signingkey",
    "pem": "LEAK7pemblock",
    "cookie_line": "LEAK8cookieline",
    "input": "LEAK9input",
    "fail_msg": "LEAKAfailmsg",
    "pause": "LEAKBpause",
    "start_fail": "LEAKCstartfail",
    "pair_error": "LEAKDpairerror",
    "pair_check": "LEAKEpaircheck",
    "pair_tick": "LEAKFpairtick",
}

LEAK_TASKS = f"""
from keel import Step, Tool, run

S = {ROUTE_S!r}


def keys():
    return {{
        "env": {{"DB_PASSWORD": S["k8s_env"]}},
        "parameter": {{"Name": "/prod/db/password", "SecretString": S["ssm"]}},
        "headers": {{"X-Api-Key": S["hdr_pairs"]}},
        "passphrase": S["passphrase"],
        "jwt_seen": "eyJhbGciOiJIUzI1NiJ9." + S["jwt"] + ".c2ln",
        "signing_key": S["signing_key"],
        "pem": "-----BEGIN RSA PRIVATE KEY-----\\nMIIB" + S["pem"]
        + "\\n-----END RSA PRIVATE KEY-----",
        "log": "GET / HTTP/1.1\\nCookie: connect.sid=" + S["cookie_line"] + "; lang=en",
    }}


def boom():
    raise RuntimeError("connect failed: db_password=" + S["start_fail"] + " host=db1")


def pair(marker):
    return "deploy failed: " + repr({{"DB_PASSWORD": S[marker]}})


def pair_boom():
    raise RuntimeError(pair("pair_error"))


def verify():
    return [pair("pair_check")]


def _one(call, name, step, tool):
    return run(
        name=name,
        goal="g",
        steps=(step,),
        tools=(tool,),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        tool_allow={{"crm:read"}},
    )


def pairs(call):
    step = Step("boom", tool="pair_boom", system="crm", access="read")
    return _one(call, "pairs", step, Tool("pair_boom", pair_boom))


def checks(call):
    step = Step("verify", tool="verify", system="crm", access="read", check=True)
    return _one(call, "checks", step, Tool("verify", verify))


def leak(call):
    step = Step("keys", tool="keys", system="crm", access="read")
    return _one(call, "leak", step, Tool("keys", keys))


def fails(call):
    step = Step("boom", tool="boom", system="crm", access="read")
    return _one(call, "fails", step, Tool("boom", boom))


def raises(call):
    result = run(
        name="raises",
        goal="g",
        steps=(Step("ok", approval=True),),
        store=call.store,
        run_id=call.run_id,
        input=call.input,
    )
    if result.status == "done":
        # The task's own code fails after the run: ``tick`` prints why.
        raise RuntimeError(pair("pair_tick"))
    return result


TASKS = {{"leak": leak, "fails": fails, "pairs": pairs, "checks": checks, "raises": raises}}
"""

# ``keel`` commands that print no run data: a server, the schema and the Temporal worker.
QUIET_KEEL = {"serve", "migrate", "grants", "temporal"}

# POST routes are decisions and controls: each answers with what it stored or a refusal.
POST_BODY = {"by": "ops", "request": "000000000000", "verdict": "hit", "step": "boom"}


def _route_boom() -> dict:
    raise RuntimeError(f"connect failed: db_password={ROUTE_S['fail_msg']} host=db1")


def _seed_routes(store: str) -> Any:
    import leak_tasks  # type: ignore[import-not-found]

    run(
        name="leak",
        goal="g",
        steps=(Step("keys", tool="keys", system="crm", access="read"), Step("ok", approval=True)),
        tools=(Tool("keys", leak_tasks.keys),),
        store=store,
        run_id="r1",
        input={"db_password": ROUTE_S["input"], "who": "ana"},
        tool_allow={"crm:read"},
    )
    with contextlib.suppress(Exception):
        run(
            name="e",
            goal="g",
            steps=(Step("boom", tool="boom", system="crm", access="read"),),
            tools=(Tool("boom", _route_boom),),
            store=store,
            run_id="r2",
            tool_allow={"crm:read"},
        )
    pause_run(store, "r1", by="ops", note=f"rotate api_key={ROUTE_S['pause']} first")
    return leak_tasks


def _cli_runs(store: str, app: str) -> dict[str, list[list[str]]]:
    """The argv each ``keel runs`` command that prints run data is run with."""

    on = ["--store", store]
    started = ["--app", app, *on]
    by = ["--by", "ops", *on]
    return {
        "list": [["list", *on], ["list", *on, "--json"]],
        "show": [
            ["show", run_id, *on, *extra] for run_id in ("r1", "r2") for extra in ([], ["--json"])
        ],
        "report": [
            ["report", run_id, *on, *extra] for run_id in ("r1", "r2") for extra in ([], ["--json"])
        ],
        "due": [["due", *on]],
        "health": [["health", *on], ["health", *on, "--json"]],
        "start": [
            ["start", "leak", "c1", *started, "--input", json.dumps({"api_key": ROUTE_S["input"]})],
            ["start", "leak", "c2", *started, "--json"],
            ["start", "fails", "c3", *started],
            ["start", "fails", "c4", *started, "--json"],
        ],
        "tick": [["tick", "--app", app, *on], ["tick", "--app", app, *on, "--json"]],
        # The commands that confirm or refuse: each is run, and what it prints is read too.
        "signal": [["signal", "r2", "go", "--payload", "{}", *on]],
        "approve": [["approve", "r1", "ok", *by]],
        "deny": [["deny", "r1", "ok", *by]],
        "retry": [["retry", "r2", "boom", *by]],
        "label": [["label", "r2", "miss", *by]],
        "pause": [["pause", "r2", *by]],
        "resume": [["resume", "r2", *by]],
        "cancel": [["cancel", "r2", *by]],
        "prune": [["prune", "--older-than", "1s", "--dry-run", *on]],
        "release-hold": [["release-hold", "1", *by]],
        "void-charge": [["void-charge", "1", "--by", "ops", "--note", "n", *on]],
    }


def test_every_route_and_command_is_run_or_listed() -> None:
    assert set(runs_cli.COMMANDS) == set(_cli_runs("s", "a:B"))
    assert set(keel_cli.COMMANDS) == {"runs", "traces"} | QUIET_KEEL


def test_no_route_or_command_shows_a_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "leak_tasks.py").write_text(LEAK_TASKS, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "leak_tasks", raising=False)
    store = str(tmp_path / "s.sqlite")
    leak_tasks = _seed_routes(store)
    app = "leak_tasks:TASKS"
    surfaces: dict[str, str] = {}
    # ``keel runs start`` in text: a tool error and a check reason that quote a pair, and a run
    # that waits on an approval and whose task raises one once ``tick`` starts it again.
    for task, run_id in (("pairs", "p1"), ("checks", "p2"), ("raises", "p3")):
        argv = ["start", task, run_id, "--app", app, "--store", store]
        surfaces["keel runs " + " ".join(argv)] = cli(*argv)
    asked = pending_approvals(store, "p3")[0]
    approve(store, "p3", asked["step"], by="ops", request=asked["request"])
    for run_id in ("r1", "r2", "p1", "p2", "p3"):
        surfaces[f"keel traces {run_id}"] = cli(
            "traces", run_id, "--store", store, main=keel_cli.main
        )
    # The read commands are listed before the ones that change r1 and r2, and run in order;
    # the POST routes below change r2 after them.
    for argvs in _cli_runs(store, app).values():
        for argv in argvs:
            surfaces["keel runs " + " ".join(argv)] = cli(*argv)
    with serving(store, leak_tasks.TASKS) as base:
        for path in every_get(("r1", "r2")):
            surfaces[f"GET {path}"] = page(base + path, status=None)
        for task, run_id in (("leak", "h1"), ("fails", "h2")):
            body = {"task": task, "run_id": run_id, "input": {"api_key": ROUTE_S["input"]}}
            surfaces[f"POST /runs {task}"] = page(
                base + "/runs", json.dumps(body).encode(), status=None
            )
        for verb in served._VERBS:
            path = f"/runs/r2/{verb}"
            surfaces[f"POST {path}"] = page(base + path, json.dumps(POST_BODY).encode(), None)

    found = {name: _found(text, ROUTE_S) for name, text in surfaces.items()}
    assert {name: leaked for name, leaked in found.items() if leaked} == {}
    # The surfaces did show the run data, masked.
    assert "/prod/db/password" in surfaces["GET /runs/r1/report"]
    assert "db_password" in surfaces[f"keel runs show r2 --store {store}"]
    assert '"failed"' in surfaces["GET /runs/r2"]
    assert '"outputs"' in surfaces["POST /runs leak"]
    # The texts that quote a secret's name were shown, with their values masked.
    pair_shown = "'DB_PASSWORD': '***'"
    assert pair_shown in surfaces[f"keel runs start checks p2 --app {app} --store {store}"]
    assert pair_shown in surfaces["keel traces p1"]
    assert "raises error" in surfaces[f"keel runs tick --app {app} --store {store}"]


# --- A store URL is printed without its password ------------------------------------------------
# ``redact_dsn`` hides a store password however the URL spells or encodes it: the CLI prints the
# store URL for exactly the URLs the driver cannot read. ``keel serve`` refuses a store it cannot
# read on one line before it listens, and every log path scrubs the URL's pieces.


def _pw() -> str:
    return "Pw" + uuid.uuid4().hex[:12]


@pytest.mark.parametrize(
    "shape",
    [
        "postgresql://app:{pw}@db.example:5432/keel",
        "postgresql:///keel?user=app&password={pw}",
        "postgresql://app@db/keel?PASSWORD={pw}",
        "postgresql://app@db/keel?password%3D{pw}",
        "postgresql://app@db/keel?password%253D{pw}",
        "postgresql://app@db/keel?p%61ssword={pw}",
        "postgresql://db/keel?options=-c%20password%3D{pw}",
        "postgresql://app@db/keel?passwd={pw}",
        "postgresql://app@db/keel?pwd={pw}&sslmode=require",
        "host=db user=app password={pw} dbname=keel",
        "host=db user=app password = {pw} dbname=keel",
        "host=db user=app pwd={pw} dbname=keel",
    ],
)
def test_the_password_is_hidden(shape: str) -> None:
    pw = _pw()

    shown = redact_dsn(shape.format(pw=pw))

    assert pw not in shown
    assert pw[2:] not in shown
    assert "***" in shown


@pytest.mark.parametrize(
    ("dsn", "shown", "hidden"),
    [
        (
            "postgresql://keel:secret@127.0.0.1:5432/db",
            "postgresql://keel:***@127.0.0.1:5432/db",
            "secret",
        ),
        (
            "postgresql://keel:sec/ret@127.0.0.1:5432/db",
            "postgresql://keel:***@127.0.0.1:5432/db",
            "sec/ret",
        ),
        ("postgresql://u:hun@ter2@h/db", "postgresql://u:***@h/db", "ter2"),
        ("postgresql://u:p#w@h/db", "postgresql://u:***@h/db", "p#w"),
        ("password='my pass' host=localhost", "password=*** host=localhost", "my pass"),
        (
            "host=localhost password=hun@ter2 dbname=db",
            "host=localhost password=*** dbname=db",
            "ter2",
        ),
        (
            "postgresql://h/db?password=secret&user=keel",
            "postgresql://h/db?password=***&user=keel",
            "secret",
        ),
        ("postgresql://h/db?password=SEC RET&x=1", "postgresql://h/db?password=***&x=1", "SEC"),
        ("postgresql://h/db?PASSWORD=UPP ERCASE", "postgresql://h/db?PASSWORD=***", "ERCASE"),
        (
            "postgresql://h/db?password=ONE UNO&password=TWO DOS",
            "postgresql://h/db?password=***&password=***",
            "UNO",
        ),
    ],
)
def test_a_dsn_password_is_replaced_by_stars(dsn: str, shown: str, hidden: str) -> None:
    assert redact_dsn(dsn) == shown
    assert hidden not in shown


def test_a_url_with_no_password_is_kept() -> None:
    url = "postgresql://app@db/keel?sslmode=require&application_name=a%20b"

    assert redact_dsn(url) == url


def test_a_store_and_a_ledger_repr_hide_a_dsn_password() -> None:
    store = Store(":memory:")
    ledger = SpendLedger(":memory:")
    try:
        store.path = "postgresql://keel:secret@127.0.0.1:5432/db"
        ledger.path = store.path
        assert "secret" not in repr(store)
        assert "secret" not in repr(ledger)
        assert "***" in repr(store)
    finally:
        store.close()
        ledger.close()


DSN = "postgresql://keel:S3cretPassw0rd@db.internal:5432/keel"

ASKED: list[dict[str, Any]] = [
    {
        "run_id": "r1",
        "step": "review.send",
        "request": "abcabcabcabc",
        "tool": "send",
        "arguments": {"to": "bob"},
        "reads": None,
        "deadline": None,
    }
]


def test_a_store_from_keel_store_is_printed_as_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KEEL_STORE", DSN)
    monkeypatch.setattr(runs_cli, "pending_approvals", lambda *a, **k: ASKED)
    monkeypatch.setattr(runs_cli, "waiting_requests_masked", lambda *a, **k: ASKED)
    flags = argparse.Namespace(store=DSN, schema=None)
    where = runs_cli._where(flags)

    assert where is not None
    assert runs_cli._show_command(where, "r1") == 'keel runs show r1 --store "$KEEL_STORE"'
    assert runs_cli._decide_command(where, "r1", "review.send", "req1") == (
        'keel runs approve r1 review.send --request req1 --by NAME --store "$KEEL_STORE"'
    )
    lines = runs_cli._approver_lines(flags, "r1")
    assert lines[-1].endswith('--store "$KEEL_STORE"') and "S3cret" not in "\n".join(lines)


def test_a_store_given_with_store_is_printed_without_its_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The password is left out, for Postgres to read from ``PGPASSWORD`` or ``~/.pgpass``,
    and the printed lines say so."""

    monkeypatch.setattr(runs_cli, "pending_approvals", lambda *a, **k: ASKED)
    monkeypatch.setattr(runs_cli, "waiting_requests_masked", lambda *a, **k: ASKED)
    where = runs_cli._where(argparse.Namespace(store=DSN, schema="ops"))
    assert where is not None
    assert runs_cli._show_command(where, "r1") == (
        "keel runs show r1 --schema ops --store postgresql://keel@db.internal:5432/keel"
    )
    assert "PGPASSWORD" in where.note
    flags = argparse.Namespace(store=DSN, schema=None)
    for lines in (
        runs_cli._approver_lines(flags, "r1"),
        runs_cli._started_lines(flags, "r1", None),
    ):
        text = "\n".join(lines)
        assert "S3cretPassw0rd" not in text, text
        assert "--store postgresql://keel@db.internal:5432/keel" in text, text
        assert lines[-1] == runs_cli._PASSWORD_LEFT_OUT
    # A store with no password is printed as typed, with nothing under it.
    plain = runs_cli._where(argparse.Namespace(store="runs/s.db", schema=None))
    assert plain is not None and plain.given == "runs/s.db" and plain.note == ""
    # A task's own store with a password, or one whose password cannot be left out, is left
    # for the reader to fill in.
    app = argparse.Namespace(store=DSN, schema=None)
    own = runs_cli._where(argparse.Namespace(store=None, schema=None), app)
    assert own is not None and runs_cli._show_command(own, "r1").endswith("--store STORE")
    given, note = runs_cli._given_store("x", "host=db user=keel password=S3cretPassw0rd")
    assert given == "STORE" and note == ""


def test_keel_runs_show_prints_a_decide_command_that_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = str(tmp_path / "s.sqlite")

    def send(to: str) -> dict[str, bool]:
        return {"ok": True}

    result = run(
        name="pay",
        goal="g",
        steps=(Step("send", tool="send", args={"to": "bob"}, system="bank"),),
        tools=(Tool("send", send, approval="review"),),
        store=store,
        run_id="r1",
        tool_allow={"bank"},
    )
    assert result.status == "waiting"
    monkeypatch.setenv("KEEL_STORE", store)

    (line,) = [
        line for line in cli("show", "r1", "--store", store).splitlines() if "decide with:" in line
    ]
    assert line.endswith('--store "$KEEL_STORE"'), line


def _serve_refused(store: str, *flags: str, cwd: Path | None = None) -> str:
    """``keel serve`` on ``store``: it exits 1 with one line on stderr and never listens."""

    port = _free_port()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "keel",
            "serve",
            *_APP,
            "--store",
            store,
            "--port",
            str(port),
            *flags,
        ],
        capture_output=True,
        timeout=10,
        check=False,
        env=_serve_env(),
        cwd=cwd,
    )
    err = proc.stderr.decode()
    assert proc.returncode == 1, store
    assert err.endswith("\n") and err.count("\n") == 1, err
    assert "Traceback" not in err
    assert b"keel serve http://" not in proc.stdout
    _closed_port(port)
    return err


def _no_piece_of(text: str, hidden: tuple[str, ...], store: str) -> None:
    for secret in hidden:
        for piece in secret.replace("\t", " ").split(" "):
            if len(piece) >= 2:
                assert piece not in text, (store, piece, text)


_BASE = "postgresql://u@127.0.0.1:1/db?"


@pytest.mark.parametrize(
    ("store", "hidden"),
    [
        ("postgresql://u:s3c ret@127.0.0.1:1/db", ("s3c ret",)),
        ("postgresql://u:pa%zzSECRET@127.0.0.1:1/db", ("pa%zzSECRET",)),
        (_BASE + "password=SEC RET", ("SEC RET",)),
        (_BASE + "password=SEC%zz RET", ("SEC%zz RET",)),
        ("postgresql://u:pa@ssSECRET@127.0.0.1:1/db", ("ssSECRET", "pa@ssSECRET")),
        ("postgresql://u:sekret@127.0.0.1:1/x", ("sekret",)),
        ("postgresql://u:sekret@/", ("sekret",)),
        ("postgresql://u:p%40ss@127.0.0.1:1/db", ("p%40ss", "p@ss")),
        (_BASE + "password=sekret", ("sekret",)),
        (_BASE + "sslmode=disable&password=TOP SECRET&x=1", ("TOP SECRET",)),
        (_BASE + "password=AAA BBB CCC", ("AAA BBB CCC",)),
        (_BASE + "password=AAA\tBBB", ("AAA\tBBB",)),
        (_BASE + "password=ONE UNO&password=TWO DOS", ("ONE UNO", "TWO DOS")),
        (_BASE + "PASSWORD=UPP ERCASE", ("UPP ERCASE",)),
        (_BASE + "Password=Mix edCase&x=1", ("Mix edCase",)),
        ("postgresql://u:US ER@127.0.0.1:1/db?password=QU ERY", ("US ER", "QU ERY")),
        (_BASE + "user=u&password=NOU SER", ("NOU SER",)),
    ],
)
def test_a_malformed_postgres_url_is_one_line_and_leaks_nothing(
    store: str, hidden: tuple[str, ...]
) -> None:
    _no_piece_of(_serve_refused(store), hidden, store)
    with pytest.raises(ServeError) as refused:
        DemoService(store).start()
    _no_piece_of(refused.value.message, hidden, store)


def test_a_keyword_dsn_and_a_broken_sqlite_path_exit_before_listen(tmp_path: Path) -> None:
    keyword = "host=127.0.0.1 password=SEC RET dbname=db"
    directory = tmp_path / "not-a-file"
    directory.mkdir()
    for store, needle in (
        (keyword, "keyword DSN"),
        (":memory:", "memory"),
        ("", "required"),
        (str(tmp_path / "missing-parent" / "db.sqlite"), "does not exist"),
        (str(directory), "not a file"),
        ("file:///no/such/parent/db.sqlite", "does not exist"),
    ):
        err = _serve_refused(store, cwd=tmp_path)
        assert needle in err
        assert "SEC RET" not in err
    assert not (tmp_path / keyword).exists()


def test_a_bad_token_fails_before_a_postgres_connect() -> None:
    err = _serve_refused("postgresql://u:pw@127.0.0.1:1/db", "--token", "")

    assert "token is empty" in err
    assert "cannot connect" not in err


def test_scrub_drops_userinfo_pieces_and_query_values(capsys) -> None:
    print_stderr("failed to resolve host ssSECRET", "postgresql://u:pa@ssSECRET@127.0.0.1:1/db")
    resolved = capsys.readouterr().err
    assert resolved.startswith("failed to resolve host ")
    assert "ssSECRET" not in resolved
    print_stderr('unexpected spaces found in "SEC RET"', _BASE + "password=SEC RET")
    quoted = capsys.readouterr().err
    assert quoted.startswith("unexpected spaces found in ")
    assert "SEC" not in quoted and "RET" not in quoted


@pytest.mark.parametrize(
    ("store", "hidden"),
    [
        ("postgresql://u:s3c ret@127.0.0.1:1/db", ("s3c ret",)),
        ("postgresql://u:pa%zzSECRET@127.0.0.1:1/db", ("pa%zzSECRET",)),
        (_BASE + "password=SEC%zzRET", ("SEC%zzRET",)),
        ("postgresql://u:pa@ssSECRET@127.0.0.1:1/db", ("ssSECRET", "pa@ssSECRET")),
    ],
)
def test_an_uncaught_store_error_hides_the_driver_chain(store: str, hidden: tuple) -> None:
    with pytest.raises(ServeError) as refused:
        DemoService(store).start()

    _no_piece_of("".join(traceback.format_exception(refused.value)), hidden, store)
    assert refused.value.__cause__ is None
    assert refused.value.__suppress_context__


def test_the_library_refuses_a_malformed_store_without_logging_it(capsys) -> None:
    service = DemoService("POSTGRESQL://u:s3c ret@127.0.0.1:1/db")
    with pytest.raises(ServeError) as caught:
        service.start()
    assert service.httpd is None
    assert service.store.startswith("postgresql://")
    assert "POSTGRESQL" not in service.store
    assert "s3c ret" not in str(caught.value)
    assert "\n" not in str(caught.value)
    assert "s3c ret" not in capsys.readouterr().err


def test_store_errors_are_scrubbed_on_every_log_path(tmp_path: Path, capsys) -> None:
    url = "postgresql://u:s3c ret@127.0.0.1:1/db"
    message = _connect_message(url, RuntimeError('unexpected spaces found in "s3c ret"'))
    assert "s3c ret" not in message
    assert "\n" not in message
    assert message.startswith("cannot connect to the store postgresql://")
    print_stderr(f'quoted "s3c ret" in {url}', url, one_line=True)
    assert "s3c ret" not in capsys.readouterr().err
    try:
        raise RuntimeError('unexpected spaces found in "s3c ret"')
    except RuntimeError as exc:
        log_internal(exc, url)
    logged = capsys.readouterr().err
    assert "s3c ret" not in logged
    assert "RuntimeError" in logged
    assert "Traceback (most recent call last):" in logged
    service, _base = _start(tmp_path)
    service.store = "postgresql://u:pa%zzSECRET@127.0.0.1:1/db"
    try:
        try:
            raise RuntimeError('invalid percent-encoded token: "pa%zzSECRET"')
        except RuntimeError:
            assert service.httpd is not None
            service.httpd.handle_error(None, ("127.0.0.1", 1))
        err = capsys.readouterr().err
        assert "pa%zzSECRET" not in err
        assert "RuntimeError" in err
        assert "Traceback (most recent call last):" in err
    finally:
        service.stop()
        clear_drain()


# --- Reprs --------------------------------------------------------------------------------------

# A field named like this holds a secret, or something that can print one.
_SECRET_FIELD = re.compile(
    r"(?i)api_?key|secret|passw|credential|auth|bearer|^headers?$|(?:^|_)token$"
)
# A lease's owner token: a random id Keel makes to tell one holder of a row from the next.
# It opens nothing outside the store, and the store shows it in the row it guards.
_OWNER_TOKENS = {
    ("keel.runtime.steps", "_Claimed", "token"),
    ("keel.spend.hold_beat", "Hold", "token"),
    ("keel.store.idempotency", "Claim", "token"),
    ("keel.wrappers.middleware", "_Hold", "token"),
}


def _dataclasses() -> list[type]:
    """Every dataclass in the package. A module whose extra is not installed cannot be read,
    so it is left out here; CI installs every extra, so there it is read."""

    found: list[type] = []
    for info in pkgutil.walk_packages(keel.__path__, "keel."):
        try:
            module = importlib.import_module(info.name)
        except MissingExtra:
            continue
        except ModuleNotFoundError as missing:  # a third-party package an extra installs
            if (missing.name or "keel").split(".")[0] == "keel":
                raise
            continue
        for value in vars(module).values():
            if (
                isinstance(value, type)
                and dataclasses.is_dataclass(value)
                and value.__module__ == module.__name__
            ):
                found.append(value)
    return found


def test_every_dataclass_field_named_like_a_secret_is_left_out_of_repr() -> None:
    classes = _dataclasses()
    assert len(classes) > 20
    named = {
        (cls.__module__, cls.__name__, field.name, field.repr)
        for cls in classes
        for field in dataclasses.fields(cls)
        if _SECRET_FIELD.search(field.name)
    }
    # The walk reads the settings classes and their key fields.
    assert {("App", "credentials"), ("RunConfig", "credentials")} <= {
        (cls, field) for _module, cls, field, _repr in named
    }
    shown = sorted(
        f"{module}.{cls}.{field}"
        for module, cls, field, in_repr in named
        if in_repr and (module, cls, field) not in _OWNER_TOKENS
    )
    assert shown == []


def test_a_provider_client_does_not_print_its_key() -> None:
    key = provider_key()
    client = provider_client({"ANTHROPIC_API_KEY": key, "KEEL_ALLOW_NETWORK": "1"})

    for shown in (repr(client), repr(vars(client)), repr(vars(client._model))):
        assert key not in shown


def test_an_app_does_not_print_what_its_resolver_holds() -> None:
    key = provider_key()

    def vault(tenant: str, system: str, *, token: str) -> str:
        return token

    app = App(
        name="a",
        goal="g",
        steps=(),
        store="unused.sqlite",
        credentials=functools.partial(vault, token=key),
    )

    assert key not in repr(app)


def test_a_registered_secret_typed_as_an_operators_name_is_masked_in_events_and_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from tests.telemetry_support import provide

    from keel import RunSuspended, approve, durable_tool, label, list_runs
    from keel.ops.learning import labels

    secret = "Zq7-hunter-9921x"
    monkeypatch.setenv("DB_PASSWORD", secret)
    monkeypatch.setenv("KEEL_SECRET_ENV", "DB_PASSWORD")
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(lambda: "ok", name="act", system="x", approval="review")

    def go() -> None:
        with keel.wrap_messages(keel.FakeMessages([]), store=store, spend_cap=0.5, run_id="op"):
            tool()

    seen_gen = provide()
    seen = next(seen_gen)
    try:
        seen.instrument()
        with pytest.raises(RunSuspended):
            go()
        (asked,) = pending_approvals(store, "op")
        approve(store, "op", asked["step"], by=f"sam {secret}", request=asked["request"])
        go()
        label(store, "op", "hit", by=f"sam {secret}", note=f"fine {secret}")
        events = [
            (event.name, dict(event.attributes or {}))
            for span in seen.spans()
            for event in span.events
        ]
    finally:
        with contextlib.suppress(StopIteration):
            next(seen_gen)
    by = [said["keel.approval.by"] for name, said in events if name == "keel.approval.approved"]
    assert by and all(secret not in name and name.startswith("sam ") for name in by)
    assert secret not in json.dumps(list_runs(store)) + json.dumps(labels(store, "op"))
    assert list_runs(store)[0]["labels"][0]["verdict"] == "hit"
