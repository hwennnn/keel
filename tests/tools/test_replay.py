"""Replaying a stored run: errors, scratch stores, the corpus and live replay."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import pydantic
import pytest
from pydantic_core import PydanticCustomError
from tests.data.replay_corpus import CASES, LAZY, Case
from tests.fake_systems import FakeChat
from tests.support import at_catalog, empty_store, store_case, store_rows

import keel
from keel import (
    BudgetExceeded,
    Policy,
    ReplayResult,
    Step,
    StepInput,
    Tool,
    durable_tool,
    label,
    labels,
    list_runs,
    recording,
    replay,
    run,
    run_report,
    run_status,
    wrap_messages,
)
from keel.errors import ReplayedError, ReplayMissing, StepMismatch, UnknownRun
from keel.llm.fake import FakeMessages, ScriptedTurn
from keel.llm.types import Completion, CompletionRequest, ToolCall
from keel.ops.readmodel import all_run_ids
from keel.ops.report import render_report
from keel.runtime.model_step import RunCrash, _crash_at
from keel.runtime.stored_errors import error_fields, exception_type, rebuild
from keel.spend.ledger import SpendLedger
from keel.spend.pricing import cost_usd
from keel.store.catalog import SchemaMismatch
from keel.store.db import Store
from keel.store.migrate import main as migrate_main
from keel.store.probe import PROBE_HEAD
from keel.store.readonly import open_readonly
from postgres_dsn import require_postgres

_STEPS = (
    Step("read_hire", tool="read_hire", system="hr", access="read"),
    Step("notify", tool="notify", system="chat"),
)


def _tools(chat: FakeChat, field: str = "mgr") -> tuple[Tool, ...]:
    def read_hire(input: dict) -> dict:
        return {"name": input["name"], "manager": "m-9"}

    def notify(prior: dict) -> dict:
        return chat.send(prior["read_hire"].get(field, "nobody"), "Welcome!")

    return (Tool("read_hire", read_hire), Tool("notify", notify))


def _three_runs(tmp_path: Path) -> str:
    store = str(tmp_path / "run.sqlite")
    for run_id, tenant, name in (
        ("sam", "example-co", "onboard"),
        ("ada", "example-co", "onboard"),
        ("kim", "other-co", "offboard"),
    ):
        run(
            name=name,
            goal="Onboard the new hire",
            steps=_STEPS,
            tools=_tools(FakeChat(tmp_path / "chat.json")),
            store=store,
            run_id=run_id,
            tool_allow={"hr:read", "chat"},
            tenant_id=tenant,
            input={"name": run_id},
        )
    label(store, "sam", "miss", by="hr-lead", step="notify", note="went to nobody")
    label(store, "ada", "hit", by="hr-lead")
    return store


def test_list_runs_recording_and_labels_read_the_stored_runs(tmp_path: Path) -> None:
    for name in ("Recording", "ReplayMissing", "labels", "list_runs", "recording"):
        assert name in keel.__all__
        assert getattr(keel, name) is not None
    store = _three_runs(tmp_path)
    rows = {row["run_id"]: row for row in list_runs(store)}
    assert set(rows) == {"sam", "ada", "kim"}
    assert (rows["kim"]["name"], rows["kim"]["tenant_id"]) == ("offboard", "other-co")
    assert rows["sam"]["status"] == "done"
    assert [(item["step"], item["verdict"]) for item in rows["sam"]["labels"]] == [
        ("notify", "miss")
    ]
    assert rows["kim"]["labels"] == []

    def ids(**filters) -> list[str]:
        return sorted(row["run_id"] for row in list_runs(store, **filters))

    assert ids(tenant_id="example-co") == ["ada", "sam"]
    assert ids(name="offboard") == ["kim"]
    # ``task=`` is the wrappers' and the CLI's word for the same filter.
    assert ids(task="offboard") == ids(task="offboard", name="offboard") == ["kim"]
    with pytest.raises(ValueError, match="name= or task=, not both"):
        list_runs(store, name="offboard", task="onboard")
    assert ids(label="miss") == ["sam"]
    assert ids(tenant_id="other-co", label="miss") == []
    with pytest.raises(ValueError, match="hit or miss"):
        list_runs(store, label="bad")
    miss = list_runs(store, label="miss")[0]["run_id"]
    assert recording(store, miss).outputs["read_hire"] == {"name": "sam", "manager": "m-9"}
    assert labels(store, miss)[0]["note"] == "went to nobody"
    with pytest.raises(FileNotFoundError):
        list_runs(str(tmp_path / "nope.sqlite"))


def test_a_replay_runs_live_only_the_steps_the_run_never_saw(tmp_path: Path) -> None:
    store = _three_runs(tmp_path)

    def again(live, scratch: str):
        chat = FakeChat(tmp_path / f"{scratch}-chat.json")
        result = replay(
            store,
            "sam",
            name="onboard",
            goal="Onboard the new hire",
            steps=(*_STEPS, Step("confirm", tool="confirm", system="chat", access="read")),
            tools=(
                *_tools(chat, "manager"),
                Tool("confirm", lambda prior: {"sent_to": prior["notify"]["to"]}),
            ),
            into=str(tmp_path / f"{scratch}.sqlite"),
            live=live,
            tool_allow={"hr:read", "chat"},
        )
        return result, chat

    result, chat = again("unrecorded", "replay")
    assert result.status == "done"
    assert result.outputs["confirm"] == {"sent_to": "nobody"}
    assert chat.messages() == []
    with pytest.raises(keel.ReplayMissing, match="confirm"):
        again((), "strict")


DATA = Path(__file__).parents[1] / "data"


def _class(path: str) -> type:
    module, _, qualname = path.partition(":")
    found: Any = importlib.import_module(module)
    for part in qualname.split("."):
        found = getattr(found, part)
    assert isinstance(found, type)
    return found


def _stored(exc: BaseException) -> dict[str, Any]:
    saved: dict[str, Any] = json.loads(json.dumps(error_fields(exc)))
    return saved


def _again(exc: BaseException) -> BaseException:
    return rebuild(_stored(exc))


def _close(*errors: BaseException) -> None:
    """Close an error that holds a file, as urllib's HTTPError does: Python 3.14 warns if not."""

    for exc in errors:
        with contextlib.suppress(Exception):
            getattr(exc, "close", lambda: None)()


@pytest.fixture(scope="module")
def lazy_path() -> Any:
    sys.path.insert(0, str(DATA))
    try:
        yield
    finally:
        sys.path.remove(str(DATA))
        for name in [m for m in sys.modules if m.startswith("replay_lazypkg")]:
            del sys.modules[name]


@pytest.mark.parametrize("case", CASES, ids=[case.label for case in CASES])
def test_each_error_is_as_the_corpus_says_and_replays_as_it_was_raised(case: Case) -> None:
    live = case.make()
    if case.text is not None:
        assert str(live) == case.text
    if case.shown is not None:
        assert repr(live) == case.shown
    got = _again(live)
    assert (str(got), repr(got)) == (str(live), repr(live))
    for path in case.catches:
        assert isinstance(live, _class(path)), path
        assert isinstance(got, _class(path)), path
    _close(live, got)


def test_each_error_replays_as_it_was_raised_in_a_fresh_process(lazy_path: None) -> None:
    assert len(CASES) >= 35
    assert len({case.label for case in CASES}) == len(CASES)
    cases = [(case.make(), case) for case in CASES]
    pairs = [[_stored(live), list(case.catches)] for live, case in cases]
    lazy = []
    for module, name, args, text, shown in LAZY:
        live = getattr(importlib.import_module(module), name)(*args)
        assert (str(live), repr(live)) == (text, shown)
        lazy.append(live)
        pairs.append([_stored(live), ["builtins:Exception"]])
    src = str(Path(keel.__file__).resolve().parent.parent)
    done = subprocess.run(
        [sys.executable, str(DATA / "replay_fresh.py")],
        input=json.dumps(pairs),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([src, str(DATA)])},
        timeout=120,
        check=True,
    )
    results = json.loads(done.stdout)
    for (live, case), got in zip(cases, results, strict=False):
        assert (got["text"], got["shown"]) == (str(live), repr(live)), case.label
        assert all(got["caught"]), (case.label, got["mro"])
    for live, got in zip(lazy, results[len(cases) :], strict=True):
        # The class is not loaded, and the replay does not import it to load it. It is a
        # ReplayedError with the live error's text, so the resume matches the live run.
        assert not got["lazy_loaded"]
        assert "keel.errors:ReplayedError" in got["mro"]
        assert (got["text"], got["shown"]) == (str(live), repr(live))
        assert got["caught"] == [True]
    _close(*(live for live, _ in cases))


def test_a_replay_never_runs_a_loaded_packages_getattr(lazy_path: None) -> None:
    errors = importlib.import_module("replay_lazypkg.errors")
    saved = _stored(errors.NotFound("bucket gs://b/x not found"))
    package = importlib.import_module("replay_lazypkg")
    del sys.modules["replay_lazypkg.errors"]
    vars(package).pop("errors", None)
    package.LOOKED_UP.clear()
    # The class named through the package, so a ``getattr`` walk would ask its ``__getattr__``.
    saved.update(error_module="replay_lazypkg", error_qualname="errors.NotFound")
    got = rebuild(saved)
    assert package.LOOKED_UP == []
    assert str(got) == "404 bucket gs://b/x not found"


SUBCLASSED: list[str] = []


class Hooked(Exception):
    def __init_subclass__(cls, **kwargs: Any) -> None:
        SUBCLASSED.append(cls.__name__)
        super().__init_subclass__(**kwargs)

    def __init__(self, code: int) -> None:  # a constructor the stored args cannot call
        super().__init__(f"code {code}")
        self.code = code

    def __str__(self) -> str:
        return f"hooked {self.code}"


def test_a_replay_never_runs_a_loaded_classs_init_subclass() -> None:
    live = Hooked(7)
    saved = _stored(live)
    SUBCLASSED.clear()
    got = rebuild(saved)
    assert SUBCLASSED == []
    assert (str(got), repr(got)) == (str(live), repr(live))
    assert isinstance(got, Exception)


TOKEN = "tok_1N3xyzQ8"


class CardError(Exception):
    """Shaped like ``stripe.error.CardError``: a message and a code."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message, code)
        self.code = code

    def __str__(self) -> str:
        return str(self.args[0])


class Crash(BaseException):
    """The worker dies here: nothing after it runs."""


def _expire_leases(store: str) -> None:
    """The dead worker's leases run out, as they would a lease later."""

    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("UPDATE spend SET lease_expires_at = ? WHERE status = 'reserved'", (1.0,))
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE status = 'in_progress'",
            ("1970-01-01T00:00:00+00:00",),
        )


_READ = ("returncode", "output", "stderr", "timeout", "pos")
# The fields and ``args`` the errors below keep.
_KEPT = ("errno", "filename", "strerror", "tenant", "used", "code", "param", "http_status")


def _seen(exc: BaseException) -> tuple[Any, ...]:
    """What the loop reads from the error, the way callers read these errors."""

    read: dict[str, Any] = {}
    # A UnicodeDecodeError's ``reason`` and ``start`` come from its bytes argument, and bytes
    # are not JSON, so a replay does not keep them; its text is pinned.
    for name in _READ:
        if not isinstance(getattr(exc, name, b""), bytes):
            read[name] = getattr(exc, name)
    if isinstance(exc, (OSError, CardError, QuotaError, StripeLikeError)):
        read["args"] = exc.args
        read.update((name, getattr(exc, name)) for name in _KEPT if hasattr(exc, name))
    if isinstance(getattr(exc, "status_code", None), int):
        read["status"] = exc.status_code  # type: ignore[attr-defined]
    if isinstance(exc, BaseExceptionGroup):
        read["members"] = [(type(item).__name__, str(item)) for item in exc.exceptions]
    if exc.__cause__ is not None:
        read["cause"] = (type(exc.__cause__).__name__, repr(exc.__cause__))
    return (type(exc).__module__, type(exc).__qualname__, str(exc), repr(exc), read)


_ARGS = {"order_id": "A-1", "amount_cents": "ten", "to": "acct-9"}


def _agent_loop(
    store: str,
    tool: Any,
    caught: type[BaseException],
    seen: list[Any],
    crash: bool,
    name: str = "refund",
    args: dict[str, str] = _ARGS,
) -> list[str]:
    """The docs' loop: each tool error goes back to the model as a ``tool_result``; ``notify``
    dies when ``crash`` is set, as a worker that crashed there."""

    turns = [
        ScriptedTurn(content="calling", tool_calls=(ToolCall("tu_1", name, json.dumps(args)),)),
        ScriptedTurn(
            content="telling them", tool_calls=(ToolCall("tu_2", "notify", '{"text": "failed"}'),)
        ),
        ScriptedTurn(content="done"),
    ]
    sent: list[str] = []

    def notify(text: str) -> str:
        if crash:
            raise Crash
        sent.append(text)
        return "sent"

    with wrap_messages(FakeMessages(turns), store=store, spend_cap=1.0, run_id="r") as wrapped:
        tools = {
            name: durable_tool(tool, name=name, store=store, run_id="r"),
            "notify": durable_tool(notify, name="notify", store=store, run_id="r"),
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
        while True:
            reply = wrapped.messages.create(
                model="claude-haiku-4-5", max_tokens=100, messages=messages
            )
            messages.append({"role": "assistant", "content": [vars(b) for b in reply.content]})
            uses = [b for b in reply.content if b.type == "tool_use"]
            if not uses:
                return sent
            results = []
            for use in uses:
                try:
                    out = tools[use.name](**use.input)
                except caught as exc:
                    seen.append(_seen(exc))
                    # The text the model reads names the class, the message and the status.
                    out = f"{type(exc).__name__}: {exc} {seen[-1][4].get('status', '')}"
                results.append({"type": "tool_result", "tool_use_id": use.id, "content": out})
            messages.append({"role": "user", "content": results})


def _crash_and_resume(store: str, tool: Any, caught: type[BaseException], **loop) -> list[Any]:
    live: list[Any] = []
    with pytest.raises(Crash):
        _agent_loop(store, tool, caught, live, True, **loop)
    _expire_leases(store)
    for name in [m for m in sys.modules if m.startswith("replay_lazypkg.")]:
        del sys.modules[name]  # the resume runs in a fresh process
    replayed: list[Any] = []
    # The resumed worker: the turns and the failed call replay, ``notify`` runs now. A replay
    # whose error text differs sends the model another request: ``StepMismatch``.
    try:
        sent = _agent_loop(store, tool, caught, replayed, False, **loop)
    except StepMismatch as exc:  # pragma: no cover - the failure this guards against
        pytest.fail(f"the resume was refused: {exc}")
    assert sent == ["failed"]
    assert len(live) == 1
    assert replayed == live
    return live


def test_a_tool_error_replays_as_raised_and_the_loop_resumes_after_a_crash(
    tmp_path: Path,
) -> None:
    def charge(card: str) -> str:
        raise CardError(f"No such token: '{card}'", "resource_missing")

    store = empty_store(tmp_path / "keel.sqlite")
    live = _crash_and_resume(store, charge, CardError, name="charge", args={"card": TOKEN})
    assert [(item[1], item[2]) for item in live] == [("CardError", f"No such token: '{TOKEN}'")]

    # The store keeps the text as raised; every way out masks the token for display.
    with Store(store, policy=None) as db:
        raw = [row["result"] for row in db.fetchall("SELECT result FROM idempotency")]
    assert any(TOKEN in str(row) for row in raw)
    report = run_report(store, "r")
    charged = next(s for s in report["steps"] if s["name"] == "tool:charge:0")
    assert [a["message"] for a in charged["attempts"]] == ["No such token: '***'"]
    # The model's own tool call names the card under ``card``: no secret name, no credential
    # shape, so the report shows it. The error text the tool raised is what got masked.
    assert "No such token: '***'" in render_report(report)
    assert f"No such token: '{TOKEN}'" not in render_report(report)


def test_the_replayed_error_has_the_live_type_message_and_arguments(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    texts = [
        f"No such token: '{TOKEN}'",
        "Pass: 3, Fail: 2",
        "invalid signature: 9f8e7d",
        "auth: denied",
        "DB_PASSWORD=hunter2 refused",
        "expired jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc",
        "x" * 5000,
    ]
    for at, text in enumerate(texts):

        def fails(n: int, said: str = text) -> None:
            raise CardError(said, "code-7")

        caught = []
        # A new wrapper each time, as a restarted process makes: the second call replays.
        for _ in range(2):
            tool = durable_tool(fails, name=f"fails{at}", store=store, run_id="r2")
            with pytest.raises(CardError) as raised:
                tool(1)
            caught.append((type(raised.value), str(raised.value), raised.value.args))
        assert caught[0] == caught[1], text


# A replay once built the error again as ``cls(*args)``. ``filename`` is not in
# an ``OSError``'s ``args``, and a class whose constructor takes other arguments than it keeps
# raised ``TypeError``, so the docs' loop stopped with ``StepMismatch`` on every resume. The
# replay makes the instance with ``cls.__new__``, sets the stored ``args``, ``OSError`` fields
# and attributes, and pins its ``str()`` to the stored text when it still differs.


class QuotaError(Exception):
    """A constructor that takes keyword-only arguments and keeps a formatted message."""

    def __init__(self, *, tenant: str, used: int) -> None:
        super().__init__(f"tenant {tenant} used {used} of its quota")
        self.tenant = tenant
        self.used = used


class StripeLikeError(Exception):
    """Shaped like ``stripe.error.StripeError``: ``args`` holds the message, ``str()`` reads
    ``_message`` and the request id from the headers."""

    def __init__(
        self,
        message: str | None = None,
        http_body: str | None = None,
        http_status: int | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self._message = message
        self.http_body = http_body
        self.http_status = http_status
        self.json_body = json_body
        self.headers = headers or {}
        self.code = code
        self.request_id = self.headers.get("request-id")

    def __str__(self) -> str:
        said = self._message or "<empty message>"
        return f"Request {self.request_id}: {said}" if self.request_id else said


class StripeLikeCardError(StripeLikeError):
    def __init__(self, message: str, param: str, code: str, **more: Any) -> None:
        super().__init__(message, code=code, **more)
        self.param = param


class Refund(pydantic.BaseModel):
    order_id: str
    to: str

    @pydantic.field_validator("to")
    @classmethod
    def allowed(cls, value: str) -> str:
        raise PydanticCustomError("recipient_blocked", "recipient {to} is blocked", {"to": value})


def _missing_file(**_: Any) -> str:
    with open("/no/such/dir/in.csv") as handle:
        return handle.read()


def _quota(**_: Any) -> str:
    raise QuotaError(tenant="north", used=120)


def _card(**_: Any) -> str:
    raise StripeLikeCardError(
        "Your card was declined.",
        "card",
        "card_declined",
        http_status=402,
        json_body={"error": {"code": "card_declined"}},
        headers={"request-id": "req_8Xk2PQ9"},
    )


def _custom_validation(**args: Any) -> str:
    Refund.model_validate(args)
    return "ok"


def _lazy_google_style(**args: Any) -> str:
    # Its replay rebuilt the text from ``.message`` and changed it, so the model saw other
    # text on resume and the run was refused.
    errors = importlib.import_module("replay_lazypkg.errors")
    raise errors.NotFound(f"bucket gs://exports/{args['order_id']} not found")


def _key_error(**_: Any) -> str:
    return {"a": 1}["missing"]  # type: ignore[return-value]


def _json_error(**_: Any) -> str:
    return str(json.loads("{bad"))


def _unicode_error(**_: Any) -> str:
    return b"\xff\xfe".decode("utf-8")


def _called_process_bytes(**_: Any) -> str:
    code = "import sys; sys.stdout.write('half'); sys.stderr.write('boom'); sys.exit(3)"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    return "ok"


def _timeout(**_: Any) -> str:
    raise subprocess.TimeoutExpired(["sleep", "5"], 0.2, output=b"partial", stderr=b"late")


def _caused(**_: Any) -> str:
    try:
        {}["region"]
    except KeyError as exc:
        raise ValueError("bad region") from exc
    return "ok"


def _task_group(**_: Any) -> str:
    async def main() -> None:
        async def lookup() -> None:
            raise LookupError("no order A-1")

        async with asyncio.TaskGroup() as group:
            group.create_task(lookup())

    asyncio.run(main())
    return "ok"


def _http_status(**_: Any) -> str:
    request = httpx.Request("GET", "https://shop.example.com/orders/A-1")
    response = httpx.Response(
        404, request=request, headers={"Retry-After": "7"}, json={"error": "no order"}
    )
    response.raise_for_status()
    return "ok"


def _pydantic(**args: Any) -> str:
    class Order(pydantic.BaseModel):
        order_id: str
        amount_cents: int

    return str(Order.model_validate(args))


def _sdk_http() -> Any:
    try:
        import httpx2

        return httpx2
    except ImportError:
        return httpx


def _anthropic(**_: Any) -> str:
    anthropic = pytest.importorskip("anthropic")
    http = _sdk_http()
    body = {"type": "error", "error": {"type": "not_found_error", "message": "model: x"}}
    response = http.Response(
        404, request=http.Request("POST", "https://api.anthropic.com/v1/messages"), json=body
    )
    raise anthropic.NotFoundError("Error code: 404 - model: x", response=response, body=body)


def _openai(**_: Any) -> str:
    openai = pytest.importorskip("openai")
    http = _sdk_http()
    response = http.Response(
        400, request=http.Request("POST", "https://api.openai.com/v1/chat/completions")
    )
    raise openai.BadRequestError(
        "Error code: 400", response=response, body={"message": "bad", "code": "invalid"}
    )


# The tool and the class the loop catches. A pydantic ValidationError cannot be made without
# its line errors: it replays as a ReplayedError that is a ValueError, with the live text.
_FAILS: dict[str, tuple[Any, Any]] = {
    "file-not-found": (_missing_file, FileNotFoundError),
    "keyword-only-init": (_quota, QuotaError),
    "stripe-style": (_card, StripeLikeCardError),
    "custom-validation": (_custom_validation, ValueError),
    "lazy-google-style": (_lazy_google_style, Exception),
    "key": (_key_error, KeyError),
    "json": (_json_error, json.JSONDecodeError),
    "unicode": (_unicode_error, UnicodeDecodeError),
    "called-process-bytes": (_called_process_bytes, subprocess.CalledProcessError),
    "timeout": (_timeout, subprocess.TimeoutExpired),
    "cause": (_caused, ValueError),
    "task-group": (_task_group, ExceptionGroup),
    "http-status": (_http_status, httpx.HTTPStatusError),
    "pydantic": (_pydantic, ValueError),
    "anthropic": (_anthropic, "anthropic:NotFoundError"),
    "openai": (_openai, "openai:BadRequestError"),
}


@pytest.mark.parametrize("name", list(_FAILS))
def test_the_live_error_replays_and_the_loop_resumes_after_a_crash(
    tmp_path: Path, name: str, lazy_path: None
) -> None:
    tool, caught = _FAILS[name]
    if isinstance(caught, str):
        module, _, attr = caught.partition(":")
        caught = getattr(pytest.importorskip(module), attr)
    _crash_and_resume(empty_store(tmp_path / "keel.sqlite"), tool, caught)


def test_json_attributes_and_one_cause_come_back_and_bytes_do_not() -> None:
    try:
        _called_process_bytes()
    except subprocess.CalledProcessError as exc:
        live = exc
    again = _again(live)
    assert isinstance(again, subprocess.CalledProcessError)
    assert again.returncode == 3 and (str(again), repr(again)) == (str(live), repr(live))
    assert "stderr" not in vars(again) and "output" not in vars(again)

    try:
        _caused()
    except ValueError as exc:
        chained = exc
    again = _again(chained)
    assert isinstance(again.__cause__, KeyError)
    assert repr(again.__cause__) == "KeyError('region')"
    assert again.__suppress_context__


class _Unmakeable(ValueError):
    """A class whose ``__new__`` needs keyword arguments and that refuses subclasses."""

    def __new__(cls, *, code: int, text: str) -> _Unmakeable:
        return super().__new__(cls, code, text)

    def __init__(self, *, code: int, text: str) -> None:
        super().__init__(code, text)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("final")

    def __str__(self) -> str:
        return f"[{self.args[0]}] {self.args[1]}"


def test_replayed_error_is_the_last_resort_and_keeps_the_nearest_base() -> None:
    live = _Unmakeable(code=7, text="card declined")
    again = _again(live)
    assert isinstance(again, ReplayedError)
    assert isinstance(again, ValueError)
    assert not isinstance(again, RuntimeError)
    assert (str(again), repr(again)) == (str(live), repr(live))
    assert type(again).__name__ == "_Unmakeable"
    assert (again.type_name, again.message) == ("_Unmakeable", "[7] card declined")

    saved = _stored(ValueError("x"))
    saved.update(error_module="no_such_pkg_keel.errors", error_qualname="Gone", error_mro=[])
    gone = rebuild(saved)
    assert isinstance(gone, ReplayedError) and isinstance(gone, Exception)
    assert (str(gone), repr(gone), gone.type_name) == ("x", "ValueError('x')", "ValueError")

    try:
        Refund(order_id="A-1", to="acct-9")
    except pydantic.ValidationError as exc:
        invalid = exc
    again = _again(invalid)
    assert isinstance(again, ValueError) and isinstance(again, ReplayedError)
    assert (str(again), repr(again)) == (str(invalid), repr(invalid))


def test_an_error_whose_class_is_gone_replays_as_replayed_error(tmp_path: Path) -> None:
    store = empty_store(tmp_path / "keel.sqlite")
    with pytest.raises(QuotaError):
        durable_tool(_quota, name="quota", store=store, run_id="r10")()
    with Store(store, policy=None) as db, db.transaction() as conn:
        for row in conn.execute("SELECT key, result FROM idempotency").fetchall():
            if row["result"] and "QuotaError" in row["result"]:
                stored = json.loads(row["result"])
                stored["error_module"] = "gone_module_r10"
                conn.execute(
                    "UPDATE idempotency SET result = ? WHERE key = ?",
                    (json.dumps(stored), row["key"]),
                )
    with pytest.raises(ReplayedError) as raised:
        durable_tool(_quota, name="quota", store=store, run_id="r10")()
    # The live text and repr, the live class's name, and no base the live class did not have.
    assert not isinstance(raised.value, RuntimeError)
    assert type(raised.value).__name__ == "QuotaError"
    assert raised.value.type_name == "QuotaError"
    assert raised.value.module == "gone_module_r10"
    assert str(raised.value) == "tenant north used 120 of its quota"
    assert repr(raised.value) == "QuotaError('tenant north used 120 of its quota')"


class RefundRefused(Exception):
    pass


def _tampered(module: str, qualname: str = "RefundRefused", base: str = "Exception") -> dict:
    saved = _stored(RefundRefused("refund of A-1 refused"))
    saved["error_module"] = module
    saved["error_qualname"] = qualname
    saved["error_mro"] = [[module, qualname], ["builtins", base]]
    return saved


@pytest.mark.parametrize(
    ("module", "qualname", "base"),
    [
        # A submodule of a package that is loaded, as any process that imports an SDK has it.
        ("unittest.__main__", "RefundRefused", "Exception"),
        ("json.tool", "JSONDecodeError", "Exception"),
        ("this", "Nope", "Exception"),
        ("keel_replay_probe_mod", "ProbeError", "LookupError"),
    ],
)
def test_a_row_naming_a_module_that_is_not_imported_imports_nothing(
    tmp_path: Path,
    module: str,
    qualname: str,
    base: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json as loaded  # noqa: F401
    import unittest  # noqa: F401

    marker = tmp_path / "imported.txt"
    (tmp_path / "keel_replay_probe_mod.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n"
        "class ProbeError(LookupError):\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module, raising=False)

    assert exception_type(module, qualname) is None
    got = rebuild(_tampered(module, qualname, base))

    assert module not in sys.modules
    assert not marker.exists()
    assert "Zen of Python" not in capsys.readouterr().out
    assert isinstance(got, ReplayedError) and isinstance(got, getattr(builtins, base))
    assert str(got) == "refund of A-1 refused"


def test_a_resume_with_a_tampered_row_does_not_run_code_from_the_working_directory(
    tmp_path: Path,
) -> None:
    """The review's proof, in a fresh process: a ``test_marker.py`` in the working directory
    that writes a file when imported, and a row naming ``unittest.__main__``."""

    marker = tmp_path / "marker.txt"
    (tmp_path / "test_marker.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n", encoding="utf-8"
    )
    script = (
        "import json, sys, unittest\n"
        "from keel.runtime.stored_errors import rebuild\n"
        "got = rebuild(json.loads(sys.stdin.read()))\n"
        "print(json.dumps([type(got).__name__, str(got), 'unittest.__main__' in sys.modules]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(_tampered("unittest.__main__")),
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            "PYTHONPATH": str(Path(keel.__file__).resolve().parent.parent),
            "PATH": "/usr/bin:/bin",
        },
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["RefundRefused", "refund of A-1 refused", False]
    assert not marker.exists()


_NOTIFY = (Step("notify", tool="notify", system="chat"),)


def _notify_replay(tmp_path: Path, source: str, live, into: str, sent: list[str]):
    def notify() -> dict:
        sent.append("live")
        return {"sent": "live"}

    return replay(
        source,
        "onboard-1",
        steps=_NOTIFY,
        tools=(Tool("notify", notify),),
        into=str(tmp_path / into),
        live=live,
        name="onboard",
        goal="Onboard Sam Lee",
        tool_allow={"chat"},
    )


def test_a_tool_name_passed_as_one_string_is_refused(tmp_path: Path) -> None:
    source = str(tmp_path / "run.sqlite")
    run(
        name="onboard",
        goal="Onboard Sam Lee",
        steps=_NOTIFY,
        tools=(Tool("notify", lambda: {"sent": "recorded"}),),
        store=source,
        run_id="onboard-1",
        tool_allow={"chat"},
    )
    sent: list[str] = []

    with pytest.raises(TypeError, match=r'live=\["notify"\]'):
        _notify_replay(tmp_path, source, "notify", "replay.sqlite", sent)
    assert sent == []
    assert not (tmp_path / "replay.sqlite").exists()

    # A list of names, and the word ``unrecorded``, are accepted.
    listed = _notify_replay(tmp_path, source, ["notify"], "replay.sqlite", sent)
    assert listed.outputs["notify"] == {"sent": "live"}
    assert sent == ["live"]
    unrecorded = _notify_replay(tmp_path, source, "unrecorded", "unrecorded.sqlite", sent)
    assert unrecorded.outputs["notify"] == {"sent": "recorded"}
    assert sent == ["live"]


MODEL = "claude-haiku-5-5"


def _steps(prompt: str = "Say hi.") -> tuple[Step, ...]:
    return (
        Step("read", tool="read", system="hr", access="read"),
        Step("welcome", prompt=prompt),
        Step("send", tool="send", system="chat"),
    )


class _Systems:
    """The HR and chat systems, counting every call."""

    def __init__(self) -> None:
        self.reads = 0
        self.sent: list[str] = []

    def tools(self) -> tuple[Tool, ...]:
        def read() -> dict:
            self.reads += 1
            return {"name": "Sam"}

        def send(prior: dict) -> dict:
            self.sent.append(prior["welcome"]["text"])
            return {"sent": prior["welcome"]["text"]}

        return (Tool("read", read), Tool("send", send))


def _record(store: str, run_id: str, systems: _Systems | None = None, **kwargs) -> None:
    kwargs.setdefault("steps", _steps())
    kwargs.setdefault("model", lambda step: "old welcome")
    kwargs.setdefault("call_cost", 0.01)
    result = run(
        name="welcome",
        goal="Welcome the hire",
        tools=(systems or _Systems()).tools(),
        store=store,
        run_id=run_id,
        tool_allow={"hr", "chat"},
        input={"hire": "h-1"},
        **kwargs,
    )
    assert result.status == "done"


def _replay(
    store: str, run_id: str, into: str, systems: _Systems | None = None, **kwargs
) -> ReplayResult:
    kwargs.setdefault("steps", _steps("Say hi and use the name."))
    return replay(
        store,
        run_id,
        name="welcome",
        goal="Welcome the hire",
        tools=(systems or _Systems()).tools(),
        into=into,
        tool_allow={"hr", "chat"},
        **kwargs,
    )


class _Client:
    def __init__(self, model: str = MODEL) -> None:
        self.model = model
        self.requests: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        return Completion(content="new welcome", input_tokens=1000, output_tokens=1000)


def _source_and_scratch(tmp_path: Path, backends: str) -> tuple[str, str, str, str]:
    """A store that holds the recorded run, another store to replay into, and a replay id."""

    source, scratch = backends.split("->")
    store, run_id = store_case(tmp_path, source, "recorded")
    into, replay_id = store_case(tmp_path, scratch, "replayed")
    return store, run_id, into, replay_id


_STORES = ["sqlite->sqlite", "postgres->sqlite", "sqlite->postgres"]


def _two(tmp_path: Path) -> tuple[str, str]:
    return str(tmp_path / "run.sqlite"), str(tmp_path / "scratch.sqlite")


@pytest.mark.parametrize("backends", _STORES)
def test_a_live_model_step_is_called_with_the_new_prompt_on_what_the_run_saw(
    tmp_path: Path, backends: str
) -> None:
    store, run_id, into, replay_id = _source_and_scratch(tmp_path, backends)
    real, scratch = _Systems(), _Systems()
    _record(store, run_id, real)
    seen: list[StepInput] = []

    def new_model(step: StepInput) -> str:
        seen.append(step)
        return f"Hi {step.prior['read']['name']}!"

    result = _replay(
        store, run_id, into, scratch, live=["welcome"], model=new_model, replay_id=replay_id
    )

    assert isinstance(result, ReplayResult)
    assert (result.run_id, result.status, result.live) == (replay_id, "done", ("welcome",))
    assert result.outputs["welcome"] == {"text": "Hi Sam!"}
    assert result.recorded["welcome"] == {"text": "old welcome"}
    # The model got the new prompt, and the recorded hire and input.
    assert [(s.step, s.prompt) for s in seen] == [("welcome", "Say hi and use the name.")]
    assert dict(seen[0].prior) == {"read": {"name": "Sam"}}
    assert dict(seen[0].input) == {"hire": "h-1"}
    # No tool ran: the read and the send played back, so no system was touched.
    assert (scratch.reads, scratch.sent) == (0, [])
    assert result.outputs["send"] == result.recorded["send"] == {"sent": "old welcome"}
    assert (real.reads, real.sent) == (1, ["old welcome"])


@pytest.mark.parametrize("backends", _STORES)
def test_the_charge_lands_in_the_scratch_store_and_never_in_the_source(
    tmp_path: Path, backends: str
) -> None:
    store, run_id, into, replay_id = _source_and_scratch(tmp_path, backends)
    _record(store, run_id, spend_cap=0.25)
    before = run_status(store, run_id)
    client = _Client()

    result = _replay(store, run_id, into, live=["welcome"], model=client, replay_id=replay_id)

    price = cost_usd(MODEL, 1000, 1000)
    assert len(client.requests) == 1
    assert result.charged_usd == pytest.approx(price)
    replayed = run_status(into, result.run_id)
    assert replayed.settled_usd == pytest.approx(price)
    assert replayed.reserved == 0
    # The replay is capped by the recorded run's cap.
    assert replayed.spend_cap == 0.25
    assert run_status(store, run_id) == before
    assert run_status(store, result.run_id).status is None
    step = next(s for s in run_report(into, result.run_id)["steps"] if s["name"] == "welcome")
    assert step["model"] == MODEL


def test_a_step_after_a_live_one_sees_the_new_reply(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    steps = (
        Step("read", tool="read", system="hr", access="read"),
        Step("welcome"),
        Step("subject"),
        Step("send", tool="send", system="chat"),
    )
    _record(store, "r", steps=steps, model=lambda step: f"old {step.step}")
    scratch = _Systems()
    seen: dict[str, dict] = {}

    def new_model(step: StepInput) -> str:
        seen[step.step] = dict(step.prior)
        return f"new {step.step}"

    live = {"steps": steps, "model": new_model}
    result = _replay(store, "r", into, scratch, live=["welcome", "send"], **live)

    # ``subject`` is not live, so it plays back, and the live send reads the new welcome.
    assert result.outputs["subject"] == {"text": "old subject"}
    assert scratch.sent == ["new welcome"]
    assert result.live == ("welcome", "send")

    again = _replay(store, "r", into, live=["welcome", "subject"], replay_id="r.both", **live)
    assert seen["subject"]["welcome"] == {"text": "new welcome"}
    assert again.outputs["subject"] == {"text": "new subject"}
    # The send played back, so the scratch chat was not written to.
    assert again.outputs["send"] == {"sent": "old welcome"}


def test_unrecorded_takes_a_model_and_calls_it_only_for_steps_the_run_never_recorded(
    tmp_path: Path,
) -> None:
    store, into = _two(tmp_path)
    _record(store, "r")
    steps = (*_steps(), Step("follow_up", prompt="Ask how day one went."))
    asked: list[str] = []

    def new_model(step: StepInput) -> str:
        asked.append(step.step)
        return "How was day one?"

    scratch = _Systems()
    result = _replay(store, "r", into, scratch, steps=steps, live="unrecorded", model=new_model)

    assert asked == ["follow_up"]
    assert result.outputs["welcome"] == {"text": "old welcome"}
    assert result.outputs["follow_up"] == {"text": "How was day one?"}
    assert result.live == ("follow_up",)
    assert "follow_up" not in result.recorded
    assert (scratch.reads, scratch.sent) == (0, [])
    with pytest.raises(ReplayMissing, match="model step follow_up has no recorded reply"):
        _replay(store, "r", into, steps=steps, live="unrecorded", replay_id="r.2")


def test_a_live_step_uses_its_own_model(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    _record(store, "r")
    steps = (_steps()[0], Step("welcome", model="candidate"), _steps()[2])
    candidate = _Client("claude-opus-5-5")

    result = _replay(
        store, "r", into, steps=steps, live=["welcome"], models={"candidate": candidate}
    )

    assert result.outputs["welcome"] == {"text": "new welcome"}
    assert result.charged_usd == pytest.approx(cost_usd("claude-opus-5-5", 1000, 1000))
    step = next(s for s in run_report(into, "r.replay")["steps"] if s["name"] == "welcome")
    assert step["model"] == "candidate"


def test_a_recorded_step_plays_back_free_under_any_cap(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    steps = (Step("a"), Step("b"), Step("c"))
    run(name="t", goal="g", steps=steps, store=store, run_id="r", model=lambda s: f"old {s.step}")
    called: list[str] = []

    result = replay(
        store,
        "r",
        name="t",
        goal="g",
        # A recorded step keeps its own model in the step list and still is not called.
        steps=(Step("a", model=lambda s: called.append("a") or "x"), Step("b"), Step("c")),
        into=into,
        spend_cap=0.0001,
        call_cost=0.01,
    )

    assert result.status == "done"
    assert called == []
    assert result.live == ()
    assert result.charged_usd == 0.0
    assert result.outputs == result.recorded
    models = [step["model"] for step in run_report(into, "r.replay")["steps"]]
    assert models == ["recorded", "recorded", "recorded"]


def test_the_replay_cap_refuses_a_live_call_before_it_is_sent(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    _record(store, "r", spend_cap=0.02)
    # At $15 and $75 per million tokens, its reservation is over the cap.
    client = _Client("claude-opus-4-1")

    with pytest.raises(BudgetExceeded):
        _replay(store, "r", into, live=["welcome"], model=client)
    assert client.requests == []

    raised = _replay(
        store, "r", into, live=["welcome"], model=client, spend_cap=5.0, replay_id="r.2"
    )
    assert raised.status == "done"
    assert run_status(into, "r.2").spend_cap == 5.0

    # A run recorded with no cap is replayed under the default cap.
    _record(store, "n", spend_cap=None)
    result = _replay(store, "n", into, live=["welcome"], model=lambda s: "new")
    assert run_status(into, result.run_id).spend_cap == 1.0


def test_the_account_cap_of_a_replay_counts_the_scratch_store_only(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    # The run's own store has already been charged more than the replay's account cap.
    for n in range(3):
        _record(store, f"r{n}", call_cost=0.05)
    live = {"live": ["welcome"], "model": lambda s: "new", "call_cost": 0.05, "account_cap": 0.08}

    first = _replay(store, "r0", into, **live)
    assert first.charged_usd == pytest.approx(0.05)
    # The second replay into the same scratch store would pass its account cap.
    with pytest.raises(BudgetExceeded, match="account_cap"):
        _replay(store, "r1", into, **live)

    other = str(tmp_path / "other.sqlite")
    # A writer policy runs on a migrated catalog.
    Store(other, policy=None).close()
    with pytest.raises(ValueError, match="would be charged there and not in"):
        _replay(
            store,
            "r2",
            other,
            live=["welcome"],
            model=lambda s: "new",
            policy=Policy(spend_cap=1.0, ledger=store),
        )
    assert run_status(other, "r2.replay").status is None
    assert run_status(store, "r2.replay").status is None


def test_live_must_name_a_tool_or_a_model_step_that_has_a_model(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    _record(store, "r")

    with pytest.raises(ValueError, match="neither a tool that was passed nor a model step: draft"):
        _replay(store, "r", into, live=["draft"], model=lambda s: "new")
    with pytest.raises(ValueError, match="live names the model step welcome, so pass model="):
        _replay(store, "r", into, live=["welcome"])
    assert not Path(into).exists()


def test_a_when_is_asked_again_on_the_replays_outputs(tmp_path: Path) -> None:
    store, into = _two(tmp_path)

    def steps(threshold: int) -> tuple[Step, ...]:
        return (
            Step("read", tool="read", system="hr", access="read"),
            Step("welcome", when=lambda prior: len(prior["read"]["name"]) > threshold),
            Step("send", tool="send", system="chat", when=lambda prior: "welcome" in prior),
        )

    _record(store, "r", steps=steps(10))
    statuses = {step["name"]: step["status"] for step in run_report(store, "r")["steps"]}
    assert statuses == {"read": "done", "welcome": "skipped", "send": "skipped"}

    scratch = _Systems()
    result = _replay(
        store, "r", into, scratch, steps=steps(1), live="unrecorded", model=lambda s: "Hi Sam"
    )

    assert result.recorded == {"read": {"name": "Sam"}}
    assert result.live == ("welcome", "send")
    assert scratch.sent == ["Hi Sam"]


def test_a_replay_that_crashed_is_run_again_under_a_new_id(tmp_path: Path) -> None:
    store, into = _two(tmp_path)
    _record(store, "r")
    before = run_status(store, "r")
    live = {"live": ["welcome"], "model": lambda s: "new", "call_cost": 0.01}

    with pytest.raises(RunCrash), _crash_at("after_settle", "welcome"):
        _replay(store, "r", into, **live)
    with pytest.raises(ValueError, match="already has rows"):
        _replay(store, "r", into, **live)
    result = _replay(store, "r", into, replay_id="r.again", **live)

    assert result.outputs["welcome"] == {"text": "new"}
    assert result.charged_usd == pytest.approx(0.01)
    assert run_status(store, "r") == before
    ledger = SpendLedger(store)
    try:
        assert {row.run_id for row in ledger.rows("r")} == {"r"}
        assert ledger.rows("r.replay") == ledger.rows("r.again") == []
    finally:
        ledger.close()


_PROBE = """
import sys
import threading

from keel import FakeLLM, ScriptedTurn, Step, replay, run

store, into = sys.argv[1], sys.argv[2]
steps = (Step("a"),)
run(name="t", goal="g", steps=steps, store=store, run_id="r", model=FakeLLM([ScriptedTurn("old")]))
replay(store, "r", name="t", goal="g", steps=steps, into=into)
print(getattr(threading.Thread.__init__, "_keel_thread_hook", False))
"""


def test_playing_a_model_step_back_leaves_threading_alone(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_PROBE), *_two(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False"


# A second store in one database is a second schema, which only Postgres has.
POSTGRES = pytest.mark.parametrize("backend", ["postgres"])
_OWN = "replay into another store, not the run's own"


def _scratch(store: str, run_id: str, into: str, client: _Client, **kwargs) -> ReplayResult:
    kwargs.setdefault("replay_id", f"{run_id}.replay")
    return _replay(store, run_id, into, live=["welcome"], model=client, **kwargs)


def _rows(store: str, run_id: str, **layout) -> tuple[list[str], list[tuple]]:
    """Every idempotency key and spend row ``run_id`` and its replay hold in ``store``."""

    head = f"{run_id}%"
    with Store(store, policy=None, **layout) as db:
        keys = db.fetchall("SELECT key FROM idempotency WHERE key LIKE ? ORDER BY key", (head,))
        spend = db.fetchall(
            "SELECT run_id, step_key, status, cost_usd FROM spend WHERE run_id LIKE ? ORDER BY id",
            (head,),
        )
    return [str(row["key"]) for row in keys], [
        (row["run_id"], row["step_key"], row["status"], row["cost_usd"]) for row in spend
    ]


def _another_spelling(url: str) -> str:
    """The same Postgres database under a URL that differs as text."""

    parts = urlsplit(url)
    host = parts.hostname or ""
    swapped = {"localhost": "127.0.0.1", "127.0.0.1": "localhost"}.get(host)
    if swapped is not None:
        parts = parts._replace(netloc=parts.netloc.replace(host, swapped, 1))
    query = "&".join(item for item in (parts.query, "application_name=keel-replay") if item)
    return urlunsplit(parts._replace(query=query))


def _layout(word: str) -> dict[str, str]:
    return {"schema": f"{word}_{uuid.uuid4().hex[:8]}"}


def test_a_connection_passed_to_replay_is_refused(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "recorded")
    _record(store, run_id)
    before = _rows(store, run_id)
    into = str(tmp_path / "scratch.sqlite")
    client = _Client()
    if backend == "postgres":
        import psycopg

        connection = lambda: psycopg.connect(store, autocommit=True)  # noqa: E731
    else:
        connection = lambda: sqlite3.connect(store, check_same_thread=False)  # noqa: E731

    with pytest.raises(TypeError, match="connection"):
        _scratch(store, run_id, into, client, connection=connection)

    assert client.requests == []
    assert _rows(store, run_id) == before
    assert not Path(into).exists()


def test_the_runs_own_store_under_another_name_is_refused(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "recorded")
    _record(store, run_id)
    before = _rows(store, run_id)
    if backend == "postgres":
        spellings = [_another_spelling(store)]
    else:
        # A hard link, and a symlink from another folder.
        os.link(store, tmp_path / "linked.sqlite")
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "elsewhere" / "scratch.sqlite").symlink_to(store)
        spellings = [
            str(tmp_path / "linked.sqlite"),
            str(tmp_path / "elsewhere" / "scratch.sqlite"),
        ]
    client = _Client()

    for into in spellings:
        with pytest.raises(ValueError, match=_OWN):
            _scratch(store, run_id, into, client)

    assert client.requests == []
    assert _rows(store, run_id) == before


def test_a_refused_replay_leaves_an_old_catalog_as_it_was(
    tmp_path: Path, layout: tuple[str, str | None]
) -> None:
    store, schema = layout
    _record(store, "r", schema=schema)
    at_catalog(store, schema, 1, 18)
    before = store_rows(store, schema)
    if schema is not None:
        into = _another_spelling(store)
    else:
        into = str(tmp_path / "linked.sqlite")
        os.link(store, into)

    # The recording's catalog is checked first: a pre-release store is not read at all.
    with pytest.raises(SchemaMismatch, match="this Keel opens only catalog"):
        _scratch(store, "r", into, _Client(), schema=schema, into_schema=schema)

    assert store_rows(store, schema) == before


@POSTGRES
def test_another_schema_in_the_same_database_is_another_store(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "recorded")
    layout = _layout("recorded")
    _record(store, run_id, **layout)
    before = run_status(store, run_id, **layout)

    result = _scratch(store, run_id, store, _Client(), **layout)

    price = cost_usd(MODEL, 1000, 1000)
    assert result.outputs["welcome"] == {"text": "new welcome"}
    assert result.charged_usd == pytest.approx(price)
    # The replay ran in the database's default layout; the recorded layout is untouched.
    assert run_status(store, result.run_id).settled_usd == pytest.approx(price)
    assert run_status(store, run_id, **layout) == before
    assert run_status(store, result.run_id, **layout).status is None


@POSTGRES
def test_into_a_schema_naming_the_runs_own_tables_is_refused(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "recorded")
    layout = _layout("recorded")
    _record(store, run_id, **layout)
    before = _rows(store, run_id, **layout)
    client = _Client()

    with pytest.raises(ValueError, match=_OWN):
        _scratch(store, run_id, store, client, **layout, into_schema=layout["schema"])

    assert client.requests == []
    assert _rows(store, run_id, **layout) == before


@POSTGRES
def test_into_a_scratch_schema_in_the_same_database_is_allowed(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "recorded")
    _record(store, run_id)
    before = _rows(store, run_id)
    scratch = _layout("scratch")

    result = _scratch(store, run_id, store, _Client(), into_schema=scratch["schema"])

    price = cost_usd(MODEL, 1000, 1000)
    assert result.outputs["welcome"] == {"text": "new welcome"}
    assert run_status(store, result.run_id, **scratch).settled_usd == pytest.approx(price)
    assert _rows(store, run_id) == before


def test_a_copy_of_the_runs_file_is_another_store(tmp_path: Path) -> None:
    store = str(tmp_path / "recorded.sqlite")
    _record(store, "r")
    before = _rows(store, "r")
    copy = str(tmp_path / "copy.sqlite")
    shutil.copyfile(store, copy)

    result = _scratch(store, "r", copy, _Client())

    assert result.status == "done"
    assert run_status(copy, "r.replay").settled_usd > 0
    assert _rows(store, "r") == before


@pytest.mark.parametrize("ledger", ["the scratch store spelled another way", "another store"])
def test_a_policy_ledger_must_name_the_scratch_store(
    tmp_path: Path, backend: str, ledger: str
) -> None:
    if ledger.startswith("the scratch") and backend == "sqlite":
        pytest.skip("only a Postgres URL can name one database another way")
    store = str(tmp_path / "recorded.sqlite")
    _record(store, "r")
    into, run_id = store_case(tmp_path, backend, "scratch")
    elsewhere = str(tmp_path / "ledger.sqlite")
    # A writer policy runs on a migrated catalog.
    Store(into, policy=None).close()
    Store(elsewhere, policy=None).close()
    named = _another_spelling(into) if ledger.startswith("the scratch") else elsewhere
    policy = Policy(spend_cap=1.0, ledger=named, tools=frozenset({"hr", "chat"}))
    client = _Client()

    if named == elsewhere:
        with pytest.raises(ValueError, match="policy.ledger is"):
            _scratch(store, "r", into, client, replay_id=run_id, policy=policy)
        assert client.requests == []
        assert run_status(into, run_id).status is None
        return
    result = _scratch(store, "r", into, client, replay_id=run_id, policy=policy)
    price = cost_usd(MODEL, 1000, 1000)
    assert result.charged_usd == pytest.approx(price)
    assert run_status(into, run_id).settled_usd == pytest.approx(price)


_PASSWORD = "replay-role-test"


def _as(dsn: str, *, user: str | None = None, database: str) -> str:
    """``dsn`` with another database, and another user when ``user`` is given."""

    parts = urlsplit(dsn)
    netloc = parts.netloc
    if user is not None:
        host = parts.hostname or "127.0.0.1"
        netloc = f"{user}:{_PASSWORD}@{host}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, f"/{database}", parts.query, ""))


@pytest.fixture
def two_roles() -> Iterator[tuple[str, str]]:
    """One database reached as its owning login role and as the admin role.

    Only the admin may read ``pg_control_system()`` there, as on a hardened server.
    """

    psycopg = pytest.importorskip("psycopg")
    admin_dsn = require_postgres()
    name = f"keel_rr_{uuid.uuid4().hex[:10]}"
    admin = psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2)
    admin.execute(f"CREATE ROLE \"{name}\" LOGIN PASSWORD '{_PASSWORD}'")
    admin.execute(f'CREATE DATABASE "{name}" OWNER "{name}"')
    as_admin = _as(admin_dsn, database=name)
    try:
        with psycopg.connect(as_admin, autocommit=True, connect_timeout=2) as conn:
            conn.execute("REVOKE EXECUTE ON FUNCTION pg_control_system() FROM public")
        yield _as(admin_dsn, user=name, database=name), as_admin
    finally:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (name,),
        )
        admin.execute(f'DROP DATABASE "{name}"')
        admin.execute(f'DROP ROLE "{name}"')
        admin.close()


def test_one_database_reached_through_two_roles_is_refused(two_roles: tuple[str, str]) -> None:
    as_owner, as_admin = two_roles
    _record(as_owner, "r")
    before = _rows(as_owner, "r")
    client = _Client()

    with pytest.raises(ValueError, match=_OWN):
        _scratch(as_owner, "r", as_admin, client)

    assert client.requests == []
    assert _rows(as_owner, "r") == before


def test_a_probe_row_left_behind_shows_in_no_reader(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "recorded")
    _record(store, run_id)
    # As a replay that died between writing its probe row and deleting it leaves it.
    key = f"{PROBE_HEAD}{uuid.uuid4().hex}"
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute(
            "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'probe', 'completed', NULL, ?)",
            (key, db.clock().isoformat()),
        )

    runs = {row["run_id"] for row in list_runs(store)}
    with open_readonly(store) as reader:
        shown = set(all_run_ids(reader))
    assert run_id in runs and run_id in shown
    assert not [name for name in runs | shown if name.startswith(PROBE_HEAD)]
    with pytest.raises(UnknownRun):
        run_report(store, key)
    assert run_status(store, key).status is None
    migrate_main(["migrate", "--store", store, "--mode", "verify"])
