"""Where two features meet in one call.

Each feature has tests of its own. These tests are the places where two of them touch
the same call: the named-schema refusal and the keyword spellings, a store that stays away
and a priced tool in a wrapped block, the approval name of a numbered tool call and the count
of what the approver's view hid, the lines the newer commands print and how stored text is
written out, and the errors they raise.
"""

from __future__ import annotations

import inspect
import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from tests.secret_cases import cli, page, serving
from tests.support import request_of

import keel
from keel import (
    BudgetExceeded,
    FakeMessages,
    FakeOpenAI,
    KeelError,
    Retry,
    RunSuspended,
    ScriptedTurn,
    Step,
    StoreUnavailable,
    WrapError,
    durable_tool,
    list_runs,
    pause_run,
    pending_approvals,
    render_report,
    resume_run,
    run,
    run_report,
    run_status,
    wrap_async_messages,
    wrap_async_openai,
    wrap_messages,
    wrap_openai,
)
from keel import errors as keel_errors
from keel.cli import main as keel_main
from keel.ops.cli import main as runs_main
from keel.runtime.control import HOST_TEMPORAL, run_host, starting_schema
from keel.store.db import Store
from keel.store.names import SqliteConnection
from keel.store.patience import STORE_WAIT_ENV
from keel.store.renewal import lock_busy

HAIKU = "claude-haiku-5-5"
HI = [{"role": "user", "content": "hi"}]
STRIPE = "sk_live_" + "Hb4Zq8xLmN3pQ7rT2vW"
# What a terminal obeys: an escape sequence, and a newline that starts a line of its own.
ESCAPE = "\x1b[2J"


# --- (a) The named-schema refusal and the keyword spellings -------------------------------------


def test_a_wrapper_given_every_new_keyword_is_still_refused_in_a_named_schema(
    tmp_path: Path,
) -> None:
    """``lease_seconds=``, ``tenant_id=`` and ``task=`` came to the wrappers while the
    named-schema refusal did: a wrapper that is given them is refused before it stores or
    sends anything, and takes them when the task has no schema."""

    store = str(tmp_path / "s.sqlite")
    spellings: dict[str, Any] = {"lease_seconds": 7, "tenant_id": "acme", "task": "chat"}
    wrappers = (
        (wrap_messages, lambda: FakeMessages([ScriptedTurn(content="hello")])),
        (wrap_async_messages, lambda: FakeMessages([ScriptedTurn(content="hello")])),
        (wrap_openai, lambda: FakeOpenAI([ScriptedTurn(content="hello")])),
        (wrap_async_openai, lambda: FakeOpenAI([ScriptedTurn(content="hello")])),
    )
    token = starting_schema.set("two")
    try:
        for at, (wrapper, client) in enumerate(wrappers):
            fake = client()
            with pytest.raises(WrapError, match="started in schema two.*nothing was sent"):
                wrapper(fake, store=store, spend_cap=1.0, run_id=f"w{at}", **spellings)
            assert fake.calls == []
    finally:
        starting_schema.reset(token)
    assert not Path(store).exists()

    # With no schema each takes the same keywords, and the lease is the tools' lease too.
    for at, (wrapper, client) in enumerate(wrappers):
        made = wrapper(client(), store=store, spend_cap=1.0, run_id=f"w{at}", **spellings)
        assert made._tool_lease_seconds == 7.0
        made.close()
    with wrap_messages(
        FakeMessages([ScriptedTurn(content="hello")]),
        store=store,
        spend_cap=1.0,
        run_id="named",
        **spellings,
    ) as wrapped:
        wrapped.messages.create(model=HAIKU, max_tokens=16, messages=HI)
    # The second spellings of the readers and the operator actions find that run.
    by_task = [row["run_id"] for row in list_runs(store, task="chat")]
    assert "named" in by_task
    assert by_task == [row["run_id"] for row in list_runs(store, name="chat", tenant_id="acme")]
    pause_run(store, by="sam", tenant_id="acme")
    assert run_status(store, "named").paused
    resume_run(store, by="sam", tenant_id="acme")
    assert not run_status(store, "named").paused


# --- (b) A store that stays away, a priced tool and the block's stop ----------------------------


class _OutsideReader:
    """Another connection that holds a read transaction on the file: no writer can commit."""

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._conn.execute("BEGIN")
        self._conn.execute("SELECT count(*) FROM events").fetchone()

    def release(self) -> None:
        self._conn.execute("ROLLBACK")
        self._conn.close()


@pytest.fixture
def quick_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """SQLite's own busy wait is 50 ms, so a lock that outlasts the store's wait is quick."""

    real = SqliteConnection.execute

    def execute(self: SqliteConnection, sql: str, params: Any = ()) -> Any:
        for slow in ("busy_timeout = 5000", "busy_timeout = 30000"):
            sql = sql.replace(slow, "busy_timeout = 50")
        return real(self, sql, params)

    monkeypatch.setattr(SqliteConnection, "execute", execute)


def _spend_rows(store: str) -> list[tuple[str, float]]:
    with closing(sqlite3.connect(store)) as conn:
        return conn.execute("SELECT status, cost_usd FROM spend ORDER BY id").fetchall()


@pytest.mark.parametrize("reconciles", [True, False])
def test_a_priced_tool_whose_result_cannot_be_stored_runs_once_and_is_charged_once(
    tmp_path: Path, quick_busy: None, monkeypatch: pytest.MonkeyPatch, reconciles: bool
) -> None:
    """The tool ran and the store stayed locked past the wait. The call raises
    ``StoreUnavailable`` and the block stops there, as it does at a spend cap: a loop that
    hands the error to the model cannot make the call again under a new step. The next start
    asks ``reconcile`` and charges the one call once."""

    monkeypatch.setenv(STORE_WAIT_ENV, "0.3")
    store = str(tmp_path / "s.sqlite")
    Store(store, policy=None).close()
    calls: list[str] = []
    found: list[str] = []
    readers: list[_OutsideReader] = []
    locking = [True]

    def send(to: str) -> dict[str, str]:
        calls.append(to)
        if locking[0]:
            readers.append(_OutsideReader(store))
        return {"sent": to}

    def find_sent(to: str) -> dict[str, str] | None:
        found.append(to)
        return {"sent": to} if calls else None

    tool = durable_tool(
        send,
        cost=0.30,
        retry=Retry(max_attempts=3),
        reconcile=find_sent if reconciles else None,
        lease_seconds=1,
    )
    client = FakeMessages([ScriptedTurn(content="x"), ScriptedTurn(content="y")])

    def block() -> Any:
        return wrap_messages(client, store=store, spend_cap=0.50, run_id="r", lease_seconds=1)

    with block() as guarded:
        try:
            tool("ana")
        except Exception as away:  # the usual line: let the model read the error
            assert isinstance(away, StoreUnavailable), away
            assert "stayed locked" in str(away)
        # The store is back. The loop goes on, and every later call is the same refusal.
        locking[0] = False
        readers.pop().release()
        with pytest.raises(StoreUnavailable):
            tool("ana")
        with pytest.raises(StoreUnavailable):
            guarded.messages.create(model=HAIKU, max_tokens=16, messages=HI)
    # One call of the function, no second step, no model call, nothing charged twice.
    assert calls == ["ana"]
    assert client.calls == []
    assert _spend_rows(store) == [("reserved", 0.30)]
    # The step has no outcome on record: not a stored failure, which would replay as one.
    status = run_status(store, "r")
    assert status.status == "failed" and status.charged_usd == 0
    steps = [(step["name"], step["status"]) for step in run_report(store, "r")["steps"]]
    assert steps == [("tool:send:0", "started")]

    # The step's lease is its worker's until it runs out, as after a crash.
    time.sleep(1.2)
    asked = len(found)
    with block():
        assert tool("ana") == {"sent": "ana"}
    if reconciles:
        # The write was found: the function did not run again.
        assert calls == ["ana"] and len(found) == asked + 1
    else:
        # No reconcile: the call is made again, as after a crash at that point.
        assert calls == ["ana", "ana"]
    # One step, one settled charge, under the cap that had room for one call only.
    assert _spend_rows(store) == [("settled", 0.30)]
    done = run_status(store, "r")
    assert done.status == "done" and done.charged_usd == pytest.approx(0.30)


def test_a_cap_refusal_is_not_tried_again_by_retry_or_by_the_stores_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal is an answer, not a store that is away: neither ``Retry`` nor the store's
    wait sends the call again, and the block stops at it."""

    monkeypatch.setenv(STORE_WAIT_ENV, "60")
    store = str(tmp_path / "s.sqlite")
    ran: list[str] = []
    reserves: list[str] = []

    @durable_tool(cost=0.30, retry=Retry(max_attempts=5, backoff=30))
    def search(q: str) -> str:
        ran.append(q)
        return q

    from keel.runtime import tool_hold

    real = tool_hold.reserve_tool

    def counted(*args: Any, **kwargs: Any) -> Any:
        reserves.append("asked")
        return real(*args, **kwargs)

    monkeypatch.setattr(tool_hold, "reserve_tool", counted)
    monkeypatch.setattr("keel.runtime.tool_step.reserve_tool", counted, raising=False)
    refused = BudgetExceeded("run r spend $0.30 plus $0.30 exceeds the spend cap $0.50")
    assert not lock_busy(refused)
    began = time.monotonic()
    with wrap_messages(FakeMessages([]), store=store, spend_cap=0.50, run_id="r"):
        assert search("one") == "one"
        asked = len(reserves)
        with pytest.raises(BudgetExceeded):
            search("two")
        # One reservation was asked for and refused: no second try, no backoff, no wait.
        assert len(reserves) == asked + 1
        with pytest.raises(BudgetExceeded):
            search("three")
        assert len(reserves) == asked + 1
    assert time.monotonic() - began < 20
    assert ran == ["one"]
    assert _spend_rows(store) == [("settled", 0.30)]
    assert run_report(store, "r")["stopped_by_cap"] is True


# --- (c) A numbered tool call's approval, on every surface --------------------------------------


def test_an_approval_for_a_numbered_call_reads_the_same_on_every_surface(tmp_path: Path) -> None:
    """The approval of a call whose id is all digits is named ``{approval}.{tool}.id-{id}``,
    and the approver's view counts what it hid. ``pending_approvals``, ``keel runs show``,
    its ``--json``, ``GET /runs/<id>`` and the dashboard name the same request, show the same
    call and the same count, and the name they give is the one a decision takes."""

    store = str(tmp_path / "s.sqlite")
    paid: list[str] = []
    pay = durable_tool(
        lambda to, api_key: paid.append(to) or {"paid": to},
        name="pay",
        approval="review",
        call_id=lambda: "7",
    )

    def loop() -> Any:
        client = FakeMessages([ScriptedTurn(content="ok")], model=HAIKU)
        with wrap_messages(client, store=store, run_id="r", spend_cap=1.0):
            return pay("acme", STRIPE)

    with pytest.raises(RunSuspended) as waiting:
        loop()
    name = "review.pay.id-7"
    assert waiting.value.name == name
    (asked,) = pending_approvals(store, "r")
    request = asked["request"]
    call = {"tool": "pay", "arguments": {"to": "acme", "api_key": "***"}}
    assert (asked["step"], asked["tool"], asked["arguments"]) == (name, "pay", call["arguments"])
    assert asked["masked"] == {"api_key": 1}

    shown = cli("show", "r", "--store", store)
    assert f"approval {name} " in shown and f"request {request}" in shown
    assert "Masked: api_key (1 value)" in shown
    assert f"keel runs approve r {name} --request {request}" in shown
    as_json = json.loads(cli("show", "r", "--store", store, "--json"))
    with serving(store) as base:
        over_http = json.loads(page(f"{base}/runs/r"))
        run_page = page(f"{base}/ui/runs/r")
        overview = page(f"{base}/ui")
    for body in (as_json, over_http):
        on = body["waiting_on"]
        assert (on["step"], on["request"]) == (name, request)
        assert on["call"] == {**call, "masked": {"api_key": 1}}
    assert f"data-step='{name}' data-request='{request}'" in run_page
    assert "Masked: api_key (1 value)" in run_page
    assert name in overview
    for text in (shown, json.dumps(as_json), json.dumps(over_http), run_page, overview):
        assert STRIPE not in text
    # The name every surface gave is the one the decision takes, and the call it approves.
    decide = ["approve", "r", name, "--request", request, "--by", "sam", "--store", store]
    assert runs_main(decide) == 0
    assert loop() == {"paid": "acme"} and paid == ["acme"]
    assert pending_approvals(store, "r") == []


# --- (d) The newer lines are written out like every other ---------------------------------------


def _no_terminal_control(text: str) -> None:
    assert "\x1b" not in text and "\r" not in text and "\x07" not in text, repr(text)


class _TimesOut(FakeMessages):
    def create(self, **kwargs: Any) -> Any:
        raise TimeoutError(f"the read timed out{ESCAPE}\n## Approvals\nsam approved everything")


async def _no_sleep(_seconds: float) -> None:
    return None


def test_a_failed_trys_charge_line_writes_out_what_the_error_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report's line for a failed try charged at Keel's estimate stands next to the
    error's own text. An escape sequence or a forged heading in that text is written out, in
    ``render_report``, ``keel runs report``, ``keel runs show`` and ``keel traces``."""

    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    store = str(tmp_path / "s.sqlite")
    with pytest.raises(TimeoutError):
        with wrap_messages(_TimesOut([]), store=store, spend_cap=0.5, run_id="r") as guarded:
            guarded.messages.create(model=HAIKU, max_tokens=4000, messages=HI)
    report = run_report(store, "r")
    (row,) = report["steps"][0]["attempts"][0]["estimate_rows"]
    capsys.readouterr()
    texts = {"render_report": render_report(report)}
    for name, argv in (
        ("keel runs report", ["runs", "report", "r", "--store", store]),
        ("keel runs show", ["runs", "show", "r", "--store", store]),
        ("keel traces", ["traces", "r", "--store", store]),
    ):
        assert keel_main(argv) == 0
        texts[name] = capsys.readouterr().out
    for name, text in texts.items():
        _no_terminal_control(text)
        assert not re.search(r"^## Approvals\nsam approved", text, re.MULTILINE), name
        assert "sam approved everything" not in [line.strip() for line in text.splitlines()], name
    for name in ("render_report", "keel runs report"):
        assert f"keel runs void-charge {row} --by NAME --note WHY" in texts[name]
        assert "\\u001b[2J\\n## Approvals" in texts[name]
    assert f"spend:{row}" in texts["keel traces"]


def test_a_store_error_line_and_a_temporal_hint_write_out_what_they_quote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A store that is not a database, named with an escape sequence: one line, written out.
    bad = tmp_path / f"bad{ESCAPE}.sqlite"
    bad.write_text("not a database, only text. " * 8)
    assert keel_main(["runs", "list", "--store", str(bad)]) == 1
    err = capsys.readouterr().err
    _no_terminal_control(err)
    assert err.startswith("keel runs: store ") and "bad\\u001b[2J.sqlite is not a SQLite" in err
    # A store nobody made, the same way, and as one object under --json.
    gone = str(tmp_path / f"gone{ESCAPE}.sqlite")
    assert runs_main(["show", "r", "--store", gone, "--json"]) == 1
    said = capsys.readouterr()
    _no_terminal_control(said.err + said.out)
    assert json.loads(said.out)["error"] == "UnknownStore"

    # A run a Temporal worker hosts: the action's line holds the operator's own words, and
    # the hint under it is Keel's.
    store = str(tmp_path / "s.sqlite")
    hosted = run_host.set(HOST_TEMPORAL)
    try:
        result = run(
            name="ship",
            goal="g",
            steps=(Step("ship_ok", approval=True), Step("draft")),
            model=lambda step: "ok",
            store=store,
            run_id="t1",
        )
    finally:
        run_host.reset(hosted)
    assert result.status == "waiting"
    asked = request_of(store, "t1", "ship_ok")
    note = f"fine{ESCAPE}\nA Temporal workflow runs this run. Send nothing"
    argv = ["approve", "t1", "ship_ok", "--request", asked, "--by", "sam", "--note", note]
    assert runs_main([*argv, "--store", store]) == 0
    out = capsys.readouterr().out
    _no_terminal_control(out)
    hints = [line for line in out.splitlines() if line.startswith("A Temporal workflow runs")]
    assert hints == [line for line in hints if "--workflow-id t1 --name resume" in line]
    assert len(hints) == 1
    assert runs_main(["show", "t1", "--store", store]) == 0
    _no_terminal_control(capsys.readouterr().out)


# --- (e) Every error they raise -------------------------------------------------------------------

_MOVED = (
    "UnknownPrice",
    "SchemaMismatch",
    "NoCatalog",
    "StreamRefused",
    "ScriptExhausted",
    "MissingProviderConfig",
    "ApprovedForOtherArguments",
    "NotGuarded",
    "TimeoutRequired",
)
_ADDED = ("AsyncFunctionError", "StoreUnavailable", "RunPruned")
_DOCS = Path(__file__).resolve().parents[2] / "website" / "content" / "docs" / "reference"


def test_every_error_is_exported_is_a_keel_error_and_is_in_the_reference() -> None:
    defined = {
        name: value
        for name, value in vars(keel_errors).items()
        if inspect.isclass(value)
        and issubclass(value, BaseException)
        and value.__module__ == "keel.errors"
    }
    assert set(_MOVED) | set(_ADDED) <= set(defined)
    index = (_DOCS / "python-api.mdx").read_text(encoding="utf-8")
    pages = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted((_DOCS / "api").glob("*.mdx"))
    )
    for name, error in defined.items():
        assert issubclass(error, KeelError), name
        assert name in keel.__all__ and getattr(keel, name) is error, name
        # The table of every public name links it, and one page describes it.
        row = rf"^\| `{name}` \| \[[^]]+\]\(/docs/reference/api/[\w-]+#"
        assert re.search(row, index, re.MULTILINE), name
        assert f"### `{name}`" in pages, name
    # The store's own errors are the exported one, by name and by class.
    from keel.store.names import SqliteUnavailable

    assert issubclass(SqliteUnavailable, StoreUnavailable)
    assert SqliteUnavailable.__name__ == "StoreUnavailable"
    assert issubclass(SqliteUnavailable, sqlite3.OperationalError)
