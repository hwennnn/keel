"""A forked child never reuses its parent's store, ledger or held work."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread

import pytest
from tests.support import store_case

from keel import App, Step, run_status
from keel.llm.factory import live_complete
from keel.llm.types import Completion
from keel.store.db import Store

needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

# Shared by the scripts. ``snapshot`` is what a run's rows look like to the parent, leases left
# out, since the parent's own renewals move them. ``in_child`` reports an error the child raised
# and ends it; in the parent it raises the error again.
_PRELUDE = """
import os, signal, sys, threading
from keel.store.db import Store

PARENT = os.getpid()

def in_child(exc, text):
    if os.getpid() == PARENT:
        raise exc
    print("child:", text, flush=True)
    os._exit(0)

def exec_nothing():
    os.execvp("/nonexistent/keel-test-binary", ["keel-test-binary"])

def exec_nothing_or_hang():
    def hung(*_):
        print("child: hung", flush=True)
        os._exit(1)
    signal.signal(signal.SIGALRM, hung)
    signal.alarm(10)
    exec_nothing()

class ChildFailed(Exception):
    pass

def snapshot(store, run_id):
    db = Store(store, policy=None)
    try:
        reads = [
            ("SELECT id, status, cost_usd, step_key, owner_token, late_billed FROM spend "
             "WHERE run_id = ? ORDER BY id", (run_id,)),
            ("SELECT key, token, status, result FROM idempotency WHERE key LIKE ? ORDER BY key",
             (run_id + ":%",)),
            ("SELECT event_id, field, value FROM events WHERE entity = ? ORDER BY seq",
             (run_id,)),
            ("SELECT span_id, status, detail FROM spans WHERE trace_id = ? ORDER BY span_id",
             (run_id,)),
            ("SELECT owner, fence FROM run_fence WHERE run_id = ?", (run_id,)),
        ]
        return [
            [tuple(row[i] for i in range(len(row))) for row in db.fetchall(sql, params)]
            for sql, params in reads
        ]
    finally:
        db.close()
"""


def _run_script(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    code = _PRELUDE + textwrap.dedent(script)
    return subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


_TOOL_SCRIPT = """
import asyncio
from types import SimpleNamespace
from keel import Retry, durable_tool, wrap_messages
from keel.spend.ledger import SpendLedger

STORE, RUN, KIND, RETRY = sys.argv[1:5]
client = SimpleNamespace()
client.messages = client
with wrap_messages(client, store=STORE, spend_cap=5.0, run_id=RUN):
    pass
seen = {}

def fork_and_exec():
    seen["before"] = snapshot(STORE, RUN)
    pid = os.fork()
    if pid == 0:
        exec_nothing()
    os.waitpid(pid, 0)
    seen["after"] = snapshot(STORE, RUN)
    return "parent result"

def says(exc):
    in_child(exc, f"{type(exc).__name__} notes={getattr(exc, '__notes__', None)}")

retry = Retry(max_attempts=2) if RETRY == "retry" else None
if KIND == "sync":
    tool = durable_tool(fork_and_exec, store=STORE, run_id=RUN, name="t", cost=0.1, retry=retry)
    try:
        got = tool()
    except BaseException as exc:
        says(exc)
else:
    async def body():
        return fork_and_exec()

    tool = durable_tool(body, store=STORE, run_id=RUN, name="t", cost=0.1, retry=retry)

    async def call():
        try:
            return await tool()
        except BaseException as exc:
            says(exc)

    got = asyncio.run(call())
print("parent:", got, flush=True)
print("child wrote nothing:", seen["before"] == seen["after"], flush=True)
ledger = SpendLedger(STORE, policy=None)
print("rows:", [(r.status, r.cost_usd, r.late_billed) for r in ledger.rows(RUN)], flush=True)
ledger.close()
again = durable_tool(fork_and_exec, store=STORE, run_id=RUN, name="t", cost=0.1, retry=retry)
print("replay:", again(), flush=True)
"""


@needs_fork
@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("retry", ["once", "retry"])
def test_a_child_forked_in_a_tool_body_leaves_the_parents_step_alone(
    tmp_path: Path, backend: str, kind: str, retry: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"fork-{kind}-{retry}")

    done = _run_script(_TOOL_SCRIPT, store, run_id, kind, retry)

    assert done.stdout.splitlines() == [
        "child: FileNotFoundError notes=None",
        "parent: parent result",
        "child wrote nothing: True",
        "rows: [('settled', 0.1, False)]",
        "replay: parent result",
    ], done.stderr


# WHERE "tool": the tool step's function forks and the child's exec fails. WHERE "when": the
# step's ``when`` forks and the child raises its own error.
_RUN_SCRIPT = """
from keel import Step, Tool, run

STORE, RUN, WHERE = sys.argv[1:4]
seen = {}

def fork(child):
    seen["before"] = snapshot(STORE, RUN)
    pid = os.fork()
    if pid == 0:
        child()
    os.waitpid(pid, 0)
    seen["after"] = snapshot(STORE, RUN)

def child_fails():
    raise ChildFailed("the child's own work failed")

def send():
    if WHERE == "tool":
        fork(exec_nothing)
    return {"sent": True}

def when(prior):
    fork(child_fails)
    return True

try:
    result = run(
        name="notify",
        goal="Tell the team",
        steps=(Step("send", tool="send", system="chat", when=when if WHERE == "when" else None),),
        tools=(Tool("send", send),),
        store=STORE,
        model=lambda step: "unused",
        run_id=RUN,
        tool_allow={"chat"},
    )
except BaseException as exc:
    notes, context = getattr(exc, "__notes__", None), type(exc.__context__).__name__
    in_child(exc, f"{type(exc).__name__} notes={notes} context={context}")
print("parent:", result.status, result.outputs, flush=True)
print("child wrote nothing:", seen["before"] == seen["after"], flush=True)
"""


@needs_fork
@pytest.mark.parametrize(
    ("where", "child"),
    [
        pytest.param("tool", "FileNotFoundError notes=None context=NoneType", id="run-tool-step"),
        pytest.param("when", "ChildFailed notes=None context=NoneType", id="steps-when"),
    ],
)
def test_a_child_forked_in_a_run_leaves_the_parents_run_alone(
    tmp_path: Path, backend: str, where: str, child: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"fork-run-{where}")

    done = _run_script(_RUN_SCRIPT, store, run_id, where)

    assert done.stdout.splitlines() == [
        f"child: {child}",
        "parent: done {'send': {'sent': True}}",
        "child wrote nothing: True",
    ], done.stderr


# ENTRY names the function of the run that forks. The child returns, raises or exits there, and one
# that does not exit goes on through the same code as the parent, as after a library forks.
_RETURNS_SCRIPT = """
import asyncio
from keel import App, Step, Tool, run
from keel.spend.ledger import SpendLedger

STORE, RUN, ENTRY, LOG = sys.argv[1:5]
seen = {}

def note(what):
    with open(LOG, "a") as log:
        log.write(("parent " if os.getpid() == PARENT else "child ") + what + "\\n")

def say(text):
    print(seen["kind"] + " child:", text, flush=True)

def fork(where):
    if where != ENTRY.removeprefix("App.").removeprefix("async_") or "before" in seen:
        return
    seen["before"] = snapshot(STORE, RUN)
    for kind in ("exit", "return", "raise"):
        seen["kind"] = kind
        pid = os.fork()
        if pid == 0:
            if ENTRY == "App.async_run":
                # The steps run on a pool thread, and a child that leaves them there waits for
                # the pool's next job, as in any Python program.
                threading.Timer(1.5, os._exit, (0,)).start()
            signal.alarm(40)
            if kind == "exit":
                os._exit(0)
            if kind == "raise":
                raise ChildFailed("the child's own work failed")
            return
        os.waitpid(pid, 0)
    seen["after"] = snapshot(STORE, RUN)

def first():
    fork("run")
    return "first"

def when(prior):
    fork("when")
    return True

def reconcile():
    fork("reconcile")

def approval_when():
    fork("approval_when")
    return False

def second():
    note("second")
    return "second"

def model(step):
    note("model")
    fork("model")
    return "text"

task = dict(
    name="t", goal="g", store=STORE, model=model, call_cost=0.1, spend_cap=5.0,
    steps=(Step("first", tool="first", system="a", access="write", when=when),
           Step("second", tool="second", system="a", access="write"), Step("text")),
    tools=(Tool("first", first, reconcile=reconcile, approval="ok", approval_when=approval_when),
           Tool("second", second)),
    tool_allow=["a"],
)
try:
    if ENTRY == "App.run":
        got = App(**task).run(RUN)
    elif ENTRY == "App.async_run":
        got = asyncio.run(App(**task).async_run(RUN))
    else:
        got = run(run_id=RUN, **task)
except BaseException as exc:
    if os.getpid() == PARENT:
        raise
    say("ended by " + type(exc).__name__)
    os._exit(0)
if os.getpid() != PARENT:
    say("finished the run: " + got.status)
    os._exit(0)
print("parent:", got.status, flush=True)
print("child wrote nothing:", seen["before"] == seen["after"], flush=True)
ledger = SpendLedger(STORE, policy=None)
print("rows:", [(r.status, r.cost_usd) for r in ledger.rows(RUN)], flush=True)
ledger.close()
print("sent:", open(LOG).read().splitlines(), flush=True)
"""


@needs_fork
@pytest.mark.parametrize(
    "entry",
    ["run", "App.run", "App.async_run", "when", "reconcile", "approval_when", "model"],
)
def test_a_child_that_leaves_a_function_of_the_run_does_not_finish_the_run(
    tmp_path: Path, backend: str, entry: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "fork-returns")

    done = _run_script(_RETURNS_SCRIPT, store, run_id, entry, str(tmp_path / "sent"))

    ends = ["return child: ended by ForkedStore", "raise child: ended by ChildFailed"]
    assert done.stdout.splitlines() == [
        *([] if entry == "App.async_run" else ends),
        "parent: done",
        "child wrote nothing: True",
        "rows: [('settled', 0.1)]",
        "sent: ['parent second', 'parent model']",
    ], done.stderr


_POOL_SCRIPT = """
import multiprocessing
from types import SimpleNamespace
from keel import Step, Tool, durable_tool, run, wrap_messages

STORE, RUN, ENTRY = sys.argv[1:4]
at = {"store": STORE, "run_id": RUN} if ENTRY == "pinned" else {}

def square(n):
    return [n * n, os.getpid() != PARENT]

def call(n):
    # A name for each item: every child counts a tool's calls from where the parent was.
    return durable_tool(square, name=f"square-{n}", **at)(n)

def spread():
    if ENTRY != "block":
        # The parent used the run's store before the fork. A block keeps it open, and then its
        # children cannot use the run's tools.
        call(9)
    with multiprocessing.get_context("fork").Pool(2) as pool:
        return pool.map(call, range(4))

if ENTRY == "run":
    got = run(
        name="t", goal="g", store=STORE, run_id=RUN, tool_allow=["a"],
        steps=(Step("spread", tool="spread", system="a"),), tools=(Tool("spread", spread),),
    ).outputs["spread"]["value"]
elif ENTRY == "block":
    client = SimpleNamespace()
    client.messages = client
    with wrap_messages(client, store=STORE, spend_cap=5.0, run_id=RUN):
        got = spread()
else:
    got = spread()
print("parent:", got, flush=True)
db = Store(STORE, policy=None)
rows = db.fetchall("SELECT key FROM idempotency WHERE key LIKE ? AND status = 'completed'",
                   (RUN + ":%square-%",))
print("stored:", len(rows) - (ENTRY != "block"), flush=True)
db.close()
"""


@needs_fork
@pytest.mark.parametrize("entry", ["run", "block", "pinned"])
def test_a_pool_of_forked_children_may_call_the_runs_tools(
    tmp_path: Path, backend: str, entry: str
) -> None:
    # On purpose: each child opens a store of its own, and the parent takes their results.
    store, run_id = store_case(tmp_path, backend, "fork-pool")

    done = _run_script(_POOL_SCRIPT, store, run_id, entry)

    assert done.stdout.splitlines() == [
        "parent: [[0, True], [1, True], [4, True], [9, True]]",
        "stored: 4",
    ], done.stderr


_WRAPPED_SCRIPT = """
import asyncio
from keel.llm.types import Completion, CompletionRequest, Message
from keel.spend.ledger import SpendLedger
from keel.wrappers.middleware import wrap

STORE, RUN, LAYER = sys.argv[1:4]

class Billed(Exception):
    # A provider error the retry layer bills as a failed call.
    status_code = 400
    billed_usd = 0.01

async def model(request):
    pid = os.fork()
    if pid == 0:
        raise (Billed if LAYER == "retry" else ChildFailed)("the child's own work failed")
    os.waitpid(pid, 0)
    return Completion(content="parent", input_tokens=1, output_tokens=1)

async def main():
    wrapped = wrap(model, spend_cap=1.0, store=STORE, run_id=RUN)
    # The trace layer alone records a call with no step; cap and retry hold a step's row.
    step = None if LAYER == "trace" else "s1"
    try:
        got = await wrapped.complete(
            CompletionRequest(messages=[Message(role="user", content="hi")], step=step)
        )
    except BaseException as exc:
        # Checked in the coroutine: a loop the child copied may not run again.
        in_child(exc, f"{type(exc).__name__} context={type(exc.__context__).__name__}")
    wrapped.close()
    print("parent:", got.content, flush=True)
    ledger = SpendLedger(STORE, policy=None)
    print("rows:", [(row.status, row.step_key) for row in ledger.rows(RUN)], flush=True)
    ledger.close()

asyncio.run(main())
"""


@needs_fork
@pytest.mark.parametrize("layer", ["cap", "retry", "trace"])
def test_a_child_forked_in_a_wrapped_model_call_raises_its_own_error(
    tmp_path: Path, backend: str, layer: str
) -> None:
    # No layer may write the child's failure to the parent's row or trace on its way out.
    store, run_id = store_case(tmp_path, backend, f"fork-wrap-{layer}")

    done = _run_script(_WRAPPED_SCRIPT, store, run_id, layer)

    raised = "Billed" if layer == "retry" else "ChildFailed"
    step_key = None if layer == "trace" else f"{run_id}:s1"
    assert done.stdout.splitlines() == [
        f"child: {raised} context=NoneType",
        "parent: parent",
        f"rows: [('settled', {step_key!r})]",
    ], done.stderr


_SPAN_SCRIPT = """
from keel.store.traces import TraceLog

STORE, RUN = sys.argv[1:3]
db = Store(STORE, policy=None)
traces = TraceLog(db)
try:
    with traces.span(trace_id=RUN, span_id=RUN + ":s", parent_id="", kind="tool", name="s"):
        pid = os.fork()
        if pid == 0:
            raise ChildFailed("the child's own work failed")
        os.waitpid(pid, 0)
        print("open after the child:", [s.span_id for s in traces.open_spans(RUN)], flush=True)
except BaseException as exc:
    in_child(exc, type(exc).__name__)
print("parent:", [(s.span_id, s.status) for s in traces.spans(RUN)], flush=True)
db.close()
"""


@needs_fork
def test_a_child_forked_in_a_trace_span_leaves_the_span_to_the_parent(
    tmp_path: Path, backend: str
) -> None:
    # A span block is no Keel work in flight; the child must not close the parent's span.
    store, run_id = store_case(tmp_path, backend, "fork-span")

    done = _run_script(_SPAN_SCRIPT, store, run_id)

    assert done.stdout.splitlines() == [
        "child: ChildFailed",
        f"open after the child: ['{run_id}:s']",
        f"parent: [('{run_id}:s', 'ok')]",
    ], done.stderr


_HELD_RUN_LOCK_SCRIPT = """
from types import SimpleNamespace
from keel import durable_tool, wrap_messages
from keel.runtime.tool_run import tool_run

STORE, RUN, WHERE = sys.argv[1:4]
grab, grabbed, let_go = threading.Event(), threading.Event(), threading.Event()
runs = []

def holder():
    # A concurrent call of the same tool, taking its index, holds the run's lock at the fork.
    grab.wait(30)
    with runs[0]._lock:
        grabbed.set()
        let_go.wait(30)

def body():
    grab.set()
    grabbed.wait(30)
    pid = os.fork()
    if pid == 0:
        exec_nothing_or_hang()
    let_go.set()
    os.waitpid(pid, 0)
    return "parent result"

threading.Thread(target=holder, daemon=True).start()
try:
    if WHERE == "pinned":
        tool = durable_tool(body, store=STORE, run_id=RUN, name="t")
        runs.append(tool._state())
        got = tool()
    else:
        client = SimpleNamespace()
        client.messages = client
        with wrap_messages(client, store=STORE, spend_cap=5.0, run_id=RUN):
            runs.append(tool_run.get())
            got = durable_tool(body, name="t")()
except BaseException as exc:
    in_child(exc, type(exc).__name__)
print("parent:", got, flush=True)
"""

# LOCK "none": the parent checks what the child left. Otherwise another thread of the worker,
# such as the dispatcher taking a slot or a request reading the pool, holds that lock of the
# service at the fork.
_QUEUED_SCRIPT = """
from keel import Step, Tool, run
from keel.serve.app import Service
from keel.serve.queue import enqueue, queued

STORE, RUN, LOCK = sys.argv[1:4]
grab, grabbed, let_go = threading.Event(), threading.Event(), threading.Event()
seen = {}

def rows():
    db = Store(STORE, policy=None)
    try:
        return [
            (row["key"], row["token"], row["status"], row["result"])
            for row in db.fetchall(
                "SELECT key, token, status, result FROM idempotency WHERE key LIKE ? "
                "ORDER BY key",
                ("%" + RUN + "%",),
            )
        ]
    finally:
        db.close()

def holder():
    grab.wait(30)
    lock = {"slots": service._slots, "runs": service._guards, "workers": service._worker_guard}
    with lock[LOCK]:
        grabbed.set()
        let_go.wait(30)

def send():
    if LOCK != "none":
        grab.set()
        grabbed.wait(30)
    seen["before"] = rows()
    pid = os.fork()
    if pid == 0:
        exec_nothing_or_hang()
    let_go.set()
    os.waitpid(pid, 0)
    seen["after"] = rows()
    return {"sent": True}

def notify(call):
    return run(
        name="notify",
        goal="Tell the team",
        steps=(Step("send", tool="send", system="chat"),),
        tools=(Tool("send", send),),
        store=call.store,
        model=lambda step: "unused",
        run_id=call.run_id,
        spend_cap=call.spend_cap,
        tool_allow={"chat"},
        lease_seconds=call.lease_seconds,
    )

service = Service(STORE, tasks={"notify": notify}, queue=True)
if LOCK != "none":
    threading.Thread(target=holder, daemon=True).start()
enqueue(STORE, task="notify", run_id=RUN, data={}, limit=10)
(job,) = [each for each in queued(STORE) if each.run_id == RUN]
assert service._acquire_slot() and service._try_lock(RUN)
try:
    service._run_job(job)
except BaseException as exc:
    in_child(exc, type(exc).__name__)
print("parent: run lock free", not service._held(RUN), flush=True)
if LOCK == "none":
    print("child wrote nothing:", seen["before"] == seen["after"], flush=True)
    db = Store(STORE, policy=None)
    marks = sorted(row["key"].rsplit(":", 1)[-1] for row in db.fetchall(
        "SELECT key FROM idempotency WHERE key LIKE ? AND key NOT LIKE ?",
        (RUN + ":%", RUN + ":%:%"),
    ))
    db.close()
    print("run marks:", marks, flush=True)
    print("job left:", [row for row in rows() if not row[0].startswith(RUN)], flush=True)
"""


@needs_fork
def test_a_child_forked_in_a_queued_task_neither_fails_the_run_nor_finishes_the_job(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "fork-job")

    done = _run_script(_QUEUED_SCRIPT, store, run_id, "none")

    lines = done.stdout.splitlines()
    assert lines[:3] == [
        "child: FileNotFoundError",
        "parent: run lock free True",
        "child wrote nothing: True",
    ], done.stderr
    assert "failed" not in lines[3], lines
    assert lines[4] == "job left: []", lines


# A task of a ``keel serve`` with no queue forks. HOW says what the child does there. The parent
# waits until the child has ended, so what the child sent on their connection comes first.
_SERVED_SCRIPT = """
import http.client, json, time
from keel import Step, Tool, run
from keel.serve.app import Service

STORE, RUN, HOW = sys.argv[1:4]
seen = {}

def fork():
    seen["before"] = snapshot(STORE, RUN)
    pid = os.fork()
    if pid:
        seen["code"] = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        seen["after"] = snapshot(STORE, RUN)
        return
    signal.alarm(20)
    if HOW == "raises":
        raise ChildFailed("the child's own")
    if HOW == "exits":
        sys.exit(7)

def send():
    if HOW == "in a tool":
        fork()
    return {"sent": True}

def notify(call):
    result = run(
        name="notify",
        goal="Tell the team",
        steps=(Step("send", tool="send", system="chat"),),
        tools=(Tool("send", send),),
        store=call.store,
        model=lambda step: "unused",
        run_id=call.run_id,
        tool_allow={"chat"},
    )
    if HOW != "in a tool":
        fork()
    return result

service = Service(STORE, tasks={"notify": notify}, token="t")
threading.Thread(target=service.serve_forever, daemon=True).start()
while service.httpd is None:
    time.sleep(0.01)
client = http.client.HTTPConnection(*service.httpd.server_address[:2], timeout=60)
body = json.dumps({"task": "notify", "run_id": RUN, "input": {}})
sent = {"Authorization": "Bearer t", "Content-Type": "application/json"}
for ask in ("first", "same connection"):
    client.request("POST" if ask == "first" else "GET", "/runs" if ask == "first" else "/pool",
                   body if ask == "first" else None, sent)
    reply = client.getresponse()
    got = json.loads(reply.read())
    print(ask, reply.status, got.get("status", ""), flush=True)
print("child ended with", seen["code"], flush=True)
print("child wrote nothing:", seen["before"] == seen["after"], flush=True)
os._exit(0)
"""


@needs_fork
@pytest.mark.parametrize(
    ("how", "code", "said"),
    [
        ("in a tool", 1, "raised ForkedStore"),
        ("returns", 1, "returned"),
        ("raises", 1, "raised ChildFailed"),
        ("exits", 7, ""),
    ],
)
def test_a_child_forked_in_a_served_task_leaves_the_reply_to_its_parent(
    tmp_path: Path, backend: str, how: str, code: int, said: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "fork-serve")

    done = _run_script(_SERVED_SCRIPT, store, run_id, how)

    assert done.stdout.splitlines() == [
        "first 200 done",
        "same connection 200 ",
        f"child ended with {code}",
        "child wrote nothing: True",
    ], done.stderr
    ended = [line for line in done.stderr.splitlines() if "forked inside a task" in line]
    assert [said in line for line in ended] == [True] * bool(said), done.stderr


# ``tick`` starts two ready runs, and the first one's task forks. HOW says what the child does
# there; FROM is "ready" for two runs that wait on a signal, "queued" for two whose queue server
# is gone, "capped" for two that a spend cap stopped and that now fit.
_TICKED_SCRIPT = """
from keel import Step, Tool, run, signal as answer
from keel.errors import BudgetExceeded, LeaseHeld
from keel.ops.tick import tick
from keel.runtime import queue
from keel.serve.queue import enqueue

STORE, SCHEMA, RUN, FROM, HOW, LOG = sys.argv[1:7]
SCHEMA = SCHEMA or None
FIRST, SECOND = RUN + "-1", RUN + "-2"
seen = {}
cap = 1.0
forks = False
queue.UNSERVED_SECONDS = -1

def rows():
    db = Store(STORE, policy=None, schema=SCHEMA)
    try:
        return [
            [tuple(row[i] for i in range(len(row))) for row in db.fetchall(sql, params)]
            for sql, params in [
                ("SELECT key, token, status, result FROM idempotency WHERE key LIKE ? "
                 "ORDER BY key", ("%" + RUN + "%",)),
                ("SELECT event_id, field, value FROM events WHERE entity LIKE ? ORDER BY seq",
                 (RUN + "%",)),
                ("SELECT id, status, cost_usd, step_key FROM spend WHERE run_id LIKE ? "
                 "ORDER BY id", (RUN + "%",)),
            ]
        ]
    finally:
        db.close()

def fork():
    global forks
    forks = False
    seen["before"] = rows()
    pid = os.fork()
    if pid:
        os.waitpid(pid, 0)
        seen["after"] = rows()
        return
    if HOW == "raises":
        raise ChildFailed("the child's own")
    if HOW == "held":
        raise LeaseHeld("the child's own")
    if HOW == "over cap":
        raise BudgetExceeded("the child's own")

def send():
    if forks and HOW == "in a tool":
        fork()
    with open(LOG, "a") as log:
        log.write(f"{'parent' if os.getpid() == PARENT else 'child'} sent\\n")
    return {"sent": True}

def notify(call):
    result = run(
        name="notify",
        goal="Tell the team",
        steps=(
            *([Step("ok", wait=True)] if FROM == "ready" else []),
            *([Step("think")] if FROM == "capped" else []),
            Step("send", tool="send", system="chat"),
        ),
        tools=(Tool("send", send),),
        store=call.store,
        schema=SCHEMA,
        model=lambda step: "thought",
        run_id=call.run_id,
        spend_cap=cap,
        call_cost=2.0 if FROM == "capped" else 0.01,
        tool_allow={"chat"},
    )
    if forks:
        fork()
    return result

TASKS = {"notify": notify}
Store(STORE, schema=SCHEMA).close()
for each in (FIRST, SECOND):
    if FROM == "queued":
        enqueue(STORE, task="notify", run_id=each, data={}, limit=10, schema=SCHEMA)
        continue
    try:
        notify(type("Call", (), {"store": STORE, "run_id": each})())
    except BudgetExceeded:
        pass
    if FROM == "ready":
        answer(STORE, each, "ok", {}, schema=SCHEMA)
cap, forks = 5.0, True
try:
    ticked = tick(TASKS, STORE, schema=SCHEMA)
except BaseException as exc:
    in_child(exc, f"{type(exc).__name__} context={type(exc.__context__).__name__}")
if os.getpid() != PARENT:
    print("child: went on with", [(one.outcome, one.detail) for one in ticked], flush=True)
    os._exit(0)
print("parent:", [(one.run_id == FIRST, one.outcome) for one in ticked], flush=True)
print("child wrote nothing:", seen["before"] == seen["after"], flush=True)
print("log:", open(LOG).read().split("\\n")[:-1], flush=True)
"""


@needs_fork
@pytest.mark.parametrize("ready", ["ready", "queued", "capped"])
@pytest.mark.parametrize(
    ("how", "child"),
    [
        ("in a tool", "ForkedStore"),
        ("returns", "ForkedStore"),
        ("raises", "ChildFailed"),
        ("held", "LeaseHeld"),
        ("over cap", "BudgetExceeded"),
    ],
)
def test_a_child_forked_in_a_task_does_not_go_on_as_a_second_tick(
    tmp_path: Path, layout: tuple[str, str | None], ready: str, how: str, child: str
) -> None:
    # A schema of its own: tick starts every ready run it finds, also what another test left.
    store, schema = layout

    done = _run_script(
        _TICKED_SCRIPT, store, schema or "", "fork-tick", ready, how, str(tmp_path / "log")
    )

    # The child of a tool returns from that one call. It never makes the other run's.
    sent = ["child sent"] * (how == "in a tool") + ["parent sent", "parent sent"]
    assert done.stdout.splitlines() == [
        f"child: {child} context=NoneType",
        "parent: [(True, 'done'), (False, 'done')]",
        "child wrote nothing: True",
        f"log: {sent}",
    ], done.stderr


@needs_fork
@pytest.mark.parametrize(
    ("script", "where", "parent"),
    [
        pytest.param(_HELD_RUN_LOCK_SCRIPT, "pinned", "parent result", id="tool-pinned"),
        pytest.param(_HELD_RUN_LOCK_SCRIPT, "wrapped run", "parent result", id="tool-wrapped"),
        pytest.param(_QUEUED_SCRIPT, "slots", "run lock free True", id="queued-slots"),
        pytest.param(_QUEUED_SCRIPT, "runs", "run lock free True", id="queued-runs"),
        pytest.param(_QUEUED_SCRIPT, "workers", "run lock free True", id="queued-workers"),
    ],
)
def test_a_child_forked_in_keel_work_does_not_wait_on_a_lock_a_parent_thread_held(
    tmp_path: Path, script: str, where: str, parent: str
) -> None:
    # A child must not wait for good on its way out, on a copy of a lock no thread of its own
    # would release.
    store, run_id = store_case(tmp_path, "sqlite", "fork-held-lock")

    done = _run_script(script, store, run_id, where)

    assert done.stdout.splitlines() == ["child: FileNotFoundError", f"parent: {parent}"], (
        done.stderr
    )


_COPIED_SCRIPT = """
import sqlite3
from keel import durable_tool
from keel.errors import ForkedStore
from keel.spend.ledger import SpendLedger
from keel.store.readonly import open_readonly

STORE, MODE = sys.argv[1:3]
postgres = STORE.startswith("postgresql")
db = Store(STORE, policy=None)
ledger = SpendLedger(STORE, policy=None)
reader = open_readonly(STORE)
if MODE == "passed-in":
    db.close()
    db = Store(STORE, policy=None, connection=sqlite3.connect(STORE, check_same_thread=False))

def backend(store):
    return store.fetchone("SELECT pg_backend_pid() AS pid")["pid"] if postgres else None

def write():
    with db.transaction() as conn:
        conn.execute("UPDATE spend SET status = status WHERE 1 = 0")

before = backend(db)
inside, release = threading.Event(), threading.Event()
worker = None
if MODE == "in-flight":
    # A durable_tool's body is running in another thread when the process forks.
    def body():
        inside.set()
        release.wait(30)
        return "ok"

    tool = durable_tool(body, store=STORE, run_id="in-flight", name="t")
    worker = threading.Thread(target=tool)
    worker.start()
    inside.wait(30)
pid = os.fork()
if pid == 0:
    signal.alarm(20)
    for name, call in [
        ("store read", lambda: db.fetchone("SELECT 1 AS one")),
        ("store write", write),
        ("ledger read", lambda: ledger.rows("r")),
        ("reader read", lambda: reader.fetchone("SELECT 1 AS one")),
    ]:
        try:
            call()
            print(f"child {name}: ran", flush=True)
        except ForkedStore as exc:
            text = str(exc)
            why = "in flight" if "work was in flight" in text else "?"
            why = "passed in" if "passed in" in text else why
            print(f"child {name}: ForkedStore, {why}", flush=True)
    if postgres and MODE == "quiet":
        print("child session is its own:", backend(db) != before, flush=True)
    for each in (db, ledger, reader):
        each.close()
    del db, ledger, reader
    import gc
    gc.collect()
    os._exit(0)
os.waitpid(pid, 0)
release.set()
if worker is not None:
    worker.join()
print("parent store:", db.fetchone("SELECT 1 AS one")["one"], flush=True)
print("parent ledger:", ledger.rows("r"), flush=True)
if postgres:
    print("parent session kept:", backend(db) == before, flush=True)
for each in (db, ledger, reader):
    each.close()
"""

_RAN = ["store read: ran", "store write: ran", "ledger read: ran", "reader read: ran"]
_IN_FLIGHT = [line.replace("ran", "ForkedStore, in flight") for line in _RAN]
_PASSED_IN = [
    "store read: ForkedStore, passed in",
    "store write: ForkedStore, passed in",
    "ledger read: ran",
    "reader read: ran",
]


@needs_fork
@pytest.mark.parametrize(
    ("mode", "child"),
    [
        # A pre-fork server: the stores are opened at import, then the process forks with no
        # Keel work in flight, and only the child uses them.
        pytest.param("quiet", _RAN, id="a-quiet-parent-is-opened-again"),
        pytest.param("in-flight", _IN_FLIGHT, id="keel-work-in-flight-is-refused"),
        pytest.param("passed-in", _PASSED_IN, id="a-passed-in-connection-is-refused"),
    ],
)
def test_a_child_uses_a_store_it_copied_only_when_the_parent_was_quiet(
    tmp_path: Path, backend: str, mode: str, child: list[str]
) -> None:
    if mode == "passed-in" and backend == "postgres":
        pytest.skip("a passed-in connection is a SQLite one")
    store, _run = store_case(tmp_path, backend, f"copied-{mode}")

    done = _run_script(_COPIED_SCRIPT, store, mode)

    postgres = backend == "postgres"
    expected = [f"child {line}" for line in child]
    expected += ["child session is its own: True"] if postgres and mode == "quiet" else []
    expected += ["parent store: 1", "parent ledger: []"]
    expected += ["parent session kept: True"] if postgres else []
    assert done.stdout.splitlines() == expected, done.stderr


_COUNT_SCRIPT = """
from types import SimpleNamespace
from keel import Step, Tool, durable_tool, run, wrap_messages
from keel.errors import ForkedStore

STORE, RUN, ENTRY, MODE = sys.argv[1:5]
db = Store(STORE, policy=None)
db.fetchone("SELECT 1 AS one")

def read(store):
    try:
        return str(store.fetchone("SELECT 1 AS one")["one"])
    except ForkedStore:
        return "ForkedStore"

def fork(child):
    pid = os.fork()
    if pid == 0:
        signal.alarm(20)
        child()
        os._exit(0)
    os.waitpid(pid, 0)

def child():
    own = Store(STORE, policy=None)
    print("child:", read(own), flush=True)

    def grandchild(when):
        print(f"grandchild, {when}: child's store {read(own)}, first store {read(db)}", flush=True)

    fork(lambda: grandchild("child idle"))
    body = lambda: fork(lambda: grandchild("child in a tool"))
    durable_tool(body, store=STORE, run_id=RUN + "-child", name="t")()
    # The child's own work is over, so the count is back to none.
    fork(lambda: grandchild("child idle again"))

def body():
    if MODE == "raises":
        raise RuntimeError("the body failed")
    fork(child)
    return "ok"

try:
    if ENTRY == "run":
        run(name="t", goal="g", store=STORE, run_id=RUN, tool_allow=["a"],
            steps=(Step("s", tool="s", system="a"),), tools=(Tool("s", body),))
    elif ENTRY == "tool":
        durable_tool(body, store=STORE, run_id=RUN, name="t")()
    else:
        client = SimpleNamespace()
        client.messages = client
        with wrap_messages(client, store=STORE, spend_cap=5.0, run_id=RUN):
            body()
except Exception as exc:
    print("raised:", type(exc).__name__, flush=True)
fork(lambda: print("child after:", read(db), flush=True))
print("parent:", read(db), flush=True)
db.close()
"""


@needs_fork
@pytest.mark.parametrize("entry", ["run", "tool", "block"])
def test_a_child_forks_with_its_own_work_counted_and_not_its_parents(
    tmp_path: Path, backend: str, entry: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"count-{entry}")

    done = _run_script(_COUNT_SCRIPT, store, run_id, entry, "forks")

    assert done.stdout.splitlines() == [
        "child: 1",
        "grandchild, child idle: child's store 1, first store ForkedStore",
        "grandchild, child in a tool: child's store ForkedStore, first store ForkedStore",
        "grandchild, child idle again: child's store 1, first store ForkedStore",
        "child after: 1",
        "parent: 1",
    ], done.stderr


@needs_fork
@pytest.mark.parametrize("entry", ["run", "tool", "block"])
def test_work_that_raised_is_over_for_the_next_fork(
    tmp_path: Path, backend: str, entry: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"raised-{entry}")

    done = _run_script(_COUNT_SCRIPT, store, run_id, entry, "raises")

    printed = done.stdout.splitlines()
    assert printed[0].startswith("raised: "), done.stderr
    assert printed[1:] == ["child after: 1", "parent: 1"], done.stderr


_SQLITE_FORK_SCRIPT = """
from keel.errors import ForkedStore
from keel.spend.ledger import SpendLedger
from keel.store import catalog

PATH, OTHER, MODE = sys.argv[1:4]
Store(PATH, policy=None).close()
inside, release = threading.Event(), threading.Event()

def hold_a_write():
    db = Store(PATH, policy=None)
    try:
        with db.transaction() as conn:
            conn.execute("UPDATE spend SET status = status WHERE 0")
            inside.set()
            release.wait(30)
    finally:
        db.close()

def hold_a_catalog_create():
    # Stops inside the catalog create of a.sqlite, holding the catalog-create lock.
    real = catalog._apply

    def stalled(conn, **kwargs):
        if threading.current_thread() is worker:
            inside.set()
            release.wait(30)
        return real(conn, **kwargs)

    catalog._apply = stalled
    Store(PATH, policy=None).close()

worker = None
if MODE == "write":
    worker = threading.Thread(target=hold_a_write)
elif MODE == "create":
    worker = threading.Thread(target=hold_a_catalog_create)
if worker is not None:
    worker.start()
    inside.wait(30)
pid = os.fork()
if pid == 0:
    # A child that waited on SQLite's lock would fail only after its busy timeout; the alarm
    # ends one that waits for good.
    signal.alarm(20)
    for path in (PATH, OTHER):
        try:
            ledger = SpendLedger(path, policy=None)
            ledger.reserve_within(account_cap=float("inf"), spend_cap=float("inf"),
                                  run_id="r", provider="hold", model="m", input_tokens=0,
                                  output_tokens=0, cost_usd=0.0, step_key=path,
                                  owner_token="t", lease_seconds=30)
            print("child opened and wrote", os.path.basename(path), flush=True)
            ledger.close()
        except ForkedStore as exc:
            print("child refused", os.path.basename(path), "while" in str(exc), flush=True)
    os._exit(0)
release.set()
if worker is not None:
    worker.join()
os.waitpid(pid, 0)
db = Store(PATH, policy=None)
print("parent rows:", len(db.fetchall("SELECT id FROM spend WHERE run_id = 'r'")), flush=True)
db.close()
"""

_REFUSED_A = ["child refused a.sqlite True", "child opened and wrote b.sqlite", "parent rows: 0"]


@needs_fork
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        # A thread is inside a write transaction on a.sqlite when the process forks.
        pytest.param("write", _REFUSED_A, id="write"),
        # A thread holds the process's catalog-create lock for a.sqlite; b.sqlite still opens.
        pytest.param("create", _REFUSED_A, id="create"),
        pytest.param(
            "idle",
            [
                "child opened and wrote a.sqlite",
                "child opened and wrote b.sqlite",
                "parent rows: 1",
            ],
            id="idle",
        ),
    ],
)
def test_a_sqlite_file_a_call_was_inside_at_the_fork_is_refused_in_the_child_at_once(
    tmp_path: Path, mode: str, expected: list[str]
) -> None:
    done = _run_script(
        _SQLITE_FORK_SCRIPT, str(tmp_path / "a.sqlite"), str(tmp_path / "b.sqlite"), mode
    )

    assert done.stdout.splitlines() == expected, done.stderr


def test_a_sqlite_commit_that_fails_leaves_no_transaction_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A COMMIT that waits out its busy timeout behind a reader fails and leaves SQLite's
    # transaction open; the connection must not keep the file's write lock after it. The
    # store's own wait for a lock is off, so the one try is the whole of it.
    monkeypatch.setenv("KEEL_STORE_WAIT_SECONDS", "0")
    path = str(tmp_path / "store.sqlite")
    store = Store(path, policy=None)
    store._conn.execute("PRAGMA busy_timeout = 50")
    reader = sqlite3.connect(path, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM spend").fetchall()
    with pytest.raises(sqlite3.OperationalError, match="locked"), store.transaction() as conn:
        conn.execute(
            "INSERT INTO spend(at, run_id, provider, model, input_tokens, output_tokens, "
            "cost_usd, status) VALUES ('t', 'r', 'p', 'm', 0, 0, 0, 'settled')"
        )
    reader.execute("COMMIT")
    reader.close()

    other = sqlite3.connect(path, isolation_level=None, timeout=0.2)
    other.execute("BEGIN IMMEDIATE")
    other.execute("COMMIT")
    other.close()
    with store.transaction() as conn:
        conn.execute("UPDATE spend SET status = status WHERE 1 = 0")
    assert store.fetchone("SELECT COUNT(*) AS n FROM spend")["n"] == 0
    store.close()


_PROBE = """
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from keel import FakeLLM, ScriptedTurn, Step, Tool, run

kind, store = sys.argv[1], sys.argv[2]
common = dict(name="t", goal="g", store=store, run_id="r-1", tool_allow={"crm"})
if kind == "client":
    run(steps=(Step("draft"),), model=FakeLLM([ScriptedTurn("text")]), **common)
elif kind in ("tools", "live-tools", "tools-then-live"):
    if kind == "live-tools":
        import keel.llm.factory
    read = Step("read", tool="read", system="crm")
    run(steps=(read,), tools=(Tool("read", lambda: 1),), **common)
    if kind == "tools-then-live":
        import keel.llm.factory
elif kind == "live":
    import keel.llm.factory
elif kind == "function":
    run(steps=(Step("draft"),), model=lambda step: "text", **common)
print(",".join(
    name
    for name, fn in (
        ("Thread.__init__", threading.Thread.__init__),
        ("Thread._bootstrap_inner", threading.Thread._bootstrap_inner),
        ("ThreadPoolExecutor.submit", ThreadPoolExecutor.submit),
    )
    if getattr(fn, "_keel_thread_hook", False)
))
"""


@pytest.mark.parametrize(
    ("kind", "wrapped"),
    [
        pytest.param("import", "", id="import"),
        pytest.param("client", "", id="client"),
        pytest.param("tools", "", id="tools"),
        pytest.param("live", "", id="live-complete-loaded"),
        pytest.param(
            "live-tools",
            "Thread.__init__,Thread._bootstrap_inner,ThreadPoolExecutor.submit",
            id="tools-with-live-complete-loaded",
        ),
        pytest.param(
            "tools-then-live",
            "Thread.__init__,Thread._bootstrap_inner,ThreadPoolExecutor.submit",
            id="live-complete-loaded-after-a-tool",
        ),
        pytest.param(
            "function",
            "Thread.__init__,Thread._bootstrap_inner,ThreadPoolExecutor.submit",
            id="function",
        ),
    ],
)
def test_only_a_model_function_wraps_threading_and_only_three_names(
    kind: str, wrapped: str, tmp_path: Path
) -> None:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_PROBE), kind, str(tmp_path / f"{kind}.sqlite")],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == wrapped


class _Priced:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request) -> Completion:
        self.calls += 1
        return Completion(content="text", input_tokens=10, output_tokens=10)


def _hooked_app(name: str, reply, store: Path, thread_hook: bool) -> App:
    return App(
        name=name,
        goal="g",
        steps=(Step("draft"),),
        model=reply,
        store=store,
        spend_cap=10,
        thread_hook=thread_hook,
    )


def test_thread_hook_false_does_not_tie_an_older_pool_to_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The documented limit of turning the hook off: the job is charged to the process ledger.
    monkeypatch.delenv("KEEL_THREAD_HOOK", raising=False)
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(tmp_path / "process.sqlite"))
    monkeypatch.setenv("KEEL_RUN_ID", "process")
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "10")
    monkeypatch.setenv("KEEL_SPEND_CAP", "10")
    priced = _Priced()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda: None).result()

        def reply(step) -> str:
            return pool.submit(lambda: live_complete("Email Dana", client=priced)).result()

        assert _hooked_app("pool", reply, tmp_path / "runs.sqlite", False).run("p-1").status == (
            "done"
        )
    assert priced.calls == 1
    assert run_status(tmp_path / "runs.sqlite", "p-1").settled_usd == 0
    assert run_status(tmp_path / "process.sqlite", "process").settled == 1


def test_thread_hook_false_refuses_a_live_call_from_a_thread_the_step_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KEEL_THREAD_HOOK", raising=False)
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(tmp_path / "process.sqlite"))
    priced = _Priced()

    def reply(step) -> str:
        box: dict = {}

        def work() -> None:
            try:
                box["text"] = live_complete("Email Dana", client=priced)
            except Exception as exc:
                box["error"] = exc

        thread = Thread(target=work)
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["text"]

    store = tmp_path / "runs.sqlite"
    with pytest.raises(RuntimeError, match="did not inherit the step"):
        _hooked_app("off", reply, store, False).run("off-1")
    assert priced.calls == 0
    assert run_status(store, "off-1").charged_usd == 0
    assert not (tmp_path / "process.sqlite").exists()

    assert _hooked_app("on", reply, store, True).run("on-1").status == "done"
    assert priced.calls == 1
    assert run_status(store, "on-1").settled == 1
