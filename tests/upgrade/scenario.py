"""The runs the upgrade test stores with a released Keel and goes on with in the checkout.

``python scenario.py ACTION STORE MAILBOX``, with the interpreter of either version. It uses
only names that 0.1.0 has, so the same file is the old program and the new one. Each action
prints one JSON object.
"""

import json
import os
import signal as signals
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import keel
from keel import (
    App,
    BudgetExceeded,
    Cap,
    FakeMessages,
    FakeOpenAI,
    KeelError,
    Policy,
    ScriptedTurn,
    Step,
    Tool,
    ToolCall,
    approve,
    durable_tool,
    list_runs,
    pending_approvals,
    render_report,
    retry_from,
    run_report,
    run_status,
    signal,
    tick,
    wrap_messages,
    wrap_openai,
)

STORE = MAILBOX = ""
CALL_COST = 0.01
# Three calls of ``CALL_COST`` fit in a day and a fourth does not.
NORTH_DAY = 0.03
LEASE = 2.0


class MailDown(Exception):
    pass


def send(to: str) -> str:
    with open(MAILBOX, "a", encoding="utf-8") as box:
        box.write(f"{to}\n")
    return f"sent to {to}"


def find(to: str) -> str | None:
    """The send's ``reconcile``: what the mailbox says about an earlier try."""

    path = Path(MAILBOX)
    sent = path.read_text(encoding="utf-8").split() if path.exists() else []
    return f"sent to {to}" if to in sent else None


def send_and_die(to: str) -> str:
    """The write happens, and the process is killed before it can be stored."""

    send(to)
    os.kill(os.getpid(), signals.SIGKILL)
    return "never"


def send_down(to: str) -> str:
    raise MailDown("the mail server answered 503")


class DiesInCall(FakeMessages):
    """A model client whose process is killed after the request went out."""

    def create(self, **_request):
        os.kill(os.getpid(), signals.SIGKILL)


def wrapped(
    run_id: str,
    *,
    tool=send,
    approval: str | None = None,
    call_id=None,
    client=FakeMessages,
    task: str | None = None,
) -> dict:
    """A tool loop of the caller's own: ask for one send, then answer."""

    ask = ToolCall("t1", "send", json.dumps({"to": f"{run_id}@oakline.example"}))
    client = client([ScriptedTurn(tool_calls=(ask,)), ScriptedTurn(content="Sent.")])
    guarded_send = durable_tool(
        tool,
        name="send",
        system="mail",
        approval=approval,
        reconcile=find,
        lease_seconds=LEASE,
        call_id=call_id,
    )
    messages: list = [{"role": "user", "content": "write to the customer"}]
    with wrap_messages(
        client, store=STORE, run_id=run_id, spend_cap=0.05, lease_seconds=LEASE, task=task
    ) as guarded:
        while True:
            reply = guarded.messages.create(
                model="claude-haiku-5-5", max_tokens=64, messages=messages
            )
            if reply.stop_reason != "tool_use":
                return {"text": reply.content[0].text, "model_calls": len(client.calls)}
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": guarded_send(**block.input),
                }
                for block in reply.content
                if block.type == "tool_use"
            ]
            messages.append({"role": "assistant", "content": reply.content})
            messages.append({"role": "user", "content": results})


def digits() -> dict:
    """A send that waits for a person and whose call id is all digits, as a task for ``tick``."""

    return wrapped("digits", approval="review", call_id=lambda: "7", task="digits")


def app(
    name: str,
    *,
    tool=send,
    wait: bool = False,
    tenant: str = "",
    cap: float = 0,
    account: float | None = None,
) -> App:
    """A step list: a model step, a step that stops or writes, and a last model step."""

    middle = (
        Step("shipped", wait=True, timeout=30 * 86400.0)
        if wait
        else Step(
            "id-send" if name == "steps-id" else "send",
            tool="send",
            args={"to": f"{name}@oakline.example"},
            system="mail",
        )
    )
    # The step's own approval, by its tool. 0.1.x drops the "id-" of a step's name from it.
    review = "review" if name in ("steps-tool-approval", "steps-id") else None
    steps = [Step("draft"), middle, Step("note")]
    if name == "steps-approval":
        steps.insert(1, Step("ok", approval=True))
    policy = Policy(
        spend_cap=1.0,
        tools=frozenset({"mail"}),
        tenant_caps={"north": Cap(cap or NORTH_DAY, per="day")},
        account_cap=account,
    )
    return App(
        name=name,
        goal="write to the customer",
        store=STORE,
        model=lambda step: f"{step.goal}: done",
        steps=steps,
        tools=[Tool("send", tool, reconcile=find, approval=review)],
        call_cost=CALL_COST,
        lease_seconds=LEASE,
        policy=policy,
        tenant_id=tenant,
    )


def step_list(name: str):
    return lambda: app(name).run(name)


def attempt(start) -> dict:
    """What a start came to: its outcome, or the error's class and text."""

    try:
        found = start()
    except (KeelError, MailDown) as err:
        return {"raised": type(err).__name__, "detail": str(err)}
    if isinstance(found, dict):
        return found
    return {
        "status": found.status,
        "outputs": found.outputs,
        "replayed": sorted(found.replayed),
        "charged_usd": round(found.charged_usd, 6),
    }


def make() -> dict:
    """Every run but the killed ones."""

    return {
        "done": attempt(lambda: wrapped("done")),
        "approval": attempt(lambda: wrapped("approval", approval="review")),
        "digits": attempt(digits),
        "failed": attempt(lambda: wrapped("failed", tool=send_down)),
        "steps-done": attempt(lambda: app("steps-done", tenant="south").run("steps-done")),
        "steps-approval": attempt(lambda: app("steps-approval").run("steps-approval")),
        "steps-tool-approval": attempt(step_list("steps-tool-approval")),
        "steps-id": attempt(step_list("steps-id")),
        "steps-signal": attempt(lambda: app("steps-signal", wait=True).run("steps-signal")),
        "steps-failed": attempt(lambda: app("steps-failed", tool=send_down).run("steps-failed")),
        # Two calls, then one, then none: the second run stops at the tenant's daily cap.
        "north-1": attempt(lambda: app("north-1", tenant="north").run("north-1")),
        "north-2": attempt(lambda: app("north-2", tenant="north").run("north-2")),
    }


def kill_wrapped() -> dict:
    return wrapped("killed", tool=send_and_die)


def kill_call() -> dict:
    return wrapped("killed-call", client=DiesInCall)


def kill_steps() -> dict:
    return attempt(lambda: app("steps-killed", tool=send_and_die).run("steps-killed"))


def read() -> dict:
    """What an operator reads of every run: status, spend, waits and the report."""

    found = {}
    for row in list_runs(STORE):
        run_id = row["run_id"]
        status = run_status(STORE, run_id)
        report = render_report(run_report(STORE, run_id))
        found[run_id] = {
            "status": status.status,
            "listed": row["status"],
            "charged_usd": round(status.charged_usd, 9),
            "settled": status.settled,
            "settled_usd": round(status.settled_usd, 9),
            "reserved": status.reserved,
            "reserved_usd": round(status.reserved_usd, 9),
            "failed": status.failed,
            "ready": status.ready,
            "stopped_by_cap": status.stopped_by_cap,
            "wait_name": status.wait_name,
            "pending": [
                {key: asked[key] for key in ("step", "request", "arguments")}
                for asked in pending_approvals(STORE, run_id)
            ],
            "report_names_run": run_id in report,
        }
    return found


def _approve(run_id: str) -> str:
    (asked,) = pending_approvals(STORE, run_id)
    approve(STORE, run_id, asked["step"], by="sam", request=asked["request"])
    return asked["step"]


def proceed() -> dict:
    """Decide what waits, and start every run again."""

    found: dict = {"done": attempt(lambda: wrapped("done"))}
    _approve("approval")
    found["approval"] = attempt(lambda: wrapped("approval", approval="review"))
    # Asked again when the version that runs this gives the approval another name.
    found["digits"] = {"step": _approve("digits"), **attempt(digits)}
    if pending_approvals(STORE, "digits"):
        found["digits-again"] = {"step": _approve("digits"), **attempt(digits)}
    retry_from(STORE, "failed", "tool:send:0", by="sam")
    found["failed"] = attempt(lambda: wrapped("failed"))
    found["killed"] = attempt(lambda: wrapped("killed"))
    found["killed-call"] = attempt(lambda: wrapped("killed-call"))
    found["steps-done"] = attempt(lambda: app("steps-done", tenant="south").run("steps-done"))
    _approve("steps-approval")
    found["steps-approval"] = attempt(lambda: app("steps-approval").run("steps-approval"))
    _approve("steps-tool-approval")
    found["steps-tool-approval"] = attempt(step_list("steps-tool-approval"))
    # As for digits: asked again.
    found["steps-id"] = {"step": _approve("steps-id"), **attempt(step_list("steps-id"))}
    if pending_approvals(STORE, "steps-id"):
        again = {"step": _approve("steps-id"), **attempt(step_list("steps-id"))}
        found["steps-id-again"] = again
    signal(STORE, "steps-signal", "shipped", {"box": 1})
    found["steps-signal"] = attempt(lambda: app("steps-signal", wait=True).run("steps-signal"))
    retry_from(STORE, "steps-failed", "send", by="sam")
    found["steps-failed"] = attempt(lambda: app("steps-failed").run("steps-failed"))
    found["steps-killed"] = attempt(lambda: app("steps-killed").run("steps-killed"))
    return found


def ticks() -> dict:
    """Three rounds of ``tick`` over the runs ``digits`` and ``steps-id``."""

    starts = {"digits": digits, "steps-id": step_list("steps-id")}
    seen: dict[str, dict] = {name: {"rounds": [], "starts": []} for name in starts}

    def task(name: str):
        def again(_call):
            seen[name]["starts"].append(attempt(starts[name]))

        return again

    table = {name: task(name) for name in starts}
    for _ in range(3):
        lines = tick(table, STORE)
        for name in starts:
            seen[name]["rounds"].append([line.outcome for line in lines if line.run_id == name])
    return seen


def twins(run_id: str) -> dict:
    """Two sends 0.1.x asks for under one name: ids ``0`` and none, or steps ``id-a`` and ``a``.
    In ``steps-other`` the second send has other arguments."""

    to = f"{run_id}@oakline.example"
    if run_id == "calls":
        ids: list[str | None] = ["0", None]
        guarded = durable_tool(
            send, name="send", system="mail", approval="review", call_id=lambda: ids[0]
        )
        with wrap_messages(FakeMessages([]), store=STORE, run_id=run_id, spend_cap=1.0):
            while ids:
                guarded(to=to)
                ids.pop(0)
        return {"status": "done"}
    second = f"{run_id}@elsewhere.example" if run_id == "steps-other" else to
    return attempt(
        lambda: App(
            name=run_id,
            goal="write twice",
            store=STORE,
            model=lambda step: "",
            steps=[
                Step("id-a", tool="send", args={"to": to}, system="mail"),
                Step("a", tool="send", args={"to": second}, system="mail"),
            ],
            tools=[Tool("send", send, approval="review")],
            policy=Policy(spend_cap=1.0, tools=frozenset({"mail"})),
        ).run(run_id)
    )


TWINS = ("calls", "steps", "steps-other")


def twins_ask() -> dict:
    """Start each run, and approve the first send it asks for."""

    asked = {}
    for run_id in TWINS:
        attempt(lambda run_id=run_id: twins(run_id))
        asked[run_id] = _approve(run_id)
    return asked


def twins_go_on() -> dict:
    """Go on with each run, approving what it asks for, until it ends."""

    found = {}
    for run_id in TWINS:
        asked = []
        while True:
            end = attempt(lambda run_id=run_id: twins(run_id))
            if end.get("raised") != "RunSuspended" and end.get("status") != "waiting":
                break
            asked.append(_approve(run_id))
        found[run_id] = {"asked": asked, "end": end.get("raised") or end["status"]}
    return found


def caps() -> dict:
    """The tenant's day, spent by the old version, is held against the new version's calls."""

    def start(run_id: str, cap: float = 0) -> dict:
        try:
            return attempt(lambda: app(run_id, tenant="north", cap=cap).run(run_id))
        except BudgetExceeded as err:
            return {"raised": type(err).__name__, "detail": str(err)}

    return {
        "stopped run": start("north-2"),
        "new run": start("north-3"),
        # Room for one call past the three the old version made: the draft and not the note.
        "one call more": start("north-4", cap=NORTH_DAY + CALL_COST),
        "room": start("north-2", cap=1.0),
    }


def spend() -> dict:
    """One more run of two model calls."""

    name = f"later-{len(list_runs(STORE))}"
    return {"later": attempt(lambda: app(name).run(name))}


def account() -> dict:
    """An account cap under one more call than the store has spent, and one that has room."""

    runs = list_runs(STORE)
    spent = sum(run_status(STORE, row["run_id"]).settled_usd for row in runs)

    def start(name: str, room: float) -> dict:
        name = f"{name}-{len(runs)}"
        return attempt(lambda: app(name, account=spent + room).run(name))

    return {
        "spent": spent,
        "over": start("over", CALL_COST / 2),
        "room": start("room", 2.5 * CALL_COST),
    }


class _Chat(BaseHTTPRequestHandler):
    """Chat Completions on this machine: it keeps the model each request names."""

    asked: list[str] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(body["model"])
        message = {"role": "assistant", "content": f"answer {len(self.asked)}"}
        reply = {
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        }
        sent = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(sent)))
        self.end_headers()
        self.wfile.write(sent)

    def log_message(self, *_args) -> None:
        pass


def _openai_steps() -> dict:
    """A step list on ``provider_client()`` that waits between its two model steps."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Chat)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {
        "KEEL_ALLOW_NETWORK": "1",
        "KEEL_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
    }
    try:
        end = attempt(
            lambda: App(
                name="openai-steps",
                goal="write to the customer",
                store=STORE,
                model=keel.provider_client(env=env),
                steps=[Step("draft"), Step("shipped", wait=True, timeout=86400.0), Step("note")],
                policy=Policy(spend_cap=1.0),
            ).run("openai-steps")
        )
    finally:
        server.shutdown()
        server.server_close()
    return {**end, "asked": _Chat.asked}


def _openai_turns(kind: str, turns: int) -> dict:
    """``turns`` turns of an OpenAI loop that never names a model."""

    fake = FakeOpenAI([ScriptedTurn(content="one"), ScriptedTurn(content="two")])
    replies: list = []
    with wrap_openai(fake, store=STORE, run_id=f"openai-{kind}", spend_cap=1.0) as client:
        messages: list = [{"role": "user", "content": "hi"}]
        for _ in range(turns):
            if kind == "chat":
                reply = client.chat.completions.create(messages=messages)
                said = reply.choices[0].message.content
                messages += [
                    {"role": "assistant", "content": said},
                    {"role": "user", "content": "go on"},
                ]
            else:
                more = {"previous_response_id": replies[-1].id} if replies else {}
                reply = client.responses.create(input="hi", **more)
            replies.append(reply)
    return {"models": [reply.model for reply in replies], "calls": len(fake.calls)}


class _Looks(FakeOpenAI):
    """A fake that calls ``look`` while its chat call is in flight."""

    def __init__(self, look) -> None:
        super().__init__([ScriptedTurn(content="one")])
        answer = self.chat.completions.create

        def create(**request):
            look()
            return answer(**request)

        self.chat.completions.create = create


def _openai_big(look, cap: float) -> dict:
    """One call that names no model and may write 100,000 tokens."""

    fake = _Looks(look)
    try:
        with wrap_openai(fake, store=STORE, run_id="openai-killed", spend_cap=cap) as client:
            reply = client.chat.completions.create(
                messages=[{"role": "user", "content": "hi"}], max_completion_tokens=100_000
            )
    except BudgetExceeded as err:
        return {"raised": "BudgetExceeded", "detail": str(err), "calls": len(fake.calls)}
    return {"reply": reply.model}


def kill_openai() -> dict:
    return _openai_big(lambda: os.kill(os.getpid(), signals.SIGKILL), 1.0)


def openai_take_over() -> dict:
    """Go on with the killed call, under a cap too small for it and then under one it fits."""

    from keel.spend.ledger import SpendLedger

    def row() -> list:
        with SpendLedger(STORE) as ledger:
            (only,) = ledger.rows("openai-killed")
        return [only.model, only.status, only.output_tokens, only.cost_usd]

    small = _openai_big(lambda: None, 0.01)
    small["row"] = row()
    seen: list = []
    end = _openai_big(lambda: seen.extend(row()), 0.1)
    return {"small cap": small, "during": seen, **end}


def openai_start() -> dict:
    """OpenAI runs with no model named, each stopped after its first model call."""

    return {
        "chat": _openai_turns("chat", 1),
        "responses": _openai_turns("responses", 1),
        "steps": _openai_steps(),
    }


def openai_go_on() -> dict:
    signal(STORE, "openai-steps", "shipped", {"box": 1})
    return {
        "chat": _openai_turns("chat", 2),
        "responses": _openai_turns("responses", 2),
        "steps": _openai_steps(),
    }


def refused() -> dict:
    """Every way in, on a store this version must not open."""

    return {
        "run_status": attempt(lambda: {"read": str(run_status(STORE, "done"))}),
        "list_runs": attempt(lambda: {"read": len(list_runs(STORE))}),
        "run_report": attempt(lambda: {"read": len(run_report(STORE, "done"))}),
        "pending_approvals": attempt(lambda: {"read": pending_approvals(STORE, "approval")}),
        "approve": attempt(
            lambda: {"read": approve(STORE, "approval", "x", by="sam", request="x")}
        ),
        "signal": attempt(lambda: {"read": signal(STORE, "steps-signal", "shipped", {})}),
        "retry_from": attempt(
            lambda: {"read": retry_from(STORE, "steps-failed", "send", by="sam")}
        ),
        "wrap_messages": attempt(lambda: wrapped("done")),
        "run": attempt(lambda: app("steps-done", tenant="south").run("steps-done")),
    }


ACTIONS = {
    f.__name__: f
    for f in (
        *(make, kill_wrapped, kill_call, kill_steps, read, proceed),
        *(ticks, twins_ask, twins_go_on, caps, spend, account, refused),
        *(openai_start, openai_go_on, kill_openai, openai_take_over),
    )
}

if __name__ == "__main__":
    action, STORE, MAILBOX = sys.argv[1:]
    print(json.dumps({"keel": keel.__version__, "found": ACTIONS[action]()}))
