"""From a plain agent loop to a guarded one: one guardrail added at a time."""

import json
import tempfile
from pathlib import Path

from keel import (
    BudgetExceeded,
    FakeMessages,
    LoopLimit,
    PermissionDenied,
    Policy,
    RunSuspended,
    ScriptedTurn,
    ToolCall,
    approve,
    current_step_key,
    durable_tool,
    pending_approvals,
    run_report,
    run_status,
    wrap_messages,
)
from keel.testing import fake_clock

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
MODEL = "claude-haiku-5-5"
ASK = "Write a follow-up email to ana."
SENT: list[dict] = []  # the mail server's outbox; it does not dedupe


def scripted(last: str = "Sent a follow-up to Ana.") -> FakeMessages:
    """A stub model: reads the contact, sends one email, then answers ``last``."""

    email = {"to": "ana@oakline.example", "subject": "A quick note for Ana"}
    turns = [
        ScriptedTurn(
            tool_calls=(
                ToolCall("t1", "read_contact", json.dumps({"contact": "ana"})),
            )
        ),
        ScriptedTurn(tool_calls=(ToolCall("t2", "send", json.dumps(email)),)),
        ScriptedTurn(content=last),
    ]
    return FakeMessages(turns, model=MODEL)


# region plain
def read_contact(contact: str) -> dict:
    return {"name": contact.title(), "email": f"{contact}@oakline.example"}


def send(to: str, subject: str) -> str:
    SENT.append({"to": to, "subject": subject})
    return "sent"


TOOLS = {"read_contact": read_contact, "send": send}
# what goes back to the model as an error
TOOL_ERRORS: tuple = (LookupError, TypeError)
MAX_STEPS = 6


def call_tool(block) -> dict:
    """Run one tool call. The model gets a result or an error for every call id."""
    try:
        if block.name not in TOOLS:
            raise LookupError(f"unknown tool: {block.name}")
        content, failed = json.dumps(TOOLS[block.name](**block.input)), False
    except TOOL_ERRORS as err:
        content, failed = f"error: {err}", True
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": content,
        "is_error": failed,
    }


def agent_loop(client, ask: str) -> str:
    messages: list = [{"role": "user", "content": ask}]
    for _ in range(MAX_STEPS):  # a step limit stops a runaway
        reply = client.messages.create(
            model=MODEL, max_tokens=1024, messages=messages, tools=SPECS
        )
        if reply.stop_reason != "tool_use":
            return reply.content[0].text
        messages.append({"role": "assistant", "content": reply.content})
        results = [
            call_tool(block) for block in reply.content if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})
    return f"stopped after {MAX_STEPS} steps"


# endregion

_TEXT = {"type": "string"}
SPECS = [
    {
        "name": "read_contact",
        "description": "Read one contact from the CRM.",
        "input_schema": {
            "type": "object",
            "properties": {"contact": _TEXT},
            "required": ["contact"],
            "additionalProperties": False,
        },
    },
    {
        "name": "send",
        "description": "Send one email.",
        "input_schema": {
            "type": "object",
            "properties": {"to": _TEXT, "subject": _TEXT},
            "required": ["to", "subject"],
            "additionalProperties": False,
        },
    },
]

print("::part plain")
print(f"{agent_loop(scripted(), ASK)} Emails sent: {len(SENT)}")

print("::part cap")
SENT.clear()
# region cap
with wrap_messages(
    scripted(), store=STORE, spend_cap=0.10, run_id="email-ana"
) as client:
    print(agent_loop(client, ASK))  # the same loop

spend = run_report(STORE, "email-ana")["spend"]
print(f"charged ${spend['settled_usd']:.6f} of a ${spend['spend_cap']:.2f} cap")

try:
    with wrap_messages(
        scripted(), store=STORE, spend_cap=0.0005, run_id="email-ben"
    ) as client:
        agent_loop(client, ASK)
except BudgetExceeded as err:
    print(f"not sent: {err}")
# endregion

print("::part limits")


def stuck() -> FakeMessages:
    """A stub model that asks for the same contact again and again."""

    again = ToolCall("t1", "read_contact", json.dumps({"contact": "ana"}))
    return FakeMessages([ScriptedTurn(tool_calls=(again,))] * 10, model=MODEL)


# region limits
try:
    with wrap_messages(
        stuck(), store=STORE, spend_cap=0.10, run_id="email-gus", max_turns=4
    ) as client:
        agent_loop(client, ASK)
except LoopLimit as err:
    print(
        f"stopped by {err.name}: {err.count} of {err.limit}."
        " The next call was not sent."
    )
status = run_status(STORE, "email-gus")
print(f"the run reads {status.status}, stopped_by_limit={status.stopped_by_limit}")
# endregion

print("::part stored")
# region stored
again = scripted()
with wrap_messages(
    again, store=STORE, spend_cap=0.10, run_id="email-ana"
) as client:
    agent_loop(client, ASK)  # the same run id, started again
print(f"model calls: {len(again.calls)}; emails sent: {len(SENT)}")
# endregion

print("::part once")
SENT.clear()


class Died(SystemExit):
    """The process died. Nothing in the loop catches it."""


DIE_ONCE = [True]


# region once
def send(to: str, subject: str) -> str:
    SENT.append({"to": to, "subject": subject, "reference": current_step_key()})
    if DIE_ONCE and DIE_ONCE.pop():  # this demo kills the process once, right here
        raise Died("the process died after the mail server took the email")
    return "sent"


def find_sent(to: str, subject: str) -> str | None:  # asked before send runs again
    found = [row for row in SENT if row["reference"] == current_step_key()]
    return "sent" if found else None  # None: it is not there, so send runs


TOOLS["read_contact"] = durable_tool(read_contact, system="crm", access="read")
TOOLS["send"] = durable_tool(send, system="mail", reconcile=find_sent)


def start(run_id: str, **guards) -> str:  # one start of the agent, used below
    with wrap_messages(
        scripted(), store=STORE, spend_cap=0.10, run_id=run_id, **guards
    ) as client:
        return agent_loop(client, ASK)


# endregion

try:
    start("email-cy")
except Died as err:
    print(err)
# Rather than wait 30 seconds for the dead process's claim to end, move the clock.
with fake_clock() as clock:
    clock.advance(seconds=60)
    print(f"started again: {start('email-cy')} Emails sent: {len(SENT)}")

print("::part permissions")
SENT.clear()
# region permissions
POLICY = Policy(
    spend_cap=0.10,
    tools=frozenset({"crm", "mail"}),  # the most any run may touch
    tenant_tools={
        "north": None,
        "trial": frozenset({"crm:read"}),  # trial may not send
    },
)
# a refusal goes back to the model, and the loop goes on
TOOL_ERRORS += (PermissionDenied,)

model = scripted(last="I could not send the email: mail is not allowed here.")
with wrap_messages(
    model,
    store=STORE,
    spend_cap=0.10,
    run_id="email-di",
    tenant_id="trial",
    policy=POLICY,
) as client:
    print(agent_loop(client, ASK))
# endregion
refusal = model.calls[-1]["messages"][-1]["content"][0]
print(f"the model was told: {refusal['content'][:52]}")
print(f"emails sent: {len(SENT)}")

print("::part approval")
# region approval
TOOLS["send"] = durable_tool(
    send, system="mail", reconcile=find_sent, approval="review"
)

try:
    start("email-ed", tenant_id="north", policy=POLICY)
except RunSuspended as waiting:
    print(f"first start: waiting on {waiting.name}; emails sent: {len(SENT)}")
(asked,) = pending_approvals(STORE, "email-ed")  # what is asked, and its request id
to = asked["arguments"]["to"]
print(f"asked: {asked['tool']} to {to}, request {asked['request']}")
approve(
    STORE,
    "email-ed",
    "review",
    by="sam",
    request=asked["request"],
    note="good to go",
)
print(f"next start: {start('email-ed', tenant_id='north', policy=POLICY)}")
# endregion
print(f"emails sent: {len(SENT)}")

print("::part record")
# region record
report = run_report(STORE, "email-ed")
print(f"{report['status']}, ${report['spend']['settled_usd']:.6f} charged")
for step in report["steps"]:
    print(f"  {step['kind']} {step['name']}: {step['status']}")
# endregion

print("::part test")


# region test
def test_nothing_is_sent_before_a_person_approves() -> None:
    SENT.clear()
    try:
        start("test-1", tenant_id="north", policy=POLICY)
    except RunSuspended:
        assert SENT == []  # the send never ran
    (asked,) = pending_approvals(STORE, "test-1")
    approve(STORE, "test-1", "review", by="sam", request=asked["request"])
    answer = start("test-1", tenant_id="north", policy=POLICY)
    assert answer == "Sent a follow-up to Ana."
    # a finished run, started again
    start("test-1", tenant_id="north", policy=POLICY)
    assert len(SENT) == 1


test_nothing_is_sent_before_a_person_approves()
print("passed")
# endregion
print("::end")
