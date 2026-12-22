"""See what a run did: a loop that leaves no record, then one you can read back."""

import subprocess
import sys
import tempfile
from pathlib import Path

from keel import (
    FakeMessages,
    PermissionDenied,
    Policy,
    ScriptedTurn,
    durable_tool,
    run_report,
    wrap_messages,
)

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
# this agent may not touch mail
POLICY = Policy(spend_cap=0.10, tools=frozenset({"crm"}))


def anthropic_client() -> FakeMessages:  # anthropic.Anthropic() in your code
    return FakeMessages([ScriptedTurn(content="Hi Ana, following up on our call.")])


@durable_tool(system="crm", access="read")
def read_contact(contact: str) -> dict:
    return {"name": contact.title(), "email": f"{contact}@oakline.example"}


@durable_tool(system="mail")
def send(to: str, body: str) -> str:
    return "sent"


# your loop: here, one model call and the tools it asked for
def agent_loop(client) -> str:
    contact = read_contact("ana")
    messages = [
        {
            "role": "user",
            "content": f"Draft a short follow-up to {contact['name']}.",
        }
    ]
    draft = client.messages.create(
        model="claude-haiku-5-5", max_tokens=1024, messages=messages
    )
    return send(contact["email"], draft.content[0].text)


# region after
try:
    with wrap_messages(
        anthropic_client(),
        store=STORE,
        spend_cap=0.10,
        run_id="email-ana",
        policy=POLICY,
    ) as recorded:
        agent_loop(recorded)  # your loop, unchanged
except PermissionDenied:
    pass  # the refusal is in the record too
# endregion

print("::part read")
# region read
report = run_report(STORE, "email-ana")
spend = report["spend"]
spent, cap = spend["settled_usd"], spend["spend_cap"]
print(f"{report['status']}: ${spent:.6f} spent of ${cap:.2f}")
for step in report["steps"]:
    print(f"  {step['kind']} {step['name']}: {step['status']}")
for event in report["events"]:
    print(f"  {event['field']}: {event['value']['reason']}")
# endregion

print("::part show")
sys.stdout.flush()
subprocess.run(
    [sys.executable, "-m", "keel", "runs", "show", "email-ana", "--store", STORE],
    check=True,
)
print("::end")
