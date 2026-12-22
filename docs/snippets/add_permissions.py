"""Limit what an agent may touch: plain tools, then tools under an allow list."""

import tempfile
from pathlib import Path

from keel import (
    FakeMessages,
    PermissionDenied,
    Policy,
    ScriptedTurn,
    current_credential,
    durable_tool,
    run_status,
    wrap_messages,
)

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
SENT: list[dict] = []


def read_contact(contact: str) -> dict:
    return {"name": contact.title(), "email": f"{contact}@oakline.example"}


def send(to: str, body: str) -> str:
    SENT.append({"to": to, "body": body})
    return "sent"


# your loop: here, one model call and the tools it asked for
def agent_loop(client) -> str:
    contact = TOOLS["read_contact"]("ana")
    messages = [
        {
            "role": "user",
            "content": f"Draft a short follow-up to {contact['name']}.",
        }
    ]
    draft = client.messages.create(
        model="claude-haiku-5-5", max_tokens=1024, messages=messages
    )
    return TOOLS["send"](contact["email"], draft.content[0].text)


def anthropic_client() -> FakeMessages:  # anthropic.Anthropic() in your code
    return FakeMessages([ScriptedTurn(content="Hi Ana, following up on our call.")])


# region before
TOOLS = {"read_contact": read_contact, "send": send}  # the model may call either
# endregion

# region after
TOOLS = {
    "read_contact": durable_tool(read_contact, system="crm", access="read"),
    "send": durable_tool(send, system="mail", access="write"),
}
POLICY = Policy(
    spend_cap=0.10,
    tools=frozenset({"crm", "mail"}),  # the most any tenant may touch
    tenant_tools={
        "north": None,
        "trial": frozenset({"crm", "mail:read"}),  # trial may not send
    },
)


def follow_up(client, tenant: str) -> str:
    run = f"email-ana-{tenant}"
    with wrap_messages(
        client,
        store=STORE,
        spend_cap=0.10,
        run_id=run,
        tenant_id=tenant,
        policy=POLICY,
    ) as checked:
        return agent_loop(checked)  # your loop, unchanged


# endregion

print("::part refused")
# region refused
for tenant in ("north", "trial"):
    try:
        print(f"{tenant}: {follow_up(anthropic_client(), tenant)}")
    except PermissionDenied as err:
        print(f"{tenant}: {err}")
status = run_status(STORE, "email-ana-trial").status
print(f"emails sent: {len(SENT)}; trial's run: {status}")
# endregion
print("::part credential")


# region credential
def mail_token(tenant_id: str, system: str) -> str:  # your secret manager
    return {"north": "mt-north-4f9a2c"}[tenant_id]


@durable_tool(system="mail", access="read")
def mail_login() -> str:
    # a leak, to show what is stored
    return f"logged in with {current_credential()}"


with wrap_messages(
    anthropic_client(),
    store=STORE,
    spend_cap=0.10,
    run_id="login-north",
    tenant_id="north",
    policy=POLICY,
    credentials=mail_token,
):
    print(mail_login())
# endregion
