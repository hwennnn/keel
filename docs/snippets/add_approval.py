"""Require approval: a loop that sends unasked, then one whose send waits."""

import tempfile
from pathlib import Path

from keel import (
    ApprovalDenied,
    FakeMessages,
    KeelError,
    RunSuspended,
    ScriptedTurn,
    approve,
    deny,
    durable_tool,
    pending_approvals,
    run_status,
    wait_for_approval,
    wrap_messages,
)

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
SENT: list[dict] = []
MODEL = "claude-haiku-5-5"
ASK = [{"role": "user", "content": "Draft a short follow-up email."}]
CRM = {name: f"{name}@oakline.example" for name in ("ana", "ben", "cy", "ed")}
WRITTEN_BEFORE = {"ben@oakline.example"}  # contacts we have emailed already


def anthropic_client() -> FakeMessages:  # anthropic.Anthropic() in your code
    return FakeMessages([ScriptedTurn(content="Hi, following up on our call.")])


def send(to: str, body: str) -> str:
    SENT.append({"to": to, "body": body})
    return "sent"


# region before
TOOLS = {"send": send}


def agent_loop(client, to: str) -> str:  # your loop: here, one draft and one send
    draft = client.messages.create(model=MODEL, max_tokens=1024, messages=ASK)
    return TOOLS["send"](to, draft.content[0].text)  # nobody was asked


# endregion


# region after
def first_contact(to: str, body: str) -> bool:  # gets the call's arguments
    return to not in WRITTEN_BEFORE


TOOLS["send"] = durable_tool(
    send,
    system="mail",
    approval="review",  # the approval's name
    approval_when=first_contact,  # which calls need one
)


def follow_up(contact: str) -> str:
    with wrap_messages(
        anthropic_client(), store=STORE, spend_cap=0.10, run_id=f"email-{contact}"
    ) as client:
        return agent_loop(client, CRM[contact])  # your loop, unchanged


# endregion

# region decide
try:
    follow_up("ana")
except RunSuspended as waiting:
    print(f"ana: waiting on {waiting.name}; the process can exit")
# the request, its id and arguments
(asked,) = pending_approvals(STORE, "email-ana")
print(f"asked: {asked['tool']} {asked['arguments']['to']}")
decision = approve(
    STORE,
    "email-ana",
    "review",
    by="sam",
    request=asked["request"],
    note="good to go",
)
print(f"{decision['decision']} by {decision['by']}; next start: {follow_up('ana')}")
print(f"ben, written to before: {follow_up('ben')}, without a review")
# endregion

# region stopped
try:
    follow_up("cy")
except RunSuspended:
    (asked,) = pending_approvals(STORE, "email-cy")
    deny(
        STORE,
        "email-cy",
        "review",
        by="sam",
        request=asked["request"],
        note="wrong tone",
    )
try:
    follow_up("cy")
except ApprovalDenied as err:
    status = run_status(STORE, "email-cy").status
    print(f"cy: {type(err).__name__}; the run reads {status}")
try:
    follow_up("ed")
except RunSuspended:
    (asked,) = pending_approvals(STORE, "email-ed")
    approve(STORE, "email-ed", "review", by="sam", request=asked["request"])
CRM["ed"] = "ed@elsewhere.example"  # the address changed while the run waited
try:
    follow_up("ed")
except KeelError as err:  # ApprovedForOtherArguments
    print(f"ed: {type(err).__name__}; the call was not run")
print(f"emails sent: {len(SENT)}")
# endregion

print("::part inside")


# region inside
def reviewed_send(to: str, body: str) -> str:
    print("  the function starts")  # runs again after the decision
    wait_for_approval("check")  # one decision for this call and its arguments
    return send(to, body)


checked = durable_tool(reviewed_send, name="send", system="mail")
with wrap_messages(
    anthropic_client(), store=STORE, spend_cap=0.10, run_id="email-fay"
) as client:
    try:
        checked("fay@oakline.example", "Hi Fay.")
    except RunSuspended as waiting:
        print(f"waiting on {waiting.name}")
(asked,) = pending_approvals(STORE, "email-fay")
approve(STORE, "email-fay", asked["step"], by="sam", request=asked["request"])
with wrap_messages(
    anthropic_client(), store=STORE, spend_cap=0.10, run_id="email-fay"
) as client:
    print(checked("fay@oakline.example", "Hi Fay."))
# endregion
print("::end")
