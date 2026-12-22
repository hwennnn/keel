"""See what a run waits on: each request's id, tool and arguments, before deciding.

The store is ``pending.sqlite`` in the working directory, so ``keel runs show``
reads the same run afterwards. No other sample uses that file or the run id
``email-pat``.
"""

from keel import (
    FakeMessages,
    RunSuspended,
    ScriptedTurn,
    durable_tool,
    pending_approvals,
    wrap_messages,
)

STORE = "pending.sqlite"
ASK = [{"role": "user", "content": "Draft a short follow-up email."}]


@durable_tool(system="mail", approval="review")
def send(to: str, body: str) -> str:
    return "sent"


client = FakeMessages([ScriptedTurn(content="Hi Pat, following up on our call.")])
try:
    with wrap_messages(
        client, store=STORE, spend_cap=0.10, run_id="email-pat"
    ) as wrapped:
        draft = wrapped.messages.create(
            model="claude-haiku-5-5", max_tokens=1024, messages=ASK
        )
        send("pat@oakline.example", draft.content[0].text)
except RunSuspended:
    pass  # the send waits for a person, and the process can exit

# region pending
for asked in pending_approvals(STORE, "email-pat"):
    print(
        f"{asked['step']} {asked['tool']} {asked['arguments']}"
        f" request {asked['request']}"
    )
# endregion
