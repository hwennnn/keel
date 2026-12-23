"""A wrapped loop as a task that tick can start, and a model with no price."""

import tempfile
from pathlib import Path

from keel import (
    FakeMessages,
    FakeOpenAI,
    KeelError,
    ScriptedTurn,
    approve,
    durable_tool,
    pending_approvals,
    run_report,
    start_run,
    tick,
    wrap_messages,
    wrap_openai,
)

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
SENT: list[str] = []
ASK = [{"role": "user", "content": "Draft a short follow-up email."}]


@durable_tool(system="mail", approval="review")
def send(to: str, body: str) -> str:
    SENT.append(to)
    return "sent"


print("::part task")


# region task
# keel runs tick and keel serve call this with the stored input
def follow_up(call) -> str:
    contact = call.input["contact"]
    client = FakeMessages(
        [ScriptedTurn(content=f"Hi {contact.title()}, following up.")]
    )
    with wrap_messages(
        client,
        store=call.store,
        run_id=call.run_id,
        spend_cap=0.10,
        task="follow_up",
    ) as wrapped:
        draft = wrapped.messages.create(
            model="claude-haiku-5-5", max_tokens=1024, messages=ASK
        )
        return send(f"{contact}@oakline.example", draft.content[0].text)


TASKS = {"follow_up": follow_up}

first = start_run(
    TASKS, "follow_up", "email-ana", store=STORE, input={"contact": "ana"}
)
print(f"first start: {first.status}; emails sent: {len(SENT)}")
(asked,) = pending_approvals(STORE, "email-ana")
approve(STORE, "email-ana", "review", by="sam", request=asked["request"])
for ticked in tick(TASKS, STORE):  # what cron runs; no input is passed
    print(f"tick: {ticked.run_id} {ticked.outcome}; emails sent: {len(SENT)}")
# endregion

print("::part price")
# region price
client = FakeMessages([ScriptedTurn(content="Hi Ana.")], model="our-tuned-model")
try:
    with wrap_messages(
        client, store=STORE, spend_cap=0.10, run_id="email-ben"
    ) as wrapped:
        wrapped.messages.create(
            model="our-tuned-model", max_tokens=1024, messages=ASK
        )
except KeelError as err:  # UnknownPrice: Keel will not guess what the call costs
    print(f"{type(err).__name__}, and the model was not called")
rates = (0.80, 4.00)  # your price: dollars per million input and output tokens
with wrap_messages(
    client, store=STORE, spend_cap=0.10, run_id="email-ben", rates=rates
) as wrapped:
    wrapped.messages.create(model="our-tuned-model", max_tokens=1024, messages=ASK)
charged = run_report(STORE, "email-ben")["spend"]["settled_usd"]
print(f"with rates=: charged ${charged:.6f}")
# endregion

print("::part openai")
# region openai
# openai.OpenAI() in your code
openai_client = FakeOpenAI([ScriptedTurn(content="Hi Cy, following up.")])
with wrap_openai(
    openai_client, store=STORE, spend_cap=0.10, run_id="email-cy"
) as wrapped:
    reply = wrapped.chat.completions.create(model="gpt-6-luna", messages=ASK)
print(reply.choices[0].message.content)
# endregion

print("::end")
