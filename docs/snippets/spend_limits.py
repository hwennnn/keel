"""Stop a runaway loop with loop limits, and cap a tenant per day, not for ever."""

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from keel import (
    BudgetExceeded,
    Cap,
    FakeMessages,
    LoopLimit,
    Policy,
    ScriptedTurn,
    ToolCall,
    durable_tool,
    run_status,
    wrap_messages,
)
from keel.testing import fake_clock

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
MODEL = "claude-haiku-5-5"


@durable_tool(system="search", access="read")
def company_news(company: str) -> str:
    return f"{company.title()} Studio opened a second office this month."


def agent_loop(client) -> str:  # your loop, with no limit of its own
    messages: list = [
        {"role": "user", "content": "Write a follow-up email to Ana."}
    ]
    while True:
        reply = client.messages.create(
            model=MODEL, max_tokens=1000, messages=messages
        )
        if reply.stop_reason != "tool_use":
            return reply.content[0].text
        messages.append({"role": "assistant", "content": reply.content})
        results = [
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": company_news(**block.input),
            }
            for block in reply.content
            if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})


# a model that searches for the same thing again and again
def stuck() -> FakeMessages:
    search = ToolCall("t1", "company_news", json.dumps({"company": "oakline"}))
    return FakeMessages([ScriptedTurn(tool_calls=(search,))] * 20, model=MODEL)


def one_draft() -> FakeMessages:  # one reply of 1,000 tokens
    return FakeMessages([ScriptedTurn(content="Thanks. " * 500)], model=MODEL)


print("::part limits")
# region limits
try:
    with wrap_messages(
        stuck(),
        store=STORE,
        spend_cap=0.50,
        run_id="email-ana",
        max_turns=10,
        max_repeats=3,
    ) as client:
        agent_loop(client)
except LoopLimit as err:
    print(f"{err.name}: {err.count} of {err.limit}. Nothing more was sent.")
print(f"the run reads {run_status(STORE, 'email-ana').status}")
# endregion

print("::part window")
# region window
POLICY = Policy(spend_cap=0.50, tenant_caps={"north": Cap(0.05, per="day")})
RATES = (0.0, 20.0)  # dollars per million input and output tokens: $0.02 a draft


def follow_up(run_id: str) -> str:
    with wrap_messages(
        one_draft(),
        store=STORE,
        spend_cap=0.50,
        run_id=run_id,
        rates=RATES,
        tenant_id="north",
        policy=POLICY,
    ) as client:
        agent_loop(client)
    return "drafted"


with fake_clock(datetime(2026, 3, 2, 9, 0, tzinfo=UTC)) as clock:
    print(f"monday: ben {follow_up('email-ben')}, cy {follow_up('email-cy')}")
    try:
        follow_up("email-di")
    except BudgetExceeded as err:
        print(f"monday: di not sent: {err}")
    clock.move_to(datetime(2026, 3, 3, 0, 5, tzinfo=UTC))  # five past midnight UTC
    print(f"tuesday: di {follow_up('email-di')}")
# endregion
print("::end")
