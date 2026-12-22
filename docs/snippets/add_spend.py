"""Cap what an agent spends: a plain Anthropic loop, then the loop under a cap."""

import tempfile
from pathlib import Path

from keel import BudgetExceeded, FakeMessages, ScriptedTurn, wrap_messages

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")


def agent_loop(client) -> str:  # your loop: here, one model call
    messages = [
        {"role": "user", "content": "Draft a short follow-up email to Ana."}
    ]
    response = client.messages.create(
        model="claude-haiku-5-5", max_tokens=1024, messages=messages
    )
    return response.content[0].text


def anthropic_client() -> FakeMessages:  # anthropic.Anthropic() in your code
    return FakeMessages([ScriptedTurn(content="Hi Ana, following up on our call.")])


# region before
client = anthropic_client()
print(agent_loop(client))
# endregion

# region after
with wrap_messages(
    client, store=STORE, spend_cap=0.50, run_id="email-ana"
) as capped:
    print(agent_loop(capped))
# endregion

# region refused
try:
    with wrap_messages(
        client, store=STORE, spend_cap=0.0001, run_id="email-ben"
    ) as capped:
        agent_loop(capped)
except BudgetExceeded as err:
    print(f"not sent: {err}")
# endregion
