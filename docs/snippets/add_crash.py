"""Survive a crash: a loop that pays for a turn twice, then one that replays it."""

import tempfile
from pathlib import Path

from keel import FakeMessages, ScriptedTurn, wrap_messages

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
MODEL = "claude-haiku-5-5"


def anthropic_client() -> FakeMessages:  # anthropic.Anthropic() in your code
    turns = [
        ScriptedTurn(content="Ana runs Oakline Studio."),
        ScriptedTurn(content="Hi Ana!"),
    ]
    return FakeMessages(turns, model=MODEL)


class DiesAfterFirstTurn:
    """A plain client that counts model calls and dies after the first one."""

    def __init__(self, client: FakeMessages, die: bool) -> None:
        self.messages, self.client, self.die, self.calls = self, client, die, 0

    def create(self, **request):
        reply = self.client.messages.create(**request)
        self.calls += 1
        if self.die:
            raise SystemExit("the process died")
        return reply


# region before
def agent_loop(client) -> str:  # your loop: here, two model turns
    messages = [
        {"role": "user", "content": "Research Ana, then draft a follow-up email."}
    ]
    for _turn in range(2):
        reply = client.messages.create(
            model=MODEL, max_tokens=1024, messages=messages
        )
        messages.append({"role": "assistant", "content": reply.content[0].text})
        messages.append({"role": "user", "content": "Go on."})
    return reply.content[0].text


# endregion

first, second = (
    DiesAfterFirstTurn(anthropic_client(), die) for die in (True, False)
)
try:
    agent_loop(first)
except SystemExit:
    agent_loop(second)  # starts from the top: the first turn is paid for again
print(f"plain loop, started again: {first.calls + second.calls} model calls")


# region after
def follow_up(client, after_turn=None) -> str:
    with wrap_messages(
        client,
        store=STORE,
        spend_cap=0.10,
        run_id="email-ana",
        after_turn=after_turn,
    ) as durable:
        return agent_loop(durable)  # your loop, unchanged


# endregion


# region kill
# called after each real model call, once its reply is stored
def die(turn: int) -> None:
    raise SystemExit("the process died")


first, second, third = anthropic_client(), anthropic_client(), anthropic_client()
try:
    follow_up(first, after_turn=die)
except SystemExit:
    print(f"same run id, started again: {follow_up(second)}")
calls = len(first.calls) + len(second.calls)
print(f"wrapped loop, started again: {calls} model calls")
follow_up(third)
print(f"the finished run, started once more: {len(third.calls)} model calls")
# endregion
