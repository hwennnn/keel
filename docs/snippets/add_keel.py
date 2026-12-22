"""The plain tool loop the add-keel pages use, then the same loop under Keel."""

import tempfile
from pathlib import Path

from keel import (
    FakeMessages,
    ScriptedTurn,
    ToolCall,
    durable_tool,
    run_status,
    wrap_messages,
)

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
MODEL = "claude-haiku-5-5"
ASK = [{"role": "user", "content": "Send Ana a follow-up."}]


def anthropic_client() -> FakeMessages:  # anthropic.Anthropic() in your code
    ask = ToolCall("t1", "send", '{"to": "ana@oakline.example", "body": "Hi Ana"}')
    return FakeMessages(
        [ScriptedTurn(tool_calls=(ask,)), ScriptedTurn(content="Sent.")]
    )


# region before
def send(to: str, body: str) -> str:  # a tool that writes
    return "sent"


TOOLS = {"send": send}


def call_tool(call) -> dict:
    result = TOOLS[call.name](**call.input)
    return {"type": "tool_result", "tool_use_id": call.id, "content": result}


def agent_loop(client) -> str:  # call the model until it stops asking for tools
    messages = list(ASK)
    while True:
        reply = client.messages.create(
            model=MODEL, max_tokens=1024, messages=messages
        )
        if reply.stop_reason != "tool_use":
            return reply.content[0].text
        results = [call_tool(b) for b in reply.content if b.type == "tool_use"]
        messages.append({"role": "assistant", "content": reply.content})
        messages.append({"role": "user", "content": results})


client = anthropic_client()
print(agent_loop(client))
# endregion

client = anthropic_client()

# region after
TOOLS["send"] = durable_tool(send, system="mail")  # name the system it touches

with wrap_messages(
    client, store=STORE, run_id="email-ana", spend_cap=0.50
) as guarded:
    print(agent_loop(guarded))  # your loop, unchanged
# endregion

status = run_status(STORE, "email-ana")
print(f"run email-ana: {status.status}, ${status.charged_usd:.6f} of a $0.50 cap")
