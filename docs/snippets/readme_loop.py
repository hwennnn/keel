from keel import FakeMessages, RunSuspended, ScriptedTurn, ToolCall
from keel import approve, durable_tool, pending_approvals, wrap_messages


def send(to: str, body: str) -> str:  # your tool
    print(f"  mail server: sent to {to}")
    return "sent"


def agent_loop(client, tools) -> str:  # your loop: stops when no tool is asked for
    messages = [{"role": "user", "content": "Send Ana a follow-up."}]
    while True:
        reply = client.messages.create(
            model="claude-haiku-5-5", max_tokens=1024, messages=messages
        )
        if reply.stop_reason != "tool_use":
            return reply.content[0].text
        calls = [b for b in reply.content if b.type == "tool_use"]
        results = [
            {
                "type": "tool_result",
                "tool_use_id": b.id,
                "content": tools[b.name](**b.input),
            }
            for b in calls
        ]
        messages.append({"role": "assistant", "content": reply.content})
        messages.append({"role": "user", "content": results})


ask = ToolCall("t1", "send", '{"to": "ana@oakline.example", "body": "Hi Ana"}')
turns = [ScriptedTurn(tool_calls=(ask,)), ScriptedTurn(content="Sent.")]
client = FakeMessages(turns)  # stand-in

# Keel: each turn is capped and stored, and each send waits for a person.
tools = {"send": durable_tool(send, system="mail", approval="review")}
for start in ("first start", "after sam approves"):
    print(start)
    with wrap_messages(
        client, store="agent.sqlite", run_id="email-ana", spend_cap=0.05
    ) as guarded:
        try:
            answer = agent_loop(guarded, tools)  # your loop, unchanged
            print(f"  {answer} Model calls in all: {len(client.calls)}")
        except RunSuspended:  # the process may exit here and wait for days
            (asked,) = pending_approvals("agent.sqlite", "email-ana")
            print(f"  waiting on {asked['step']}: {asked['arguments']}")
            approve(
                "agent.sqlite",
                "email-ana",
                asked["step"],
                by="sam",
                request=asked["request"],
            )
