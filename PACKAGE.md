<img src="https://raw.githubusercontent.com/hwennnn/keel/main/website/app/icon.svg" width="72" height="72" alt="">

# Keel

Keel is a Python library that puts guardrails on the AI agent you already have. It wraps the
model client and the tools, and adds spend caps, writes that happen once, permissions,
approvals and a record of every run.

No server and no account: runs are stored in a SQLite file. Beta (0.6.1): a minor release can
still change the API, and [says how](https://hwennnn.github.io/keel/docs/reference/compatibility).

The distribution is `keel-runtime` and the import is `keel`.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install keel-runtime
```

You need Python 3.11 or newer, on macOS or Linux: `python3 --version` says which you have.
Windows is not tested yet.
`No matching distribution found for keel-runtime` means that Python is too old, as the 3.9 that
comes with Apple's command line tools is: install a newer one from
[python.org](https://www.python.org/downloads/) and make the environment again with it, such as
`python3.13 -m venv --clear .venv`.

Install an extra by name: `pip install "keel-runtime[serve]"`.
The extras are `serve`, `postgres`, `anthropic`, `openai`, `temporal`, `otel`, `pydantic-ai`,
`langgraph` and `openai-agents`; `import keel` needs none of them. `keel serve`, the HTTP API
and the dashboard, needs the `serve` extra. A live model call
through `provider_client()` needs the `anthropic` or `openai` extra.

## Quickstart

Your tool loop, unchanged, with Keel around the client and the tool. The program is complete
and runs offline: no server, no network, no API key.

<!-- program: docs/snippets/readme_loop.py -->
```python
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
```

```text
first start
  waiting on review.send.0: {'to': 'ana@oakline.example', 'body': 'Hi Ana'}
after sam approves
  mail server: sent to ana@oakline.example
  Sent. Model calls in all: 2
```

In your code `client` is `anthropic.Anthropic()`; `wrap_openai` does the same for OpenAI.
`run_id` names one piece of work: start it again with the same id and finished calls are read
from the store, not paid for again. Use a new id for new work. While a run waits,
`keel runs show email-ana --store agent.sqlite` prints the request and the command that approves it.
`keel runs report email-ana --store agent.sqlite` prints the run's record.

## What Keel adds

Spend caps and loop limits checked before each call, writes that happen once through
`reconcile`, permissions per tenant (each customer you run the agent for), approvals bound to the arguments a person saw, and a
record of every run. It works on your own loop and under the OpenAI Agents SDK, LangGraph and
Pydantic AI, and writes OpenTelemetry spans. The [docs](https://hwennnn.github.io/keel/docs)
have a page for each.

## Status and limits

- Beta, version 0.6.1, Python only. A 0.x minor release can still change the API: see [Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility).
- No streaming: a streamed call is refused before anything is sent. That is `stream=True` and the `stream()` methods on `wrap_messages` and `wrap_openai`, and the agent SDK adapters' stream methods.
- A wrapped loop has no `when` rules (run a step only if a condition holds) and no check steps (a last step that reads the real system, so the run is done only if it passes). Both need a [step list](https://hwennnn.github.io/keel/docs/add-keel/steps), where Keel runs the steps.
- A tool whose write cannot be read back can still write twice after a crash.
- Not tested against a live model provider in CI. [Crash cases](https://hwennnn.github.io/keel/docs/reference/crash-cases) lists what is tested.

## Next steps

- [Quickstart](https://hwennnn.github.io/keel/docs/getting-started/quickstart): install Keel and run a loop under it.
- [Run the full example](https://hwennnn.github.io/keel/docs/getting-started/examples): an email agent's tool loop with an approval, a crash, a spend cap and a refused call.
- [Add Keel to your agent](https://hwennnn.github.io/keel/docs/add-keel): one page per guardrail, each with a before and an after.
- [Why Keel](https://hwennnn.github.io/keel/docs/why-keel): when a provider spend limit, a tracing tool or Temporal is enough.
- [Run in production](https://hwennnn.github.io/keel/docs/guides/production), and [on Temporal](https://hwennnn.github.io/keel/docs/guides/temporal).
- [Upgrade](https://hwennnn.github.io/keel/docs/guides/upgrade): what to check first. From 0.5, raise the cap of a run that calls `live_complete` on a thread of a wrapped loop, or whose model client calls a second wrapped model or `run()`, and wait for such threads inside the block. From 0.4, raise the cap of a run whose tools, conditions, wrapped loop or model client call `live_complete`: the run now pays for those model calls. Upgrade every `keel serve --queue` server on a store. From 0.2, a reply cut at its output limit before any text is an error. From 0.1, set an account cap if your store may spend more than $10 a day, and on Postgres run `keel migrate`, then `keel grants --apply`.
- [Changelog](https://github.com/hwennnn/keel/blob/main/CHANGELOG.md) · [Issues](https://github.com/hwennnn/keel/issues)

Apache-2.0. See [LICENSE](https://github.com/hwennnn/keel/blob/main/LICENSE).
