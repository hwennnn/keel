"""A tool loop written against the OpenAI Chat Completions and Responses APIs, with a fake.

The tests wrap it with ``wrap_openai``. Run as a script, it runs the chat loop once from the
environment, as ``tests/byo_messages.py`` does.
"""

from __future__ import annotations

import json
import os
import signal
from contextlib import closing
from types import SimpleNamespace

from keel import durable_tool, wrap_openai
from keel.spend.pricing import GPT5_MINI, cost_usd

MODEL = GPT5_MINI
EXAMPLE_ANSWER = "Noted."
TURN_IN = 100
TURN_OUT = 100_000
TURN_COST = cost_usd(MODEL, TURN_IN, TURN_OUT)
_CALL_LOG = "KEEL_BYO_CALL_LOG"
_KILL_AFTER = "KEEL_BYO_KILL_AFTER"

CHAT_TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Read the note.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    },
)
RESPONSE_TOOLS = (
    {
        "type": "function",
        "name": "lookup",
        "description": "Read the note.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
)


def client_for():
    """The client the loop already had: a recorded fake that opens no socket."""

    return FakeOpenAI()


def run_chat(client, lookup=None) -> str:
    """Stop when the model stops asking for a tool. This function is the loop."""

    messages: list = [{"role": "user", "content": "Look up the note."}]
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=256,
            messages=messages,
            tools=CHAT_TOOLS,
        )
        choice = response.choices[0]
        if choice.finish_reason != "tool_calls":
            return choice.message.content or ""
        messages.append(choice.message)
        for call in choice.message.tool_calls or ():
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": _lookup_result(call.function.arguments, lookup),
                }
            )


def run_responses(client, lookup=None) -> str:
    """The Responses API loop. Each turn continues from ``response.id``."""

    items: list = [{"role": "user", "content": "Look up the note."}]
    previous = None
    while True:
        kwargs = {
            "model": MODEL,
            "max_output_tokens": 256,
            "input": items,
            "tools": RESPONSE_TOOLS,
        }
        if previous:
            kwargs["previous_response_id"] = previous
        response = client.responses.create(**kwargs)
        previous = response.id
        calls = [item for item in response.output if getattr(item, "type", None) == "function_call"]
        if not calls:
            return _response_text(response)
        items = []
        for call in calls:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": _lookup_result(call.arguments, lookup),
                }
            )


def main() -> int:
    """Run the chat loop once under ``wrap_openai``, configured by the environment."""

    store = os.environ["KEEL_BYO_STORE"]
    run_id = os.environ["KEEL_BYO_RUN"]
    lookup = durable_tool(_lookup, store=store, run_id=run_id, name="lookup")
    with closing(
        wrap_openai(
            client_for(),
            store=store,
            spend_cap=float(os.environ["KEEL_BYO_SPEND_CAP"]),
            run_id=run_id,
            after_turn=_kill_after if os.environ.get(_KILL_AFTER, "").strip() else None,
        )
    ) as client:
        print(run_chat(client, lookup))
    return 0


def _kill_after(completed: int) -> None:
    """Test hook. Installed only when KEEL_BYO_KILL_AFTER is set."""

    raw = os.environ.get(_KILL_AFTER, "").strip()
    if not raw:
        return
    try:
        limit = int(raw)
    except ValueError:
        return
    if limit >= 1 and completed >= limit:
        os.kill(os.getpid(), signal.SIGKILL)


class FakeOpenAI:
    """Recorded Chat Completions and Responses. No socket and no key."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_ChatScript())
        self.responses = _ResponsesScript()


class _ChatScript:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def create(self, **kwargs):
        index = _assistant_count(kwargs.get("messages") or ())
        self.calls.append(index)
        _log_call(index)
        usage = SimpleNamespace(prompt_tokens=TURN_IN, completion_tokens=TURN_OUT)
        if index == 0:
            call = SimpleNamespace(
                id="call_lookup",
                type="function",
                function=SimpleNamespace(name="lookup", arguments='{"q": "note"}'),
            )
            message = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
            return SimpleNamespace(
                model=MODEL,
                usage=usage,
                choices=[SimpleNamespace(finish_reason="tool_calls", message=message)],
            )
        if index == 1:
            message = SimpleNamespace(role="assistant", content=EXAMPLE_ANSWER, tool_calls=None)
            return SimpleNamespace(
                model=MODEL,
                usage=usage,
                choices=[SimpleNamespace(finish_reason="stop", message=message)],
            )
        raise RuntimeError(f"chat script has 2 turns; transcript asked for {index}")


class _ResponsesScript:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def create(self, **kwargs):
        prev = kwargs.get("previous_response_id")
        index = 0 if not (isinstance(prev, str) and prev.strip()) else 1
        self.calls.append(index)
        _log_call(index)
        usage = SimpleNamespace(input_tokens=TURN_IN, output_tokens=TURN_OUT)
        if index == 0:
            return SimpleNamespace(
                id="resp_lookup",
                model=MODEL,
                status="completed",
                usage=usage,
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_lookup",
                        name="lookup",
                        arguments='{"q": "note"}',
                    )
                ],
            )
        if index == 1:
            return SimpleNamespace(
                id="resp_done",
                model=MODEL,
                status="completed",
                usage=usage,
                output=[
                    SimpleNamespace(
                        type="message",
                        role="assistant",
                        content=[SimpleNamespace(type="output_text", text=EXAMPLE_ANSWER)],
                    )
                ],
            )
        raise RuntimeError(f"responses script has 2 turns; transcript asked for {index}")


def _assistant_count(messages) -> int:
    found = 0
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", "")
        if role == "assistant":
            found += 1
    return found


def _lookup(q: str) -> str:
    """Side effect, then the note. A resume returns the stored note."""

    path = os.environ.get("KEEL_BYO_TOOL_LOG", "").strip()
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("lookup\n")
            handle.flush()
            os.fsync(handle.fileno())
    return "the note is ready" if q == "note" else q


def _lookup_result(arguments, lookup) -> str:
    if lookup is None:
        return "the note is ready"
    try:
        payload = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        payload = {}
    query = str(payload.get("q") or "") if isinstance(payload, dict) else ""
    return lookup(query)


def _response_text(response) -> str:
    parts: list[str] = []
    for item in response.output or ():
        if getattr(item, "type", None) != "message":
            continue
        for block in getattr(item, "content", None) or ():
            if getattr(block, "type", None) == "output_text":
                parts.append(str(getattr(block, "text", "") or ""))
    return "".join(parts)


def _log_call(index: int) -> None:
    path = os.environ.get(_CALL_LOG, "").strip()
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{index}\n")
        handle.flush()
        os.fsync(handle.fileno())


if __name__ == "__main__":
    raise SystemExit(main())
