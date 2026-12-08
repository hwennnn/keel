"""A tool loop written against the Anthropic Messages API, with a recorded fake client.

The tests wrap it with ``wrap_messages``. Run as a script, it runs the loop once from the
environment (``KEEL_BYO_STORE``, ``KEEL_BYO_RUN``, ``KEEL_BYO_SPEND_CAP``), and
``KEEL_BYO_KILL_AFTER`` kills the process with SIGKILL after that many turns.
"""

from __future__ import annotations

import json
import os
import signal
from contextlib import closing
from types import SimpleNamespace

from keel import durable_tool, wrap_messages
from keel.spend.pricing import HAIKU, cost_usd

MODEL = HAIKU
EXAMPLE_ANSWER = "Noted."
TURN_IN = 100
TURN_OUT = 100_000
TURN_COST = cost_usd(MODEL, TURN_IN, TURN_OUT)
_CALL_LOG = "KEEL_BYO_CALL_LOG"
_KILL_AFTER = "KEEL_BYO_KILL_AFTER"

TOOLS = (
    {
        "name": "lookup",
        "description": "Read the note.",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
)


def client_for():
    """The client the loop already had: a recorded fake that opens no socket."""

    return FakeMessages(_script())


def run_loop(client, lookup=None) -> str:
    """Stop when the model stops asking for a tool. This function is the loop."""

    messages: list = [{"role": "user", "content": "Look up the note."}]
    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=256,
            messages=messages,
            tools=TOOLS,
        )
        if response.stop_reason != "tool_use":
            return _text(response)
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": _tool_result(response, lookup)})


def main() -> int:
    """Run the loop once under ``wrap_messages``, configured by the environment."""

    store = os.environ["KEEL_BYO_STORE"]
    run_id = os.environ["KEEL_BYO_RUN"]
    lookup = durable_tool(_lookup, store=store, run_id=run_id, name="lookup")
    with closing(
        wrap_messages(
            client_for(),
            store=store,
            spend_cap=float(os.environ["KEEL_BYO_SPEND_CAP"]),
            run_id=run_id,
            after_turn=_kill_after if os.environ.get(_KILL_AFTER, "").strip() else None,
        )
    ) as client:
        print(run_loop(client, lookup))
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


class FakeMessages:
    """Recorded Messages responses. ``calls`` is the transcript index of each create."""

    def __init__(self, turns: list) -> None:
        self._turns = list(turns)
        self.calls: list[int] = []
        self.messages = self

    def create(self, **kwargs):
        index = _assistant_count(kwargs.get("messages") or ())
        self.calls.append(index)
        _log_call(index)
        if index >= len(self._turns):
            raise RuntimeError(f"script has {len(self._turns)} turns; transcript asked for {index}")
        return self._turns[index]


def _script() -> list:
    usage = SimpleNamespace(input_tokens=TURN_IN, output_tokens=TURN_OUT)
    tool = SimpleNamespace(
        stop_reason="tool_use",
        model=MODEL,
        usage=usage,
        content=(
            SimpleNamespace(
                type="tool_use",
                id="toolu_lookup",
                name="lookup",
                input={"q": "note"},
            ),
        ),
    )
    done = SimpleNamespace(
        stop_reason="end_turn",
        model=MODEL,
        usage=usage,
        content=(SimpleNamespace(type="text", text=EXAMPLE_ANSWER),),
    )
    return [tool, done]


def _assistant_count(messages) -> int:
    found = 0
    for message in messages:
        role = message["role"] if isinstance(message, dict) else getattr(message, "role", "")
        if role == "assistant":
            found += 1
    return found


def _log_call(index: int) -> None:
    path = os.environ.get(_CALL_LOG, "").strip()
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{index}\n")
        handle.flush()
        os.fsync(handle.fileno())


def _text(response) -> str:
    parts: list[str] = []
    for block in response.content or ():
        kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if kind == "text":
            raw = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
            parts.append(str(raw))
    return "".join(parts)


def _lookup(q: str) -> str:
    """Side effect, then the note. A resume returns the stored note."""

    _note_effect()
    return "the note is ready" if q == "note" else q


def _note_effect() -> None:
    path = os.environ.get("KEEL_BYO_TOOL_LOG", "").strip()
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("lookup\n")
        handle.flush()
        os.fsync(handle.fileno())


def _tool_result(response, lookup=None) -> list:
    blocks = []
    for block in response.content or ():
        kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if kind != "tool_use":
            continue
        call_id = block.get("id") if isinstance(block, dict) else getattr(block, "id", "")
        name = block.get("name") if isinstance(block, dict) else getattr(block, "name", "")
        raw = block.get("input") if isinstance(block, dict) else getattr(block, "input", {})
        if name == "lookup" and lookup is not None:
            query = str((raw or {}).get("q") or "") if isinstance(raw, dict) else ""
            found = lookup(query)
        elif name == "lookup":
            found = "the note is ready"
        else:
            found = json.dumps(raw or {})
        blocks.append({"type": "tool_result", "tool_use_id": str(call_id or ""), "content": found})
    return blocks


if __name__ == "__main__":
    raise SystemExit(main())
