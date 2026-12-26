"""The tool calls a stored model reply asks for, read from every part of it that can hold one."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from typing import Any

from keel.integrations._guard import key_safe

# Calls in a Responses reply that OpenAI runs itself and that ask nothing of the loop. A kind
# that is not listed counts as the loop's when it has a ``call_id``: its answer has to come from
# somewhere, and a call too many is only named.
_OPENAI_RUNS = frozenset(
    {
        "clock_call",
        "code_interpreter_call",
        "file_search_call",
        "image_generation_call",
        "mcp_call",
        "web_search_call",
    }
)
# The same in an Anthropic message.
_ANTHROPIC_RUNS = frozenset({"mcp_tool_use", "server_tool_use"})
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def asked_calls(turn: str, reply: dict[str, Any]) -> set[str]:
    """The names of the ``durable_tool`` calls the reply of ``turn`` asks for, as an agent SDK
    keys them: ``tool:{name}:id-{call id}``. A call without an id is named by its turn and its
    number there, since nothing else tells it from the next one.

    ``tool_calls`` holds the function calls every wrapper reads. ``raw``, the reply as an SDK
    gave it, has the rest: a custom, shell, patch or computer call, and the other choices of a
    reply with ``n=``. The loop is handed that whole reply, so it can act on them too.
    """

    raw = reply.get("raw")
    sdk = raw.get("body") if isinstance(raw, dict) else None
    listed = ((call.get("name"), call.get("call_id")) for call in _dicts(reply.get("tool_calls")))
    return {
        name
        for calls in (listed, _in_sdk_reply(sdk if isinstance(sdk, dict) else {}))
        for name in _names(turn, calls)
    }


def _names(turn: str, calls: Iterator[tuple[object, object]]) -> Iterator[str]:
    unnumbered: Counter[str] = Counter()
    for tool, call_id in calls:
        # A missing id was stored as the text "None" by some wrappers.
        safe = None if call_id == "None" else key_safe(call_id)
        if safe is None:
            safe = key_safe(f"{_UNSAFE.sub('.', turn)}.{unnumbered[str(tool)]}")
            unnumbered[str(tool)] += 1
        yield storable(f"tool:{tool}:id-{safe}")


def storable(name: str) -> str:
    """``name`` as a store and a shell can take it: half a surrogate pair, which a model's reply
    can hold, is written out as ``\\udXXX``. No step is stored under such a name."""

    return name.encode("utf-8", "backslashreplace").decode()


def _in_sdk_reply(body: dict[str, Any]) -> Iterator[tuple[object, object]]:
    """The name and the id of each call in an SDK's reply that the caller has to run."""

    items = _dicts(body.get("output"))
    answered = {
        str(item.get("call_id")) for item in items if str(item.get("type")).endswith("_call_output")
    }
    for item in items:
        if _is_the_loops(item) and str(item.get("call_id")) not in answered:
            yield item.get("name") or item["type"], item.get("call_id") or item.get("id")
    for choice in _dicts(body.get("choices")):
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        for call in _dicts(message.get("tool_calls")):
            # ``function``, ``custom``, or a kind that came later, under its own name.
            kind = str(call.get("type") or "function")
            held = call.get(kind) or call.get("function")
            yield (held.get("name") if isinstance(held, dict) else None) or kind, call.get("id")
        # What Chat Completions had before ``tool_calls``.
        if isinstance(old := message.get("function_call"), dict):
            yield old.get("name") or "function_call", None
    for block in _dicts(body.get("content")):
        kind = str(block.get("type"))
        if kind.endswith("tool_use") and kind not in _ANTHROPIC_RUNS:
            yield block.get("name") or kind, block.get("id")


def _is_the_loops(item: dict[str, Any]) -> bool:
    """Whether the caller runs this item of a Responses reply, and not OpenAI."""

    kind = str(item.get("type"))
    if kind == "function_call":
        return True
    if not kind.endswith("_call") or kind in _OPENAI_RUNS or item.get("execution") == "server":
        return False
    # A shell call in a container of OpenAI's.
    place = item.get("environment")
    if isinstance(place, dict) and place.get("type") == "container_reference":
        return False
    return bool(item.get("call_id"))


def _dicts(value: object) -> list[dict[str, Any]]:
    return [one for one in value if isinstance(one, dict)] if isinstance(value, list) else []
