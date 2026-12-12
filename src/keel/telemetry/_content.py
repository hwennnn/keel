"""Prompts, replies and tool arguments as the GenAI conventions shape them, redacted first.

Nothing here runs unless content capture is on. Every text is first masked as every other
surface shows it (``mask_secrets``: secret-named fields in any shape, then the text
patterns), then goes through the display scrub logs use (``scrub_message``): each secret a
tenant's runs resolved in this process and each provider key, in every form.
Values are then cut to ``LIMIT`` characters, so one long transcript cannot fill a span.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from keel.runtime.credentials import REDACTED, all_known_secrets, scrub, scrub_message
from keel.runtime.secret_names import is_secret, mask_secrets

# The most characters one text keeps. The rest is replaced by a note of how much was cut.
LIMIT = 8000
_MAX_DEPTH = 8
_MAX_ITEMS = 200


def text(value: object) -> str:
    """``value`` as redacted, bounded text."""

    raw = value if isinstance(value, str) else _dump(value)
    clean = scrub_message(mask_secrets(raw, REDACTED), all_known_secrets())
    if len(clean) <= LIMIT:
        return clean
    return f"{clean[:LIMIT]}... [{len(clean) - LIMIT} more characters]"


def value(raw: object) -> Any:
    """``raw`` as a redacted value an attribute can hold: text, numbers, lists and maps.

    It is masked as every way out masks it first (``mask_secrets``), then loses each known
    secret, then each text is cut (``_clean``)."""

    shown = mask_secrets(_plain(raw, 0), REDACTED)
    return _clean(scrub(shown, all_known_secrets()), 0)


def input_messages(messages: Iterable[Any]) -> tuple[list[Any], list[Any]]:
    """``(system instructions, chat history)`` for a request's messages."""

    system: list[Any] = []
    history: list[Any] = []
    for message in messages:
        role = str(getattr(message, "role", "") or "user")
        content = getattr(message, "content", "")
        if role == "system":
            system.append({"type": "text", "content": text(content)})
            continue
        parts: list[Any] = []
        if role == "tool":
            part = {"type": "tool_call_response", "response": text(content)}
            call_id = str(getattr(message, "tool_call_id", "") or "")
            if call_id:
                part["id"] = call_id
            parts.append(part)
        elif content:
            parts.append({"type": "text", "content": text(content)})
        parts.extend(_tool_calls(getattr(message, "tool_calls", ()) or ()))
        history.append({"role": role, "parts": parts})
    return system, history


def output_messages(completion: Any) -> list[Any]:
    """The one assistant message a completion is."""

    parts: list[Any] = []
    content = getattr(completion, "content", "")
    if content:
        parts.append({"type": "text", "content": text(content)})
    parts.extend(_tool_calls(getattr(completion, "tool_calls", ()) or ()))
    return [{"role": "assistant", "parts": parts}]


def prompt(said: object) -> list[Any]:
    return [{"role": "user", "parts": [{"type": "text", "content": text(said)}]}]


def reply(said: object) -> list[Any]:
    return [{"role": "assistant", "parts": [{"type": "text", "content": text(said)}]}]


def arguments(args: Iterable[Any], kwargs: Mapping[str, Any]) -> Any:
    """A tool call's arguments as one map; positional ones are listed under ``args``."""

    packed: dict[str, Any] = dict(kwargs)
    positional = list(args)
    if positional:
        packed["args"] = positional
    return value(packed)


def _tool_calls(calls: Iterable[Any]) -> list[Any]:
    parts = []
    for call in calls:
        part: dict[str, Any] = {"type": "tool_call", "name": str(getattr(call, "name", ""))}
        call_id = str(getattr(call, "call_id", "") or "")
        if call_id:
            part["id"] = call_id
        raw = getattr(call, "arguments", None)
        if raw:
            part["arguments"] = _arguments(raw)
        parts.append(part)
    return parts


def _arguments(raw: object) -> Any:
    """A model's arguments: the parsed JSON when it parses, else the redacted text."""

    if isinstance(raw, str):
        try:
            return value(json.loads(raw))
        except ValueError:
            return text(raw)
    return value(raw)


def _dump(raw: object) -> str:
    try:
        return json.dumps(raw, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return str(raw)


def _plain(raw: object, depth: int) -> Any:
    """``raw`` as JSON-like data, with anything else as its text."""

    if raw is None or isinstance(raw, bool | int | float | str):
        return raw
    if depth >= _MAX_DEPTH:
        # Masked before it becomes text: text masking reads no structure.
        return str(mask_secrets(raw, REDACTED))
    if isinstance(raw, Mapping):
        return {str(key): _plain(item, depth + 1) for key, item in list(raw.items())[:_MAX_ITEMS]}
    if isinstance(raw, list | tuple | set | frozenset):
        return [_plain(item, depth + 1) for item in list(raw)[:_MAX_ITEMS]]
    if isinstance(raw, bytes | bytearray):
        return f"[{len(raw)} bytes]"
    return str(raw)


def _clean(raw: Any, depth: int) -> Any:
    """Redact by pattern and cut each text; drop None, which an attribute cannot hold."""

    if isinstance(raw, str):
        return text(raw)
    if isinstance(raw, dict):
        # A value the one rule calls a secret is redacted (``is_secret``, as ``mask_secrets``).
        return {
            key: REDACTED if is_secret(key, item) else _clean(item, depth + 1)
            for key, item in raw.items()
            if item is not None
        }
    if isinstance(raw, list):
        return [_clean(item, depth + 1) if item is not None else "" for item in raw]
    if raw is None:
        return ""
    return raw
