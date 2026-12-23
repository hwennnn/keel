"""Keel's default OpenAI model, and what OpenAI's own pages say about calling a few models.

Two short lists say which models take tools on Chat Completions only under a rule. A model is
on a list only when its own page states the rule, and it is matched by its whole id. Read on
2026-12-23, at https://developers.openai.com/api/docs/models/ followed by the id:

- ``gpt-6-luna`` and ``gpt-6-sol``: "Chat Completions supports function calling only with
  ``reasoning_effort`` set to ``none``." Their default is ``medium``.
- ``gpt-6.1-terra`` and ``gpt-6.1-sol``: "Tool calling requires the Responses API."

These are the rules of OpenAI's own host, so they are applied only to a request that goes there
(``goes_to_openai``). A gateway that serves the same name gets the request as the caller made it.

``gpt-5-mini``, the default until 0.2.0, was shut down on 2026-12-11:
https://developers.openai.com/api/docs/deprecations.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from keel.errors import ToolsRefused
from keel.spend.pricing import GPT5_MINI, table_id

# https://developers.openai.com/api/docs/models: "GPT-6 Luna for cost-sensitive, high-volume
# workloads". Read on 2026-12-23.
GPT6_LUNA = "gpt-6-luna"

TOOLS_NEED_NO_REASONING = frozenset({GPT6_LUNA, "gpt-6-sol"})
TOOLS_NEED_RESPONSES = frozenset({"gpt-6.1-terra", "gpt-6.1-sol"})

_log = logging.getLogger(__name__)
_said_shut_down = False


def goes_to_openai(client: object) -> bool:
    """True for the OpenAI SDK's own client, or a subclass of it, on OpenAI's own host."""

    if not any(cls.__module__.partition(".")[0] == "openai" for cls in type(client).__mro__):
        return False
    host = urlsplit(str(getattr(client, "base_url", ""))).hostname or ""
    return host == "openai.com" or host.endswith(".openai.com")


def chat_body(body: Mapping[str, Any]) -> dict[str, Any]:
    """The Chat Completions arguments to send to OpenAI for ``body``, which is not changed.

    A request with tools to a model in ``TOOLS_NEED_NO_REASONING`` gets
    ``reasoning_effort="none"`` when the caller set none. Every other request is as given.

    Raises:
        ToolsRefused: the request has tools, and the model takes them on the Responses API only.
    """

    from keel.wrappers.byo import sent_request

    sent = dict(body)
    merged = sent_request(body)
    name = str(merged.get("model") or "").strip().lower()
    if not _given(merged.get("tools")):
        return sent
    if name in TOOLS_NEED_RESPONSES:
        raise ToolsRefused(
            f"{name} takes tools on OpenAI's Responses API only, and this is a Chat Completions "
            f"request. Nothing was sent. Use {GPT6_LUNA}, or call responses.create."
        )
    if name in TOOLS_NEED_NO_REASONING and not _set(merged.get("reasoning_effort")):
        sent["reasoning_effort"] = "none"
    return sent


def say_if_shut_down(model: str) -> None:
    """Log one line, once in a process, before a request for ``gpt-5-mini`` goes to OpenAI.

    A gateway may still serve the name, so the caller checks ``goes_to_openai``. A turn
    replayed from the store sends nothing, so it says nothing.
    """

    global _said_shut_down
    if _said_shut_down or table_id(model) != GPT5_MINI:
        return
    _said_shut_down = True
    _log.warning("OpenAI shut down %s on 2026-12-11. Use another model: %s", GPT5_MINI, GPT6_LUNA)


def _set(value: object) -> bool:
    """False for None and the SDK's ``NotGiven`` and ``Omit``, which leave an argument out."""

    from keel.wrappers.byo import is_unset

    return not is_unset(value)


def _given(tools: object) -> bool:
    return _set(tools) and bool(tools)
