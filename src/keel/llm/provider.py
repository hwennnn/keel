"""Build a live provider client over the official SDK, with the network off by default.

``provider_client`` reads the environment and returns an ``SdkClient``: the ``anthropic`` SDK
for the Messages API, or the ``openai`` SDK for Chat Completions, which with a base URL also
reaches Gemini, vLLM and any compatible server. Each needs its extra; a missing one raises
``MissingExtra`` with the ``pip install`` line. The SDK's own retries are off, so Keel's retry
layer is the only one and stops at the cap.

Nothing is built unless ``KEEL_ALLOW_NETWORK=1``: a key in the environment is not enough, so
the worker would rather fail to start than call out, or fall back to the fake, unasked.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any

from keel.errors import MissingExtra
from keel.errors import MissingProviderConfig as MissingProviderConfig
from keel.errors import NetworkDisabled as NetworkDisabled
from keel.llm.openai_models import GPT6_LUNA
from keel.llm.types import Completion, CompletionRequest, Message, ToolSpec, call_model
from keel.runtime.credentials import remember_key
from keel.spend.pricing import HAIKU

_ALLOW = "KEEL_ALLOW_NETWORK"
# A stuck socket must end.
HTTP_TIMEOUT_SECONDS = 60.0
# The output limit a Chat Completions call is sent, and reserves, when neither the request
# nor ``KEEL_MAX_OUTPUT_TOKENS`` sets one. Reasoning tokens count toward it there.
CHAT_MAX_OUTPUT_TOKENS = 4096

# OpenAI-compatible bases. Anthropic's own Messages API is the default for an Anthropic key;
# this map is the compatible route when the provider is named openai, gemini, or
# anthropic-compatible.
COMPATIBLE_BASES = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "anthropic-compatible": "https://api.anthropic.com/v1",
}


def network_allowed(env: Mapping[str, str] | None = None) -> bool:
    """True only when the process has opted in to real model calls."""

    source = os.environ if env is None else env
    return source.get(_ALLOW) == "1"


def ensure_network_allowed(env: Mapping[str, str] | None = None) -> None:
    """Raise ``NetworkDisabled`` unless the process opted in to real model calls."""

    if not network_allowed(env):
        raise NetworkDisabled(
            f"Refusing to call a model provider. Set {_ALLOW}=1 to allow it. "
            "Tests and the default worker leave this unset."
        )


# Each call closes its connection. A model step runs in an event loop of its own, and a
# connection an earlier loop opened fails in the next one, or has the request sent again.
_ONE_CALL = {"Connection": "close"}


class SdkClient:
    """A live client for ``run(model=...)``: each ``CompletionRequest`` becomes one SDK call.

    It wraps the ``MessagesModel`` or ``OpenAIModel`` that ``wrap_messages`` and
    ``wrap_openai`` use, so the keys, the request count and the usage are read as there.
    Constructing it does not connect or reserve; ``run()`` and ``keel.wrap`` reserve.
    """

    def __init__(
        self,
        model: Any,
        body: Callable[[CompletionRequest], dict[str, Any]],
        max_output_tokens: int,
    ) -> None:
        self._model = model
        self._body = body
        # What a call that sets no limit of its own reserves (``CapLayer``).
        self.max_output_tokens = max_output_tokens
        self.provider: str = model.provider
        self.model: str = model.model

    async def complete(self, request: CompletionRequest) -> Completion:
        from keel.wrappers.byo import call_kwargs_var

        token = call_kwargs_var.set(self._body(request))
        try:
            completion: Completion = await self._model.complete(request)
        finally:
            call_kwargs_var.reset(token)
        return completion


def build_provider_client(source: Mapping[str, str], max_output_tokens: int) -> SdkClient:
    """The client ``source`` names, with no spend wrapper and no socket yet.

    - ``ANTHROPIC_API_KEY`` or ``KEEL_PROVIDER=anthropic``: the Messages API, on Haiku unless
      ``KEEL_MODEL`` names another model. ``KEEL_API_KEY`` and ``KEEL_BASE_URL`` stand in for
      an unset ``ANTHROPIC_API_KEY`` and ``ANTHROPIC_BASE_URL``.
    - ``KEEL_PROVIDER=openai``: Chat Completions on ``gpt-6-luna`` unless a model is set. It
      reads only ``OPENAI_API_KEY`` and ``OPENAI_BASE_URL``.
    - ``KEEL_PROVIDER=gemini`` or ``anthropic-compatible``: the compatible endpoint, which
      requires ``KEEL_API_KEY`` and a model.
    - A ``KEEL_BASE_URL`` with no provider name: any Chat Completions server, which requires
      ``KEEL_API_KEY`` and ``KEEL_MODEL``.

    Every call carries an output limit, the one its estimate assumes: the request's own, or
    ``max_output_tokens``. On Chat Completions that is at least ``CHAT_MAX_OUTPUT_TOKENS``
    unless ``KEEL_MAX_OUTPUT_TOKENS`` is set.
    """

    def read(name: str) -> str:
        return source.get(name, "").strip()

    provider = read("KEEL_PROVIDER").lower()
    if provider not in {"", "anthropic", *COMPATIBLE_BASES}:
        # A policy reads the same setting as a list of providers, and a base URL of its own
        # says where the call goes. Any other name is a mistake: the call must not go elsewhere.
        listed = "anthropic" in {name.strip() for name in provider.split(",")}
        if not listed and (read("ANTHROPIC_API_KEY") or not read("KEEL_BASE_URL")):
            raise ValueError(
                f"KEEL_PROVIDER is {provider!r}. Use anthropic, openai, gemini or "
                "anthropic-compatible, or leave it unset. For another Chat Completions server "
                "set KEEL_BASE_URL, KEEL_API_KEY and KEEL_MODEL, and no ANTHROPIC_API_KEY."
            )
    model = read("KEEL_MODEL")
    openai_key = read("OPENAI_API_KEY")
    chat_limit = max_output_tokens
    if not read("KEEL_MAX_OUTPUT_TOKENS"):
        chat_limit = max(max_output_tokens, CHAT_MAX_OUTPUT_TOKENS)
    if provider == "openai" or (openai_key and not provider and not read("ANTHROPIC_API_KEY")):
        if not openai_key:
            raise MissingProviderConfig(["OPENAI_API_KEY"])
        return _chat(
            openai_key,
            read("OPENAI_BASE_URL") or None,
            model or GPT6_LUNA,
            "openai",
            chat_limit,
        )
    if provider in COMPATIBLE_BASES or (provider != "anthropic" and not read("ANTHROPIC_API_KEY")):
        base = read("KEEL_BASE_URL") or COMPATIBLE_BASES.get(provider, "")
        found = {"KEEL_API_KEY": read("KEEL_API_KEY"), "KEEL_BASE_URL": base, "KEEL_MODEL": model}
        missing = [name for name, value in found.items() if not value]
        if missing:
            raise MissingProviderConfig(missing)
        headers = {"anthropic-version": "2023-06-01"} if provider == "anthropic-compatible" else {}
        return _chat(found["KEEL_API_KEY"], base, model, "openai-compatible", chat_limit, headers)
    key = read("ANTHROPIC_API_KEY") or read("KEEL_API_KEY")
    if not key:
        raise MissingProviderConfig(["ANTHROPIC_API_KEY"])
    sdk = _sdk("anthropic", "provider_client() for Anthropic")
    # A provider can echo the key in an error body, which Keel stores.
    remember_key(key)
    client = sdk.AsyncAnthropic(
        api_key=key,
        base_url=read("ANTHROPIC_BASE_URL") or read("KEEL_BASE_URL") or None,
        max_retries=0,
        timeout=HTTP_TIMEOUT_SECONDS,
        default_headers=_ONE_CALL,
    )
    from keel.wrappers.byo import positive_int
    from keel.wrappers.messages import MessagesModel

    named = model or HAIKU
    return SdkClient(
        MessagesModel(client, model=named),
        lambda request: build_messages_body(
            request, named, positive_int(request.max_output_tokens) or max_output_tokens
        ),
        max_output_tokens,
    )


def _chat(
    key: str,
    base: str | None,
    model: str,
    provider: str,
    max_output_tokens: int,
    headers: dict[str, str] | None = None,
) -> SdkClient:
    sdk = _sdk("openai", "provider_client() for an OpenAI or compatible endpoint")
    remember_key(key)
    client = sdk.AsyncOpenAI(
        api_key=key,
        base_url=base,
        max_retries=0,
        timeout=HTTP_TIMEOUT_SECONDS,
        default_headers={**_ONE_CALL, **(headers or {})},
    )
    from keel.wrappers.byo import positive_int
    from keel.wrappers.openai_loop import OpenAIModel

    chat = OpenAIModel(
        client.chat.completions.create, model=model, rates=None, kind="chat", client=client
    )
    chat.provider = provider

    def body(request: CompletionRequest) -> dict[str, Any]:
        made = build_chat_request(request, model)
        # OpenAI's newer models take the first name only, other servers the second.
        name = "max_completion_tokens" if provider == "openai" else "max_tokens"
        made[name] = positive_int(request.max_output_tokens) or max_output_tokens
        return made

    return SdkClient(chat, body, max_output_tokens)


def _sdk(name: str, what: str) -> Any:
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError:
        raise MissingExtra(name, what) from None


def build_chat_request(request: CompletionRequest, model: str) -> dict[str, Any]:
    """Build a Chat Completions body, keeping tool calls and their ``tool_call_id``.

    Dropping either makes the next provider turn invalid, the same rule the loop follows in
    memory.
    """

    body: dict[str, Any] = {
        "model": call_model(request, model),
        "messages": [_chat_message(message) for message in request.messages],
    }
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in request.tools
        ]
        body["tool_choice"] = "auto"
    return body


def _chat_message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content or None,
            "tool_calls": [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in message.tool_calls
            ],
        }
    if message.role == "summary":
        # Chat Completions has no summary role. Keel still keeps the role in our
        # transcript so compaction can find the note.
        return {"role": "user", "content": message.content}
    if message.role not in {"system", "user", "assistant"}:
        raise ValueError(f"unsupported message role: {message.role}")
    return {"role": message.role, "content": message.content}


def build_messages_body(
    request: CompletionRequest, model: str, max_output_tokens: int
) -> dict[str, Any]:
    """Translate the transcript into a Messages body, merging consecutive user turns.

    The Messages API rejects two user messages in a row, and two tool results are exactly that.
    """

    system: list[str] = []
    messages: list[dict[str, Any]] = []

    def user(blocks: list[dict[str, Any]]) -> None:
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": "user", "content": blocks})

    for message in request.messages:
        if message.role == "system":
            system.append(message.content)
        elif message.role in {"user", "summary"}:
            user([{"type": "text", "text": message.content}])
        elif message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            user([block])
        elif message.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks += [
                {"type": "tool_use", "id": c.call_id, "name": c.name, "input": _input(c.arguments)}
                for c in message.tool_calls
            ]
            messages.append(
                {"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]}
            )
        else:
            raise ValueError(f"unsupported message role: {message.role}")
    body: dict[str, Any] = {
        "model": call_model(request, model),
        "max_tokens": max_output_tokens,
        "messages": messages or [{"role": "user", "content": ""}],
    }
    if system:
        body["system"] = "\n\n".join(system)
    if request.tools:
        body["tools"] = [_messages_tool(spec) for spec in request.tools]
    return body


def _input(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_raw": raw}


def _messages_tool(spec: ToolSpec) -> dict[str, Any]:
    return {"name": spec.name, "description": spec.description, "input_schema": spec.parameters}
