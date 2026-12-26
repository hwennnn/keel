"""One run under an agent SDK that asks the same question for several kinds of answer.

``python agent_sdks.py SDK STORE RUN KIND,KIND`` runs it with the interpreter's own Keel and prints
one JSON object. With ``AGENT_SDKS_KILL`` set, the tool of a ``trip`` kills the process.
It imports nothing of the tests, so a released Keel runs it too. The SDKs are
the real ones; the provider is a function behind the ``openai`` client's transport, and a chat
model of this file for LangGraph, which needs no provider package.
"""

import asyncio
import importlib
import json
import os
import sys
from typing import Any

import keel
from keel.store.db import Store
from keel.wrappers.store_layers import read_checkpoint

SDKS = ("pydantic_ai", "langgraph", "openai_agents")
# ``text`` is a plain answer, ``none`` one with ``tool_choice="none"``, the rest an output type.
# ``trip`` asks for a ``city`` too, and the model calls the tool ``look`` first: two turns.
# ``other`` asks for a ``city`` with another question.
KINDS = ("text", "none", "city", "age", "trip", "other")
STEP = {"pydantic_ai": "turn-0", "langgraph": "turn-0", "openai_agents": "chat:0"}
_FIELDS = {"city": str, "age": int}


def look(place: str) -> str:
    """Look a place up."""

    if os.environ.get("AGENT_SDKS_KILL"):
        os._exit(9)
    return f"{place} is in Norway"


def client(sent: list[Any], usage: dict[str, Any] | None = None) -> Any:
    """The ``openai`` SDK's own client. Each request goes to ``sent``, and no socket opens."""

    import openai

    lib = importlib.import_module(
        openai.DefaultAsyncHttpxClient.__mro__[1].__module__.split(".")[0]
    )

    async def reply(request: Any) -> Any:
        body = json.loads(request.content)
        sent.append(body)
        message: dict[str, Any] = {"role": "assistant", "content": None}
        said, tools = _answer(body, len(sent)), body.get("tools")
        looks = _looks(tools, any(item["role"] == "tool" for item in body["messages"]))
        calls = looks or (tools and not body.get("response_format"))
        if calls:
            name = "look" if looks else tools[-1]["function"]["name"]
            function = {"name": name, "arguments": '{"place": "Oslo"}' if looks else said}
            message["tool_calls"] = [{"id": "c1", "type": "function", "function": function}]
        else:
            message["content"] = said
        stop = "tool_calls" if calls else "stop"
        made = {"id": "c", "object": "chat.completion", "created": 1, "model": body["model"]}
        counts = usage or {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        choice = {"index": 0, "finish_reason": stop, "message": message}
        return lib.Response(200, json={**made, "choices": [choice], "usage": counts})

    http = openai.DefaultAsyncHttpxClient(transport=lib.MockTransport(reply))
    return openai.AsyncOpenAI(api_key="k", max_retries=0, http_client=http)


def _looks(tools: list[Any] | None, looked: bool) -> bool:
    """Whether the model calls ``look`` now: it has the tool and no result of it yet."""

    return not looked and any(tool["function"]["name"] == "look" for tool in tools or ())


def _answer(body: dict[str, Any], count: int) -> str:
    """What the schema in the request asks for, else a text that names the request."""

    asked = json.dumps([body.get("tools"), body.get("response_format")])
    if '"city"' in asked:
        return '{"city": "Oslo"}'
    return '{"age": 7}' if '"age"' in asked else f"text {count}"


def output_type(kind: str, **fields: Any) -> Any:
    from pydantic import create_model

    return create_model(kind.title(), **{kind: (_FIELDS.get(kind, str), ...)}, **fields)


def _pydantic_ai(sent: list[Any], options: dict[str, Any], kinds: list[Any]) -> list[Any]:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from keel.integrations.pydantic_ai import guarded_model

    inner = OpenAIChatModel("gpt-5.4-mini", provider=OpenAIProvider(openai_client=client(sent)))

    async def ask(model: Any) -> list[Any]:
        said = []
        for kind in kinds:
            settings: Any = {"tool_choice": "none"} if kind == "none" else None
            wanted: Any = str if kind in ("text", "none") else _type(kind)
            # No retry: it would hide a reply of the wrong kind behind a second question.
            tools = [look] if kind == "trip" else []
            agent = Agent(
                model, output_type=wanted, model_settings=settings, tools=tools, retries=0
            )
            said.append((await agent.run(_question(kind))).output)
        return said

    with guarded_model(inner, **options) as model:
        return asyncio.run(ask(model))


def _openai_agents(sent: list[Any], options: dict[str, Any], kinds: list[Any]) -> list[Any]:
    from agents import Agent, ModelSettings, function_tool, set_tracing_disabled
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    from keel.integrations.openai_agents import guarded_model, run_agent

    set_tracing_disabled(True)
    inner = OpenAIChatCompletionsModel(model="gpt-5.4-mini", openai_client=client(sent))

    async def ask(model: Any) -> list[Any]:
        said = []
        for kind in kinds:
            settings = ModelSettings(tool_choice="none" if kind == "none" else None)
            wanted = None if kind in ("text", "none") else _type(kind)
            tools: list[Any] = [function_tool(look)] if kind == "trip" else []
            agent = Agent(
                name="a", model=model, output_type=wanted, model_settings=settings, tools=tools
            )
            said.append((await run_agent(agent, _question(kind))).final_output)
        return said

    with guarded_model(inner, **options) as model:
        return asyncio.run(ask(model))


def _langgraph(sent: list[Any], options: dict[str, Any], kinds: list[Any]) -> list[Any]:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from keel.integrations.langgraph import guarded_model

    class Chat(BaseChatModel):
        model_name: str = "gpt-5.4-mini"

        @property
        def _llm_type(self) -> str:
            return "openai"

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

        def _generate(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **bound: Any
        ) -> ChatResult:
            sent.append(bound)
            used = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
            if _looks(bound.get("tools"), any(m.type == "tool" for m in messages)):
                call = {"name": "look", "args": {"place": "Oslo"}, "id": "c1"}
                said = AIMessage(content="", tool_calls=[call], usage_metadata=used)
            else:
                said = AIMessage(content=_answer(bound, len(sent)), usage_metadata=used)
            return ChatResult(generations=[ChatGeneration(message=said)])

    said: list[Any] = []
    with guarded_model(Chat(), **options) as model:
        for kind in kinds:
            if kind == "text":
                said.append(model.invoke("hi").content)
            elif kind == "none":
                said.append(model.bind(tool_choice="none").invoke("hi").content)
            elif kind == "trip":
                from langchain.agents import create_agent
                from langchain.agents.structured_output import ProviderStrategy

                agent = create_agent(model, [look], response_format=ProviderStrategy(_type(kind)))
                found = agent.invoke({"messages": [("user", "hi")]})
                said.append(found["structured_response"])
            else:
                wanted = _type(kind)
                # As ``create_agent`` binds it for ``ProviderStrategy``.
                schema = {"name": wanted.__name__, "schema": wanted.model_json_schema()}
                bound = model.bind(response_format={"type": "json_schema", "json_schema": schema})
                said.append(wanted.model_validate_json(bound.invoke(_question(kind)).content))
    return said


def _type(kind: Any) -> Any:
    if not isinstance(kind, str):
        return kind
    return output_type("city" if kind in ("trip", "other") else kind)


def _question(kind: Any) -> str:
    return "ho" if kind == "other" else "hi"


def ask(
    sdk: str, store: str, kinds: list[Any], *, run_id: str = "r", cap: float = 1.0
) -> dict[str, Any]:
    """Start the run and ask ``hi`` once for each of ``kinds``, an output type or a name
    in ``KINDS``. ``replies`` are the answers, ``sent`` the requests that reached the provider
    and ``hash`` the digest its first turn is stored under."""

    sent: list[Any] = []
    options = {"store": store, "run_id": run_id, "spend_cap": cap}
    run = {
        "pydantic_ai": _pydantic_ai,
        "langgraph": _langgraph,
        "openai_agents": _openai_agents,
    }[sdk]
    said = run(sent, options, kinds)
    with Store(store, policy=None) as db:
        stored = read_checkpoint(db, f"{run_id}:{STEP[sdk]}")
    return {
        "keel": keel.__version__,
        "replies": [x if isinstance(x, str) else x.model_dump() for x in said],
        "sent": len(sent),
        "hash": stored and stored[1],
        "charged_usd": keel.run_status(store, run_id).charged_usd,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(ask(sys.argv[1], sys.argv[2], sys.argv[4].split(","), run_id=sys.argv[3])))
    except keel.StepMismatch:
        spent = keel.run_status(sys.argv[2], sys.argv[3]).charged_usd
        print(json.dumps({"raised": "StepMismatch", "charged_usd": spent}))
