"""Keel under the OpenAI Agents SDK.

The SDK keeps the loop: ``Agent``, ``Runner`` and function tools. ``guarded_model`` wraps the
SDK ``Model`` the agent uses and ``guarded_tool`` makes its function tools::

    from keel.integrations.openai_agents import guarded_model, guarded_tool, run_agent

    with guarded_model(
        sdk_model, store="keel.sqlite", run_id="email-1", spend_cap=0.50
    ) as model:
        agent = Agent(name="Outreach", model=model, tools=[
            guarded_tool(read_contact, system="crm", access="read"),
            guarded_tool(send, system="mail", approval="review"),
        ])
        result = await run_agent(agent, "Write to contact 17.")

Needs the SDK: the ``openai-agents`` extra. Without it, importing this
module raises ``keel.MissingExtra``.
"""

from __future__ import annotations

import contextvars
import copy
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict
from types import SimpleNamespace, TracebackType
from typing import Any, Literal

from keel.integrations._guard import guard, missing, refuse_stream, sdk_call, unnamed

try:
    from agents import Agent, Runner, RunResult, Usage, function_tool
    from agents.exceptions import UserError
    from agents.items import ModelResponse
    from agents.model_settings import MCPToolChoice
    from agents.models.chatcmpl_converter import Converter
    from agents.models.fake_id import FAKE_RESPONSES_ID
    from agents.models.interface import Model
    from agents.tool import FunctionTool
    from openai.types.responses import (
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
    )
except ModuleNotFoundError as error:
    missing(error, "agents", "openai-agents", "keel.integrations.openai_agents")

from keel.errors import KeelError
from keel.policy import Policy
from keel.spend.pricing import PRICED_AS_HINT, require_price
from keel.wrappers.byo import ADDED, LEFT_OUT, is_unset, quiet_copy, retry_count
from keel.wrappers.openai_loop import wrap_async_openai

__all__ = ["KeelModel", "guarded_model", "guarded_tool", "run_agent"]


class KeelModel(Model):
    """An Agents SDK ``Model`` whose every turn is one capped, stored Keel step.

    Make it with ``guarded_model`` and use it as a ``with`` block around the run. Inside the
    block a ``guarded_tool``, ``durable_tool`` and ``wait_for_approval`` need no ``store`` or
    ``run_id``, and take the model's tenant and policy. Leaving the block stores how the run
    ended, as ``with wrap_async_openai(...)`` does, and closes the model's store connections,
    so make a new one for each start.

    A turn is sent through Keel as a Chat Completions call (``wrap_async_openai``), so the
    step is ``chat:{n}``, where n counts the assistant messages already in the transcript.
    Another ``output_type``, ``tool_choice`` or ``prompt`` is another request.
    Start a run again from the top with the same input: a turn that is already stored is
    returned from the store and the SDK
    model is not called. The reply Keel keeps is the text and the tool calls, so a reasoning
    item or a hosted tool call in a reply is dropped.

    Streaming is refused: ``Runner.run_streamed`` raises ``StreamRefused`` (a ``KeelError``
    and a ``NotImplementedError``) before the model is called.
    """

    def __init__(
        self,
        inner: Model,
        *,
        store: str | os.PathLike[str],
        run_id: str,
        spend_cap: float,
        tenant_id: str | None = None,
        policy: Policy | None = None,
        priced_as: str | None = None,
        task: str | None = None,
        input: Mapping[str, Any] | None = None,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        max_repeats: int | None = None,
    ) -> None:
        name = priced_as or getattr(inner, "model", None)
        if not isinstance(name, str) or not name.strip():
            raise unnamed("gpt-6-luna")
        # A name the price table lacks is refused here, not billed at the fallback rate.
        require_price(name, PRICED_AS_HINT)
        # The SDK model's own client retries are turned off and Keel makes them, charging each
        # try that sent a request, as ``wrap_async_openai`` does for a client it is given.
        self._inner, retries, http = _quiet(inner)
        self._name = name
        self._call: contextvars.ContextVar[Callable[[], Any]] = contextvars.ContextVar("call")
        client = _Client(self, retries, http)
        self.store = os.fspath(store)
        self.run_id = run_id
        self.keel = wrap_async_openai(
            client,
            model=name,
            store=self.store,
            run_id=run_id,
            spend_cap=spend_cap,
            tenant_id=tenant_id,
            policy=policy,
            task=task,
            input=input,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_repeats=max_repeats,
        )

    def __enter__(self) -> KeelModel:
        self.keel.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        return self.keel.__exit__(exc_type, exc, tb)

    async def get_response(
        self,
        system_instructions: Any,
        input: Any,
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **more: Any,
    ) -> ModelResponse:
        messages: list[Any] = list(Converter.items_to_messages(input))
        if system_instructions:
            messages.insert(0, {"role": "system", "content": system_instructions})
        specs = [Converter.tool_to_openai(tool) for tool in tools]
        specs += [Converter.convert_handoff_tool(handoff) for handoff in handoffs]
        # Plain JSON, so the same request hashes the same in the next process.
        request = json.loads(json.dumps({"model": self._name, "messages": messages}, default=list))
        if specs:
            request["tools"] = specs
        if model_settings.max_tokens:
            # What Keel reserves for the turn before it runs.
            request["max_tokens"] = model_settings.max_tokens
        choice = model_settings.tool_choice
        # What else changes the answer. Keel 0.4 hashed a turn without these.
        asked = {
            "response_format": Converter.convert_response_format(output_schema),
            "tool_choice": asdict(choice) if isinstance(choice, MCPToolChoice) else choice,
            "prompt": more.get("prompt"),
        }
        asked = {name: value for name, value in asked.items() if not is_unset(value)}
        if asked:
            request.update(asked, **{LEFT_OUT: tuple(asked)})
        extra_body = getattr(model_settings, "extra_body", None)
        added = {"extra_body": extra_body, **(getattr(model_settings, "extra_args", None) or {})}
        if any(value is not None for value in added.values()):
            # The SDK sends these too, so the estimate counts them.
            request[ADDED] = added
        token = self._call.set(
            lambda: self._inner.get_response(
                system_instructions,
                input,
                model_settings,
                tools,
                output_schema,
                handoffs,
                tracing,
                **more,
            )
        )
        try:
            reply = await self.keel.chat.completions.create(**request)
        finally:
            self._call.reset(token)
        return _model_response(reply)

    async def create(self, **_request: Any) -> SimpleNamespace:
        """The call Keel makes when the turn is not stored yet: the model the agent had."""

        return _chat_completion(await self._call.get()(), self._name)

    def stream_response(self, *args: Any, **kwargs: Any) -> Any:
        raise refuse_stream(
            "openai_agents", "Use Runner.run or run_agent, not Runner.run_streamed."
        )


class _Client:
    """What ``wrap_async_openai`` reads from the client it wraps: ``chat.completions.create``
    (the ``KeelModel``), the SDK model's ``max_retries``, and its HTTP client (``_client``),
    whose requests Keel counts. ``with_options`` returns the same object: ``_quiet`` already
    turned the SDK model's own retries off."""

    def __init__(self, completions: KeelModel, retries: int | None, http: object) -> None:
        self.chat = SimpleNamespace(completions=completions)
        if retries is not None:
            self.max_retries = retries
        self._client = http

    def with_options(self, **_options: Any) -> _Client:
        return self


def _quiet(inner: Model) -> tuple[Model, int | None, object]:
    """``inner``, a copy of it whose OpenAI client makes no retries of its own, the retries the
    client had, and the client's HTTP client.

    The SDK's ``OpenAIChatCompletionsModel`` and ``OpenAIResponsesModel`` keep their
    ``AsyncOpenAI`` client as ``_client``. A model without one, or whose client has no
    ``max_retries`` and ``with_options``, is used as it is, and Keel judges a failed turn by
    its error alone.
    """

    sdk = getattr(inner, "_client", None)
    retries = retry_count(getattr(sdk, "max_retries", None))
    if retries is None:
        return inner, None, None
    # Only a model known to send through the client's HTTP client has its requests counted.
    # ``OpenAIResponsesWSModel`` (``OpenAIProvider(use_responses_websocket=True)``) sends over a
    # WebSocket the hook never sees, and so may any other subclass: Keel judges its failed
    # turns by their error alone, and bills them.
    http = getattr(sdk, "_client", None) if _sends_over_http(inner) else None
    if retries == 0:
        return inner, 0, http
    sdk_quiet = quiet_copy(sdk)
    if sdk_quiet is None:
        return inner, None, None
    try:
        quiet = copy.copy(inner)
        quiet._client = sdk_quiet  # type: ignore[attr-defined]
    except Exception:
        return inner, None, None
    return quiet, retries, http


# The Agents SDK models that send each request through their ``AsyncOpenAI`` client's HTTP
# client, by module and name: exactly these, not a subclass.
_HTTP_MODELS = frozenset(
    {
        ("agents.models.openai_chatcompletions", "OpenAIChatCompletionsModel"),
        ("agents.models.openai_responses", "OpenAIResponsesModel"),
    }
)


def _sends_over_http(inner: object) -> bool:
    kind = type(inner)
    return (kind.__module__, kind.__qualname__) in _HTTP_MODELS


def guarded_model(
    model: Model,
    *,
    store: str | os.PathLike[str],
    run_id: str,
    spend_cap: float,
    tenant_id: str | None = None,
    policy: Policy | None = None,
    priced_as: str | None = None,
    task: str | None = None,
    input: Mapping[str, Any] | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    max_repeats: int | None = None,
) -> KeelModel:
    """Put an Agents SDK ``model`` under Keel for one run. Use the result as a ``with`` block.

    ``store`` and ``run_id`` name the run: the same two on a later start replay what finished.
    ``spend_cap`` is the run's cap in dollars, held before each model turn and each priced
    tool. ``tenant_id`` records the run under a tenant and counts its spend toward the
    tenant's cap in ``policy``, whose ``tools`` are the allow list every ``guarded_tool`` is
    checked against. ``priced_as`` is the model id the token counts are priced as; it is
    needed when the model has no ``model`` name of its own. Set ``ModelSettings(max_tokens=)``
    on the agent: it is the output each turn reserves before the call.

    ``task`` is the name the run is found under in a task table: the key of a function that
    runs this agent, so ``keel runs tick`` and ``keel serve`` can start the run again after an
    approval or a crash. ``input`` is the JSON object the run was started with, stored with
    it and handed back to that function as ``Call.input``; inside a task function leave it
    out, and the request's input is stored.

    ``max_turns``, ``max_tool_calls`` and ``max_repeats`` are the run's loop limits, off by
    default: the model turns it may take, the ``guarded_tool`` calls it may make, and the
    calls of one tool with the same arguments. A call past one raises ``LoopLimit`` before it
    is sent and the run reads ``failed``. The counts survive a restart; a replay adds none.
    """

    return KeelModel(
        model,
        store=store,
        run_id=run_id,
        spend_cap=spend_cap,
        tenant_id=tenant_id,
        policy=policy,
        priced_as=priced_as,
        task=task,
        input=input,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        max_repeats=max_repeats,
    )


def guarded_tool(
    fn: Callable[..., Any], *, approval: str | None = None, **options: Any
) -> FunctionTool:
    """Make an Agents SDK function tool whose calls are ``durable_tool`` steps.

    ``fn`` is a plain function, sync or async: the model sees its name, docstring and
    arguments. ``options`` are ``durable_tool``'s: ``name``, ``system``, ``access``, ``cost``,
    ``reconcile``, ``retry`` and the rest. Each call is keyed by the model's own tool-call id,
    ``tool:{name}:id-{id}``, so tools the SDK runs side by side replay whatever order they
    finish in. ``approval`` names an approval each call waits for before it runs: one
    decision for each call, stored with the call's arguments, and ``approval_when=`` (a
    function of the call's arguments) limits it to the calls that need it. Use the tool
    inside ``with guarded_model(...)``, or pin it with ``store=`` and ``run_id=``.

    An error from the tool ends the run, as it does under Pydantic AI and LangGraph: a Keel
    stop (a refusal, a spend cap, a wait), a mistake such as a tool used outside the ``with``
    block, and an error the function raises. The SDK's default, which hands the model the
    text "An error occurred while running the tool." and carries on, is turned off
    (``failure_error_function=None``): the run would read ``done`` with a tool that did not
    run. ``Runner.run`` raises the error wrapped in the SDK's ``UserError``; ``run_agent``
    raises it as itself. To let the model see a failure and try something else, catch it in
    ``fn`` and return the text.
    """

    call = guard(fn, approval, options)
    name = options.get("name")
    tool = function_tool(
        call,
        name_override=str(name) if name else None,
        failure_error_function=None,
    )
    invoke = tool.on_invoke_tool

    async def on_invoke_tool(context: Any, arguments: str) -> Any:
        with sdk_call(getattr(context, "tool_call_id", None)):
            try:
                return await invoke(context, arguments)
            except Exception as error:
                _from_tool(error)
                raise

    tool.on_invoke_tool = on_invoke_tool
    return tool


async def run_agent(agent: Agent[Any], input: Any, **options: Any) -> RunResult:
    """``Runner.run``, with an error from a ``guarded_tool`` raised as itself.

    The SDK wraps an error a tool raises in ``UserError``. Without this, ``except
    RunSuspended`` and ``except BudgetExceeded`` would not match a stop that came from a tool,
    nor ``except ConnectionError`` an error the tool's function raised. The SDK has no other
    way to start a run that does this: ``Runner.run_sync`` raises the ``UserError``, so from
    sync code call ``asyncio.run(run_agent(...))``.
    """

    try:
        return await Runner.run(agent, input, **options)
    except UserError as wrapped:
        cause = wrapped.__cause__
        if isinstance(cause, KeelError) or (
            isinstance(cause, BaseException) and getattr(cause, _TOOL_ERROR, False)
        ):
            raise cause from None
        raise


# Set on an error a ``guarded_tool`` call raised, so ``run_agent`` can tell it from the SDK's
# own ``UserError`` causes.
_TOOL_ERROR = "_keel_guarded_tool_error"


def _from_tool(error: Exception) -> None:
    try:
        setattr(error, _TOOL_ERROR, True)
    except Exception:  # an error type that takes no new attribute stays wrapped
        pass


def _chat_completion(response: ModelResponse, model: str) -> SimpleNamespace:
    """An SDK reply in the Chat Completions shape ``wrap_async_openai`` reads."""

    text: list[str] = []
    calls: list[SimpleNamespace] = []
    for item in response.output:
        if isinstance(item, ResponseFunctionToolCall):
            function = SimpleNamespace(name=item.name, arguments=item.arguments)
            calls.append(SimpleNamespace(id=item.call_id, type="function", function=function))
        elif isinstance(item, ResponseOutputMessage):
            text += [part.text for part in item.content if isinstance(part, ResponseOutputText)]
    message = SimpleNamespace(role="assistant", content="".join(text) or None, tool_calls=calls)
    usage = SimpleNamespace(
        prompt_tokens=response.usage.input_tokens,
        completion_tokens=response.usage.output_tokens,
        # Tokens written to and read from the cache, which have their own prices.
        prompt_tokens_details=response.usage.input_tokens_details,
    )
    choice = SimpleNamespace(finish_reason="tool_calls" if calls else "stop", message=message)
    return SimpleNamespace(model=model, usage=usage, choices=[choice])


def _model_response(reply: Any) -> ModelResponse:
    """What Keel returned, live or from the store, as the reply the SDK's runner reads."""

    message = reply.choices[0].message
    output: list[Any] = []
    if message.content:
        output.append(
            ResponseOutputMessage(
                id=FAKE_RESPONSES_ID,
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(type="output_text", text=message.content, annotations=[])
                ],
            )
        )
    for call in message.tool_calls or ():
        output.append(
            ResponseFunctionToolCall(
                id=FAKE_RESPONSES_ID,
                type="function_call",
                call_id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            )
        )
    spent_in = reply.usage.prompt_tokens or 0
    spent_out = reply.usage.completion_tokens or 0
    usage = Usage(
        requests=1,
        input_tokens=spent_in,
        output_tokens=spent_out,
        total_tokens=spent_in + spent_out,
    )
    return ModelResponse(output=output, usage=usage, response_id=None)
