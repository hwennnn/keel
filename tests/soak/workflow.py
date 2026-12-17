"""The task the soak runs many times: an onboarding with every kind of step.

``onboard`` starts or continues one run; ``TASKS`` is what ``keel serve`` serves. Every tool
tells the external systems a digest of each earlier output it was given, and every output has a
fresh ``nonce``, so the audit can tell a rerun from a replay. ``remote_kit``'s ``when`` answers
at random, so workers that each ask it disagree. ``research`` wraps an agent loop on the run id
``loop_id(run_id)``: turns through ``keel.wrap``, a sync and an async paid ``durable_tool``, an
unpriced one that only holds its step, and one child run, ``child_id(run_id)``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from tests.soak.external import Ctx, External, credential

from keel import (
    FakeLLM,
    Retry,
    RunResult,
    ScriptedTurn,
    Step,
    StepInput,
    Tool,
    current_attempt,
    current_credential,
    current_step_key,
    durable_tool,
    run,
    run_report,
    run_status,
    wrap,
)
from keel._clock import override_clock
from keel.llm.types import Completion, CompletionRequest, Message
from keel.runtime.drain import Drained
from keel.runtime.run import RunConfig, Task
from keel.serve.app import Call, TaskFn

TASK = "onboard"
CALL_COST = 0.01
TENANTS = ("acme", "initech", "globex")
GRANTS = ("hr:read", "accounts", "tickets", "chat", "search")
EXTERNAL_ENV = "KEEL_SOAK_EXTERNAL"
DRAIN_SECONDS = 2.0  # a drained worker's grace (``KEEL_DRAIN_SECONDS``)
RESEARCH_STEP = "research"
TURNS = 2
TURN_COST = 0.002
SEARCH_COST = 0.001
LOOP_CAP = 0.5  # no soak reaches it
PAID_OPS = ("turn", "search", "fetch")  # a wrapped turn, a sync search and an async one
HOLD_OP = "cite"  # the unpriced durable tool
CHILD_OP = "brief"
CHILD_STEP = "brief"
CHILD_COST = 0.003
# A durable tool's lease is a fixed 30 seconds, so a worker holds its tools to the soak's short
# lease through the clock seam the tests use.
TOOL_LEASE_ENV = "KEEL_SOAK_TOOL_LEASE"
_TOOL_LEASE = ExitStack()
if os.environ.get(TOOL_LEASE_ENV, "").strip():
    _TOOL_LEASE.enter_context(override_clock(tool_lease_seconds=float(os.environ[TOOL_LEASE_ENV])))


def _coin() -> bool:
    return random.random() < 0.5


STEPS = (
    Step("plan", prompt="Plan the onboarding in one line."),
    Step("read_hire", tool="read_hire", system="hr", access="read", retry=Retry(2, backoff=0.05)),
    Step(RESEARCH_STEP, tool="research", system="search", access="read"),
    # The account system does not dedupe, so the tool has a reconcile and may be tried again.
    Step(
        "create_account",
        tool="create_account",
        system="accounts",
        retry=Retry(max_attempts=3, backoff=0.05),
    ),
    # The ticket system dedupes on the key it is sent.
    Step("open_ticket", tool="open_ticket", system="tickets"),
    Step("laptop_shipped", wait=True),
    Step("admin_ok", approval=True),
    Step("grant_admin", tool="grant_admin", system="accounts"),
    Step("welcome", prompt="Write a one-line welcome for the new hire.", model="writer"),
    Step("remote_kit", prompt="List what a remote hire is sent.", when=_coin),
    # No reconcile and no dedupe: a crash between the send and the checkpoint sends twice.
    Step("notify_manager", tool="notify_manager", system="chat"),
    Step("account_ok", tool="check_account", system="accounts", access="read", check=True),
    Step("ticket_ok", tool="check_ticket", system="tickets", access="read", check=True),
)
STEP_NAMES = tuple(step.name for step in STEPS)
MODEL_STEPS = tuple(s.name for s in STEPS if s.tool is None and not s.wait and not s.approval)
CHECK_STEPS = tuple(step.name for step in STEPS if step.check)
WHEN_STEPS = tuple(step.name for step in STEPS if step.when is not None)
RUN_MODEL = "planner"
STEP_MODEL = {name: "writer" if name == "welcome" else RUN_MODEL for name in MODEL_STEPS}
WAIT_STEP = "laptop_shipped"
APPROVAL_STEP = "admin_ok"
GATED_STEP = "grant_admin"
# The write steps whose effect must exist once per key: two by reconcile, one by the system.
ONCE = {"create_account": "account", "grant_admin": "grant", "open_ticket": "ticket"}


def loop_id(run_id: str) -> str:
    return f"{run_id}.research"


def child_id(run_id: str) -> str:
    return f"{run_id}.brief"


def digest(value: object) -> str:
    """A short fingerprint of a step output, the same for a live value and its stored copy."""

    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_policy(path: Path, tenant_caps: Mapping[str, float]) -> None:
    tenants = {
        tenant: {"tools": list(GRANTS), "tenant_cap": cap} for tenant, cap in tenant_caps.items()
    }
    path.write_text(json.dumps({"tools": list(GRANTS), "tenants": tenants}, indent=2) + "\n")


def _tools(
    external: External,
    run_id: str,
    tenant: str,
    research: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
) -> tuple[Tool, ...]:
    def ctx(prior: Mapping[str, Any]) -> Ctx:
        key = current_step_key()
        seen = {name: digest(value) for name, value in prior.items()}
        return Ctx(run_id, tenant, key.partition(":")[2], key, current_attempt(), seen)

    def read_hire(input: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
        token = current_credential()
        hire = external.read_hire(input["hire_id"], token=token, ctx=ctx(prior))
        # A careless client echoes the header back. The runtime redacts it.
        return {**hire, "auth": f"Bearer {token}", "nonce": uuid.uuid4().hex}

    def create_account(prior: dict[str, Any]) -> dict[str, Any]:
        call = ctx(prior)
        return external.create_account(
            prior["read_hire"]["username"],
            ref=call.key,
            token=current_credential(),
            ctx=call,
            meta={"nonce": uuid.uuid4().hex, "saw": dict(call.saw)},
        )

    def find_account(prior: dict[str, Any]) -> dict[str, Any] | None:
        call = ctx(prior)
        return external.find_account(call.key, token=current_credential(), ctx=call)

    def open_ticket(prior: dict[str, Any]) -> dict[str, Any]:
        call = ctx(prior)
        title = f"Laptop for {prior['read_hire']['name']}"
        return external.create_ticket(title, key=call.key, token=current_credential(), ctx=call)

    def grant_admin(prior: dict[str, Any]) -> dict[str, Any]:
        call = ctx(prior)
        return external.grant(
            prior["create_account"]["id"],
            "admin",
            ref=call.key,
            token=current_credential(),
            ctx=call,
            evidence=prior[APPROVAL_STEP],
        )

    def find_grant(prior: dict[str, Any]) -> dict[str, Any] | None:
        call = ctx(prior)
        return external.find_grant(call.key, token=current_credential(), ctx=call)

    def notify_manager(prior: dict[str, Any]) -> dict[str, Any]:
        call = ctx(prior)
        sent = external.send(
            prior["read_hire"]["manager"],
            prior["welcome"]["text"],
            key=call.key,
            token=current_credential(),
            ctx=call,
        )
        return {**sent, "nonce": uuid.uuid4().hex}

    def check_account(prior: dict[str, Any]) -> list[str]:
        call, token = ctx(prior), current_credential()
        accounts = external.list_effects(
            "accounts", "account", f"{run_id}:create_account", token=token, ctx=call
        )
        grants = external.list_effects(
            "accounts", "grant", f"{run_id}:{GATED_STEP}", token=token, ctx=call
        )
        problems = []
        if len(accounts) != 1:
            problems.append(f"expected one account, found {len(accounts)}")
        if len(grants) != 1:
            problems.append(f"expected one admin grant, found {len(grants)}")
        elif accounts and grants[0]["account_id"] != accounts[0]["id"]:
            problems.append("the admin grant names another account")
        return problems

    def check_ticket(prior: dict[str, Any]) -> list[str]:
        tickets = external.list_effects(
            "tickets",
            "ticket",
            f"{run_id}:open_ticket",
            token=current_credential(),
            ctx=ctx(prior),
        )
        return [] if len(tickets) == 1 else [f"expected one ticket, found {len(tickets)}"]

    return (
        Tool("read_hire", read_hire),
        Tool("research", research),
        Tool("create_account", create_account, reconcile=find_account),
        Tool("open_ticket", open_ticket),
        Tool("grant_admin", grant_admin, reconcile=find_grant),
        Tool("notify_manager", notify_manager),
        Tool("check_account", check_account),
        Tool("check_ticket", check_ticket),
    )


def _model(external: External, run_id: str, tenant: str, name: str) -> Callable[[StepInput], str]:
    def reply(step: StepInput) -> str:
        seen = {name: digest(value) for name, value in step.prior.items()}
        ctx = Ctx(run_id, tenant, step.step, f"{run_id}:{step.step}", 1, seen)
        call = external.model_call(ctx, name)
        text = f"{step.step} by {name} for {step.input['hire_id']} (completion {call})"
        request = CompletionRequest(
            messages=[Message(role=m["role"], content=m["content"]) for m in step.messages()]
        )
        return asyncio.run(FakeLLM([ScriptedTurn(content=text)]).complete(request)).content

    return reply


class _Turns(FakeLLM):
    """The loop's model, at ``TURN_COST`` a turn, each recorded as a ``turn`` call."""

    def __init__(self, external: External, ctx: Callable[[str], Ctx]) -> None:
        super().__init__([], call_cost=TURN_COST)
        self._external = external
        self._ctx = ctx

    async def complete(self, request: CompletionRequest) -> Completion:
        ctx = self._ctx(str(request.step))
        call = self._external.model_call(ctx, "researcher", op="turn")
        text = f"turn {request.step} of {ctx.run_id} (completion {call})"
        # The fake plays the turn the transcript is at.
        script = [ScriptedTurn(content=text)] * TURNS
        return await FakeLLM(script, call_cost=TURN_COST).complete(request)


def _research(
    external: External, store: str, run_id: str, tenant: str, lease_seconds: float
) -> Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]:
    """``TURNS`` wrapped turns, each with a sync search and an unpriced citation, then an async
    search and one child run; a failure fails the step, and the next start replays the rest."""

    loop = loop_id(run_id)

    def research(input: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
        seen = {name: digest(value) for name, value in prior.items()}
        token = current_credential()

        def at(key: str) -> Ctx:
            return Ctx(run_id, tenant, RESEARCH_STEP, key, current_attempt(), seen)

        def search(query: str) -> dict[str, Any]:
            return external.search(query, token=token, ctx=at(current_step_key()))

        def cite(query: str) -> dict[str, Any]:
            return external.search(query, token=token, ctx=at(current_step_key()), op=HOLD_OP)

        async def fetch(query: str) -> dict[str, Any]:
            call = at(current_step_key())
            return await asyncio.to_thread(
                external.search, query, token=token, ctx=call, op="fetch"
            )

        # Made per call, so each start counts the tool calls from zero. A failed search fails
        # the step (``retry=True``); a failed fetch is tried again in place.
        reads: dict[str, Any] = {"system": "search", "access": "read", "tenant_id": tenant}
        searched = durable_tool(
            search, name="search", store=store, run_id=loop, cost=SEARCH_COST, retry=True, **reads
        )
        cited = durable_tool(cite, name=HOLD_OP, store=store, run_id=loop, retry=True, **reads)
        fetched = durable_tool(
            fetch,
            name="fetch",
            store=store,
            run_id=loop,
            cost=SEARCH_COST,
            retry=Retry(max_attempts=6, backoff=0.05),
            **reads,
        )
        model = _Turns(external, lambda step: at(f"{loop}:{step}"))
        hire = input["hire_id"]
        notes: list[Any] = []
        with wrap(
            model, spend_cap=LOOP_CAP, store=store, run_id=loop, lease_seconds=lease_seconds
        ) as wrapped:
            messages = [Message(role="user", content=f"Research the onboarding of {hire}.")]
            for turn in range(TURNS):
                request = CompletionRequest(messages=list(messages), step=str(turn))
                reply = asyncio.run(wrapped.complete(request))
                messages.append(Message(role="assistant", content=reply.content))
                notes.append(reply.content)
                notes.append(searched(f"{hire} topic {turn}")["hits"])
                notes.append(cited(f"{hire} source {turn}")["hits"])
        notes.append(asyncio.run(fetched(f"{hire} benefits"))["hits"])
        notes.append(_brief(external, store, run_id, lease_seconds, at))
        return {"notes": notes, "nonce": uuid.uuid4().hex}

    return research


def _brief(
    external: External,
    store: str,
    run_id: str,
    lease_seconds: float,
    at: Callable[[str], Ctx],
) -> str:
    """Run the loop's child run to its end and return its one step's text. A drained child
    hands the loop back; any other unfinished child fails the step."""

    child = child_id(run_id)

    def reply(step: StepInput) -> str:
        call = external.model_call(at(f"{child}:{step.step}"), "briefer", op=CHILD_OP)
        return f"brief of {run_id} (completion {call})"

    result = RunConfig(
        task=Task("soak-brief", "Brief the manager", (Step(CHILD_STEP),), spend_cap=LOOP_CAP),
        tools=(),
        store=store,
        reply=reply,
        model="briefer",
        call_cost=CHILD_COST,
        lease_seconds=lease_seconds,
        parent_run_id=loop_id(run_id),
    ).run(child)
    if result.status == "interrupted":
        raise Drained(child)
    if result.status != "done":
        raise RuntimeError(f"child run {child} is {result.status}")
    return str(result.outputs[CHILD_STEP]["text"])


def onboard(
    *,
    store: str,
    run_id: str,
    input: Mapping[str, Any],
    external: External,
    spend_cap: float,
    account_cap: float | None,
    lease_seconds: float,
    schema: str | None = None,
) -> RunResult:
    """Start or continue one onboarding run. ``input`` is ``{"tenant": ..., "hire_id": ...}``."""

    tenant = str(input["tenant"])
    result = run(
        name="soak-onboard",
        goal="Onboard a new hire",
        steps=STEPS,
        tools=_tools(
            external, run_id, tenant, _research(external, store, run_id, tenant, lease_seconds)
        ),
        store=store,
        model=RUN_MODEL,
        models={
            RUN_MODEL: _model(external, run_id, tenant, RUN_MODEL),
            "writer": _model(external, run_id, tenant, "writer"),
        },
        run_id=run_id,
        input=input,
        spend_cap=spend_cap,
        call_cost=CALL_COST,
        lease_seconds=lease_seconds,
        account_cap=account_cap,
        schema=schema,
        tool_allow=GRANTS,
        tenant_id=tenant,
        credentials=credential,
    )
    if result.status == "done":
        _note_done(external, store, run_id, schema=schema)
    return result


def _note_done(external: External, store: str, run_id: str, *, schema: str | None) -> None:
    """Record what the store shows unfinished when run() said done: a status other than done
    or running, a listed step not done, skipped or signaled, or another step left open."""

    at = time.time()
    word = run_status(store, run_id, schema=schema).status
    shown = {
        step["name"]: step.get("status")
        for step in run_report(store, run_id, schema=schema)["steps"]
    }
    unfinished = [] if word in ("done", "running") else [f"run status: {word}"]
    unfinished += [
        f"{name}: {shown.get(name) or 'no checkpoint'}"
        for name in STEP_NAMES
        if shown.get(name) not in ("done", "skipped", "signaled")
    ]
    unfinished += [
        f"{name}: {status or 'no outcome'}"
        for name, status in shown.items()
        if name not in STEP_NAMES and status not in ("done", "skipped", "signaled", "removed")
    ]
    external.record_return(run_id, "done", unfinished, at=at, read=time.time())


def external_from_env() -> External:
    path = os.environ.get(EXTERNAL_ENV, "").strip()
    if not path:
        raise RuntimeError(f"{EXTERNAL_ENV} is not set: start workers with python -m tests.soak")
    return External(path)


def _task(call: Call) -> RunResult:
    return onboard(
        store=call.store,
        run_id=call.run_id,
        input=call.input,
        external=external_from_env(),
        spend_cap=call.spend_cap,
        account_cap=call.account_cap,
        lease_seconds=call.lease_seconds,
        schema=call.schema,
    )


TASKS: dict[str, TaskFn] = {TASK: _task}
