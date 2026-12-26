"""The live model: ``provider_client`` and ``live_complete``.

A live client needs a key, ``KEEL_ALLOW_NETWORK=1`` and the matching extra (``anthropic`` or
``openai``). A key alone is a configuration error, not a cue to call out or to fall back to
the fake. ``keel.llm.provider.build_provider_client`` lists the variables it reads.
"""

import math
import os
from collections.abc import Mapping
from contextlib import suppress

from keel._aio import run_sync
from keel._money import usd
from keel.errors import BudgetExceeded, PolicyError
from keel.llm.live_replies import live_reply
from keel.llm.provider import (
    NetworkDisabled,
    SdkClient,
    build_provider_client,
    network_allowed,
)
from keel.llm.step_bind import LiveStep, born_step, current, from_submit, live_calls_load
from keel.llm.types import CompletionRequest, LLMClient, Message
from keel.policy import Policy
from keel.runtime.permissions import resolve_tenant_cap
from keel.runtime.status import run_status
from keel.runtime.tool_run import ToolRun, context_to_join, paying_run, paying_since, stopping
from keel.spend.caps import (
    APP_CAP_NAMES,
    ENV_CAP_NAMES,
    bind_tenant_cap,
    bound_tenant_cap,
    naming_caps,
    refused_for,
    reset_tenant_cap,
)
from keel.spend.guard import (
    account_cap_for,
    env_openai_cap,
    env_spend_cap,
    ledger_path,
    max_output_tokens,
)
from keel.spend.ledger import SpendLedger
from keel.wrappers.middleware import (
    CapLayer,
    WrappedModel,
    retry,
    turn_in_flight,
    wrap_model,
    wrap_step,
)
from keel.wrappers.store_layers import LEASE_SECONDS, checkpoint, trace


def _step_for_this_process(step: LiveStep | None) -> LiveStep | None:
    """Drop a ``run()`` step that ``fork`` copied into a child process.

    The child's charge would land on the parent's store, unseen by the parent's cap. A step that
    is still open is refused; a settled one is dropped and the call uses the plain ledger.
    """

    if step is None or step.pid == os.getpid():
        return step
    if not step.closed:
        raise RuntimeError(
            "live_complete() was called from a forked process inside a run() step, "
            "but that process did not inherit the step. The call was not made."
        )
    return None


def live_complete(
    prompt: str,
    *,
    env: Mapping[str, str] | None = None,
    client: LLMClient | None = None,
) -> str:
    """Call the provider through the spend cap.

    Inside a ``run()`` step, a model step or a tool's function, the call is reserved on that
    step's store against ``Task.spend_cap`` and settled at the provider's usage, not the flat
    ``call_cost``. A tool's function that runs again makes its calls again, and each is charged.
    So is each call in a step's ``when=``, ``until=`` or ``shows=``, in ``approval_when=``, and in
    the ``with`` block of a wrapped loop and its tools, which holds it to the block's cap, also
    on a thread started there. A
    loop opened inside a tool, or one of those functions, pays for its own calls. A model step
    pays for every call made inside it, also in a loop or a tool. A call that a model's client
    makes while its own turn is in flight is charged to the run of that turn, beside the turn.
    Outside a run it is reserved on ``KEEL_LEDGER_PATH`` (default ``keel_spend.sqlite`` in the
    working directory) under ``KEEL_RUN_ID`` or ``live``. So is a call inside a ``durable_tool``
    with ``cost=``: the run is charged that tool's price, or what it notes with
    ``note_tool_cost``. ``keel.llm.step_bind`` says which step a call on another thread charges.

    With no ``client=`` the call builds the client that ``env`` names, and closes it when it
    returns or raises. A client you pass stays open.

    Raises:
        BudgetExceeded: The call does not fit a cap: inside a run the run's ``spend_cap`` or
            its tenant, account or provider cap, else ``KEEL_SPEND_CAP``.
        RuntimeError: The call was not made: it came from a process forked inside a step, from
            a thread that outlived its step or did not inherit it, or from inside a transaction
            of yours on the ``connection=`` you gave Keel.
    """

    source = os.environ if env is None else env
    step = _step_for_this_process(current())
    inherited = step is not None
    # A pool job carries the submitter's context. The worker's birth step
    # is not that call: a reused worker must not stay bound to a closed step.
    # With the hook off, submit is not wrapped, so the birth stamp stands.
    if step is None and not from_submit():
        step = _step_for_this_process(born_step())
    if step is not None and step.closed:
        raise RuntimeError(
            "live_complete() was called after this run() step settled. The call was not made."
        )
    if step is not None and not inherited:
        raise RuntimeError(
            "live_complete() was called from a thread started inside a run() step, "
            "but that thread did not inherit the step. The call was not made. "
            "Leave KEEL_THREAD_HOOK unset and thread_hook on, or start the thread with "
            "contextvars.copy_context().run."
        )
    if client is not None:
        return _charged(client, prompt, source, step)
    made = _gated_client(source)
    try:
        return _charged(made, prompt, source, step)
    finally:
        # Every connection was closed with its request. A close that fails must not take the
        # place of a reply that was paid for, or of the call's own error.
        with suppress(Exception):
            run_sync(made.close())


def _charged(
    model: LLMClient, prompt: str, source: Mapping[str, str], step: LiveStep | None
) -> str:
    """One call, charged to ``step``, to the run of the call whose client makes it, to the
    wrapped loop or tool around it, or to the ledger ``source`` names."""

    turn = turn_in_flight()
    if turn is None and step is None:
        joined = context_to_join()
        if joined is not None:
            return joined.run(_charged, model, prompt, source, None)
    if turn is not None and (step is None or step.tool):
        paying: tuple[ToolRun, float] | None = turn
    elif step is None:
        paying = paying_run()
    elif step.tool:
        paying = paying_since(step.place, step.store, step.run_id)
    else:
        # A model step keeps the reply to each of its calls and gives it to a later start, so it
        # pays for each one, also in a loop or a tool inside it.
        paying = None
    if paying is not None:
        return _in_loop(model, prompt, *paying)
    if step is None:
        # A writer policy verifies and does not create. The first plain-script
        # call creates a missing catalog, then the cap wrapper verifies it. An older
        # catalog is left for keel migrate.
        path = ledger_path(source)
        if path == ":memory:":
            raise PolicyError(
                "KEEL_LEDGER_PATH cannot be :memory: for live_complete: each call opens the "
                "ledger anew, so no cap would count the call before it. Set it to a file path "
                "or a postgres URL. No call was made."
            )
        run_id = source.get("KEEL_RUN_ID", "").strip() or "live"
        SpendLedger(path, policy=None).close()
        with _with_cap(model, source, run_id) as wrapped:
            text = run_sync(_complete_text(wrapped, prompt))
        _stop_if_over(path, run_id, env_spend_cap(source))
        return text
    # A run with spend_cap=None has no cap of its own, which the step holds as inf. The call
    # uses the step's open store and ledger rather than opening connections of its own.
    wrapped = wrap_step(
        model,
        spend_cap=None if math.isinf(step.spend_cap) else step.spend_cap,
        store=step.ledger if step.ledger is not None else step.store,
        db=step.db,
        policy=None,
        run_id=step.run_id,
        lease_seconds=step.lease_seconds,
        schema=None,
        # On the step, since a thread it started may not have the run's context.
        account_cap=step.account_cap,
        live=True,
    )
    # The step's tenant cap, even on a thread that did not copy the
    # caller's context variables.
    tenant_id, tenant_cap = step.tenant_cap or ("", None)
    tenant_token = bind_tenant_cap(tenant_id, tenant_cap)
    try:
        with wrapped, naming_caps(APP_CAP_NAMES):
            text = live_reply(step, wrapped, model, [Message(role="user", content=prompt)])
    finally:
        reset_tenant_cap(tenant_token)
    _stop_if_over(step.store, step.run_id, step.spend_cap, step.ledger)
    return text


def _in_loop(model: LLMClient, prompt: str, run: ToolRun, cap: float) -> str:
    """One call charged to the wrapped loop, or the lone ``durable_tool``, around it.

    It has no step, so a later start makes it again: it is no turn of the loop, and never the
    reply a turn replays.
    """

    tenant, given = run.scope.tenant_id, bound_tenant_cap()
    # A tool has bound its tenant's cap already; the block's own code has not.
    bound = None
    if tenant and (given is None or given[0] != tenant):
        bound = bind_tenant_cap(tenant, resolve_tenant_cap(run.scope.policy, tenant))
    try:
        wrapped = wrap_step(
            model,
            spend_cap=cap,
            store=run.store if run.in_memory is None else run.in_memory,
            policy=run.scope.policy,
            run_id=run.run_id,
            lease_seconds=LEASE_SECONDS if run.lease is None else run.lease,
            schema=run.schema,
            live=True,
        )
        with wrapped, stopping(run.store, run.run_id):
            text = run_sync(_complete_text(wrapped, prompt))
            _stop_if_over(run.store, run.run_id, cap, run.in_memory, run.schema)
        return text
    finally:
        if bound is not None:
            reset_tenant_cap(bound)


def provider_client(env: Mapping[str, str] | None = None) -> LLMClient:
    """Return the provider client the environment names, to pass as ``model=``.

    It is the official ``anthropic`` or ``openai`` SDK's client, with the SDK's retries off;
    ``keel.llm.provider.build_provider_client`` lists the variables. ``run()`` reserves each
    of its calls against the step's ``spend_cap`` and settles at the provider's usage.

    Raises:
        NetworkDisabled: ``KEEL_ALLOW_NETWORK`` is not ``1``, so a key in the environment
            alone never reaches a provider.
        MissingExtra: the ``anthropic`` or ``openai`` extra is not installed.
    """

    return _gated_client(os.environ if env is None else env)


def _gated_client(source: Mapping[str, str]) -> SdkClient:
    if not network_allowed(source):
        raise NetworkDisabled(
            "A live model needs KEEL_ALLOW_NETWORK=1. Refusing to call a provider."
        )
    return build_provider_client(source, max_output_tokens(source))


def _stop_if_over(
    store: str,
    run_id: str,
    cap: float,
    ledger: SpendLedger | None = None,
    schema: str | None = None,
) -> None:
    """The call already happened. Usage past the cap stops the run.

    ``ledger``, the step's open one, reads the same figure ``run_status`` does without
    opening a store.
    """

    if ledger is not None:
        charged, schema = ledger.total(run_id), ledger.schema
    else:
        charged = run_status(store, run_id, schema=schema).charged_usd
    if charged > cap and not math.isclose(charged, cap):
        over = BudgetExceeded(
            f"run {run_id} spend {usd(charged)} exceeds the cap {usd(cap)}",
            kind="run",
            spent=charged,
            limit=float(cap),
        )
        raise refused_for(over, store, schema, run_id)


async def _complete_text(client: LLMClient, prompt: str) -> str:
    completion = await client.complete(
        CompletionRequest(messages=[Message(role="user", content=prompt)])
    )
    return str(completion.content)


def _provider_caps(client: LLMClient, source: Mapping[str, str]) -> dict[str, float]:
    """Per-provider env caps: ``KEEL_OPENAI_CAP`` for an OpenAI client only."""

    if getattr(client, "provider", None) == "openai":
        return {"openai": env_openai_cap(source)}
    return {}


def _with_cap(client: LLMClient, source: Mapping[str, str], run_id: str) -> WrappedModel:
    """Put the env caps on the client, which does not reserve on its own."""

    policy = Policy(
        spend_cap=env_spend_cap(source),
        account_cap=account_cap_for(ledger_path(source), env=source),
        provider_caps=_provider_caps(client, source),
    )
    return wrap_model(
        client,
        middleware=[
            CapLayer(policy.spend_cap, cap_names=ENV_CAP_NAMES),
            retry(),
            checkpoint(),
            trace(),
        ],
        spend_cap=policy.spend_cap,
        store=ledger_path(source),
        policy=policy,
        run_id=run_id,
    )


live_calls_load()
