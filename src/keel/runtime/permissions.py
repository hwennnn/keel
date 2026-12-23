"""Decide whether a tool step may touch its system, and record a refusal.

The allow list is the intersection of ``tool_allow=``, ``KEEL_TOOL_ALLOW`` and the policy's tools,
narrowed by the tenant's own list. A refused step stores a denial row and a
``permission_denied`` event before raising ``PermissionDenied``, so a later start stays denied even
if the list changes.

``require_grants`` makes that check for every unfinished tool step when a start opens, so a
start with a grant missing is refused before any step runs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

from keel.api import Step
from keel.errors import PermissionDenied
from keel.policy import (
    Policy,
    expand_grants,
    operator_tenant_caps,
    operator_tenants,
    operator_tools,
)
from keel.runtime.keys import body as row_body
from keel.runtime.keys import denial_key, when_key
from keel.spend.caps import tightest
from keel.store.db import Store
from keel.store.events import Event, EventLog
from keel.store.patience import rerun

if TYPE_CHECKING:
    from keel.runtime.run import RunConfig


def system_id(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _allow_names(value: object) -> frozenset[tuple[str, str]]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        names = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (set, frozenset, list, tuple)):
        names = []
        for name in value:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"tool_allow {name!r} must be a non-empty string")
            names.append(name.strip())
    else:
        raise ValueError(f"tool_allow must be a list of system ids, not {value!r}")
    return expand_grants(names)


def resolve_tenant_cap(
    policy: Policy | None, task: object, env: Mapping[str, str] | None = None
) -> float | None:
    """The cap on a tenant's spend: the smaller of the policy's and the operator file's.

    A cap with a window (``Cap(5, per="day")``) is compared with caps of its own window; caps
    of different windows all hold (``tightest``).

    ``task`` is anything with a ``tenant_id``, or the tenant id itself.
    """

    named = task if isinstance(task, str) else getattr(task, "tenant_id", "")
    tenant = (named or "").strip()
    if not tenant:
        return None
    caps = [
        block.get(tenant)
        for block in (operator_tenant_caps(env), getattr(policy, "tenant_caps", None))
        if block is not None
    ]
    # The smallest for each window holds; a ``Cap`` keeps its window (``tightest``).
    return tightest(cap for cap in caps if cap is not None)


def resolve_allow(
    tool_allow: object,
    policy: Policy | None,
    env: Mapping[str, str] | None = None,
    *,
    tenant: str = "",
) -> frozenset[tuple[str, str]]:
    """Resolve the ``(system, access)`` pairs this app may use.

    A ``tenants`` block (policy file or passed ``Policy``) narrows to that tenant's list: an
    unnamed tenant gets nothing, and an entry with no tool list does not narrow.
    """

    pairs = _resolve_operator_allow(tool_allow, policy, env)
    for block in (operator_tenants(env), getattr(policy, "tenant_tools", None)):
        if block is None:
            continue
        grants = block.get(tenant.strip(), frozenset())
        if grants is not None:
            pairs = pairs & expand_grants(grants)
    return pairs


def _resolve_operator_allow(
    tool_allow: object, policy: Policy | None, env: Mapping[str, str] | None
) -> frozenset[tuple[str, str]]:
    granted = None if tool_allow is None else _allow_names(tool_allow)
    listed = operator_tools(env)
    operator = None if listed is None else expand_grants(listed)
    if policy is not None:
        tools = expand_grants(policy.tools)
        operator = tools if operator is None else operator & tools
    if operator is None:
        return granted if granted is not None else frozenset()
    return operator if granted is None else operator & granted


def refusing_lists(
    tool_allow: object,
    policy: Policy | None,
    pair: tuple[str, str],
    *,
    tenant: str,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Name each list ``resolve_allow`` reads that leaves ``pair`` out, in the order it reads them.

    With no list set at all nothing grants the pair, and ``tool_allow=`` is where it goes.
    """

    source = os.environ if env is None else env
    found: list[str] = []
    if tool_allow is not None and pair not in _allow_names(tool_allow):
        found.append("tool_allow= on run() or App")
    listed = operator_tools(env)
    if listed is not None and pair not in expand_grants(listed):
        found.append(
            "KEEL_TOOL_ALLOW"
            if "KEEL_TOOL_ALLOW" in source
            else "the tools of the KEEL_POLICY file"
        )
    if policy is not None and pair not in expand_grants(policy.tools):
        found.append("the policy's tools")
    blocks = (
        (operator_tenants(env), "the KEEL_POLICY file"),
        (getattr(policy, "tenant_tools", None), "the policy"),
    )
    name = tenant.strip()
    for block, where in blocks:
        if block is None:
            continue
        if name not in block:
            # A ``Policy`` made in code has no file and no block: it has ``tenant_tools=``.
            listing = "tenant_tools=" if where == "the policy" else "the tenants block"
            found.append(f"{listing} of {where} (no entry for tenant {name!r})")
            continue
        grants = block[name]
        if grants is not None and pair not in expand_grants(grants):
            found.append(f"tenant {name!r}'s tools in {where}")
    if not found and tool_allow is None and listed is None and policy is None:
        found.append("tool_allow= on run() or App")
    return found


def loop_gated(policy: Policy | None, env: Mapping[str, str] | None = None) -> bool:
    """True when a ``durable_tool`` call is checked: an operator list or a policy is set.

    The operator's lists are ``KEEL_TOOL_ALLOW`` and the ``tools`` and ``tenants`` of the
    ``KEEL_POLICY`` file. With none of them and no ``policy=``, nothing says which systems a
    tool may touch, and a ``durable_tool`` runs as it always did.
    """

    if policy is not None:
        return True
    return operator_tools(env) is not None or operator_tenants(env) is not None


def require_loop_allowed(
    store: Store,
    run_id: str,
    step: str,
    tool: str,
    system: object,
    access: str,
    *,
    policy: Policy | None,
    tenant: str,
    tool_allow: object = None,
    nested: bool = False,
) -> None:
    """Refuse a ``durable_tool`` call before its function runs or any spend is reserved.

    ``step`` is the call's name in the run, ``tool:{name}:{index}``, and the denial is stored
    under it as a refused ``run()`` step's is: a denial row and a ``permission_denied`` event,
    so the run reads ``denied`` and the report lists the call. A stored denial is raised again
    without reading the lists, so a replay of the run takes the path it took.

    With no operator list and no policy (``loop_gated``) nothing is checked. Under either, a
    tool that declares no ``system`` is refused: nothing says what it touches.

    ``nested`` is a call made inside a ``run()`` tool step's function, and ``tool_allow`` that
    run's ``tool_allow=``. The step was granted its own system before its function ran, and a
    call that declares no ``system`` is covered by that grant. One that declares a system is
    checked against every list the run's steps are.
    """

    stored = store.fetchone(
        "SELECT result FROM idempotency WHERE key = ?", (denial_key(run_id, step),)
    )
    if stored is not None:
        saved = row_body(stored["result"]) or {}
        raise PermissionDenied(
            run_id,
            step,
            str(saved.get("system") or ""),
            str(saved.get("reason") or "refused"),
            str(saved.get("access") or access),
            message=(
                f"durable_tool {tool!r} was refused in run {run_id}: {saved.get('reason')}. The "
                "refusal is stored with this call and stays after the lists change, so a "
                "replay takes the same path. Use a new run id once the grant is there."
            ),
        )
    name = system_id(system)
    if nested:
        if not name:
            return
    elif not loop_gated(policy):
        return
    if not name:
        reason = "the tool declares no system"
        _record_denial(store, run_id, step, "", reason, access)
        raise PermissionDenied(
            run_id,
            step,
            "",
            reason,
            access,
            message=(
                f"durable_tool {tool!r} declares no system, so it was refused: an operator "
                "allow list or a policy is set, and nothing says what this tool touches. "
                "Declare it on the tool, as a Step does: "
                f'durable_tool(fn, system="crm", access="read") or access="write". '
                f"The function was not called and nothing was spent. The refusal is stored "
                f"with this call of run {run_id}; use a new run id after the fix."
            ),
        )
    if (name, access) not in resolve_allow(tool_allow, policy, tenant=tenant):
        raise _deny(store, run_id, step, name, access, tool_allow, policy, tenant)


def _denial_reason(system: str, access: str) -> str:
    return f"system {system!r} is not allowed to {access}"


def permission_denied(run_id: str, step: Step) -> PermissionDenied:
    system = system_id(step.system)
    reason = _denial_reason(system, step.access)
    return PermissionDenied(run_id, step.name, system, reason, step.access)


def denial_stored(store: Store, run_id: str, step_name: str) -> bool:
    row = store.fetchone(
        "SELECT 1 FROM idempotency WHERE key = ?",
        (denial_key(run_id, step_name),),
    )
    return row is not None


def require_tool_allowed(app: RunConfig, store: Store, run_id: str, step: Step) -> None:
    """Refuse a tool step before its body runs or any spend is reserved."""

    if (system_id(step.system), step.access) not in app.allowed:
        raise _step_denied(app, store, run_id, step)


def _step_denied(app: RunConfig, store: Store, run_id: str, step: Step) -> PermissionDenied:
    system = system_id(step.system)
    tenant = app.task.tenant_id
    return _deny(store, run_id, step.name, system, step.access, app.tool_allow, app.policy, tenant)


def _deny(
    store: Store,
    run_id: str,
    step: str,
    system: str,
    access: str,
    tool_allow: object,
    policy: Policy | None,
    tenant: str,
) -> PermissionDenied:
    """Store the refusal of ``(system, access)`` for ``step`` and return its error.

    The error names each list that leaves the pair out (``refusing_lists``). One rule for a
    tool step, a start's grants check and a ``durable_tool`` call.
    """

    reason = _denial_reason(system, access)
    _record_denial(store, run_id, step, system, reason, access)
    lists = refusing_lists(tool_allow, policy, (system, access), tenant=tenant)
    return PermissionDenied(run_id, step, system, reason, access, lists)


def require_grants(app: RunConfig, store: Store, run_id: str) -> None:
    """Refuse a start whose unfinished tool steps are not all allowed, before any step runs.

    The step list is static, so every declared ``system`` and ``access`` is known when the run
    opens. A step with a ``when`` is not checked here: it may be skipped, and a tenant that
    lacks one optional grant must not have every run refused. It is checked when it runs, as
    any tool step is (``require_tool_allowed``). A step the run has finished will not run,
    so it is not checked:
    a resumed run is held to the grants of the steps it has left. A step whose denial is
    already stored is refused here too, so a start after the lists were widened does not run
    the steps before it first.

    Each refused step gets what ``require_tool_allowed`` stores, a denial row and a
    ``permission_denied`` event, so the run reads ``denied`` and the report lists every
    refused step. Raises ``PermissionDenied`` naming them all.
    """

    refused: list[tuple[Step, PermissionDenied]] = []
    for step in app.task.steps:
        # A step with a ``when`` is checked when it runs, since the ``when`` may skip it.
        if step.tool is None or step.when is not None:
            continue
        system = system_id(step.system)
        allowed = (system, step.access) in app.allowed
        if allowed and not denial_stored(store, run_id, step.name):
            continue
        if _will_not_run(store, run_id, step):
            continue
        if allowed:
            refused.append((step, _still_denied(run_id, step)))
        else:
            refused.append((step, _step_denied(app, store, run_id, step)))
    if not refused:
        return
    first = refused[0][1]
    again = (
        f"The denial is stored with the step. Once the grant is there, run it again with "
        f"retry_from(store, {run_id!r}, {first.step!r}, by=...) or keel runs retry {run_id} "
        f"{first.step} --by NAME."
    )
    if len(refused) == 1:
        message = (
            f"{first} Run {run_id} was refused when it opened, so no step ran and no tool "
            f"was called. {again}"
        )
    else:
        each = " ".join(f"Step {step.name!r}: {denied}" for step, denied in refused)
        message = (
            f"run {run_id} was refused when it opened: {len(refused)} tool steps are not "
            f"allowed, so no step ran and no tool was called. {each} {again}"
        )
    raise PermissionDenied(
        run_id,
        first.step,
        first.system,
        first.reason,
        first.access,
        first.refused_by,
        missing=[(step.name, system_id(step.system), step.access) for step, _ in refused],
        message=message,
    )


def _still_denied(run_id: str, step: Step) -> PermissionDenied:
    system = system_id(step.system)
    reason = _denial_reason(system, step.access)
    said = (
        f"{reason}: a denial is stored for this step and stays after the lists change, "
        "until the step is run again with retry_from."
    )
    return PermissionDenied(run_id, step.name, system, reason, step.access, message=said)


def _will_not_run(store: Store, run_id: str, step: Step) -> bool:
    """True when ``step`` is finished, or its ``when`` already answered ``False``."""

    done = store.fetchone(
        "SELECT 1 FROM idempotency WHERE key = ? AND status = 'completed'",
        (f"{run_id}:{step.name}",),
    )
    if done is not None:
        return True
    row = store.fetchone(
        "SELECT result FROM idempotency WHERE key = ?", (when_key(run_id, step.name),)
    )
    answer = row_body(row["result"]) if row is not None else None
    return answer is not None and answer.get("run") is False


@rerun
def _record_denial(
    store: Store, run_id: str, step_name: str, system: str, reason: str, access: str
) -> None:
    now = store.clock()
    key = denial_key(run_id, step_name)
    payload = {
        "kind": "denied",
        "step": step_name,
        "system": system,
        "access": access,
        "reason": reason,
        "run_id": run_id,
    }
    with store.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO idempotency(key, token, status, result, lease_expires_at) "
            "VALUES (?, 'control', 'completed', ?, ?)",
            (key, json.dumps(payload), now.isoformat()),
        )
        EventLog(store).append(
            Event(
                event_id=key,
                entity=run_id,
                field="permission_denied",
                value=json.dumps(payload),
                effective_at=now,
                recorded_at=now,
                source="policy",
            ),
            conn=conn,
        )
