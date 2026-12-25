"""Approve or deny a run that is waiting on an approval step.

``Step(name, approval=True, timeout=...)`` is a wait whose signal is a decision, stored with
who made it, when (the store clock), and an optional note. A decision is refused unless the
run waits on that approval right now, so a typo or an early click stores nothing.

On the next start an approval becomes the step's output, while a denial writes
``{run}:{step}:denied`` so the run returns status ``denied`` and stays stopped. A deadline
that passes first ends the run ``failed`` and refuses later decisions. Each decision appends
an ``approval`` event under its own uuid ``signal_id``, so deciding again after ``retry_from``
records a new event.

``wait_for_approval`` is the same approval for a run with no step list: one a wrapped loop or
a ``durable_tool`` drives. ``approve`` and ``deny`` act on it, and the decision is recorded
by the same code (``record_decision``).
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, TypedDict, TypeGuard

from keel._checks import require_text
from keel.api import JSON, Stored, ToolArgs
from keel.errors import (
    ApprovalDenied,
    ApprovalRefused,
    NoCatalog,
    SignalConflict,
    StaleApproval,
    UnknownStore,
    not_undone,
)
from keel.errors import ApprovedForOtherArguments as ApprovedForOtherArguments
from keel.ops.actions import append_action
from keel.runtime.arguments import (
    Bound,
    NotCanonical,
    approval_form,
    arguments_digest,
    bound_arguments,
    canonical,
    digest,
    filled,
    no_exact_form,
)
from keel.runtime.control import fence_done_run
from keel.runtime.covered import Look, bytes_text, look, seal
from keel.runtime.credentials import exact_secrets, scope_secrets, scrub, scrub_result, store_text
from keel.runtime.keys import (
    RESERVED_STEP_NAMES,
    approval_label,
    body,
    check_name,
    check_run_id,
    denial_key,
    signal_key,
    wait_key,
)
from keel.runtime.stored_errors import ARG_DEPTH, STORED_TEXT_LIMIT, stored_text
from keel.runtime.tool_run import stopping
from keel.runtime.waits import (
    expired,
    load_row,
    request_id,
    resolve_run,
    step_wait,
    store_signal,
)
from keel.store.db import Store
from keel.store.dialect import (
    KEY_STARTS,
    existing_store,
    is_postgres,
    prefix_range,
    shown_store,
    store_path,
)
from keel.store.events import Event, EventLog
from keel.store.names import resolve_schema
from keel.store.patience import rerun
from keel.store.readonly import ReadStore
from keel.store.types import Conn

DECISIONS = ("approve", "deny")


class DecisionRecord(TypedDict):
    """A stored approval or denial: who decided, when (ISO 8601, the store clock), and why."""

    decision: Literal["approve", "deny"]
    by: str
    at: str
    note: str | None


def shown_value(
    value: object, secrets: list[str], where: str, cut: list[str], depth: int = 0
) -> JSON:
    """One value of an approval request as the store keeps it and the approver is shown it.

    JSON as the run produced it, less exact known secrets, as ``stored_arg`` keeps an error's
    argument, with one difference: nothing is cut without a mark. The store keeps the first
    ``STORED_TEXT_LIMIT`` characters of a text. A longer one is kept as an object, never as a
    text that reads as whole::

        {"$cut": "Only the first 65,536 of 70,000 characters are shown. ...",
         "sha256": "<of the whole text>", "text": "<the first 65,536 characters>"}

    ``sha256`` is of the whole text as UTF-8, less the same secrets, so a person can compare
    it with a copy they hold. ``where`` names the value (``statement``, ``reads.report[0]``)
    and is added to ``cut``, which the request carries, so every view can say up front that
    the approver cannot see all of it. The decision is bound to the whole value either way
    (``args_hash``). A dict key longer than the limit has no such form and raises
    ``TypeError`` before anything is asked.
    """

    if isinstance(value, str):
        return _shown_text(value, secrets, where, cut)
    if value is None or isinstance(value, bool | int | float):
        return value
    if depth < ARG_DEPTH and isinstance(value, list | tuple):
        return [
            shown_value(item, secrets, f"{where}[{index}]", cut, depth + 1)
            for index, item in enumerate(value)
        ]
    if (
        depth < ARG_DEPTH
        and isinstance(value, dict)
        and all(key is None or isinstance(key, str | bool | int | float) for key in value)
    ):
        shown: dict[str, JSON] = {}
        for key, item in value.items():
            name = key if isinstance(key, str) else json.dumps(key)
            if len(name) > STORED_TEXT_LIMIT:
                raise TypeError(
                    f"{where} has a key of {len(name):,} characters, and an approval request "
                    f"shows at most {STORED_TEXT_LIMIT:,} of a key. Nothing was asked."
                )
            shown[stored_text(name)] = shown_value(
                item, secrets, f"{where}.{name[:80]}", cut, depth + 1
            )
        return shown
    return _shown_text(repr(value), secrets, where, cut)


def _shown_text(text: str, secrets: list[str], where: str, cut: list[str]) -> JSON:
    """``text`` as stored, or the marked object ``shown_value`` describes when it is longer
    than the store keeps."""

    if len(text) <= STORED_TEXT_LIMIT:
        return stored_text(text)
    known = [*scope_secrets(), *(secret for secret in secrets if secret)]
    whole = scrub(text, exact_secrets(known))
    if len(whole) <= STORED_TEXT_LIMIT:
        return whole
    head = store_text(text, known, STORED_TEXT_LIMIT)
    cut.append(where)
    return {
        "$cut": (
            f"Only the first {len(head):,} of {len(whole):,} characters are shown. A decision "
            "applies to the whole text, which sha256 covers."
        ),
        "sha256": hashlib.sha256(whole.encode("utf-8", "surrogatepass")).hexdigest(),
        "text": head,
    }


def cut_note(call: Mapping[str, Any]) -> str | None:
    """One sentence for a view of the approval request ``call`` (or a ``PendingApproval``) that
    names each value the approver cannot see whole (``shown_value``), or None when the request
    shows everything. Every view that clips what it prints says this first."""

    cut = call.get("cut")
    if not isinstance(cut, list) or not cut:
        return None
    names = ", ".join(str(where) for where in cut)
    return (
        f"Not shown whole: {names}. Keel shows the first {STORED_TEXT_LIMIT:,} characters of a "
        "text, with its full length and the sha256 of all of it. A decision applies to the "
        "whole value, so deny unless you know what the rest holds."
    )


def hidden_note(call: Mapping[str, Any]) -> str | None:
    """What a view of the approval request ``call`` (or a ``PendingApproval``) says of the values
    their own types keep back (``keel.runtime.covered``): how many, and where. None when there is
    none, so a mark in the arguments is then only text the call holds."""

    said = []
    for places, words in (
        ("hidden", "Hidden by its type: {}. A decision covers it."),
        ("partly", "Shown only in part: {}. A decision does not cover the rest of it."),
    ):
        names = call.get(places)
        if isinstance(names, list) and names:
            count = f"{len(names)} value{'' if len(names) == 1 else 's'}"
            more = f"; and {len(names) - _NAMED} more" if len(names) > _NAMED else ""
            said.append(words.format(f"{count} ({'; '.join(map(str, names[:_NAMED]))}{more})"))
    return " ".join(said) or None


# How many places ``hidden_note`` names before it only counts.
_NAMED = 20


def shown_arguments(
    bound: Bound | None,
    args: ToolArgs,
    kwargs: Mapping[str, Any],
    form: Mapping[str, Any],
    looks: Mapping[str, Look],
    *,
    secrets: list[str],
    cut: list[str],
) -> JSON:
    """A call's arguments as the approval request keeps them, for ``form`` (``approval_form``).

    They are stored as passed, so the request is the call that runs, and a rule change never
    destroys one. The approval view (``pending_approvals``, the run page's approval panel,
    ``GET /runs/<id>``, ``keel runs show``) masks only exact registered secrets and known
    credential formats (``mask_for_approval``), so an approver sees what will run; every other
    way out masks them broadly (``mask_secrets``). What is stored:

    - a default the caller did not pass is kept only when it is a number, a bool, None or
      empty. Any other default (a text, a list, an object) can hold a credential the code
      was written with, so it is kept as ``[default]``, with no digest that could confirm a
      guessed value. The approval's hash still covers it;
    - a value its own type leaves out or changes is named and not kept (``looks``, see
      ``keel.runtime.covered``). The approval's hash still covers it;
    - bytes are kept as their text when they are UTF-8, and as ``[N bytes]`` otherwise;
    - every text loses exact known secrets only (``store_text``);
    - a text longer than the store keeps is kept as a marked object and named in ``cut``
      (``shown_value``), never as a cut text that reads as whole.
    """

    named: Mapping[str, Any]
    filled_in: frozenset[str] = frozenset()
    if bound is None:
        named = {"args": list(args), **kwargs}
    else:
        named = bound.named
        filled_in = bound.filled
    shown: dict[str, JSON] = {}
    for name in form:
        value = named.get(name)
        if name in filled_in and not _shown_default(form[name]):
            shown[name] = "[default]"
        else:
            seen = looks[name]
            exact = canonical(_bytes_as_text(value), strict=False, where=name)
            if seen.found or seen.partly:
                exact = seen.shown
            shown[name] = shown_value(exact, secrets, name, cut)
    return shown


def _bytes_as_text(value: Any, depth: int = 0) -> Any:
    """``value`` with each ``bytes`` as its UTF-8 text, or ``[N bytes]`` when it is not text.

    Encoded as base64, a secret in bytes would pass the display mask unseen.
    """

    if depth > 64:
        return value
    if (text := bytes_text(value)) is not None:
        return text
    if isinstance(value, Mapping):
        return {key: _bytes_as_text(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_bytes_as_text(item, depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_bytes_as_text(item, depth + 1) for item in value)
    return value


def _shown_default(form: object) -> bool:
    """True for a default an approver is shown as it is: a number, a bool, None or empty."""

    return isinstance(form, bool | int | float) or not filled(form)


def tool_call_asked(
    fn: Callable[..., Any],
    args: ToolArgs,
    kwargs: Mapping[str, Any],
    tool: str,
    *,
    injected: tuple[str, ...],
    secrets: list[str],
    step: str = "",
    reads: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A tool call as its approval request keeps it: the tool, the arguments, and the hashes.

    Used by ``Tool(approval=)`` steps, ``durable_tool(approval=)`` and a ``wait_for_approval``
    inside a ``durable_tool``, so all three show and hash a call one way. The arguments are
    by parameter name with the function's defaults applied (``injected`` are left out), in
    their exact form (``approval_form``: a ``TypeError`` for a passed value with none, before
    anything is asked), stored as ``shown_arguments`` keeps them less ``secrets``.
    ``args_hash`` covers the values themselves and ``given_hash`` only the arguments the
    caller passed (``check_asked_arguments``). ``reads`` is what a tool step reads besides its
    arguments (``prior``, ``input``): it is part of what the tool runs with, so the hash covers
    it and the request shows it under ``reads``. ``cut`` names each value too long to show
    whole (``shown_value``), and is absent when there is none.

    When a value's type hides something (``look``), both hashes cover all of it (``seal``).
    ``hidden`` names the places of those values, and ``partly`` of those only shown in part.
    ``given_hash_before`` is the ``given_hash`` of 0.4.0 and earlier, which ``ask_approval``
    compares and does not store.
    """

    bound = bound_arguments(fn, args, kwargs, injected=injected)
    form = approval_form(bound, args, kwargs, tool)
    named = {"args": list(args), **kwargs} if bound is None else bound.named
    filled_in = frozenset() if bound is None else bound.filled
    looks = {name: _looked(named[name], name, tool, name not in filled_in) for name in form}
    found = {name: seen.whole for name, seen in looks.items() if seen.found}
    call: dict[str, Any] = {"approval": form}
    asked: dict[str, Any] = {"tool": tool}
    if step:
        asked["step"] = step
    cut: list[str] = []
    shown: Any = shown_arguments(bound, args, kwargs, form, looks, secrets=secrets, cut=cut)
    asked["arguments"] = scrub_result(shown, secrets)
    if reads:
        call["reads"] = canonical(reads, strict=False)
        asked["reads"] = scrub_result(shown_value(call["reads"], secrets, "reads", cut), secrets)
    if cut:
        asked["cut"] = cut
    places = _places(seen for name, seen in looks.items() if shown[name] != "[default]")
    asked |= scrub_result(places, secrets)
    asked["args_hash"] = seal({**call, "whole": found}) if found else digest(call)
    asked["given_hash"] = given = arguments_digest(bound, args, kwargs)
    given_found = {name: value for name, value in found.items() if name not in filled_in}
    if given_found:
        asked["given_hash"] = seal({"given": given, "whole": given_found})
        asked["given_hash_before"] = given
    return asked


def _places(looks: Iterable[Look]) -> dict[str, list[str]]:
    """``hidden`` and ``partly``, the places a request marks, each absent when there is none."""

    every = list(looks)
    found = {
        "hidden": [where for seen in every for where in seen.hidden],
        "partly": [where for seen in every for where in seen.partly],
    }
    return {name: places for name, places in found.items() if places}


def _looked(value: object, name: str, tool: str, given: bool) -> Look:
    try:
        return look(value, name, refuse=given)
    except NotCanonical as exc:
        if given:
            raise no_exact_form(exc, tool) from None
        return Look()  # a default nested too deep: covered as far as its plain form goes


def ask_approval(
    db: Store,
    run_id: str,
    label: str,
    asked: dict[str, Any] | None,
    *,
    timeout: float | None = None,
) -> Stored:
    """Return the stored approval ``label`` once a person approved; else leave the run waiting.

    ``asked`` is what the request shows (``tool_call_asked``, ``shows_call``), checked against
    an earlier ask of the same name first (``check_asked_arguments``). Raises ``RunSuspended``
    until a decision is stored, and ``ApprovalDenied`` for a denial.
    """

    if asked is not None:
        asked = dict(asked)
        before = asked.pop("given_hash_before", None)
        check_asked_arguments(
            db,
            run_id,
            label,
            asked["args_hash"],
            given=asked.get("given_hash"),
            given_before=before,
            hidden=(asked.get("arguments"), asked.get("hidden", ())),
        )
    _outcome, payload, _replayed = step_wait(
        db, run_id, label, timeout=timeout, on_timeout="stop", approval=True, call=asked
    )
    return record_decision(db, run_id, label, payload)


def check_asked_arguments(
    db: Store,
    run_id: str,
    name: str,
    digest: str,
    *,
    given: str | None = None,
    given_before: str | None = None,
    hidden: tuple[object, Sequence[str]] = (None, ()),
) -> None:
    """Check that approval ``name``, if it was asked already, was asked for this call.

    ``digest`` covers everything the call runs with: the arguments with their defaults, and
    for a tool step the earlier steps' outputs it reads. ``given`` covers only the arguments
    the caller passed, and ``given_before`` is the hash 0.4.0 and earlier stored for them when
    they hide something. ``hidden`` is what the request shows of them and the names of what it
    hides. An approval not asked yet is not checked.

    When the stored hash is another one:

    - the request kept the hash of the passed arguments and it is not ``given``: the call was
      made with other arguments. ``ApprovedForOtherArguments`` is raised and nothing runs.
    - otherwise the call differs only in a default or in the outputs it reads, or an earlier
      version asked without saying what the arguments hide. The old
      request, and any decision on it, is void (``ask_again``) and the call is asked again
      with what it runs with now, so a decision always holds for what its approver was shown.
    """

    row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (wait_key(run_id, name, 0),))
    saved = body(row["result"]) if row is not None else None
    stored = saved.get("call_hash") if saved is not None else None
    if not isinstance(stored, str) or stored == digest:
        return
    asked_given = saved.get("given_hash") if saved is not None else None
    known = (given, given_before)
    if isinstance(asked_given, str) and given is not None and asked_given not in known:
        shown, names = hidden
        same = (saved or {}).get("call", {}).get("arguments") == shown
        raise ApprovedForOtherArguments(run_id, name, names if same else ())
    ask_again(db, run_id, name, stored, "the call changed since it was asked")


@rerun
def ask_again(db: Store, run_id: str, name: str, old_hash: str | None, reason: str) -> None:
    """Void approval ``name``'s request and any decision on it, so the next start asks again.

    The wait, its signal and a denial mark are deleted in one transaction, and
    an ``approval_asked_again`` event records the hash the old request was bound to and why.
    A decision sent meanwhile for the old request is refused (``store_signal``), since its
    approver saw something else.
    """

    keys = [wait_key(run_id, name, 0), denial_key(run_id, name)]
    with db.transaction() as conn:
        rows = conn.execute(
            f"SELECT key FROM idempotency WHERE {KEY_STARTS}",
            prefix_range(f"{run_id}:signal:{name}:"),
        ).fetchall()
        keys.extend(str(found["key"]) for found in rows)
        for key in keys:
            conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))
        now = db.clock()
        EventLog(db).append(
            Event(
                event_id=f"{run_id}:{name}:asked_again:{now.isoformat()}:{uuid.uuid4().hex[:8]}",
                entity=run_id,
                field=ASKED_AGAIN,
                value=json.dumps({"step": name, "call_hash": old_hash, "reason": reason}),
                effective_at=now,
                recorded_at=now,
                source="approval",
            ),
            conn=conn,
        )


# The event ``ask_again`` appends: ``{step, call_hash, reason}``.
ASKED_AGAIN = "approval_asked_again"


# The name this type had before 0.1.0. It is kept importable; ``keel.temporal.Decision`` is a
# different type, the signal payload a workflow takes.
Decision = DecisionRecord


def approve(
    store: str | os.PathLike[str],
    run_id: str,
    step: str,
    *,
    by: str,
    request: str | None = None,
    note: str | None = None,
    schema: str | None = None,
) -> DecisionRecord:
    """Store an approval for the request the run waits on and return the stored decision.

    ``request`` is required: the id of the exact request the approver saw. Find it with
    ``pending_approvals(store, run_id)``, which lists each waiting request with its id, its
    tool and its arguments, or in ``RunResult.waiting_on.request``, ``GET /runs/<id>``,
    ``keel runs show`` and on the dashboard's buttons. A decision without it raises
    ``ApprovalRefused`` and stores nothing, so a decision never lands on a request its person
    did not see. ``step`` is the approval's name: the full name of one tool call's approval
    (``review.pay.1``) or its bare label (``review``), which then means the call whose request
    has that id.

    The decision is stored only while the approval still asks that request. A request asked
    again since (its call changed, or the run was retried) has a new id, and the decision is
    refused with ``StaleApproval``. An id of a request already decided is refused as already
    decided, and an id from another request or another run never matches.

    Sending the same decision by the same person again returns the stored one and appends
    nothing. Raises ``ApprovalRefused`` when the run does not wait on ``step``, the deadline
    has passed, or a different decision is already stored.
    """

    return _decide(store, run_id, step, "approve", by, note, schema, request)


def deny(
    store: str | os.PathLike[str],
    run_id: str,
    step: str,
    *,
    by: str,
    request: str | None = None,
    note: str | None = None,
    schema: str | None = None,
) -> DecisionRecord:
    """Store a denial for the request the run waits on; ``request`` (required), repeats and
    refusals match ``approve``."""

    return _decide(store, run_id, step, "deny", by, note, schema, request)


def shows_call(shows: object, tenant: str, where: str) -> dict[str, Any]:
    """``{shows, args_hash}`` for an approval request that shows ``shows`` to its approver.

    ``shows`` is a dict of JSON values (``wait_for_approval(shows=)``, ``Step(shows=)``). It is
    stored as given less the tenant's exact secrets, and every way out masks it as it masks a
    tool call's arguments. ``args_hash`` covers it, so a request whose ``shows`` changed is
    asked again (``check_asked_arguments``). A text too long to show whole is marked and named
    in ``cut`` (``shown_value``). Raises ``TypeError``, naming ``where``, for anything else,
    before anything is stored.
    """

    from keel.runtime.credentials import known_secrets

    if not isinstance(shows, Mapping) or not all(isinstance(key, str) for key in shows):
        raise TypeError(
            f"{where} must be a dict of what the approver sees, such as "
            f"{{'amount': 900, 'to': 'sam@example.com'}}, not {type(shows).__name__}"
        )
    try:
        form = canonical(dict(shows), strict=True, where="shows")
        seen = look(dict(shows), "shows")
    except NotCanonical as exc:
        raise TypeError(
            f"{where} must hold JSON values (text, numbers, true, false, null, lists and "
            f"dicts): {exc}"
        ) from None
    secrets = list(known_secrets(tenant)) if tenant.strip() else []
    cut: list[str] = []
    call = {
        "shows": scrub_result(
            shown_value(seen.shown if seen.found or seen.partly else form, secrets, "shows", cut),
            secrets,
        ),
        "args_hash": seal({"shows": form, "whole": seen.whole})
        if seen.found
        else digest({"shows": form}),
    }
    if cut:
        call["cut"] = cut
    call |= _places([seen])
    return call


def wait_for_approval(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    shows: Mapping[str, Any] | None = None,
) -> DecisionRecord:
    """Return the approval a person gave for ``name``, or leave the run waiting for one.

    The approval ``Step(name, approval=True)`` gives a ``run()``, for a run a wrapped loop or
    a ``durable_tool`` drives: call it inside ``with wrap_messages(...)`` or ``with
    wrap_openai(...)``, or pass ``store`` and ``run_id``. The first call makes the run wait and
    raises ``RunSuspended``, so the process can exit; the run reads ``waiting`` on ``name``.
    Only ``approve(store, run_id, name, by=..., request=...)`` or ``deny(...)`` answers it,
    with the request's id from ``pending_approvals``: a ``signal`` is refused. The next start
    then gets the stored decision here.

    An approval returns ``{"decision": "approve", "by", "at", "note"}``, on every later
    start too. A denial raises ``ApprovalDenied``, stores the denial with the run, and the
    run reads ``denied`` from then on. Either way the decision is recorded once, with who
    and when, as an ``approval`` event the run report lists under its decisions.
    ``timeout`` is seconds from the first call. Once it has passed with no decision the
    call raises ``WaitTimedOut``, the run reads ``failed``, and a later decision is refused.

    A run has one approval per ``name``: a second call with the same name returns the same
    decision, so name each approval a run asks for. ``name`` has no ``:`` and is not a
    name used by ``wait_for`` in the same run.

    ``shows`` is what the approver sees: a dict of JSON values, such as ``{"to":
    customer.email, "amount": 900}``. Without it an approval outside a ``durable_tool`` shows
    only its name. It is stored on the request less the tenant's exact secrets, shown where a
    tool call's arguments are (``pending_approvals``, ``keel runs show``, ``GET /runs/<id>``,
    the dashboard), and it is part of the request: a later start that passes another
    ``shows`` voids the request and any decision on it, and the approver is asked again.

    Inside a ``durable_tool`` function the approval is one for each call of the tool, as
    ``durable_tool(approval=)`` asks: it is named ``{name}.{tool}.{n}`` (or
    ``{name}.{tool}.{call id}``, with ``id-`` before a call id made only of digits), stores
    the call's arguments for the approver, and holds only
    for those arguments, so a later call needs its own decision, a call whose arguments
    changed since raises ``ApprovedForOtherArguments`` (a ``StepMismatch``), and a call that
    differs only in a default is asked again.
    ``approve(store, run_id, name, by=..., request=...)`` with the bare name and the request's
    id (``pending_approvals``) answers that call. The function stops at the wait and is called
    again from its first line on the next start, so code before the wait runs again: keep it
    free of side effects, or make each one a ``durable_tool`` of its own, which replays. The
    tool's own reservation is released while it waits.
    """

    label = require_text(name, "name")
    if ":" in label or label in RESERVED_STEP_NAMES:
        raise ValueError(
            f"approval name {label!r} must not contain ':' and must not be one of Keel's own "
            "key names, such as 'tool', 'wait' or 'done'"
        )
    from keel.runtime.tool_step import approving_call

    within = approving_call()
    asked = None
    if within is not None:
        label = approval_label(label, within.tool, within.index)
        asked = within.asked()
    run = resolve_run(store, run_id, "wait_for_approval")
    with stopping(run.store, run.run_id), run.in_use() as state:
        db = state.db()
        if shows is not None:
            shown = shows_call(shows, state.scope.tenant_id, "wait_for_approval shows")
            if asked is None:
                asked = shown
            else:
                # The call and what it shows besides, both part of the request.
                asked = {
                    **asked,
                    "shows": shown["shows"],
                    "args_hash": digest([asked["args_hash"], shown["args_hash"]]),
                }
                for places in ("cut", "hidden", "partly"):
                    if asked.get(places) or shown.get(places):
                        asked[places] = [*asked.get(places, ()), *shown.get(places, ())]
        stored = ask_approval(db, state.run_id, label, asked, timeout=timeout)
    decision = stored.get("decision")
    assert decision == "approve"
    return {
        "decision": "approve",
        "by": str(stored.get("by")),
        "at": str(stored.get("at")),
        "note": stored.get("note"),
    }


async def wait_for_approval_async(
    name: str,
    *,
    timeout: float | None = None,
    store: str | os.PathLike[str] | None = None,
    run_id: str | None = None,
    shows: Mapping[str, Any] | None = None,
) -> DecisionRecord:
    """Await the same approval as ``wait_for_approval`` from a coroutine."""

    return wait_for_approval(name, timeout=timeout, store=store, run_id=run_id, shows=shows)


@rerun
def record_decision(
    store: Store, run_id: str, step: str, payload: object, *, ran_before: Sequence[str] = ()
) -> Stored:
    """Record the decision once; return an approval as the output, raise on a denial.

    ``step`` is the approval's name: a ``Step(approval=True)``, or a ``wait_for_approval``.
    ``ran_before`` names the steps behind it that had already run, which a denial stores and
    says: it stops the steps left and undoes none. A start that a later start overtook and
    finished records no decision (``fence_done_run``).
    """

    if not is_decision(payload):
        raise ValueError(f"approval step {step} got a signal that is not a decision")
    now = store.clock()
    denied = payload["decision"] == "deny"
    # One event per decision: a replay keeps the id, and a new decision after retry_from gets a
    # new signal_id.
    event_id = f"{run_id}:{step}:approval"
    row = store.fetchone(
        "SELECT result FROM idempotency WHERE key = ?", (wait_key(run_id, step, 0),)
    )
    wait_row = json.loads(row["result"]) if row is not None and row["result"] else {}
    if isinstance(wait_row, dict) and isinstance(wait_row.get("signal_id"), str):
        event_id += f":{wait_row['signal_id']}"
    # The tool call this approval was asked for (``durable_tool(approval=)``), if any: what
    # the approver was shown, and the hash the decision is bound to.
    asked = wait_row.get("call") if isinstance(wait_row, dict) else None
    call: dict[str, object] = {"call": asked} if isinstance(asked, dict) else {}
    if call and isinstance(wait_row.get("call_hash"), str):
        call["call_hash"] = wait_row["call_hash"]
    with store.transaction() as conn:
        recorded = EventLog(store).append(
            Event(
                event_id=event_id,
                entity=run_id,
                field="approval",
                value=json.dumps({"step": step, **payload, **call}),
                effective_at=now,
                recorded_at=now,
                source="approval",
            ),
            conn=conn,
        )
        if recorded:
            # A replay finds the decision recorded; a new record is a write the fence guards.
            fence_done_run(conn, run_id)
        if denied:
            mark = {
                "kind": "denied",
                "step": step,
                "reason": f"denied by {payload['by']}{not_undone(ran_before)}",
                "by": payload["by"],
                "at": payload.get("at"),
                "note": payload.get("note"),
                "run_id": run_id,
                **({"ran_before": list(ran_before)} if ran_before else {}),
            }
            conn.execute(
                "INSERT OR IGNORE INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, 'control', 'completed', ?, ?)",
                (denial_key(run_id, step), json.dumps(mark), now.isoformat()),
            )
            # The first denial stored stands, with the steps it found run.
            kept = conn.execute(
                "SELECT result FROM idempotency WHERE key = ?", (denial_key(run_id, step),)
            ).fetchone()
            ran_before = (json.loads(kept["result"]) if kept else mark).get("ran_before") or ()
    if denied:
        raise ApprovalDenied(
            run_id, step, payload["by"], str(payload.get("at")), payload.get("note"), ran_before
        )
    return dict(payload)


def _open_asked(store: str | os.PathLike[str], who: str, schema: str | None) -> Store:
    """Open the store an approval was asked in. One that is not there, or a Postgres schema
    with no Keel tables, raises ``UnknownStore``: nothing was asked in it, so nothing is
    created."""

    path = existing_store(store, who)
    try:
        return Store(path, migrate="existing", schema=schema, policy=None)
    except NoCatalog:
        if not is_postgres(path):
            raise UnknownStore(path) from None
        named = f"schema {resolve_schema(schema)} of {shown_store(path)}"
        raise UnknownStore(named) from None


def is_decision(payload: object) -> TypeGuard[DecisionRecord]:
    """True for a dict whose ``decision`` is ``approve`` or ``deny`` and whose ``by`` is text."""

    return (
        isinstance(payload, dict)
        and payload.get("decision") in DECISIONS
        and isinstance(payload.get("by"), str)
    )


def _decide(
    store: str | os.PathLike[str],
    run_id: str,
    step: str,
    decision: Literal["approve", "deny"],
    by: str,
    note: str | None,
    schema: str | None,
    request: str | None = None,
) -> DecisionRecord:
    run = check_run_id(run_id)
    name = check_name(require_text(step, "step"), "step")
    who = require_text(by, "by")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be text")
    if request is None or (isinstance(request, str) and not request.strip()):
        raise missing_request(run, name)
    seen = require_text(request, "request")
    store = store_path(store, decision)
    with _open_asked(store, decision, schema) as db:
        name, saved = _asked_request(db, run, name, seen)
        if not isinstance(saved, dict) or not saved.get("approval"):
            raise ApprovalRefused(f"run {run} is not waiting on approval {name}")
        current = request_id(saved)
        if seen != current:
            raise _stale(run, name, seen, current)
        stored = saved.get("payload")
        if saved.get("status") == "signaled" and is_decision(stored):
            if stored["decision"] == decision and stored["by"] == who:
                return stored
            raise ApprovalRefused(
                f"run {run} approval {name} was already decided: "
                f"{stored['decision']} by {stored['by']}"
            )
        if saved.get("status") != "pending":
            raise ApprovalRefused(_not_pending(run, name, saved, decision))
        now = db.clock()
        if expired(saved.get("deadline"), now):
            raise ApprovalRefused(f"run {run} approval {name} expired at {saved['deadline']}")
        # The call this person was shown: the decision is stored only while it still waits
        # on that call.
        shown = saved.get("call_hash")
        payload: DecisionRecord = {
            "decision": decision,
            "by": who,
            "at": now.isoformat(),
            "note": note,
        }

    def audit(conn: Conn, db: Store) -> None:
        append_action(db, run, decision, who, note, name, conn=conn)

    try:
        store_signal(
            store,
            run,
            name,
            payload,
            encode=None,
            occurrence=0,
            step=None,
            signal_id=uuid.uuid4().hex,
            schema=schema,
            decision=True,
            also=audit,
            call_hash=shown if isinstance(shown, str) else None,
            request=current,
        )
    except SignalConflict as exc:
        # A decision is already stored and the run has not read it yet.
        repeat = _stored_decision(store, run, name, schema)
        if repeat is not None and repeat["decision"] == decision and repeat["by"] == who:
            return repeat
        if repeat is not None:
            raise ApprovalRefused(
                f"run {run} approval {name} was already decided: "
                f"{repeat['decision']} by {repeat['by']}"
            ) from None
        now_asks = _current_request(store, run, name, schema)
        if now_asks != current:
            # Asked again between the read above and the write.
            raise _stale(run, name, seen, now_asks) from None
        raise ApprovalRefused(str(exc)) from None
    return payload


def missing_request(run: str, name: str) -> ApprovalRefused:
    """The refusal of a decision that names no request: it says where to find the id.

    The message leaves the id out on purpose, so a script cannot copy it from the error and
    approve a request nobody read.
    """

    return ApprovalRefused(
        f"run {run} approval {name}: a decision must name the request it was made on, and "
        "this one names none. Nothing was stored. See the pending request, its arguments and "
        f"its id with `keel runs show {run}`, or pending_approvals(store, {run!r}) in Python, "
        "then decide with that id: --request on the command line, request= in Python, "
        '"request" over HTTP.'
    )


def _stale(run: str, name: str, seen: str, current: str | None) -> StaleApproval:
    # The message leaves the current id out: it reaches HTTP callers, and a client that copied
    # it into a retry would decide a request its person never read.
    said = (
        f"run {run} approval {name} does not ask request {seen} now: it was asked again "
        "after you saw it, or the id is another request's. Nothing was stored. Look at the "
        f"request again (keel runs show {run}) and decide on what it shows now."
    )
    return StaleApproval(run, name, seen, current, said)


def _not_pending(run: str, name: str, saved: Mapping[str, Any], decision: str) -> str:
    """Why a decision on an approval that no longer waits is refused, and what to do."""

    status = saved.get("status")
    if status == "timed_out":
        happened = f"timed out at {saved.get('deadline')} before anyone decided"
        then = (
            f"The run went on as its timeout says (keel runs show {run}). To ask again, "
            f"open the approval with retry_from(store, {run!r}, {name!r}, by=...) or keel "
            f"runs retry {run} {name} --by NAME, then decide."
        )
    else:
        happened = f"is {status}, not waiting on a decision"
        then = f"keel runs show {run} says where the run is."
    return f"run {run} approval {name} {happened}. The {decision} was not stored. {then}"


def _current_request(store: str, run: str, name: str, schema: str | None) -> str | None:
    with Store(store, schema=schema, policy=None) as db:
        return request_id(load_row(db, wait_key(run, name, 0)))


def _approval_rows(db: Store | ReadStore, run: str) -> list[tuple[str, dict[str, Any]]]:
    """Every approval wait row of ``run``: ``(its full name, its body)``, in key order."""

    rows = db.fetchall(
        f"SELECT key, result FROM idempotency WHERE {KEY_STARTS} ORDER BY key",
        prefix_range(f"{run}:wait:"),
    )
    found: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        try:
            saved = json.loads(row["result"] or "")
        except ValueError:
            continue
        if isinstance(saved, dict) and saved.get("approval"):
            found.append((str(saved.get("name") or ""), saved))
    return found


def _asked_request(db: Store, run: str, name: str, seen: str) -> tuple[str, dict[str, Any] | None]:
    """The approval request ``name`` and the id ``seen`` point at: ``(full name, its row)``.

    ``name`` is an approval's full name, or the bare label of a tool's approval
    (``durable_tool(approval=name)`` asks once per call, under ``{name}.{call}``). A label
    stands for the call whose request has the id ``seen``, whatever its status, so a repeat of
    a decision already stored is answered as one and a decision on a call already decided is
    refused as such. With no call of that id it is the call that waits now, whose id the
    caller checks next and refuses as stale.
    """

    row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (wait_key(run, name, 0),))
    saved = json.loads(row["result"]) if row is not None and row["result"] else None
    if isinstance(saved, dict):
        return name, saved
    calls = [(full, row) for full, row in _approval_rows(db, run) if full.startswith(f"{name}.")]
    for full, asked in calls:
        if request_id(asked) == seen:
            return full, asked
    waiting = [(full, asked) for full, asked in calls if asked.get("status") == "pending"]
    if waiting:
        return waiting[0]
    return name, None


class PendingApproval(TypedDict):
    """One approval request a run waits on, as ``pending_approvals`` lists it.

    ``step`` is the approval's full name and ``request`` its id: pass both to ``approve`` or
    ``deny``. ``tool`` is the tool call it was asked for, or None for ``Step(approval=True)``
    and ``wait_for_approval``. ``arguments`` are the arguments the call runs with and
    ``reads`` the earlier outputs a tool step reads, both as the approver sees them
    (``mask_for_approval``: exact registered secrets and known credential formats masked,
    nothing by name), or None when there are none. ``shows`` is what ``shows=`` gave an
    approval (``wait_for_approval``, ``Step``), masked the same way, or None.
    ``deadline`` is an ISO time or None.

    ``cut`` names each value the approver cannot see whole (``statement``, ``reads.report``):
    a text longer than 65,536 characters, shown as ``{"$cut": ..., "sha256": ..., "text":
    ...}`` with its first characters, its full length and the digest of all of it. Empty when
    everything is shown whole. A decision applies to the whole value either way.

    ``masked`` says how many values the approval view hid, by where: ``{"statement": 1}`` when
    one registered secret or known credential token in ``statement`` reads ``***``. Empty when
    nothing was hidden, so a ``***`` in the arguments is then the text itself.

    ``hidden`` names the place of each value that its own type keeps back, such as a pydantic
    field with ``exclude=True`` (``order.pin``): it is not shown, and a decision covers it.
    ``partly`` names each value that only a serializer can write: a decision covers what is
    shown of it and no more. A mark in the arguments that is not listed here is text the call
    holds.
    """

    run_id: str
    step: str
    request: str
    tool: str | None
    arguments: dict[str, Any] | None
    reads: dict[str, Any] | None
    shows: dict[str, Any] | None
    deadline: str | None
    cut: list[str]
    masked: dict[str, int]
    hidden: list[str]
    partly: list[str]


def pending_approvals(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    schema: str | None = None,
) -> list[PendingApproval]:
    """Every approval request ``run_id`` waits on now, each with the id a decision names.

    Read-only. Each entry has the approval's full name (``step``), the request's id
    (``request``), the tool it was asked for, and its arguments and reads as they will run,
    less exact registered secrets and known credential formats (``mask_for_approval``), so a
    person sees what they decide::

        for asked in pending_approvals(store, run_id):
            print(asked["step"], asked["tool"], asked["arguments"])
            approve(store, run_id, asked["step"], by="sam", request=asked["request"])

    An empty list when the run waits on no approval. Raises ``UnknownStore`` for a SQLite
    path with no file.
    """

    from keel.ops.approval_view import approval_call

    return _waiting_requests(store, run_id, approval_call, schema)


def waiting_requests_masked(
    store: str | os.PathLike[str],
    run_id: str,
    *,
    schema: str | None = None,
) -> list[PendingApproval]:
    """``pending_approvals`` with the arguments and reads masked broadly (``mask_secrets``),
    by name too: for a way out that is not the approval view, such as what ``keel runs start``
    prints, which a scheduler's or a CI job's log keeps (``keel.ops.approval_view``)."""

    from keel.runtime.secret_names import mask_secrets

    return _waiting_requests(store, run_id, mask_secrets, schema)


def _waiting_requests(
    store: str | os.PathLike[str],
    run_id: str,
    masked: Callable[[Any], Any],
    schema: str | None,
) -> list[PendingApproval]:
    """Every request ``run_id`` waits on, its call (``arguments``, ``reads``, ``shows``) passed
    through ``masked``, which may add how many values it hid (``masked``)."""

    from keel.store.dialect import missing_relation
    from keel.store.readonly import open_readonly

    run = check_run_id(run_id)
    path = existing_store(store, "pending_approvals")
    with open_readonly(path, schema=schema) as db:
        try:
            rows = _approval_rows(db, run)
            # A decision stored and not read yet: the request waits only for the next start.
            decided = {
                full for full, _body in rows if decision_stored(db, signal_key(run, full, 0))
            }
        except Exception as err:
            if missing_relation(err):
                return []
            raise
    listed: list[PendingApproval] = []
    for full, wait in rows:
        asked = request_id(wait)
        if wait.get("status") != "pending" or asked is None or full in decided:
            continue
        call = wait.get("call")
        call = call if isinstance(call, dict) else {}
        shown = masked(
            {
                part: call[part]
                for part in ("arguments", "reads", "shows")
                if isinstance(call.get(part), dict)
            }
        )
        hidden = shown.get("masked")
        deadline = wait.get("deadline")
        listed.append(
            {
                "run_id": run,
                "step": full,
                "request": asked,
                "tool": str(call["tool"]) if isinstance(call.get("tool"), str) else None,
                "arguments": shown.get("arguments"),
                "reads": shown.get("reads"),
                "shows": shown.get("shows"),
                "deadline": deadline if isinstance(deadline, str) else None,
                "cut": _named(call, "cut"),
                "masked": dict(hidden) if isinstance(hidden, dict) else {},
                "hidden": _named(call, "hidden"),
                "partly": _named(call, "partly"),
            }
        )
    return listed


def _named(call: Mapping[str, Any], places: str) -> list[str]:
    found = call.get(places)
    return [str(where) for where in found] if isinstance(found, list) else []


def decision_stored(db: Store | ReadStore, key: str) -> bool:
    """Whether the signal row ``key`` holds a decision: one stored, read by the run or not."""

    row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
    try:
        found = json.loads(row["result"] or "") if row is not None else None
    except ValueError:
        return False
    return isinstance(found, dict) and bool(found.get("decision"))


def _stored_decision(store: str, run: str, name: str, schema: str | None) -> DecisionRecord | None:
    """The decision ``approve`` or ``deny`` stored for this approval, or None."""

    with Store(store, schema=schema, policy=None) as db:
        found = load_row(db, signal_key(run, name, 0))
    if found is None or not found.get("decision"):
        return None
    payload = found.get("payload")
    return payload if is_decision(payload) else None
