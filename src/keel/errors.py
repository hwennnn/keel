"""``KeelError`` and every exception the runtime raises to a caller on purpose."""

from __future__ import annotations

import copy
import importlib
import pickle
import sys
from collections.abc import Sequence
from datetime import datetime
from typing import Any


class KeelError(Exception):
    """Catch this to handle any refusal, stop or conflict the runtime raises.

    Some subclasses also derive from a builtin (``RuntimeError``, ``ValueError``,
    ``TypeError``, ``LookupError``, ``FileNotFoundError`` or ``ImportError``), so
    ``except ValueError`` matches an ``InputMismatch``. Each class statement shows which.

    ``retryable`` says whether Temporal may retry an attempt that raised it: true only where
    another attempt can end differently with nothing changed (another worker held the step, or
    the call never left the process). A subclass inherits its parent's answer.

    An error of a process pool's worker reaches the caller with its type, text and attributes.
    An attribute that cannot be sent, or a provider's error that holds its request, is None.
    """

    retryable: bool = False

    def __reduce__(self) -> tuple[Any, ...]:
        # Not ``(type(self), self.args)``, as exceptions do: ``args`` is the text, and the
        # constructor of most subclasses takes a run id and a step.
        args = self.args if all(map(_travels, self.args)) else (str(self),)
        state = {
            name: value if _travels(value) else None
            for name, value in _fields(self).items()
            if name not in _STAYS
        }
        return _sent, (_class_names(type(self)), args, state, str(self))

    def __copy__(self) -> Any:
        return _made(type(self), self.args, _fields(self))

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        fields = {name: _deep(value, memo) for name, value in _fields(self).items()}
        return _made(type(self), tuple(_deep(arg, memo) for arg in self.args), fields)


# Attributes that mean something in the process that raised the error only. ``_keel_refused``
# is the call a cap refused, known by the open store it was made on.
_STAYS = frozenset({"_keel_refused"})
# What the builtin bases keep outside ``__dict__``. ``AttributeError.obj`` is left out: it is
# the client the caller asked.
_BUILTIN_FIELDS = ("msg", "name", "path", "errno", "strerror", "filename", "filename2")


def _fields(err: BaseException) -> dict[str, Any]:
    fields = dict(vars(err))
    if isinstance(err, ImportError | AttributeError | OSError):
        for name in _BUILTIN_FIELDS:
            value = getattr(err, name, None)
            if value is not None:
                fields.setdefault(name, value)
    return fields


def _is_data(value: object) -> bool:
    if isinstance(value, list | tuple | set | frozenset):
        return all(map(_is_data, value))
    if isinstance(value, dict):
        return all(map(_is_data, value)) and all(map(_is_data, value.values()))
    return value is None or isinstance(value, str | bytes | int | float | datetime)


def _travels(value: object) -> bool:
    """Whether another process can read ``value`` back, and may: a provider's error holds its
    request, and the request the API key."""

    try:
        if isinstance(value, BaseException) and not isinstance(value, KeelError):
            if not _is_data([*value.args, *vars(value).values()]):
                return False
        # Read back too: an SDK's error is often written well and then not made again.
        pickle.loads(pickle.dumps(value))
    except Exception:
        return False
    return True


def _deep(value: Any, memo: dict[int, Any]) -> Any:
    try:
        return copy.deepcopy(value, memo)
    except Exception:
        return value  # A client or a lock: the copy shares it.


def _class_names(cls: type) -> list[tuple[str, str]]:
    """Where ``cls`` is found by name, then each error it extends, for a reader that cannot
    import the first. A store's error is shown as ``StoreUnavailable``, so not by that name."""

    names = []
    for kind in cls.__mro__:
        if not issubclass(kind, KeelError):
            continue
        module = kind.__module__
        found = vars(sys.modules[module]) if module in sys.modules else {}
        name = next((name for name, value in found.items() if value is kind), kind.__qualname__)
        if _class_at(module, name) is kind:
            names.append((module, name))
    return names


def _class_at(module: str, name: str) -> Any:
    try:
        found: Any = importlib.import_module(module)
        for part in name.split("."):
            found = getattr(found, part)
    except Exception:
        return None
    return found


def _sent(
    names: list[tuple[str, str]], args: tuple[Any, ...], fields: dict[str, Any], text: str
) -> Any:
    """The error ``KeelError.__reduce__`` wrote, made without its constructor."""

    kinds = (_class_at(module, name) for module, name in names)
    kind = next((kind for kind in kinds if kind is not None), KeelError)
    err = _made(kind, args, fields)
    try:
        same = str(err) == text
    except Exception:
        same = False
    if not same:
        err.args = (text,)
    return err


def _made(kind: Any, args: tuple[Any, ...], fields: dict[str, Any]) -> Any:
    err = kind.__new__(kind)
    err.args = args
    for name, value in fields.items():
        if name in _BUILTIN_FIELDS and isinstance(err, ImportError | AttributeError | OSError):
            setattr(err, name, value)
        else:
            vars(err)[name] = value
    return err


def install_hint(extra: str) -> str:
    """The two commands that install ``extra``: from the package index, or from a checkout."""

    return (
        f'pip install "keel-runtime[{extra}]", or from a checkout of the repo: '
        f'pip install ".[{extra}]"'
    )


def is_key(text: str) -> bool:
    """True when an error's ``text`` is the key it lost or found held, ``{run id}:{step}``, and
    not a sentence: a run id and a step name can hold a space, but none follows the ``:``."""

    return ":" in text and ": " not in text


class LeaseHeld(KeelError):
    """This step already has a reserved row whose lease is still live.

    Another process holds the step, or held it until it died less than a lease ago. The step
    was not run here and nothing was changed. Raised by ``run()``, the message says when the
    lease runs out and what to do: wait until then and start the run again, or run
    ``keel runs tick``. ``key`` is then the step's key and ``expires_at`` the moment the
    lease runs out, in UTC, or None when it could not be read. The store keeps no name for
    the process that holds a lease, so the error cannot say who holds it.
    """

    key: str | None = None
    expires_at: datetime | None = None
    retryable = True
    # The run whose call Keel found held (``keel.spend.caps.refused_for``), or None.
    _keel_refused: Any = None


class Fenced(KeelError):
    """Another worker owns what this one was about to write, so this one stops and writes nothing.

    Raised in three cases. A step's lease ran out and another worker took the step over, so
    this owner's token no longer matches and it must not reserve or commit; a call that
    returned late is billed on a row of its own. Or a ``run()`` start stalled, a later start
    took the run over and finished it, and this start then reached a write: a step boundary,
    a ``when`` answer, a wait, an approval decision, a checkpoint, a failure or an outcome.
    The run stays ``done``, and an error this start was handling is the cause. Or a ``run()``
    start ran all its steps, but the newest start's step list has a step that has not run: a
    new deploy added it, or a retry sent it back. That start owns the outcome, so this one
    stores no done outcome. ``keel serve --queue`` keeps the job in every case.

    The one argument is the key that was lost: ``<run id>:run`` for a run, or a step's key.
    """

    retryable = True

    def __str__(self) -> str:
        if len(self.args) != 1 or not isinstance(self.args[0], str) or not is_key(self.args[0]):
            return super().__str__()
        return (
            f"{self.args[0]}: another worker now owns this step or run, so this worker stopped "
            "and stored no result for it. Start the run again with the same run id: it continues "
            "from what is stored. If steps often outlast their lease, raise lease_seconds."
        )


class BlockClosed(KeelError, RuntimeError):
    """A ``durable_tool`` call began after the wrapped block it belongs to had ended.

    An agent SDK may start a tool call it no longer waits for once the run has stopped:
    Pydantic AI does after a refusal, on a worker thread. The block already stored how the run
    ended, so the call does not start: nothing is sent, reserved, billed or stored. A call that
    had started before the block ended finishes, and is stored and billed once.
    """

    def __init__(self, run_id: str, tool: str) -> None:
        self.run_id = run_id
        self.tool = tool
        super().__init__(
            f"run {run_id!r}: the wrapped block this {tool} call belongs to has ended, so the "
            "call did not start. Nothing was sent or billed."
        )


class ApprovalDenied(KeelError):
    """A person denied this approval step.

    ``run()`` does not raise it: the run returns status ``denied``. Code that reads a decision
    itself with ``wait_for`` raises it to stop on a denial. The message ends with the person's
    note, when they gave one. ``ran_before`` names the steps after the approval that had
    already run when it was denied, as after a ``retry_from`` that asked it again: the denial
    stops what is left and undoes none of them.
    """

    def __init__(
        self,
        run_id: str,
        step: str,
        by: str,
        at: str,
        note: str | None,
        ran_before: Sequence[str] = (),
    ) -> None:
        self.run_id = run_id
        self.step = step
        self.by = by
        self.at = at
        self.note = note
        self.ran_before = tuple(ran_before)
        said = f": {note}" if note else ""
        ran = not_undone(self.ran_before)
        super().__init__(f"run {run_id} step {step} was denied by {by} at {at}{said}{ran}")


def not_undone(ran_before: Sequence[str]) -> str:
    """What a denial says of the steps behind its approval that had already run."""

    return f". Already run and not undone: {', '.join(ran_before)}" if ran_before else ""


class CheckFailed(KeelError):
    """A check step read the real system and found the work not done."""

    def __init__(self, run_id: str, step: str, reasons: list[str]) -> None:
        self.run_id = run_id
        self.step = step
        self.reasons = list(reasons)
        super().__init__(f"run {run_id} check {step} failed: " + "; ".join(self.reasons))


class PermissionDenied(KeelError):
    """A tool step's system and access are not in the allow list. The run stops ``denied``.

    Raised when a run opens: every tool step it has not finished is checked before any step
    runs, so a start with a grant missing calls no tool. ``missing`` lists each
    ``(step, system, access)`` that was refused, and ``step``, ``system`` and ``access`` are
    the first of them. Also raised when the run reaches a step whose denial is stored; then
    ``missing`` is empty. A denial is stored with its step and stays after the lists change:
    ``retry_from`` the step to have it checked again.
    """

    def __init__(
        self,
        run_id: str,
        step: str,
        system: str,
        reason: str,
        access: str = "write",
        refused_by: list[str] | None = None,
        *,
        missing: list[tuple[str, str, str]] | None = None,
        message: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.step = step
        self.system = system
        self.access = access
        self.reason = reason
        # The lists that do not grant the step, such as "tool_allow= on run() or App".
        self.refused_by = list(refused_by or [])
        self.missing = list(missing or [])
        if message is not None:
            super().__init__(message)
            return
        grant = f"{system!r} (read and write) or '{system}:{access}'"
        if not self.refused_by:
            super().__init__(
                f"{reason}. To allow it, add {grant} to tool_allow= on run() or App, and to "
                "KEEL_TOOL_ALLOW or the policy's tools when either is set."
            )
            return
        lists = self.refused_by
        where = lists[0] if len(lists) == 1 else ", ".join(lists[:-1]) + " and " + lists[-1]
        verb = "does" if len(lists) == 1 else "do"
        each = "it" if len(lists) == 1 else "each of them"
        said = f"{reason}: {where} {verb} not grant it. To allow it, add {grant} to {each}."
        if any("(no entry for tenant '')" in item for item in lists):
            said += (
                " Tenant '' means the run has no tenant: pass tenant_id= (a task function "
                "passes call.tenant) for a run that belongs to one."
            )
        super().__init__(said)


class RetryRefused(KeelError, RuntimeError):
    """The run cannot be retried from that step. Nothing was changed.
    ``only`` lists the later calls of a wrapped loop when a retry that names them too is accepted.
    """

    only: tuple[str, ...] = ()


class RunPruned(KeelError, ValueError):
    """``keel runs prune`` removed this run id, so it cannot be started again.

    Its tombstone keeps late bills counted toward its tenant. Start a new run id.
    """


class InputMismatch(KeelError, ValueError):
    """A start passed an ``input`` or a tenant the run was not first started with.

    Nothing was changed. The run keeps its status, its stored failure and any worker that holds
    it. Omit ``input=``, pass the tenant the run started with, or use a new run id.
    ``tenants`` is ``(stored, given)`` when the tenant differs, else None.
    """

    def __init__(
        self, run_id: str, *, had_input: bool = False, tenants: tuple[str, str] | None = None
    ) -> None:
        self.run_id = run_id
        self.tenants = tenants
        if tenants is not None:
            had, given = (f"tenant {name!r}" if name else "no tenant" for name in tenants)
            said = (
                f"run {run_id} was started for {had}, so it cannot continue for {given}. "
                "A run's tenant is part of the run, like its input: continue it with the "
                "tenant_id it started with, or use a new run id."
            )
        elif had_input:
            said = (
                f"run {run_id} was started with a different input. Omit input= to continue "
                "it with the stored input, or use a new run id for new input."
            )
        else:
            said = (
                f"run {run_id} was started with no input, so it cannot take one now. Omit "
                "input= to continue it, or use a new run id for this input."
            )
        super().__init__(said)


class TaskChanged(KeelError, ValueError):
    """A start's step list does not fit the work the run has stored. Nothing was changed.

    Work is stored under a step's name, so a step that was renamed or removed while the run
    was in flight would run again under its new name, external writes included. ``missing``
    names the stored steps the new list does not have. Finish the run with the step list it
    was started with, and start the new list under a new run id.
    """

    def __init__(self, run_id: str, missing: list[str]) -> None:
        self.run_id = run_id
        self.missing = list(missing)
        super().__init__(
            f"run {run_id} has stored work for steps the new step list does not have: "
            f"{', '.join(self.missing)}. Nothing was changed. Finish the run with the step "
            "list it started with, and start the new list under a new run id."
        )


class ApprovalRefused(KeelError, RuntimeError):
    """No decision was stored. The run is not waiting on this approval."""


class StaleApproval(ApprovalRefused):
    """No decision was stored: it names a request the approval no longer asks.

    Each approval request has an id (``waiting_on.request``, shown by ``keel runs show`` and
    on the dashboard's buttons). A request asked again since the person saw it, because the
    call changed or the run was retried, has a new id, and a decision made on the old one is
    refused. A decision with no id is refused the same way for a request that was asked more
    than once. ``step`` is the approval, ``request`` the id the decision named (None when it
    named none), and ``current`` the id of the request that waits now.
    """

    def __init__(
        self, run_id: str, step: str, request: str | None, current: str | None, message: str
    ) -> None:
        self.run_id = run_id
        self.step = step
        self.request = request
        self.current = current
        super().__init__(message)


class ReplayMissing(KeelError, LookupError):
    """A replayed tool step has no recorded output and is not live."""


class UnknownRun(KeelError, LookupError):
    """The store has no evidence that the run started. Nothing was stored.

    A signal stored ahead of a run and a label are not evidence. ``pruned_at`` is when ``keel
    runs prune`` removed the run, in UTC, and None for a run id the store never held: a pruned
    run needs nothing, and a run that should be there may mean the wrong store.
    """

    pruned_at: datetime | None = None


class UnknownStep(KeelError, ValueError):
    """The run has no step of that name, so nothing about it was stored.

    ``label(step=...)``, ``keel runs label --step`` and ``POST /runs/<id>/label`` raise it
    (HTTP ``404`` ``unknown step``) for a name the run's report does not list.
    """


class UnknownStore(KeelError, FileNotFoundError):
    """The SQLite file is not there, or, for a decision on an approval, the Postgres
    schema has no Keel tables. Nothing was created.

    Starting a run creates its store, and so do ``keel migrate`` and a ``signal`` stored ahead
    of a run. Every call that reads or steers stored runs raises this instead, so a mistyped
    path never makes an empty store.
    """

    def __init__(self, store: str) -> None:
        self.store = store
        super().__init__(
            f"no such store: {store}. A store is created by the first run() or keel migrate."
        )


class StoreUnavailable(KeelError):
    """The store could not be read or written for as long as Keel waits for it.

    A SQLite file stayed locked by another connection (a ``sqlite3`` shell, a database
    browser, a backup or a slow read), or the Postgres server could not be reached. Keel
    tries such a call again for ``KEEL_STORE_WAIT_SECONDS`` (30 unset) before it raises this,
    so a lock or a restart of a few seconds costs a run nothing. A SQLite file on a full disk,
    or one this user may not write, raises it at once: waiting does not help.

    What was stored before stays stored. A step whose tool had run and whose result could not
    be stored has no outcome on record, as after a crash at that point: the next start asks
    the tool's ``reconcile`` first, and calls the function again only when there is none or
    it finds nothing. ``Retry`` does not run the step again in the same start, and inside a
    wrapped block every later call raises this same error, so a loop that hands errors to
    the model cannot make the call again under a new step. The error is
    also the driver's own (``sqlite3.OperationalError`` or ``psycopg.OperationalError``), so
    code that caught that still does. ``store`` is the store with any password hidden and
    ``waited`` the seconds Keel waited.
    """

    retryable = True
    store: str = ""
    waited: float = 0.0


class StepMismatch(KeelError, RuntimeError):
    """This step was saved for a different request, so its stored reply is not returned.

    A run id continues one piece of work from what is stored. The first model call a start
    makes at each position of the conversation must send what the run stored there: a start
    with another input or prompt raises this, calls nothing, and leaves a run that had
    finished ``done``. Start the run with what it was first started with, or give new work a
    new run id. A later, different call at a position (a trimmed history, a helper call with
    its own messages) is a turn of its own and does not raise. After a crash
    with several prompts out at once, one the run does not know raises it. A ``durable_tool``
    call raises it too, when the run stored that call with other arguments.

    ``billed`` is True when this call reached the model before the clash was found: another
    worker took the step over and stored its reply first, and this call stays billed. Otherwise
    the model was not called.
    """

    def __init__(self, run_id: str, step: str, *, billed: bool = False) -> None:
        self.run_id = run_id
        self.step = step
        self.billed = billed
        if billed:
            message = (
                f"run {run_id} step {step}: this call was made and billed, but a different "
                "request's reply was already stored at this position, so no reply is returned."
            )
        else:
            message = (
                f"run {run_id} step {step} was saved for a different request. "
                "The stored turn was not replayed, and the model was not called again. "
                "A run id continues one piece of work: start this run with the input and "
                "prompt it was first started with, or give new work a new run id."
            )
        super().__init__(message)


class RunCancelled(KeelError):
    """Raised before a new model call, tool call, or wait when a cancel request is stored."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(
            f"run {run_id} is cancelled. No new model call, tool call, or wait will start."
        )


class CancelRefused(KeelError, RuntimeError):
    """Raised by ``cancel_run`` when the run is ``done`` or is not in the store.

    ``finished`` is True for a ``done`` run (HTTP ``409`` ``Finished``), False for an unknown
    one (``404``).
    """

    def __init__(self, run_id: str, detail: str | None = None) -> None:
        self.run_id = run_id
        self.finished = detail is None
        super().__init__(detail or f"run {run_id} is finished. It was not cancelled.")


class PauseRefused(KeelError, RuntimeError):
    """Raised by ``pause_run`` for a run that is done, cancelled or unknown, and by
    ``resume_run`` when no such pause is stored."""

    def __init__(self, run_id: str, detail: str) -> None:
        self.run_id = run_id
        super().__init__(detail)


class BudgetExceeded(KeelError, RuntimeError):
    """The next call's estimate does not fit in the account or in this run.

    Also raised after a provider billed a failed call and the bill, kept on a settled row,
    passed a cap; ``provider_error`` is then the provider's exception, which a run stores,
    scrubbed, on the step's try. ``holder`` and ``cap`` name what the cap measured, such as
    ``run r`` and ``spend_cap ($0.50)``. Each is None when the raise did not give it.

    The refused check is also given as fields, which a run stores on its failed mark and
    ``tick`` reads (``refusal``): ``kind`` is ``"account"``, ``"run"``, ``"tenant"`` or
    ``"provider"``, ``window`` the cap's window (``"lifetime"``, ``"day"`` or ``"month"``),
    ``spent`` what the cap had counted, ``amount`` what the refused call asked for and
    ``limit`` the cap in dollars. ``amount`` is None for a bill that already happened, and
    every field but ``window`` is None when the raise did not give it.
    """

    # None as well on one a tool replays, which stored the error's JSON fields only.
    provider_error: BaseException | None = None
    # The run whose call Keel refused (``keel.spend.caps.refused_for``). None for an error the
    # user's own code made, and for a stored one raised again.
    _keel_refused: Any = None
    # What the run's own calls held when Keel refused this one: ``(step key, dollars)`` each.
    _keel_held: tuple[tuple[str, float], ...] = ()
    # True when code inside a tool or a ``run()`` step gave the cap that refused it, and that cap
    # is lower than the run's.
    _keel_own: bool = False
    # True for the refusal of ``tick``'s own check (``StillOverCap``). It is never the reason a
    # run stopped: the refusal that is stored already stays.
    _keel_gate: bool = False
    # True when the spend that was too much is in a second database (``Policy.ledger``).
    _keel_apart: bool = False
    # Set on one a tool replays as its stored outcome: why it stands, and what to do.
    _keel_kept: str = ""

    def __init__(
        self,
        message: str,
        *,
        holder: str | None = None,
        cap: str | None = None,
        provider_error: BaseException | None = None,
        kind: str | None = None,
        window: str = "lifetime",
        spent: float | None = None,
        amount: float | None = None,
        limit: float | None = None,
    ) -> None:
        self.holder = holder
        self.cap = cap
        self.provider_error = provider_error
        self.kind = kind
        self.window = window
        self.spent = spent
        self.amount = amount
        self.limit = limit
        super().__init__(message)

    def _reason(self) -> str:
        """The message, and for a stored refusal why it stands: what a run's status says."""

        return f"{self}. {self._keel_kept}" if self._keel_kept else str(self)

    def _stop(self) -> dict[str, Any] | None:
        """``refusal`` and what else ``tick`` has to know, for the run's failed mark."""

        refused = self.refusal()
        if refused is None:
            return None
        return {
            **refused,
            "held": self._keel_held,
            "own": self._keel_own,
            "apart": self._keel_apart,
        }

    def refusal(self) -> dict[str, Any] | None:
        """``{kind, window, spent, amount, limit}`` as a run's failed mark stores them, or
        None when the raise did not say which cap refused."""

        if self.kind is None:
            return None
        return {
            "kind": self.kind,
            "window": self.window,
            "spent": self.spent,
            "amount": self.amount,
            "limit": self.limit,
        }


class LoopLimit(KeelError):
    """A wrapped run reached one of its loop limits, so the next call was not made.

    ``name`` is the limit: ``max_turns`` (model calls in the run), ``max_tool_calls``
    (``durable_tool`` calls in the run) or ``max_repeats`` (calls of one tool with the same
    arguments). ``limit`` is its value and ``count`` how many such calls the run has made.
    The count is read from the store, so a restart does not reset it, and a replayed call is
    not counted again. Like a spend cap's refusal, nothing was sent, reserved or run, and a
    run whose block this leaves reads ``failed`` with this error and its message.
    """

    def __init__(self, run_id: str, name: str, limit: int, count: int, *, tool: str = "") -> None:
        self.run_id = run_id
        self.name = name
        self.limit = limit
        self.count = count
        self.tool = tool
        if name == "max_turns":
            did = f"made {count} model call{'' if count == 1 else 's'}"
            what = "model call was sent"
        elif name == "max_tool_calls":
            did = f"made {count} tool call{'' if count == 1 else 's'}"
            what = "tool call was run"
        else:
            did = f"called tool {tool} {count} time{'' if count == 1 else 's'} with these arguments"
            what = "call was run"
        super().__init__(
            f"run {run_id} has {did}, and {name}={limit} allows no more. No further {what}. "
            f"Raise {name}= and start the run again, or have the loop stop sooner."
        )


class RunSuspended(KeelError):
    """Raised when the run starts to wait; the process can exit and a later start continues.

    ``approval`` is True when the run waits on a person's decision, which only ``approve``
    or ``deny`` answers. The message names the call that ends the wait.
    """

    def __init__(self, run_id: str, step: str, name: str, *, approval: bool = False) -> None:
        self.run_id = run_id
        self.step = step
        self.name = name
        self.approval = approval
        answer = (
            "approve() or deny() stores the decision" if approval else "signal() stores the payload"
        )
        super().__init__(
            f"run {run_id} step {step} is waiting on {name}. "
            f"The process can exit. {answer}, and the next start continues."
        )


class WaitTimedOut(KeelError):
    """Raised when a wait's deadline passed with no signal; the stored timeout raises on replay."""

    def __init__(self, run_id: str, step: str, name: str) -> None:
        self.run_id = run_id
        self.step = step
        self.name = name
        super().__init__(
            f"run {run_id} step {step} wait {name} timed out. "
            "The timeout is stored, and a later start raises it again."
        )


class SignalConflict(KeelError, RuntimeError):
    """Raised when ``signal`` cannot store a payload for the occurrence, and when a wait for a
    signal has the name of an approval; nothing is stored."""

    def __init__(self, run_id: str, name: str, detail: str | None = None) -> None:
        self.run_id = run_id
        self.name = name
        if detail:
            super().__init__(detail)
            return
        super().__init__(
            f"run {run_id} wait {name} already has a different outcome. "
            "The new signal was not stored."
        )


class MissingExtra(KeelError, ImportError):
    """The call needs an optional extra that is not installed.

    A ``postgresql://`` store needs the ``postgres`` extra. ``extra`` is its name, and the
    message is the ``pip install`` line. Nothing was sent to the store.
    """

    def __init__(self, extra: str, what: str) -> None:
        self.extra = extra
        super().__init__(f"{what} needs the {extra} extra. Install it: {install_hint(extra)}")


class WrapError(KeelError, RuntimeError):
    """``wrap`` or ``wrap_model`` was called in a way that has no safe cap."""


class PolicyError(KeelError, RuntimeError):
    """The policy is missing, invalid, or refuses this call."""


class NotSent(KeelError):
    """The call was never sent, so the provider cannot have billed it.

    Raise it inside ``with guard.authorized(...)`` when the request did not leave the process
    (it failed before the socket opened), and the block releases its reservation. Any other
    error settles the reservation at its full estimate, since the provider may have answered.
    """

    retryable = True


class NetworkDisabled(NotSent, RuntimeError):
    """The process is not allowed to call a model provider. Nothing was sent."""

    retryable = False


class ToolsRefused(NotSent, ValueError):
    """The request has tools, and OpenAI takes them for that model on the Responses API only.

    Nothing was sent and nothing is charged. The message names a model that works.
    """

    retryable = False


class HoldLost(KeelError, RuntimeError):
    """This worker no longer owns the spend row it tried to renew, settle, release or replace.

    A spend row is one reservation in the ledger, held under a lease by the worker that made
    it. The lease ran out and another worker took the step over, or the row was released, so
    the write matched no row and changed nothing. Start the run again with the same run id: it
    continues from what is stored.

    The one argument is the row's id, or a full message where the raise knows more, such as
    whether the model call was made.
    """

    retryable = True

    def __str__(self) -> str:
        if len(self.args) != 1 or isinstance(self.args[0], str):
            return super().__str__()
        return (
            f"spend row {self.args[0]} was no longer this worker's to renew, settle, release or "
            "replace: its lease ran out and another worker took the step over, or the row was "
            "released. This write changed nothing in the ledger. Start the run again with the "
            "same run id: it continues from what is stored."
        )


class ForkedStore(KeelError, RuntimeError):
    """A child of ``os.fork`` used a store it cannot open again, or a SQLite file it cannot.

    A store the child copied opens a connection of its own there only when the parent had no
    Keel work in flight at the fork and the store opened its connection itself. On SQLite the
    child also shares the lock state of a file a Keel call was inside at the fork. Nothing was
    sent to the store.
    """


class ToolResultError(KeelError, TypeError):
    """The tool returned a value that is not JSON, so it cannot be stored.

    ``signal`` raises it too, for a payload that is not JSON or that has two keys that are one
    in JSON, such as ``1`` and ``"1"``. Nothing was stored."""


class ReplayedError(KeelError):
    """A stored tool error replayed when its class is not loaded in this process.

    A replay raises a tool's stored error as the class the live call raised when that class's
    module is loaded, with the same ``str()`` and ``repr()``. Otherwise, or when no subclass of
    the class can be made at replay, it raises this: a class made at replay that subclasses
    this one and the nearest loaded base of the live class (``Exception`` when none is), so
    ``except Exception`` and ``except ValueError`` catch what they caught live. The class
    carries the live class's name and module. ``str()`` is the live error's ``str()`` and
    ``repr()`` its ``repr()``, pinned at replay: no attribute changes them, ``.message``
    included, so a loop that hands error text to a model sends the same text on resume.

    The JSON attributes the live error carried are set again, and they win over this class's
    own: a live error with a ``.message`` or a ``.module`` of its own keeps it. Otherwise
    ``type_name`` and ``module`` name the class the live call raised and ``message`` is its
    ``str()``.

    It is not a ``RuntimeError``: catch ``ReplayedError``, or the live class's base.
    """

    def __init__(self, type_name: str, message: str, module: str = "") -> None:
        self.type_name = type_name
        self.message = message
        self.module = module
        super().__init__(message)

    def __str__(self) -> str:
        pinned = self.__dict__.get(REPLAYED_TEXT)
        return pinned if isinstance(pinned, str) else str(self.message)

    def __repr__(self) -> str:
        pinned = self.__dict__.get(REPLAYED_REPR)
        return pinned if isinstance(pinned, str) else f"{type(self).__name__}({str(self)!r})"


# Where a replayed error keeps its pinned ``str()`` and its pinned ``repr()``. No stored
# attribute is written to these names.
REPLAYED_TEXT = "_keel_replayed_text"
REPLAYED_REPR = "_keel_replayed_repr"


class AsyncFunctionError(KeelError, TypeError):
    """A step list was given an ``async def`` model, tool, ``reconcile`` or ``when``
    function where nothing can await it.

    ``run()`` calls each function and stores what it returns, so a coroutine would be stored
    in place of the reply. ``run()`` and ``App.run`` refuse the function before the run
    starts. ``async_run()`` and ``App.async_run`` await it on the event loop they were awaited
    on. Make the function a plain ``def``, or start the run with ``await async_run(...)``.
    """


class CheckVerdictError(KeelError, TypeError):
    """A check returned a non-verdict; it is not retried (it would return the same) and the
    run reads ``failed``."""


class CredentialInError(KeelError, RuntimeError):
    """Replaces a tool error that still showed a credential after redaction.

    Only ``error_type`` survives; the message, chained errors and attributes are dropped.
    """

    def __init__(self, step: str, error_type: str) -> None:
        self.step = step
        self.error_type = error_type
        super().__init__(
            f"tool step {step} raised {error_type} with a credential in it; "
            "the error was replaced so the credential does not leave the step"
        )


class UnknownPrice(KeelError, RuntimeError):
    """A model has no price here: its id is not in the table and no rate was given for it.

    Also raised when only one of the two override prices is set.
    """


class SchemaMismatch(KeelError, RuntimeError):
    """The database is not at the catalog version, or predates it.

    ``verify`` raises this and does not create or alter anything.
    """


class NoCatalog(SchemaMismatch):
    """``verify`` found no catalog at all: a store nothing has created yet."""


class StreamRefused(KeelError, NotImplementedError, ValueError):
    """A streamed call was asked of a wrapped client. Nothing was sent or reserved."""


class ScriptExhausted(KeelError, RuntimeError):
    """The transcript asked for a turn the script does not contain."""


class MissingProviderConfig(KeelError, RuntimeError):
    """One or more of the provider environment variables is unset."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        names = ", ".join(missing)
        if {"KEEL_API_KEY", "KEEL_BASE_URL"} <= set(missing):
            # No provider is named at all: most callers want one of these two.
            names = (
                "set ANTHROPIC_API_KEY or OPENAI_API_KEY, or for another Chat Completions "
                f"server {names}"
            )
        super().__init__(f"Missing provider settings: {names}")


class ApprovedForOtherArguments(StepMismatch):
    """A tool call reached an approval that was asked for the same call with other arguments.

    The approval stands for the arguments the approver was shown, which the run report keeps,
    so this call was not run and nothing was reserved. The arguments the caller passed changed
    between starts: they were read fresh (the time, a database, a list fetched again) instead
    of from a stored step, or new code was deployed while the run waited. A call that differs
    only in a default, or in the earlier steps' outputs a tool step reads, is asked again
    instead (``check_asked_arguments``). ``hidden`` names the values the approver was told of
    and not shown, when only one of those can have changed.
    """

    def __init__(self, run_id: str, name: str, hidden: Sequence[str] = ()) -> None:
        self.run_id = run_id
        self.step = name
        self.billed = False
        self.hidden = tuple(hidden)
        why = (
            "The arguments the approver saw are in the run report. Keep a call's arguments the "
            "same from one start to the next, or start a new run."
        )
        if hidden:
            why = (
                f"What the approver was shown is the same, so a hidden value changed: "
                f"{'; '.join(hidden)}. If it is new on each start (a default_factory, a rotated "
                "token), pass a fixed value or leave it out of the tool's arguments, or start a "
                "new run."
            )
        KeelError.__init__(
            self,
            f"run {run_id} approval {name} was asked for this call with other arguments, and "
            f"the decision stands for those. The call was not run. {why}",
        )


class NotGuarded(KeelError, AttributeError):
    """A wrapped client was asked for a method Keel does not guard, such as ``parse``,
    ``with_raw_response``, ``beta``, ``batches`` or ``embeddings``. Nothing was sent.

    A call through it would be neither capped, recorded nor replayed, so the wrapped client
    does not have it. To make the call anyway, outside the run's cap and record, make it on
    the client you passed to the wrapper. It is an ``AttributeError`` too, so ``hasattr`` and
    ``getattr(client, name, default)`` read the method as absent.
    """


class TimeoutRequired(KeelError, ValueError):
    """The Anthropic SDK refused a call that could run longer than 10 minutes, because it
    was neither streamed nor given a ``timeout``. The SDK raises before it sends, so nothing
    was sent, and the call is not charged.

    Keel does not stream, so pass ``timeout=`` in seconds to ``create`` (or
    ``client.with_options(timeout=...)``), or lower ``max_tokens``. It is a ``ValueError``,
    as the SDK's own error is.
    """
