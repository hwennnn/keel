"""The two layers that write to the store: ``checkpoint`` and ``trace``.

``checkpoint`` stores a call under ``{run_id}:{step}`` once it completes and replays that row
instead of calling the model again; a request with no ``step`` always calls the model.
``trace`` records one span per attempt on the same store.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import NamedTuple

from keel.api import JSON
from keel.errors import StepMismatch, WrapError
from keel.llm.types import Completion, CompletionRequest, Next, ToolCall, same_request
from keel.policy import Policy
from keel.runtime.credentials import (
    REDACTED,
    exact_secrets,
    known_secrets,
    scope_secrets,
    scrub,
    scrub_result,
    store_text,
)
from keel.spend.ledger import HoldLost, SpendLedger
from keel.store.db import Store, open_store
from keel.store.dialect import KEY_STARTS, prefix_range
from keel.store.idempotency import COMPLETED, completed_result, put_completed
from keel.store.identity import StoreName
from keel.store.patience import rerun
from keel.store.traces import TraceLog
from keel.store.types import Conn

replayed: ContextVar[bool] = ContextVar("keel_replayed", default=False)
# Set when this call's reply was not stored: another worker's checkpoint for the step was first.
superseded: ContextVar[bool] = ContextVar("keel_superseded", default=False)


LEASE_SECONDS = 30.0


@dataclass
class TurnHold:
    """The spend row the cap layer holds for this call, settled as the reply is stored.

    ``usage`` gives what a reply settles at: input tokens, output tokens and dollars.
    ``settled`` is set once the reply is stored and the row settled, in one transaction;
    ``stored`` once it is stored alone, with spend in a second database; and ``lost`` once
    another worker was found to hold the row: then nothing was stored. ``gone`` is set when the
    renewal before a try did not keep the row: that try must not reach the model.
    """

    ledger: SpendLedger
    row_id: int
    token: str = field(repr=False)
    step_key: str
    lease_seconds: float
    usage: Callable[[Completion], tuple[int, int, float]]
    settled: bool = False
    stored: bool = False
    lost: bool = False
    gone: bool = False

    def require(self) -> None:
        """Raise ``HoldLost`` before a call whose row the last renewal did not keep."""

        if self.gone:
            raise HoldLost(
                f"spend row {self.row_id} was no longer this worker's before the model call: its "
                "lease ran out and another worker took the step over. The model was not called."
            )

    def store(self, db: Store, completion: Completion, put: Callable[[Conn], bool]) -> bool:
        """Store the reply with ``put`` if the row is still this call's; False when the step
        has a reply already, or the row is another worker's.

        With spend in a second database (``Policy.ledger``) no transaction covers both, and
        the ledger's write lock is not held while the other database is written. The row is
        renewed just before the reply is stored, so another worker can take it in between only
        when that write outlasts a whole lease. The cap layer settles the row after.
        """

        try:
            if _same_database(self.ledger, db):
                incoming, outgoing, price = self.usage(completion)
                self.settled = self.ledger.finish(
                    self.row_id,
                    owner_token=self.token,
                    lease_seconds=self.lease_seconds,
                    store=put,
                    cost_usd=price,
                    tokens=(incoming, outgoing),
                )
                return self.settled
            if self.ledger.still_held(self.row_id, self.token, self.lease_seconds):
                self.stored = _put(db, put)
                return self.stored
        except HoldLost:
            pass
        self.lost = True
        return False


def _same_database(ledger: SpendLedger, db: Store | SpendLedger) -> bool:
    """True when the two are surely one database, however each was named: a relative path, a
    link, another spelling of one Postgres URL. Two URLs are one database only when each writes
    its host, port and database itself and they are equal (``StoreName.surely_same``); the same
    text twice is one name. Everything else is two databases: a reply then goes to the store's
    own, never into the ledger's, and a call on one is not covered by a charge on the other."""

    if (ledger.path, ledger.schema) == (str(db.path), db.schema):
        return True
    named = StoreName.of(db.path, db.schema)
    return StoreName.of(ledger.path, ledger.schema).surely_same(named)


# What the cap layer holds for this call; None for a call with no step, or with no cap layer.
turn_hold: ContextVar[TurnHold | None] = ContextVar("keel_turn_hold", default=None)


class StoredForAnotherRequest(StepMismatch):
    """The step's checkpoint answers another request; ``completion`` is the stored call.

    The cap layer bills that call once, as a replay does, before the error reaches the caller.
    """

    def __init__(self, run_id: str, step: str, completion: Completion) -> None:
        super().__init__(run_id, step)
        self.completion = completion


class _StoreLayer:
    def __init__(
        self, store: str | os.PathLike[str] | Store | None = None, run_id: str | None = None
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.policy: Policy | None = None
        self.schema: str | None = None
        self._db: Store | None = None
        self._opened_db = False

    def bind(
        self,
        *,
        spend_cap: float | None,
        store: str | os.PathLike[str] | SpendLedger | None,
        policy: Policy | None,
        run_id: str,
        lease_seconds: float = LEASE_SECONDS,
        schema: str | None = None,
    ) -> None:
        del spend_cap, lease_seconds
        self.policy = policy
        self.schema = schema
        if isinstance(store, (str, os.PathLike, Store)) and store != "":
            self.store = store
        if run_id:
            self.run_id = run_id

    def _open_store(self, store: str | os.PathLike[str] | Store) -> Store:
        if isinstance(store, Store):
            self._db = store
        else:
            self._db = open_store(store, policy=self.policy, schema=self.schema)
            self._opened_db = True
        return self._db

    def close(self) -> None:
        """Close the store this layer opened from a path; a ``Store`` passed in stays open.

        The layer can be opened again afterwards.
        """

        if self._db is not None and self._opened_db:
            self._db.close()
        self._db = None
        self._opened_db = False


class CheckpointLayer(_StoreLayer):
    """Replay ``{run_id}:{step}`` once it has completed; requests with no ``step`` always call
    the model."""

    name = "checkpoint"

    def open(self, model: object) -> None:
        del model
        if self._db is not None:
            return
        if self.store is None:
            raise WrapError(
                "checkpoint needs a store. Pass store= to wrap or wrap_model, "
                "a SQLite path or a database URL. "
                "Two wraps must pass the same run_id to replay one step."
            )
        self._open_store(self.store)

    async def __call__(self, request: CompletionRequest, nxt: Next) -> Completion:
        key = checkpoint_key(self.run_id, request)
        if self._db is None or key is None:
            return await nxt(request)
        found = read_checkpoint(self._db, key)
        if found is not None:
            saved, stored_hash = found
            if not same_request(stored_hash, request):
                # Another worker stored this turn for another request after the caller looked.
                raise StoredForAnotherRequest(str(self.run_id), str(request.step).strip(), saved)
            replayed.set(True)
            return saved
        # When the call began, kept with the reply so the turn's duration is measured.
        started = self._db.clock().isoformat()
        # Cleaned before it is stored, so this call returns what a replay will.
        completion = _without_secrets(await nxt(request), _run_secrets(self._db, self.run_id))
        stored = _save_checkpoint(
            self._db,
            key,
            completion,
            request_hash=getattr(request, "request_hash", None),
            answer_kind=getattr(request, "answer_kind", None),
            started_at=started,
        )
        hold = turn_hold.get()
        superseded.set(not stored and not (hold is not None and hold.lost))
        return completion


class TraceLayer(_StoreLayer):
    """Record one span per attempt on the checkpoint's store."""

    name = "trace"

    def __init__(
        self, store: str | os.PathLike[str] | Store | None = None, run_id: str | None = None
    ) -> None:
        super().__init__(store, run_id)
        self._n = 0

    def open(self, model: object) -> None:
        del model
        if self._db is not None:
            return
        if self.store is None:
            raise WrapError(
                "trace needs a store. Pass store= to wrap or wrap_model, "
                "a SQLite path or a database URL."
            )
        self._open_store(self.store)

    async def __call__(self, request: CompletionRequest, nxt: Next) -> Completion:
        if self._db is None or self.run_id is None:
            return await nxt(request)
        traces = TraceLog(self._db)
        self._n += 1
        number = self._n
        pid = os.getpid()
        try:
            completion = await nxt(request)
        except Exception as exc:
            if os.getpid() != pid:
                # A child os.fork made during the call: the trace is the parent's.
                raise
            traces.record(
                trace_id=self.run_id,
                span_id=f"{self.run_id}:wrap:{number}",
                parent_id="",
                kind="model",
                name=f"attempt {number}",
                status="error",
                detail=str(scrub_result(type(exc).__name__, scope_secrets())),
            )
            raise
        traces.record(
            trace_id=self.run_id,
            span_id=f"{self.run_id}:wrap:{number}",
            parent_id="",
            kind="model",
            name=f"attempt {number}",
            status="ok",
            detail="call",
        )
        return completion


def checkpoint(
    store: str | os.PathLike[str] | Store | None = None,
    *,
    run_id: str | None = None,
) -> CheckpointLayer:
    """Build the checkpoint layer, which stores a named step after it completes."""

    return CheckpointLayer(store, run_id)


def trace(
    store: str | os.PathLike[str] | Store | None = None,
    *,
    run_id: str | None = None,
) -> TraceLayer:
    """Build the trace layer, which records one span per attempt."""

    return TraceLayer(store, run_id)


def checkpoint_key(run_id: str | None, request: CompletionRequest) -> str | None:
    step = getattr(request, "step", None)
    if not run_id or not isinstance(step, str) or not step.strip():
        return None
    return f"{run_id}:{step.strip()}"


def read_checkpoint(store: Store, key: str) -> tuple[Completion, str | None] | None:
    payload = completed_result(store.fetchone(COMPLETED, (key,)))
    if payload is None:
        return None
    calls = [
        ToolCall(item["call_id"], item["name"], item["arguments"])
        for item in payload.get("tool_calls") or []
    ]
    stop = payload.get("stop_reason")
    response_id = payload.get("response_id")
    completion = Completion(
        content=str(payload.get("content") or ""),
        tool_calls=calls,
        input_tokens=payload.get("input_tokens"),
        output_tokens=payload.get("output_tokens"),
        stop_reason=stop if isinstance(stop, str) and stop.strip() else None,
        response_id=response_id if isinstance(response_id, str) and response_id.strip() else None,
    )
    priced = payload.get("priced_usd")
    if isinstance(priced, (int, float)) and not isinstance(priced, bool):
        completion.priced_usd = float(priced)
    raw = payload.get("raw")
    if isinstance(raw, dict):
        completion.raw = raw
    problem = payload.get("usage_problem")
    if isinstance(problem, str) and problem:
        completion.usage_problem = problem
    return completion, _text(payload, "request_hash")


def _text(payload: Mapping[str, object], name: str) -> str | None:
    value = payload.get(name)
    return value if isinstance(value, str) and value else None


class StoredFor(NamedTuple):
    """The request a stored turn answers: its hash, and the kind of answer it asked for."""

    request_hash: str | None
    answer_kind: str | None


def stored_for(store: Store, keys: Sequence[str]) -> dict[str, StoredFor]:
    """What each of ``keys`` that has a stored turn was stored for, in one read."""

    marks = ", ".join("?" * len(keys))
    rows = store.fetchall(
        f"SELECT key, status, result FROM idempotency WHERE key IN ({marks})", tuple(keys)
    )
    found = ((row["key"], completed_result(row)) for row in rows)
    return {
        key: StoredFor(_text(payload, "request_hash"), _text(payload, "answer_kind"))
        for key, payload in found
        if payload is not None
    }


# A prompt asked at a position of the conversation beside another one: ``{run}:{step}~{start of
# its request hash}:asked``. The one that has the position itself is marked ``first``.
ASKED_SUFFIX = ":asked"


class Asked(NamedTuple):
    """How a prompt that is written down was asked."""

    # It has the position itself: its turn is the one with no mark.
    first: bool = False
    # The turn whose own client asked it. Once that turn is stored, a replay of it asks nothing.
    inside: str | None = None
    # No prompt was out beside it, only the turn it was asked in.
    alone: bool = False


class Beside(NamedTuple):
    """What earlier starts left at one position, beside its first turn: the names of the turns
    with a stored reply, and the prompts that are written down, by the name of their own turn."""

    stored: frozenset[str]
    asked: dict[str, Asked]

    def waiting(self, first: str | None) -> set[str]:
        """The stored replies that may belong to a prompt this start asks with another text.
        ``first`` is the position, when its own reply is stored.

        A reply beside a first one that is missing is one, and so is every reply of prompts
        that were out at once. A prompt asked with no other one out is not written down: another
        text there is a new turn. Nor is the reply to a prompt that a stored turn's client asked.
        """

        have = {*self.stored, first} if first else set(self.stored)
        may = have if first is None else {*self.asked, first} if self.overlaps() else set[str]()
        inside = {name: was.inside for name, was in self.asked.items()}
        return {name for name in have & may if inside.get(name) not in have}

    def overlaps(self) -> bool:
        """Whether prompts were out here at once."""

        return any(not (was.first or was.alone) for was in self.asked.values())


def beside(store: Store, run_id: str, mark: str) -> Beside:
    """What is stored for ``run_id`` under the names that start with ``mark``, ``{step}~``."""

    head = f"{run_id}:"
    rows = store.fetchall(
        "SELECT key, status, CASE WHEN status = 'completed' AND token = 'keel' THEN result END "
        f"AS result FROM idempotency WHERE {KEY_STARTS}",
        prefix_range(head + mark),
    )
    stored, asked = set[str](), dict[str, Asked]()
    for row in rows:
        name = str(row["key"])[len(head) :]
        if name.endswith(ASKED_SUFFIX):
            was = _json_object(row["result"])
            inside = was.get("inside")
            asked[name.removesuffix(ASKED_SUFFIX)] = Asked(
                was.get("first") is True,
                inside if isinstance(inside, str) else None,
                was.get("alone") is True,
            )
        elif ":" not in name[len(mark) :] and row["status"] == "completed":
            stored.add(name)
    return Beside(frozenset(stored), asked)


@rerun
def note_asked(store: Store, run_id: str, asked: Mapping[str, Asked]) -> None:
    """Keep that the prompts ``asked`` go out at one position at the same time, before the later
    one does. One row for each, so that two workers cannot lose each other's."""

    with store.transaction() as conn:
        now = store.clock().isoformat()
        for name, was in asked.items():
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, ?, 'completed', ?, ?) ON CONFLICT(key) DO NOTHING",
                (
                    f"{run_id}:{name}{ASKED_SUFFIX}",
                    "keel",
                    json.dumps({"kind": "model_asked", **was._asdict()}),
                    now,
                ),
            )


# A wrapped model turn's failed tries: ``{turn key}:tries``, beside the turn's checkpoint.
TRIES_SUFFIX = ":tries"
# How many failed tries of one turn are kept, the latest.
TRIES_KEPT = 20


@rerun
def note_failed_try(
    store: Store, key: str, exc: BaseException, secrets: list[str] | None = None
) -> None:
    """Add a failed try of the model turn under ``key`` to its ``{key}:tries`` row.

    Each try keeps when it failed, its error's type and its message, stored as a stored error
    is (``store_text``: less ``secrets`` and the provider keys, no pattern), so the report
    lists every try of the turn and what each one raised. Every way out masks it for display.
    """

    seen = [*scope_secrets(), *(secrets or [])]
    message = store_text(str(exc), seen, 2000)
    error = str(scrub_result(type(exc).__name__, seen))
    tries_key = key + TRIES_SUFFIX
    with store.transaction() as conn:
        now = store.clock().isoformat()
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (tries_key,)).fetchone()
        body = _json_object(row["result"]) if row is not None else {}
        earlier = body.get("tries")
        kept = (
            [one for one in earlier if isinstance(one, dict)] if isinstance(earlier, list) else []
        )
        kept.append({"at": now, "error": error, "message": message})
        stored = json.dumps({"kind": "model_tries", "tries": kept[-TRIES_KEPT:]})
        if row is None:
            conn.execute(
                "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                "VALUES (?, ?, 'completed', ?, ?)",
                (tries_key, "keel", stored, now),
            )
        else:
            conn.execute(
                "UPDATE idempotency SET result = ?, lease_expires_at = ? WHERE key = ?",
                (stored, now, tries_key),
            )


def _json_object(raw: object) -> dict[str, object]:
    try:
        loaded = json.loads(str(raw or ""))
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def checkpoint_owner(store: Store, key: str) -> str | None:
    """The owner token stored with ``key``'s checkpoint; None when the checkpoint holds no owner
    token."""

    payload = completed_result(store.fetchone(COMPLETED, (key,)))
    if payload is None:
        return None
    owner = payload.get("owner_token")
    return owner if isinstance(owner, str) and owner else None


def _run_secrets(db: Store, run_id: str | None) -> list[str]:
    """The secrets this process resolved for the tenant ``run_id`` is recorded under
    (``wrap(tenant_id=)``), or none for a run with no tenant."""

    if not run_id:
        return []
    row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (f"{run_id}:task",))
    try:
        body = json.loads(row["result"]) if row is not None and row["result"] else {}
    except ValueError:
        return []
    tenant = body.get("tenant") if isinstance(body, dict) else None
    return known_secrets(tenant) if isinstance(tenant, str) and tenant else []


def _without_secrets(completion: Completion, secrets: Sequence[str] = ()) -> Completion:
    """``completion`` with provider keys redacted by value from its text and tool arguments.

    ``secrets`` are those of the run's tenant (``_run_secrets``): each value
    ``current_credential()`` returned to the tenant in this process goes too, and inside a
    ``run()`` tool step that step's tenant's. No pattern is applied: a reply is data the
    caller asked for. One that holds no secret is returned as it is.
    """

    seen = [*scope_secrets(), *(secret for secret in secrets if secret)]
    content = completion.content
    if isinstance(content, str):
        content = scrub_result(content, seen)
    calls = [
        ToolCall(call.call_id, call.name, _scrub_arguments(call.arguments, seen))
        if isinstance(call.arguments, str)
        else call
        for call in completion.tool_calls
    ]
    raw = completion.raw
    if raw is not None:
        # The SDK's own response repeats the text and the arguments, so it is cleaned too.
        raw = scrub_result(raw, seen)
    if (
        content == completion.content
        and calls == list(completion.tool_calls)
        and raw == completion.raw
    ):
        return completion
    clean = copy.copy(completion)
    clean.content = content
    clean.tool_calls = calls
    clean.raw = raw
    return clean


class _TooDeep(Exception):
    pass


def _scrub_arguments(arguments: str, seen: list[str]) -> str:
    """Tool-call ``arguments``, which are JSON text, with known secrets redacted by value.

    The text is parsed, each string in it is scrubbed, and it is encoded again, so the result
    is still JSON. A number equal to a secret becomes the string ``[redacted]``; other numbers
    and booleans stay as they are. Text that does not parse is scrubbed as text.
    """

    known = exact_secrets(seen)
    if not known:
        return arguments
    try:
        parsed = json.loads(arguments)
    except (ValueError, RecursionError):
        return scrub(arguments, known)
    exact = {secret.strip() for secret in known if secret.strip()}
    changed: list[bool] = []

    def walk(value: object, depth: int) -> object:
        if depth > _MAX_ARGUMENT_DEPTH:
            raise _TooDeep
        if isinstance(value, str):
            clean = scrub(value, known)
            if clean != value:
                changed.append(True)
            return clean
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            if str(value) in exact or json.dumps(value) in exact:
                changed.append(True)
                return REDACTED
            return value
        if isinstance(value, list):
            return [walk(item, depth + 1) for item in value]
        if isinstance(value, dict):
            return {walk(key, depth + 1): walk(item, depth + 1) for key, item in value.items()}
        return value

    try:
        clean = walk(parsed, 0)
    except (_TooDeep, RecursionError):
        return scrub(arguments, known)
    if not changed:
        return arguments
    return json.dumps(clean, ensure_ascii=False)


# Deeper arguments are scrubbed as text.
_MAX_ARGUMENT_DEPTH = 100


@rerun
def _put(store: Store, put: Callable[[Conn], bool]) -> bool:
    with store.transaction() as conn:
        return put(conn)


def _save_checkpoint(
    store: Store,
    key: str,
    completion: Completion,
    *,
    request_hash: str | None = None,
    answer_kind: str | None = None,
    started_at: str | None = None,
) -> bool:
    """Store ``completion`` as ``key``'s checkpoint; False when an earlier one stands, or when
    the call no longer holds the step (``TurnHold.store``, which settles the call's row too).

    ``started_at`` is when the call that wrote the reply began; the row's time is its end.
    """

    payload_dict: dict[str, JSON] = {
        "content": completion.content,
        "tool_calls": [
            {"call_id": call.call_id, "name": call.name, "arguments": call.arguments}
            for call in completion.tool_calls
        ],
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
    }
    priced = getattr(completion, "priced_usd", None)
    if isinstance(priced, (int, float)) and not isinstance(priced, bool):
        payload_dict["priced_usd"] = float(priced)
    stop = getattr(completion, "stop_reason", None)
    if isinstance(stop, str) and stop.strip():
        payload_dict["stop_reason"] = stop.strip()
    response_id = getattr(completion, "response_id", None)
    if isinstance(response_id, str) and response_id.strip():
        payload_dict["response_id"] = response_id.strip()
    problem = getattr(completion, "usage_problem", None)
    if isinstance(problem, str) and problem.strip():
        # Why the turn settled at its estimate, for the run's report.
        payload_dict["usage_problem"] = problem.strip()
    if isinstance(request_hash, str) and request_hash:
        payload_dict["request_hash"] = request_hash
    if answer_kind:
        payload_dict["answer_kind"] = answer_kind
    if started_at:
        payload_dict["started_at"] = started_at
    raw = getattr(completion, "raw", None)
    if isinstance(raw, dict):
        payload_dict["raw"] = raw
    hold = turn_hold.get()
    if hold is not None:
        # A replay settles the row only while this token holds it or its lease ran out.
        payload_dict["owner_token"] = hold.token

    def put(conn: Conn) -> bool:
        at = store.clock().isoformat()
        return put_completed(conn, key, payload_dict, token="wrap", at=at, keep=True)

    if hold is None or hold.step_key != key:
        return _put(store, put)
    return hold.settled or hold.store(store, completion, put)
