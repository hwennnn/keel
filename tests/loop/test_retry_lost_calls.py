"""``retry_from`` on a model turn of a wrapped loop, when a call after it stored no result: its
process was killed, it raised with ``retry=True``, it waits for an approval, or an older Keel
dropped the reply. Each may have acted, so none is made again unless the retry names it."""

import asyncio
import shlex
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support import store_case

import keel
from keel import (
    PermissionDenied,
    Policy,
    Retry,
    Step,
    Tool,
    approve,
    durable_tool,
    pending_approvals,
    retry_from,
    run,
    run_status,
    wrap,
)
from keel.errors import RetryRefused, RunSuspended
from keel.llm.types import Completion, CompletionRequest, Message, ToolCall
from keel.ops.cli import main as runs_main
from keel.ops.holds import void_billed_charge
from keel.store.db import Store

MODEL = "gpt-6-luna"
PRICE = 0.05


class _Agent:
    """One model turn that asks for the tool ``send``, then the call of it. Every reply gives
    its call a new id, as each provider does."""

    def __init__(self, store: str, run_id: str, *, by_id: bool = True, says_so: bool = True):
        self.store, self.run_id, self.by_id, self.says_so = store, run_id, by_id, says_so
        self.sent = 0
        self.acted: list[str] = []
        self.fails: BaseException | None = None
        self.tool: dict[str, Any] = {}
        self.argument: Callable[[int], str] = lambda _n: "the same"
        self.before: Callable[[], Any] = lambda: None
        self.after: Callable[[], Any] = lambda: None

    def _create(self, **_kwargs: Any) -> SimpleNamespace:
        self.sent += 1
        call = SimpleNamespace(
            id=f"call_{self.sent}",
            type="function",
            function=SimpleNamespace(name="send", arguments="{}"),
        )
        said = SimpleNamespace(
            role="assistant", content=f"a{self.sent}", tool_calls=[call] if self.says_so else None
        )
        return SimpleNamespace(
            id="c",
            choices=[SimpleNamespace(message=said, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model=MODEL,
        )

    def _send(self, text: str) -> str:
        self.acted.append(text)
        if self.fails is not None:
            raise self.fails
        return "sent"

    def start(self) -> str:
        create = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        with keel.wrap_openai(
            SimpleNamespace(chat=create), store=self.store, run_id=self.run_id, spend_cap=1.0
        ) as client:
            self.before()
            reply = client.chat.completions.create(
                model=MODEL, max_tokens=64, messages=[{"role": "user", "content": "hi"}]
            )
            said = str(reply.choices[0].message.content)
            number = int(said.removeprefix("a"))
            named: dict[str, Any] = {"call_id": lambda: f"call_{number}"} if self.by_id else {}
            durable_tool(self._send, name="send", **named, **self.tool)(self.argument(number))
            self.after()
        return said

    def stop(self, error: BaseException) -> None:
        """One start in which the tool acts and ``error`` ends it, long enough ago."""

        self.fails = error
        with suppress(BaseException):
            self.start()
        self.fails = None
        _leases_end(self.store)


def _leases_end(store: str) -> None:
    with Store(store, policy=None) as db, db.transaction() as conn:
        past = "2020-01-01T00:00:00+00:00"
        conn.execute(
            "UPDATE idempotency SET lease_expires_at = ? WHERE status = 'in_progress'", (past,)
        )
        conn.execute("UPDATE spend SET lease_expires_at = '1' WHERE status = 'reserved'")


def _refused(agent: _Agent, step: str = "chat:0", only: list[str] | None = None) -> RetryRefused:
    with pytest.raises(RetryRefused, match="Nothing was changed") as refused:
        retry_from(agent.store, agent.run_id, step, by="sam", only=only)
    return refused.value


def _spend(store: str) -> list[tuple[str, str, float]]:
    with Store(store, policy=None) as db:
        rows = db.fetchall("SELECT step_key, status, cost_usd FROM spend ORDER BY id", ())
    return [(str(r["step_key"]), str(r["status"]), float(r["cost_usd"])) for r in rows]


# What ends the tool's process: nothing it could store. A ``KeyboardInterrupt`` leaves the same
# rows as a kill: the hold, still reserved.
KILLED = KeyboardInterrupt()
LOST = pytest.mark.parametrize(
    ("tool", "error"),
    [
        ({}, KILLED),
        ({"cost": PRICE}, KILLED),
        ({"retry": Retry(3)}, KILLED),
        ({"retry": True}, RuntimeError("after the mail went out")),
        ({"retry": True, "cost": PRICE}, RuntimeError("after the mail went out")),
    ],
    ids=["killed", "priced-killed", "killed-with-tries", "retry-raised", "priced-retry-raised"],
)


@LOST
@pytest.mark.parametrize("by_id", [True, False], ids=["by-id", "by-place"])
def test_a_tool_that_may_have_acted_is_named(
    tmp_path: Path, backend: str, tool: dict[str, Any], error: BaseException, by_id: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "lost")
    # Found by what the call left alone, or where it left nothing, by the reply that asked for it.
    traced = tool != {"retry": True}
    agent = _Agent(store, run_id, by_id=by_id, says_so=not traced)
    agent.tool = tool
    agent.stop(error)
    assert len(agent.acted) == 1
    call = "tool:send:0" if not by_id and traced else "tool:send:id-call_1"
    refused = _refused(agent)
    known = "1 tool call came after" if traced else "1 tool call with no stored result came after"
    assert refused.only == (call,) and known in str(refused)
    assert len(agent.acted) == 1

    retry_from(store, run_id, "chat:0", by="sam", only=refused.only)
    assert agent.start() == agent.start() == "a2"
    assert len(agent.acted) == 2
    status = run_status(store, run_id)
    assert (status.status, status.reserved) == ("done", 0)
    # The lost call may have been billed: a priced one counts, and the hold is gone.
    lost = [row for row in _spend(store) if row[0].endswith(f"{call}#est#billed")]
    paid = 2 * PRICE if error is KILLED else PRICE
    assert status.charged_usd - 2 * 3.5e-6 == pytest.approx(paid if "cost" in tool else 0)
    assert [row[1] for row in lost] == (
        [] if error is not KILLED else ["settled" if "cost" in tool else "released"]
    )


def test_a_tool_killed_on_its_second_try_is_named(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "tries")
    agent = _Agent(store, run_id)
    agent.tool = {"retry": Retry(3)}

    def send(text: str) -> str:
        agent.acted.append(text)
        raise RuntimeError("first") if len(agent.acted) == 1 else KILLED

    agent._send = send  # type: ignore[method-assign]
    agent.stop(KILLED)
    assert len(agent.acted) == 2
    refused = _refused(agent)
    assert refused.only == ("tool:send:id-call_1",)
    del agent._send
    retry_from(store, run_id, "chat:0", by="sam", only=refused.only)
    assert agent.start() == "a2" and len(agent.acted) == 3
    with Store(store, policy=None) as db:
        left = db.fetchall("SELECT key FROM idempotency", ())
    assert not [row["key"] for row in left if "call_1" in str(row["key"])]


def test_the_price_of_a_lost_call_can_be_taken_back_out(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "void")
    agent = _Agent(store, run_id)
    agent.tool = {"cost": PRICE}
    agent.stop(KILLED)
    retry_from(store, run_id, "chat:0", by="sam", only=["tool:send:id-call_1"])
    assert run_status(store, run_id).charged_usd == pytest.approx(PRICE + 3.5e-6)
    with Store(store, policy=None) as db:
        (row,) = db.fetchall("SELECT id FROM spend WHERE step_key LIKE ?", ("%#est#billed",))
    void_billed_charge(store, int(row["id"]), by="sam", note="the other system shows no mail")
    assert run_status(store, run_id).charged_usd == pytest.approx(3.5e-6)


def test_a_plain_restart_still_takes_the_lost_call_over(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "over")
    agent = _Agent(store, run_id)
    agent.tool = {
        "cost": PRICE,
        "reconcile": lambda _text, idempotency_key: "found" if agent.acted else None,
    }
    agent.stop(KILLED)
    _refused(agent)
    assert agent.start() == "a1" and len(agent.acted) == 1
    assert run_status(store, run_id).reserved == 0


def test_a_lost_call_can_be_retried_by_itself(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "alone")
    agent = _Agent(store, run_id)
    agent.stop(KILLED)
    retry_from(store, run_id, "tool:send:id-call_1", by="sam")
    assert agent.start() == "a1" and len(agent.acted) == 2


RAISED = RuntimeError("after the mail went out")


def test_a_call_of_an_earlier_try_does_not_stand_for_the_next_one(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "second")
    agent = _Agent(store, run_id, by_id=False)
    agent.tool = {"retry": True}
    agent.stop(KILLED)
    retry_from(store, run_id, "chat:0", by="sam", only=_refused(agent).only)
    agent.stop(RAISED)
    # The closed hold of the killed call is still in the store, and it is not this call.
    assert _refused(agent).only == ("tool:send:id-call_2",)
    assert len(agent.acted) == 2


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_call_the_loop_made_itself_does_not_stand_for_one_the_model_asked_for(
    tmp_path: Path, backend: str, when: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"own-{when}")
    agent = _Agent(store, run_id, by_id=False)
    agent.tool = {"retry": True}

    def own() -> None:
        durable_tool(lambda text: "sent", name="send")("by the loop itself")

    if when == "before":
        agent.before = own
        agent.stop(RAISED)
    else:
        # The loop goes on after the call that raised, and makes one of its own.
        send = agent._send
        raised: list[str] = []

        def once(text: str) -> str:
            if text != "the same" or raised:
                return "sent"
            raised.append(text)
            agent.fails = RAISED
            return send(text)

        with keel.wrap_openai(
            SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=agent._create))
            ),
            store=store,
            run_id=run_id,
            spend_cap=1.0,
        ) as client:
            client.chat.completions.create(
                model=MODEL, max_tokens=64, messages=[{"role": "user", "content": "hi"}]
            )
            with pytest.raises(RuntimeError):
                durable_tool(once, name="send", retry=True)("the same")
            own()
    assert len(agent.acted) == 1
    only = _refused(agent).only
    assert "tool:send:id-call_1" in only
    assert ("tool:send:0" in only) is (when == "after")


def _set_back(store: str, run_id: str, table: str, at: str, key: str) -> None:
    """The tool's row as a machine whose clock is years behind writes it."""

    with Store(store, policy=None) as db, db.transaction() as conn:
        done = conn.execute(
            f"UPDATE {table} SET {at} = '2020-01-01T00:00:00+00:00' WHERE {key} LIKE ?",
            (f"{run_id}:tool:send:%",),
        )
        assert done.rowcount == 1


@pytest.mark.parametrize("asked", [True, False], ids=["asked", "own"])
def test_a_slow_clock_does_not_hide_a_call_that_was_killed(
    tmp_path: Path, backend: str, asked: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, f"clock-{asked}")
    agent = _Agent(store, run_id, by_id=asked, says_so=asked)
    agent.stop(KILLED)
    _set_back(store, run_id, "spend", "at", "step_key")
    assert _refused(agent).only == ("tool:send:id-call_1" if asked else "tool:send:0",)


def test_a_slow_clock_does_not_hide_a_finished_call_the_reply_asked_for(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "clock-done")
    agent = _Agent(store, run_id)
    agent.start()
    _set_back(store, run_id, "idempotency", "lease_expires_at", "key")
    assert _refused(agent).only == ("tool:send:id-call_1",)


class _TwoTurns:
    """Two turns that each ask for ``send`` under ``ids``, and call it. ``raises`` says which of
    the calls act and raise."""

    def __init__(self, store: str, run_id: str, ids: tuple[str | None, str | None], *, by_id: bool):
        self.store, self.run_id, self.ids, self.by_id = store, run_id, ids, by_id
        self.acted: list[int] = []

    def start(self, raises: tuple[int, ...] = ()) -> None:
        sent: list[int] = []

        def create(**kwargs: Any) -> SimpleNamespace:
            turn = len(kwargs["messages"]) - 1
            sent.append(turn)
            call = SimpleNamespace(
                id=self.ids[turn],
                type="function",
                function=SimpleNamespace(name="send", arguments="{}"),
            )
            said = SimpleNamespace(role="assistant", content=f"a{turn}", tool_calls=[call])
            return SimpleNamespace(
                id="c",
                choices=[SimpleNamespace(message=said, finish_reason="tool_calls")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                model=MODEL,
            )

        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with keel.wrap_openai(fake, store=self.store, run_id=self.run_id, spend_cap=1.0) as client:
            said = [{"role": "user", "content": "hi"}]
            for turn in (0, 1):

                def send(turn: int = turn) -> str:
                    self.acted.append(turn)
                    if turn in raises:
                        raise RAISED
                    return "sent"

                reply = client.chat.completions.create(model=MODEL, max_tokens=64, messages=said)
                said.append({"role": "assistant", "content": reply.choices[0].message.content})
                named: dict[str, Any] = {"call_id": lambda: "call_0"} if self.by_id else {}
                with suppress(RuntimeError):
                    durable_tool(send, name="send", retry=True, **named)()


def _named_steps(
    store: str, run_id: str, names: list[str], asks: str, acted: list[str], *, raises: bool = False
) -> None:
    """A wrapped client of the caller's with steps ``names``. The reply of ``asks`` asks for the
    tool ``send``, which acts and finishes, or ``raises``. Each reply has text and a call id of
    its own."""

    class _Client:
        model = MODEL

        async def complete(self, request: CompletionRequest) -> Completion:
            said = f"a{len(sent)}-{len(acted)}"
            sent.append(said)
            calls = [ToolCall(f"c{said}", "send", "{}")] if request.step == asks else []
            return Completion(said, calls, 10, 5)

    sent: list[str] = []
    asked = [Message("user", "hi")]
    with wrap(_Client(), store=store, run_id=run_id, spend_cap=1.0).as_run() as model:
        for name in names:
            digest = str([one.content for one in asked])
            request = CompletionRequest(list(asked), step=name, request_hash=digest)
            reply = asyncio.run(model.complete(request))
            asked.append(Message("assistant", reply.content))
            for call in reply.tool_calls:
                call_id = call.call_id

                def send(call_id: str = call_id) -> None:
                    acted.append(call_id)
                    if raises:
                        raise RAISED

                with suppress(RuntimeError):
                    durable_tool(send, name="send", retry=True, call_id=lambda one=call_id: one)()


# Names a ``wrap()`` step can have that Keel's own keys have too: a model call inside a step of
# ``run()``, a ``durable_tool`` call there or in a loop, a wait.
ODD = ["news:live:1", "news:tool:x:0", "tool:send:0", "wait:x:0"]


@pytest.mark.parametrize("raises", [False, True], ids=["finished", "raised"])
@pytest.mark.parametrize("name", ODD)
def test_a_turn_can_have_any_name_and_its_tool_is_named(
    tmp_path: Path, backend: str, name: str, raises: bool
) -> None:
    for case, names, step in (
        ("alone", [name], name),
        ("first", [name, "sum"], name),
        ("second", ["plan", name], "plan"),
    ):
        store, run_id = store_case(tmp_path, backend, f"odd-{case}")
        acted: list[str] = []
        _named_steps(store, run_id, names, name, acted, raises=raises)
        with pytest.raises(RetryRefused, match="Nothing was changed") as refused:
            retry_from(store, run_id, step, by="sam")
        turns = "" if case == "alone" else "1 model turn and "
        how = " with no stored result" if raises else ""
        assert f": {turns}1 tool call{how} came after" in str(refused.value)
        later = {*names[names.index(step) + 1 :], f"tool:send:id-{acted[0]}"}
        assert set(refused.value.only) == later
        retry_from(store, run_id, step, by="sam", only=refused.value.only)
        _named_steps(store, run_id, names, name, acted)
        assert len(acted) == 2
        assert run_status(store, run_id).status == "done"


@pytest.mark.parametrize("name", ODD[:2])
def test_a_retried_turn_does_not_take_one_whose_name_starts_with_its_own(
    tmp_path: Path, backend: str, name: str
) -> None:
    # The earlier turn is kept, so its reply has to stay: a new one would run its tool again.
    store, run_id = store_case(tmp_path, backend, "starts")
    acted: list[str] = []
    _named_steps(store, run_id, [name, "news"], name, acted)
    retry_from(store, run_id, "news", by="sam")
    _named_steps(store, run_id, [name, "news"], name, acted)
    assert len(acted) == 1
    assert run_status(store, run_id).charged_usd == pytest.approx(3 * 3.5e-6)
    assert [row[0].partition("#")[0] for row in _spend(store) if "#retried-" in row[0]][-1:] == [
        f"{run_id}:news"
    ]


def test_a_later_call_does_not_stand_for_an_earlier_one_that_raised(
    tmp_path: Path, backend: str
) -> None:
    # The first call gives its place back, so the second is ``tool:send:0``.
    store, run_id = store_case(tmp_path, backend, "place")
    loop = _TwoTurns(store, run_id, ("x", "y"), by_id=False)
    loop.start(raises=(0,))
    with pytest.raises(RetryRefused) as refused:
        retry_from(store, run_id, "chat:0", by="sam")
    named = {"chat:1", "tool:send:0", "tool:send:id-x", "tool:send:id-y"}
    assert set(refused.value.only) == named
    with pytest.raises(RetryRefused) as refused:
        retry_from(store, run_id, "chat:0", by="sam", only=named - {"tool:send:id-x"})
    assert refused.value.only[-1] == "tool:send:id-x"


@pytest.mark.parametrize("ids", [("", ""), (None, None)], ids=["empty", "missing"])
def test_a_call_without_an_id_is_named_by_its_turn(
    tmp_path: Path, backend: str, ids: tuple[str | None, str | None]
) -> None:
    store, run_id = store_case(tmp_path, backend, "no-id")
    loop = _TwoTurns(store, run_id, ids, by_id=False)
    loop.start(raises=(0, 1))
    with pytest.raises(RetryRefused) as refused:
        retry_from(store, run_id, "chat:0", by="sam")
    assert refused.value.only == (
        "tool:send:id-chat.0.0",
        "chat:1",
        "tool:send:id-chat.1.0",
    )
    retry_from(store, run_id, "chat:0", by="sam", only=refused.value.only)
    loop.start()
    assert loop.acted == [0, 1, 0, 1]


@pytest.mark.parametrize("how", ["finished", "raised", "tried"])
def test_one_id_in_two_replies(tmp_path: Path, backend: str, how: str) -> None:
    # Some providers number the calls of each reply from the start.
    store, run_id = store_case(tmp_path, backend, f"same-{how}")
    raises = how != "finished"
    loop = _TwoTurns(store, run_id, ("call_0", "call_0"), by_id=True)
    loop.start(raises=(0, 1) if raises else ())
    assert loop.acted == ([0, 1] if raises else [0])
    if raises:
        if how == "tried":
            # A counted try of the first call, before the second reply: a trace, and no result.
            with Store(store, policy=None) as db, db.transaction() as conn:
                conn.execute(
                    "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
                    "VALUES (?, '', 'completed', '{}', '2020-01-01T00:00:00+00:00')",
                    (f"{run_id}:tool:send:id-call_0:attempts",),
                )
        with pytest.raises(RetryRefused) as refused:
            retry_from(store, run_id, "chat:1", by="sam")
        assert refused.value.only == ("tool:send:id-call_0",)
        return
    # The second call read the result of the first, which the kept turn asked for.
    retry_from(store, run_id, "chat:1", by="sam")
    loop.start()
    assert loop.acted == [0]


def test_a_tool_the_reply_does_not_ask_for_and_that_left_nothing_is_not_seen(
    tmp_path: Path,
) -> None:
    # The page says so: who retries a loop that picks its tools itself has to look first.
    agent = _Agent(str(tmp_path / "s.sqlite"), "r", says_so=False)
    agent.tool = {"retry": True}
    agent.stop(RuntimeError("after the mail went out"))
    retry_from(agent.store, "r", "chat:0", by="sam")


def _approve(agent: _Agent) -> list[str]:
    asked = [str(one["step"]) for one in pending_approvals(agent.store, agent.run_id)]
    for one in pending_approvals(agent.store, agent.run_id):
        approve(agent.store, agent.run_id, one["step"], by="bo", request=one["request"])
    return asked


@pytest.mark.parametrize("step", ["chat:0", "the tool"])
@pytest.mark.parametrize("arguments", ["same", "other"])
@pytest.mark.parametrize("by_id", [True, False], ids=["by-id", "by-place"])
def test_a_tool_that_runs_again_asks_for_its_approval_again(
    tmp_path: Path, backend: str, by_id: bool, arguments: str, step: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "asks")
    agent = _Agent(store, run_id, by_id=by_id)
    agent.tool = {"approval": "review"}
    if arguments == "other":
        agent.argument = lambda n: f"plan {n}"
    with pytest.raises(RunSuspended):
        agent.start()
    first = _approve(agent)
    assert agent.start() == "a1" and len(agent.acted) == 1
    call = "tool:send:id-call_1" if by_id else "tool:send:0"
    if step == "chat:0":
        refused = _refused(agent)
        assert set(refused.only) == {call, "tool:send:id-call_1"}
        retry_from(store, run_id, "chat:0", by="sam", only=refused.only)
    else:
        retry_from(store, run_id, call, by="sam")
    with pytest.raises(RunSuspended):
        agent.start()
    assert len(agent.acted) == 1
    second = _approve(agent)
    assert (second == first) is (not by_id or step != "chat:0")
    assert agent.start() == ("a2" if step == "chat:0" else "a1")
    assert len(agent.acted) == 2 and agent.sent == (2 if step == "chat:0" else 1)


@pytest.mark.parametrize("said", ["waiting", "denied"])
def test_a_call_that_waits_or_was_denied_is_named_and_asked_again(
    tmp_path: Path, backend: str, said: str
) -> None:
    store, run_id = store_case(tmp_path, backend, said)
    agent = _Agent(store, run_id, by_id=False)
    agent.tool = {"approval": "review"}
    with pytest.raises(RunSuspended):
        agent.start()
    (asked,) = pending_approvals(store, run_id)
    if said == "waiting":
        # A run that waits is not stopped.
        with pytest.raises(RetryRefused, match="is waiting"):
            retry_from(store, run_id, "chat:0", by="sam")
        return
    keel.deny(store, run_id, asked["step"], by="bo", request=asked["request"])
    with pytest.raises(keel.ApprovalDenied):
        agent.start()
    refused = _refused(agent)
    assert set(refused.only) == {"tool:send:0", "tool:send:id-call_1"}
    retry_from(store, run_id, "chat:0", by="sam", only=refused.only)
    with pytest.raises(RunSuspended):
        agent.start()
    assert _approve(agent) == [asked["step"]]
    assert agent.start() == "a2" and len(agent.acted) == 1


def test_a_call_a_policy_refused_is_named_and_asked_again(tmp_path: Path, backend: str) -> None:
    # Its refusal is stored with the call, which would be refused again after a new reply.
    store, run_id = store_case(tmp_path, backend, "policy")
    agent = _Agent(store, run_id, by_id=False, says_so=False)
    agent.tool = {"system": "mail", "policy": Policy(spend_cap=1.0, tools=frozenset())}
    with pytest.raises(PermissionDenied):
        agent.start()
    refused = _refused(agent)
    assert refused.only == ("tool:send:0",)
    retry_from(store, run_id, "chat:0", by="sam", only=refused.only)
    agent.tool = {"system": "mail", "policy": Policy(spend_cap=1.0, tools=frozenset({"mail"}))}
    assert agent.start() == "a2" and len(agent.acted) == 1


def test_an_approval_of_the_loop_itself_is_named_and_asked_again(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "itself")
    agent = _Agent(store, run_id, by_id=False)
    agent.after = lambda: keel.wait_for_approval("review")
    with pytest.raises(RunSuspended):
        agent.start()
    _approve(agent)
    assert agent.start() == "a1"
    refused = _refused(agent)
    assert refused.only == ("tool:send:id-call_1", "tool:send:0", "review")
    assert "1 tool call, 1 tool call with no stored result and 1 approval came" in str(refused)
    retry_from(store, run_id, "chat:0", by="sam", only=refused.only)
    with pytest.raises(RunSuspended):
        agent.start()
    assert _approve(agent) == ["review"]


def _steps(store: str, names: list[str], sent: list[str]) -> list[str]:
    """A wrapped client of the caller's, one call for each name; each asks what came before."""

    class _Client:
        model = MODEL

        async def complete(self, request: CompletionRequest) -> Completion:
            sent.append(request.step or "")
            return Completion(f"a{len(sent)}", [], 10, 5)

    got: list[str] = []
    with wrap(_Client(), store=store, run_id="r", spend_cap=1.0).as_run() as model:
        for name in names:
            asked = CompletionRequest([Message("user", str(got))], step=name, request_hash=str(got))
            got.append(asyncio.run(model.complete(asked)).content)
    return got


def test_a_charge_whose_reply_is_gone_is_a_later_call(tmp_path: Path) -> None:
    # What a retry by Keel 0.5.0 or earlier left of each turn it named.
    store, sent = str(tmp_path / "s.sqlite"), list[str]()
    names = ["one", "two", "three"]
    _steps(store, names, sent)
    with Store(store, policy=None) as db, db.transaction() as conn:
        conn.execute("DELETE FROM idempotency WHERE key IN ('r:one', 'r:two')")
    with pytest.raises(RetryRefused) as refused:
        retry_from(store, "r", "one", by="sam")
    assert refused.value.only == ("two", "three")
    retry_from(store, "r", "one", by="sam", only=refused.value.only)
    assert _steps(store, names, sent) == ["a4", "a5", "a6"]


def test_a_turn_of_a_loop_that_shares_its_run_id_with_a_step_list_is_refused(
    tmp_path: Path,
) -> None:
    store, sent = str(tmp_path / "s.sqlite"), list[str]()
    given: dict[str, Any] = {
        "steps": [Step("go", tool="work", system="mail")],
        "tools": [Tool("work", lambda: {"said": _steps(store, ["one"], sent)})],
        "tool_allow": "mail",
    }
    run(name="t", goal="g", store=store, run_id="r", spend_cap=1.0, **given)
    for only in (None, ["go"]):
        with pytest.raises(RetryRefused, match="shares its run id with run"):
            retry_from(store, "r", "one", by="sam", only=only)
    with pytest.raises(RetryRefused, match="shares its run id with run"):
        retry_from(store, "r", "go", by="sam", only=["one"])
    assert run_status(store, "r").status == "done"


@pytest.mark.parametrize("run_id", ["r", "-r", "a --only b", "it's $HOME"])
def test_the_printed_command_runs_as_it_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], run_id: str
) -> None:
    folder = tmp_path / "of --only mine"
    folder.mkdir()
    store, sent = str(folder / "s.sqlite"), list[str]()

    class _Client:
        model = MODEL

        async def complete(self, request: CompletionRequest) -> Completion:
            sent.append(request.step or "")
            return Completion(f"a{len(sent)}", [], 10, 5)

    def start() -> None:
        with wrap(_Client(), store=store, run_id=run_id, spend_cap=1.0).as_run() as model:
            for name in ("-one", "-two", "three four", "--by"):
                asyncio.run(model.complete(CompletionRequest([Message("user", name)], step=name)))

    start()
    who = "-sam --only x"
    given = ["retry", f"--by={who}", "--store", store, "--", run_id, "-one"]
    assert runs_main(given) == 1
    said = capsys.readouterr().err
    (line,) = (one for one in said.splitlines() if one.startswith("  keel runs retry "))
    words = shlex.split(line)
    assert words[words.index("--store") + 1] == store
    assert runs_main(words[2:]) == 0
    start()
    assert len(sent) == 8
