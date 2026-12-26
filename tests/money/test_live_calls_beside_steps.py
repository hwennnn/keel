"""``live_complete`` beside a step's own function: in ``when=``, ``until=``, ``shows=`` and
``approval_when=``, in a wrapped loop, and in a ``durable_tool`` of a loop. It counts toward the
run around it, never toward ``KEEL_LEDGER_PATH`` as if no run were there."""

import asyncio
import contextvars
import itertools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tests.support import request_of, store_case, without_hash

import keel
from keel import (
    Step,
    Tool,
    approve,
    durable_tool,
    note_tool_cost,
    render_report,
    run,
    run_report,
    run_status,
)
from keel.errors import BudgetExceeded
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion, CompletionRequest, Message
from keel.ops.cli import main as runs_main
from keel.spend.ledger import SpendLedger

pytestmark = pytest.mark.usefixtures("elsewhere")
PAID = pytest.approx(0.3)
_NUMBERS = itertools.count()


class _Live(FakeLLM):
    """Each reply costs $0.30 and is numbered."""

    def __init__(self, estimate: float = 0.3) -> None:
        super().__init__([], call_cost=estimate)
        self.sent = 0

    async def complete(self, request: Any) -> Completion:
        self.sent += 1
        return Completion(content=f"reply {self.sent}", priced_usd=0.3, price_measured=True)


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "elsewhere.sqlite"
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(path))
    return path


def _charges(store: str, run_id: str) -> list[tuple[str, str, float]]:
    with SpendLedger(store) as ledger:
        rows = ledger.rows(run_id)
    return [
        (without_hash(r.step_key).removeprefix(f"{run_id}:"), r.status, r.cost_usd) for r in rows
    ]


def _steps(where: str, ask: Callable[[], str]) -> dict[str, Any]:
    """A run whose ``where=`` function asks the model."""

    tool = Tool("send", lambda: {"sent": True})
    if where == "approval_when":

        def risky() -> bool:
            return ask() == "never"

        tool = Tool("send", tool.fn, approval="ok", approval_when=risky)
    step = {
        "when": lambda: Step("go", tool="send", system="mail", when=lambda: bool(ask())),
        "until": lambda: Step("go", wait=True, on_timeout="continue", until=lambda: _past(ask())),
        "shows": lambda: Step("go", approval=True, shows=lambda: {"said": ask()}),
        "approval_when": lambda: Step("go", tool="send", system="mail"),
    }[where]()
    return {"steps": [step], "tools": [tool], "tool_allow": "mail"}


def _past(said: str) -> datetime:
    return datetime(2020 if said else 2099, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize("where", ["when", "until", "shows", "approval_when"])
def test_a_live_complete_that_decides_about_a_step_counts_toward_the_run(
    tmp_path: Path, backend: str, elsewhere: Path, where: str
) -> None:
    store, run_id = store_case(tmp_path, backend, f"beside-{where}")
    client = _Live()
    given = _steps(where, lambda: live_complete("hi", client=client))

    def start(cap: float) -> Any:
        return run(name="t", goal="g", store=store, run_id=run_id, spend_cap=cap, **given)

    with pytest.raises(BudgetExceeded):
        start(0.2)
    assert client.sent == 0
    assert start(0.5).status == ("waiting" if where == "shows" else "done")
    assert run_status(store, run_id).charged_usd == PAID
    assert _charges(store, run_id)[-1] == ("go:when:live:1", "settled", PAID)
    assert not elsewhere.exists()


def test_a_model_step_never_gets_the_answer_its_when_asked_for(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-model")
    client = _Live()

    def ask(question: str) -> str:
        return live_complete(question, client=client)

    done = run(
        name="t",
        goal="g",
        steps=[Step("go", prompt="Write.", when=lambda: ask("needed?") == "reply 1")],
        model=lambda step: ask("write it"),
        store=store,
        run_id=run_id,
        spend_cap=1.0,
    )
    assert done.outputs["go"] == {"text": "reply 2"}
    assert [key for key, _, _ in _charges(store, run_id) if ":live:" in key] == [
        "go:when:live:1",
        "go:live:1",
    ]
    assert run_status(store, run_id).charged_usd == pytest.approx(0.6)
    assert not elsewhere.exists()


def _direct(ask: Callable[[], str], store: str, run_id: str) -> str:
    return ask()


def _tool(ask: Callable[[], str], store: str, run_id: str) -> str:
    return durable_tool(ask, name="look")()


def _async_tool(ask: Callable[[], str], store: str, run_id: str) -> str:
    async def look() -> str:
        return ask()

    return asyncio.run(durable_tool(look, name="look")())


def _pinned(ask: Callable[[], str], store: str, run_id: str) -> str:
    # Each one starts its own count of places, so the second call is given another name.
    name = f"look{next(_NUMBERS)}"
    return durable_tool(ask, name=name, store=store, run_id=run_id)()


WAYS = pytest.mark.parametrize("way", [_direct, _tool, _async_tool, _pinned])


@WAYS
def test_a_live_complete_in_a_wrapped_loop_counts_toward_the_loop(
    tmp_path: Path, backend: str, elsewhere: Path, way: Callable[..., str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-loop")
    client = _Live()

    def start(cap: float, calls: int) -> None:
        model = keel.wrap(_Live(), spend_cap=cap, store=store, run_id=run_id)
        with model.as_run():
            for _ in range(calls):
                way(lambda: live_complete("hi", client=client), store, run_id)

    with pytest.raises(BudgetExceeded):
        start(0.2, 1)
    assert client.sent == 0
    # The run has room for one: a second call is refused before it is sent.
    with pytest.raises(BudgetExceeded):
        start(0.5, 2)
    assert client.sent == 1
    assert run_status(store, run_id).charged_usd == PAID
    assert run_status(store, run_id).status == "failed"
    assert not elsewhere.exists()


@pytest.mark.parametrize("estimate", [0.3, 0.1], ids=["refused", "billed-past-the-cap"])
def test_a_loop_that_swallows_the_stop_does_not_go_on(
    tmp_path: Path, backend: str, estimate: float
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-stop")
    wrote: list[int] = []
    with pytest.raises(BudgetExceeded):
        with keel.wrap(_Live(), spend_cap=0.2, store=store, run_id=run_id).as_run():
            with pytest.raises(BudgetExceeded):
                live_complete("hi", client=_Live(estimate))
            durable_tool(lambda: wrote.append(1), name="write")()
    assert wrote == []
    assert run_status(store, run_id).status == "failed"


@pytest.mark.parametrize("nested", [False, True], ids=["itself", "a-tool-it-calls"])
def test_a_priced_tool_in_a_loop_pays_for_its_live_complete_once(
    tmp_path: Path, backend: str, elsewhere: Path, nested: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-priced")
    client = _Live()

    def ask() -> str:
        return live_complete("hi", client=client)

    def paid() -> str:
        said = durable_tool(ask, name="inner")() if nested else ask()
        note_tool_cost(0.3)
        return said

    with keel.wrap(_Live(), spend_cap=1.0, store=store, run_id=run_id).as_run():
        durable_tool(paid, name="paid", cost=0.3)()
        ask()
    settled = [cost for _, status, cost in _charges(store, run_id) if status == "settled" and cost]
    assert settled == [PAID, PAID]
    assert [cost for _, _, cost in _charges(str(elsewhere), "live")] == [PAID]


def _in_a_pool(ask: Callable[[], str], store: str, run_id: str) -> str:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(ask).result()


def _in_a_model_step(work: Callable[[], str]) -> dict[str, Any]:
    return {"steps": [Step("go", prompt="Write.")], "model": lambda step: work()}


def _in_a_tool_step(work: Callable[[], str]) -> dict[str, Any]:
    step = Step("go", tool="work", system="mail")
    return {"steps": [step], "tools": [Tool("work", work)], "tool_allow": "mail"}


def _in_when(work: Callable[[], str]) -> dict[str, Any]:
    given = _in_a_tool_step(lambda: "done")
    return {**given, "steps": [replace(given["steps"][0], when=lambda: bool(work()))]}


@pytest.mark.parametrize("outer", [_in_a_tool_step, _in_when])
@pytest.mark.parametrize("way", [_direct, _tool, _async_tool, _pinned, _in_a_pool])
def test_a_loop_opened_inside_a_tool_or_a_when_pays_for_its_own_live_complete(
    tmp_path: Path,
    backend: str,
    elsewhere: Path,
    way: Callable[..., str],
    outer: Callable[..., dict[str, Any]],
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-inner")
    loop = f"{run_id}-loop"
    client = _Live()

    def ask() -> str:
        return live_complete("hi", client=client)

    def work() -> str:
        # The loop has room for one call, and the run around it for one of its own.
        with pytest.raises(BudgetExceeded):
            with keel.wrap(_Live(), spend_cap=0.5, store=store, run_id=loop).as_run():
                way(ask, store, loop)
                way(ask, store, loop)
        assert client.sent == 1
        ask()
        return ask()

    with pytest.raises(BudgetExceeded):
        run(name="t", goal="g", store=store, run_id=run_id, spend_cap=0.4, **outer(work))
    assert client.sent == 2
    assert run_status(store, loop).charged_usd == PAID
    assert run_status(store, run_id).charged_usd == PAID
    assert not elsewhere.exists()


@pytest.mark.parametrize("held", ["run", "tenant"])
@pytest.mark.parametrize(
    ("looped", "way"),
    [(True, way) for way in (_direct, _tool, _async_tool, _pinned, _in_a_pool)]
    + [(False, way) for way in (_direct, _pinned, _in_a_pool)],
)
def test_a_model_step_pays_for_every_live_complete_inside_it(
    tmp_path: Path, backend: str, elsewhere: Path, way: Callable[..., str], looped: bool, held: str
) -> None:
    # 0.4.2 charged them to the step too, so its run and its tenant keep the caps they had.
    store, run_id = store_case(tmp_path, backend, "beside-model-pays")
    SpendLedger(store).close()  # with a policy, a run does not create its store
    loop = f"{run_id}-loop"
    client = _Live()

    def work() -> str:
        def ask() -> None:
            for _ in range(3):
                way(lambda: live_complete("hi", client=client), store, loop)

        if looped:
            with keel.wrap(_Live(), spend_cap=5.0, store=store, run_id=loop).as_run():
                ask()
        else:
            ask()
        return "written"

    def start(cap: float) -> Any:
        low = held == "tenant"
        tenants = {"acme": cap if low else 9.0}
        policy = keel.Policy(tenant_caps=tenants, spend_cap=9.0, account_cap=9.0)
        return run(
            name="t",
            goal="g",
            store=store,
            run_id=run_id,
            spend_cap=5.0 if low else cap,
            tenant_id="acme",
            policy=policy,
            **_in_a_model_step(work),
        )

    with pytest.raises(BudgetExceeded):
        start(0.5)
    assert client.sent == 1
    assert run_status(store, run_id).charged_usd == PAID
    assert run_status(store, loop).charged_usd == 0
    assert not elsewhere.exists()


@pytest.mark.parametrize("way", [_direct, _in_a_pool])
def test_a_loop_in_a_model_step_that_a_start_before_left_half_done_gets_the_right_replies(
    tmp_path: Path, backend: str, elsewhere: Path, way: Callable[..., str]
) -> None:
    # The step pays for the loop's calls and keeps their replies with its own, whether the start
    # that made them had the loop or not.
    store, run_id = store_case(tmp_path, backend, "beside-numbers")
    loop = f"{run_id}-loop"
    asked: list[str] = []
    got: dict[str, str] = {}

    class Echo(FakeLLM):
        async def complete(self, request: Any) -> Completion:
            asked.append(str(request.messages[-1].content))
            return Completion(content=f"to {asked[-1]}", priced_usd=0.3, price_measured=True)

    client = Echo([], call_cost=0.3)

    def ask(question: str) -> str:
        got[question] = live_complete(question, client=client)
        return got[question]

    def start(looped: bool, dies: bool) -> Any:
        def work() -> str:
            ask("one")
            if looped:
                with keel.wrap(_Live(), spend_cap=5.0, store=store, run_id=loop).as_run():
                    way(lambda: ask("two"), store, loop)
            else:
                ask("two")
            ask("three")
            if dies:
                raise KeyboardInterrupt
            return ask("four")

        given = _in_a_model_step(work)
        return run(name="t", goal="g", store=store, run_id=run_id, spend_cap=5.0, **given)

    for first in (False, True):
        with pytest.raises(KeyboardInterrupt):
            start(first, True)
    got.clear()
    assert start(True, False).status == "done"
    assert got == {name: f"to {name}" for name in ("one", "two", "three", "four")}
    assert asked == ["one", "two", "three", "four"]
    assert run_status(store, run_id).charged_usd == pytest.approx(1.2)
    assert run_status(store, loop).charged_usd == 0


@pytest.mark.parametrize("way", [_direct, _tool, _pinned])
def test_a_loop_in_a_model_step_with_a_flat_price_is_charged_once(
    tmp_path: Path, backend: str, elsewhere: Path, way: Callable[..., str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-flat")
    loop = f"{run_id}-loop"

    def work() -> str:
        with keel.wrap(_Live(), spend_cap=5.0, store=store, run_id=loop).as_run():
            return way(lambda: live_complete("hi", client=_Live()), store, loop)

    given = _in_a_model_step(work)
    run(name="t", goal="g", store=store, run_id=run_id, spend_cap=5.0, call_cost=0.3, **given)
    assert run_status(store, run_id).charged_usd == PAID
    assert run_status(store, loop).charged_usd == 0


@pytest.mark.parametrize("inner", [_in_a_tool_step, _in_a_model_step, _in_when])
def test_a_run_started_inside_a_loop_inside_a_tool_pays_for_its_own_live_complete(
    tmp_path: Path, backend: str, elsewhere: Path, inner: Callable[..., dict[str, Any]]
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-deep")
    client = _Live()

    def ask() -> str:
        return live_complete("hi", client=client)

    def start(name: str, given: dict[str, Any]) -> None:
        run(name="t", goal="g", store=store, run_id=name, spend_cap=5.0, **given)

    def loop() -> str:
        with keel.wrap(_Live(), spend_cap=5.0, store=store, run_id=f"{run_id}-loop").as_run():
            start(f"{run_id}-deep", inner(ask))
            return ask()

    start(run_id, _in_a_tool_step(loop))
    assert run_status(store, f"{run_id}-deep").charged_usd == PAID
    assert run_status(store, f"{run_id}-loop").charged_usd == PAID
    assert run_status(store, run_id).charged_usd == 0
    assert not elsewhere.exists()


def test_a_loop_of_the_steps_own_run_is_held_to_the_cap_of_the_loop(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-own")
    client = _Live()

    def work() -> str:
        with keel.wrap(_Live(), spend_cap=0.2, store=store, run_id=run_id).as_run():
            return live_complete("hi", client=client)

    with pytest.raises(BudgetExceeded):
        run(name="t", goal="g", store=store, run_id=run_id, spend_cap=5.0, **_in_a_tool_step(work))
    assert client.sent == 0
    assert not elsewhere.exists()


def test_a_lone_tool_charges_a_run_that_has_a_cap_and_no_other(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-lone")
    client = _Live()

    def look(run_id: str) -> None:
        _pinned(lambda: live_complete("hi", client=client), store, run_id)

    with keel.wrap(_Live(), spend_cap=0.5, store=store, run_id=run_id).as_run():
        pass
    look(run_id)
    assert run_status(store, run_id).charged_usd == PAID
    with pytest.raises(BudgetExceeded):
        look(run_id)
    assert client.sent == 1 and not elsewhere.exists()
    # No cap: ``KEEL_SPEND_CAP`` is the only one there is, so it goes on holding the call.
    look(f"{run_id}-free")
    assert run_status(store, f"{run_id}-free").charged_usd == 0
    assert [cost for _, _, cost in _charges(str(elsewhere), "live")] == [PAID]


def test_the_tenant_cap_holds_a_live_complete_in_a_loop(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-tenant")
    policy = keel.Policy(tenant_caps={"acme": 0.2}, spend_cap=5.0, account_cap=9.0)
    wrapped = keel.wrap(
        _Live(), spend_cap=5.0, store=store, run_id=run_id, tenant_id="acme", policy=policy
    )
    client = _Live()
    with pytest.raises(BudgetExceeded, match="tenant"), wrapped.as_run():
        live_complete("hi", client=client)
    assert client.sent == 0


def test_a_live_complete_after_the_block_is_not_the_blocks(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-after")
    with keel.wrap(_Live(), spend_cap=1.0, store=store, run_id=run_id).as_run():
        inside = contextvars.copy_context()
    # A task or a worker that the block's code left behind still has the block in its context.
    inside.run(live_complete, "hi", client=_Live())
    assert run_status(store, run_id).charged_usd == 0
    assert elsewhere.exists()


def test_an_approval_that_waits_asks_the_model_again_at_each_start(
    tmp_path: Path, backend: str
) -> None:
    # The page says so: nothing about the question is stored before a person decided.
    store, run_id = store_case(tmp_path, backend, "beside-again")
    client = _Live()
    sent: list[int] = []
    tool = Tool(
        "send",
        lambda: sent.append(1) or {"sent": True},
        approval="ok",
        approval_when=lambda: bool(live_complete("risky?", client=client)),
    )

    def start() -> Any:
        return run(
            name="t",
            goal="g",
            steps=[Step("go", tool="send", system="mail")],
            tools=[tool],
            tool_allow="mail",
            store=store,
            run_id=run_id,
            spend_cap=2.0,
        )

    assert start().status == "waiting"
    assert start().status == "waiting"
    approve(store, run_id, "ok.send.go", by="dana", request=request_of(store, run_id, "ok.send.go"))
    assert start().status == "done"
    assert sent == [1]
    assert run_status(store, run_id).charged_usd == pytest.approx(0.3 * client.sent)


def test_the_steps_and_the_other_calls_of_a_loop_add_up_to_its_total(
    tmp_path: Path, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "beside-listed")
    look = durable_tool(lambda: live_complete("look", client=_Live()), name="look")
    with keel.wrap(_Live(), spend_cap=2.0, store=store, run_id=run_id).as_run() as model:
        asked = CompletionRequest([Message("user", "hi")], step="turn-0", request_hash="hi")
        asyncio.run(model.complete(asked))
        live_complete("safe?", client=_Live())
        look()
    report = run_report(store, run_id)
    tried = sum(one["charge_usd"] for step in report["steps"] for one in step["attempts"])
    assert [step["name"] for step in report["steps"]] == ["turn-0", "tool:look:0"]
    assert [call["charge_usd"] for call in report["other_calls"]] == [PAID, PAID]
    others = sum(call["charge_usd"] for call in report["other_calls"])
    assert tried + others == pytest.approx(report["spend"]["settled_usd"]) == pytest.approx(0.9)
    assert render_report(report).count("fake, charged $0.30.") == 2
    assert runs_main(["show", run_id, "--store", store]) == 0
    assert capsys.readouterr().out.count("  fake $0.30 at ") == 2


def test_the_run_page_lists_the_calls_beside_the_steps(tmp_path: Path) -> None:
    pytest.importorskip("jinja2")
    from tests.serve_support import _call, _served

    store = str(tmp_path / "page.sqlite")
    with keel.wrap(_Live(), spend_cap=2.0, store=store, run_id="r").as_run():
        live_complete("safe?", client=_Live())
    run(name="t", goal="g", steps=[Step("a")], model=_Live(), store=store, run_id="steps")
    with _served(Path(store)) as (_service, base):
        title = "Calls beside the steps"
        assert title in str(_call(base + "/ui/runs/r")[1])
        assert title not in str(_call(base + "/ui/runs/steps")[1])
    assert run_report(store, "steps")["other_calls"] == []
