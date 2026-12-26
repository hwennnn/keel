"""``live_complete`` made by a model's own client, such as a router's or a guard's, while the
call of that client is in flight. It is a call of its own: charged once, to the run the turn
belongs to, and held to its cap. It was charged to nobody."""

import asyncio
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support import store_case

import keel
from keel import Policy, Step, Tool, durable_tool, run, run_status
from keel.errors import BudgetExceeded, PolicyError
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion, CompletionRequest, Message
from keel.spend.ledger import SpendLedger
from keel.store.db import Store
from keel.wrappers import middleware
from keel.wrappers.middleware import wrap_model

pytestmark = pytest.mark.usefixtures("elsewhere")
QUESTION = CompletionRequest(messages=[Message(role="user", content="hi")])


class _Paid(FakeLLM):
    """Each reply costs $0.30 and is numbered."""

    def __init__(self, estimate: float = 0.3) -> None:
        super().__init__([], call_cost=estimate)
        self.sent = 0

    async def complete(self, request: Any) -> Completion:
        self.sent += 1
        return Completion(content=f"reply {self.sent}", priced_usd=0.3, price_measured=True)


class _Client:
    """A model client that does ``work`` before it answers. Its own part is free."""

    provider = "model"
    model = "gpt-4o-mini"

    def __init__(self, work: Callable[[], object], usage: int | None = 0) -> None:
        self.work = work
        self.usage = usage

    async def complete(self, request: Any) -> Completion:
        said = self.work()
        return Completion(content=str(said), input_tokens=self.usage, output_tokens=self.usage)


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "elsewhere.sqlite"
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(path))
    monkeypatch.setenv("KEEL_SPEND_CAP", "1.0")
    return path


def _charged(store: str, run_id: str, schema: str | None = None) -> list[float]:
    """What each call of the run that cost something was charged."""

    with SpendLedger(store, policy=None, schema=schema) as ledger:
        rows = ledger.rows(run_id)
    return [round(row.cost_usd, 6) for row in rows if row.status == "settled" and row.cost_usd]


def _asks(client: _Paid, times: int = 20) -> Callable[[], str]:
    """Asks ``times`` questions one after another and goes on past a refusal."""

    def work() -> str:
        for number in range(times):
            try:
                live_complete(f"question {number}", client=client)
            except BudgetExceeded:
                continue
        return "answered"

    return work


def _turn(model: Any) -> str:
    return str(asyncio.run(model.complete(QUESTION)).content)


def _block(client: Any, store: str, run_id: str) -> None:
    with keel.wrap(client, spend_cap=1.0, store=store, run_id=run_id).as_run() as model:
        _turn(model)


def _no_block(client: Any, store: str, run_id: str) -> None:
    with keel.wrap(client, spend_cap=1.0, store=store, run_id=run_id) as model:
        _turn(model)


def _model_step(client: Any, store: str, run_id: str) -> None:
    steps = [Step("go", prompt="Write.")]
    run(name="t", goal="g", store=store, run_id=run_id, spend_cap=1.0, steps=steps, model=client)


def _tool_in(client: Any, store: str, run_id: str) -> None:
    """A turn of a tool of the loop."""

    with keel.wrap(client, spend_cap=1.0, store=store, run_id=run_id).as_run() as model:
        durable_tool(lambda: _turn(model), name="look")()


def _in_another_loop(client: Any, store: str, run_id: str) -> None:
    """The turn of one run, made in the block of another."""

    with keel.wrap(_Paid(), spend_cap=9.0, store=store, run_id=f"{run_id}-around").as_run():
        _no_block(client, store, run_id)


def _in_a_tool_step(client: Any, store: str, run_id: str) -> None:
    """The turn of one run, made in the tool step of another."""

    tool = Tool("work", lambda: _no_block(client, store, run_id))
    run(
        name="t",
        goal="g",
        store=store,
        run_id=f"{run_id}-around",
        spend_cap=9.0,
        steps=[Step("go", tool="work", system="mail")],
        tools=[tool],
        tool_allow="mail",
    )


PLACES = [_block, _no_block, _model_step, _tool_in, _in_another_loop, _in_a_tool_step]


def _in_a_pool(work: Callable[[], str]) -> str:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(work).result()


@pytest.mark.parametrize("pooled", [False, True], ids=["its-own-thread", "a-pool"])
@pytest.mark.parametrize("place", PLACES)
def test_twenty_calls_inside_a_client_are_held_to_the_cap_of_the_turn(
    tmp_path: Path, backend: str, elsewhere: Path, place: Callable[..., None], pooled: bool
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-cap")
    paid = _Paid()
    work = _asks(paid)
    if pooled:
        # From the first tool step on, Keel gives a pool job the context it was submitted in.
        tool = Tool("work", lambda: "done")
        steps = [Step("go", tool="work", system="mail")]
        first = str(tmp_path / "first.sqlite")
        run(
            name="t",
            goal="g",
            store=first,
            run_id="first",
            steps=steps,
            tools=[tool],
            tool_allow="mail",
        )
    client = _Client((lambda: _in_a_pool(work)) if pooled else work)
    try:
        place(client, store, run_id)
    except BudgetExceeded:
        assert place is _tool_in or place is _block  # a block that was stopped says so
    assert paid.sent == 3
    assert _charged(store, run_id) == [0.3] * 3
    assert run_status(store, run_id).charged_usd == pytest.approx(0.9)
    assert _charged(store, f"{run_id}-around") == []
    assert not elsewhere.exists()


def test_a_refused_call_inside_a_client_stops_the_loop_until_the_cap_is_higher(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-stop")
    paid = _Paid()
    client = _Client(lambda: live_complete("hi", client=paid))

    def start(cap: float) -> str:
        with keel.wrap(client, spend_cap=cap, store=store, run_id=run_id).as_run() as model:
            return _turn(model)

    with pytest.raises(BudgetExceeded):
        start(0.2)
    assert paid.sent == 0
    assert run_status(store, run_id).status == "failed"
    assert start(0.5) == "reply 1"
    assert run_status(store, run_id).status == "done"
    assert 0.3 in _charged(store, run_id)
    assert not elsewhere.exists()


@pytest.mark.parametrize("held", ["account", "tenant"])
def test_the_account_and_the_tenant_cap_hold_a_call_inside_a_client(
    tmp_path: Path, backend: str, elsewhere: Path, held: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-caps")
    SpendLedger(store).close()  # with a policy, a wrapper does not create its store
    paid, tenant = _Paid(), f"acme-{uuid.uuid4().hex[:6]}"
    policy = Policy(
        spend_cap=9.0,
        account_cap=1.0 if held == "account" else 9.0,
        tenant_caps={tenant: 1.0 if held == "tenant" else 9.0},
    )
    model = keel.wrap(
        _Client(_asks(paid)),
        spend_cap=9.0,
        store=store,
        run_id=run_id,
        policy=policy,
        tenant_id=tenant,
    )
    with model:
        _turn(model)
    assert paid.sent == 3
    assert _charged(store, run_id) == [0.3] * 3


def test_a_model_step_that_starts_again_gets_the_reply_its_client_paid_for(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-again")
    paid = _Paid()
    dies = [True]

    def work() -> str:
        said = live_complete("safe?", client=paid)
        if dies.pop() if dies else False:
            raise ValueError(said)
        return said

    with pytest.raises(ValueError, match="reply 1"):
        _model_step(_Client(work), store, run_id)
    _model_step(_Client(work), store, run_id)
    assert paid.sent == 1
    assert _charged(store, run_id).count(0.3) == 1
    assert not elsewhere.exists()


def _own_loop(ask: Callable[[], str], store: str, run_id: str) -> str:
    with keel.wrap(_Paid(), spend_cap=1.0, store=store, run_id=run_id).as_run():
        return ask()


def _own_tool_step(ask: Callable[[], str], store: str, run_id: str) -> str:
    steps = [Step("go", tool="work", system="mail")]
    tools = [Tool("work", ask)]
    given: dict[str, Any] = {"steps": steps, "tools": tools, "tool_allow": "mail"}
    return str(run(name="t", goal="g", store=store, run_id=run_id, spend_cap=1.0, **given).status)


def _own_when(ask: Callable[[], str], store: str, run_id: str) -> str:
    steps = [Step("go", tool="work", system="mail", when=lambda: bool(ask()))]
    tools = [Tool("work", lambda: "done")]
    given: dict[str, Any] = {"steps": steps, "tools": tools, "tool_allow": "mail"}
    return str(run(name="t", goal="g", store=store, run_id=run_id, spend_cap=1.0, **given).status)


def _own_model_step(ask: Callable[[], str], store: str, run_id: str) -> str:
    steps = [Step("go", prompt="Write.")]
    model = {"model": lambda step: ask()}
    return str(
        run(name="t", goal="g", store=store, run_id=run_id, spend_cap=1.0, steps=steps, **model)
    )


@pytest.mark.parametrize("inner", [_own_loop, _own_tool_step, _own_when, _own_model_step])
def test_a_run_opened_inside_the_client_pays_for_its_own_live_complete(
    tmp_path: Path, backend: str, elsewhere: Path, inner: Callable[..., str]
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-inner")
    paid = _Paid()
    work = _asks(paid)
    _no_block(_Client(lambda: inner(work, store, f"{run_id}-in")), store, run_id)
    assert paid.sent == 3
    assert _charged(store, f"{run_id}-in") == [0.3] * 3
    assert _charged(store, run_id) == []


def test_a_priced_tool_inside_the_client_pays_for_its_live_complete_once(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-priced")
    paid = _Paid()
    look = durable_tool(lambda: live_complete("hi", client=paid), name="look", cost=0.3)
    _block(_Client(look), store, run_id)
    assert _charged(store, run_id) == [0.3]
    assert _charged(str(elsewhere), "live") == [0.3]


def test_a_priced_tool_inside_a_turn_of_a_priced_tool_pays_once_too(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-priced-twice")
    paid = _Paid()
    look = durable_tool(lambda: live_complete("hi", client=paid), name="look", cost=0.3)
    with keel.wrap(_Client(look), spend_cap=1.0, store=store, run_id=run_id).as_run() as model:
        durable_tool(lambda: _turn(model), name="outer", cost=0.1)()
    assert sorted(_charged(store, run_id)) == [0.1, 0.3]
    assert _charged(str(elsewhere), "live") == [0.3]


def test_a_live_complete_after_the_turn_is_not_the_turns(tmp_path: Path, elsewhere: Path) -> None:
    store, paid = str(tmp_path / "s.sqlite"), _Paid()

    async def loop() -> None:
        with keel.wrap(_Client(lambda: "x"), spend_cap=1.0, store=store, run_id="r") as model:
            await model.complete(QUESTION)
            live_complete("hi", client=paid)

    asyncio.run(loop())
    assert _charged(store, "r") == []
    assert _charged(str(elsewhere), "live") == [0.3]


def test_a_live_complete_inside_the_client_of_another_one_is_charged_beside_it(
    tmp_path: Path, elsewhere: Path
) -> None:
    paid = _Paid()
    live_complete("hi", client=_Client(_asks(paid)))
    assert paid.sent == 3
    assert _charged(str(elsewhere), "live") == [0.3] * 3


def test_a_wrapped_model_inside_a_wrapped_model_is_still_one_charge(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "client-twice")
    paid = _Paid()
    with keel.wrap(paid, spend_cap=1.0, store=store, run_id=run_id) as inner:
        with keel.wrap(inner, spend_cap=1.0, store=store, run_id=run_id) as outer:
            _turn(outer)
    assert paid.sent == 1
    assert _charged(store, run_id) == [0.3]


def test_a_client_that_reports_no_usage_is_charged_its_estimate_and_its_calls(
    tmp_path: Path, backend: str
) -> None:
    # Keel cannot tell a client that only passes a reply on from one that called a model of its
    # own as well, so it counts both. Zeros say that the client's own part cost nothing.
    store, run_id = store_case(tmp_path, backend, "client-usage")
    paid = _Paid()

    def ask() -> str:
        return live_complete("hi", client=paid)

    _no_block(_Client(ask, usage=None), store, run_id)
    estimate, call = sorted(_charged(store, run_id))
    assert 0 < estimate < call == 0.3
    _no_block(_Client(ask, usage=0), store, f"{run_id}-zero")
    assert _charged(store, f"{run_id}-zero") == [0.3]


@pytest.mark.parametrize(("tokens", "own"), [(0, 0.005004), (1, 0.000006)])
def test_an_sdk_reply_that_only_passes_on_reports_one_token_and_not_zero(
    tmp_path: Path, backend: str, tokens: int, own: float
) -> None:
    # Zeros in an SDK's reply are taken for a wrong count, so the turn settles at its estimate.
    store, run_id = store_case(tmp_path, backend, "client-sdk")
    paid = _Paid()

    def create(**asked: Any) -> SimpleNamespace:
        said = live_complete("hi", client=paid)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=said)],
            model=asked["model"],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=tokens, output_tokens=tokens),
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    with keel.wrap_messages(client, spend_cap=1.0, store=store, run_id=run_id) as model:
        asked: Any = [{"role": "user", "content": "hi"}]
        model.messages.create(model="claude-haiku-4-5", max_tokens=1000, messages=asked)
    assert sorted(_charged(store, run_id)) == [pytest.approx(own), 0.3]


def test_a_retry_of_the_client_pays_for_each_call_it_makes(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "client-retry")
    paid = _Paid()
    fails = [True]

    def work() -> str:
        said = live_complete("hi", client=paid)
        if fails.pop() if fails else False:
            raise ConnectionRefusedError("the client's own call was not sent")
        return said

    _no_block(_Client(work), store, run_id)
    assert paid.sent == 2
    assert _charged(store, run_id).count(0.3) == 2


def test_the_call_goes_where_the_turns_spend_goes(tmp_path: Path, elsewhere: Path) -> None:
    store, second = str(tmp_path / "s.sqlite"), str(tmp_path / "spend.sqlite")
    for path in (store, second):
        SpendLedger(path).close()
        Store(path, policy=None).close()
    paid = _Paid()
    policy = Policy(spend_cap=1.0, ledger=second)
    with keel.wrap(
        _Client(_asks(paid)), spend_cap=1.0, store=store, run_id="r", policy=policy
    ) as model:
        _turn(model)
    assert paid.sent == 3
    assert _charged(second, "r") == [0.3] * 3
    assert _charged(store, "r") == []
    with SpendLedger(second) as ledger:
        paid = _Paid()
        layers = [middleware.cap(1.0), middleware.retry()]
        client = _Client(_asks(paid))
        with wrap_model(client, middleware=layers, store=ledger, run_id="given") as model:
            _turn(model)
    assert paid.sent == 3
    assert _charged(second, "given") == [0.3] * 3


def test_a_turn_in_a_named_schema_pays_there(
    layout: tuple[str, str | None], elsewhere: Path
) -> None:
    (store, schema), run_id = layout, f"client-schema-{uuid.uuid4().hex[:8]}"
    SpendLedger(store, policy=None, schema=schema).close()
    Store(store, policy=None, schema=schema).close()
    paid = _Paid()
    client = _Client(_asks(paid))
    with keel.wrap(client, spend_cap=1.0, store=store, run_id=run_id, schema=schema) as model:
        _turn(model)
    assert paid.sent == 3
    assert _charged(store, run_id, schema) == [0.3] * 3
    assert schema is None or _charged(store, run_id) == []
    # One that costs more than was held for it stops the client too.
    client = _Client(lambda: live_complete("hi", client=_Paid(estimate=0.01)))
    with keel.wrap(
        client, spend_cap=0.2, store=store, run_id=f"{run_id}-2", schema=schema
    ) as model:
        with pytest.raises(BudgetExceeded, match="exceeds the cap"):
            _turn(model)
    assert not elsewhere.exists()


def test_a_call_inside_a_client_is_charged_to_the_ledger_in_memory_of_its_wrapper() -> None:
    """It was sent and paid, charged to a second, empty ledger, and raised ``UnknownStore``."""

    paid = _Paid()
    asks = _Client(lambda: live_complete("safe?", client=paid))
    ledger = SpendLedger(":memory:")
    try:
        layers = [middleware.cap(0.7)]
        with wrap_model(asks, middleware=layers, store=ledger, run_id="r") as wrapped:
            assert asyncio.run(wrapped.complete(QUESTION)).content == "reply 1"
            assert ledger.total("r") == pytest.approx(0.3)
            asyncio.run(wrapped.complete(QUESTION))
            with pytest.raises(BudgetExceeded):
                asyncio.run(wrapped.complete(QUESTION))
        assert paid.sent == 2 and ledger.total("r") == pytest.approx(0.6)
    finally:
        ledger.close()


def test_a_call_inside_a_client_is_charged_with_the_store_in_memory() -> None:
    """``store=":memory:"`` names no ledger that a second open would find."""

    paid = _Paid()
    asks = _Client(lambda: live_complete("safe?", client=paid))
    with wrap_model(
        asks, middleware=[middleware.cap(0.4)], store=":memory:", run_id="r"
    ) as wrapped:
        assert asyncio.run(wrapped.complete(QUESTION)).content == "reply 1"
        with pytest.raises(BudgetExceeded):
            asyncio.run(wrapped.complete(QUESTION))
    assert paid.sent == 1


def test_live_complete_refuses_a_ledger_in_memory_before_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KEEL_LEDGER_PATH", ":memory:")
    paid = _Paid()
    with pytest.raises(PolicyError, match="KEEL_LEDGER_PATH cannot be :memory:"):
        live_complete("hi", client=paid)
    assert paid.sent == 0
