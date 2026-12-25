"""An approval covers what an argument's type keeps out of its own output."""

from __future__ import annotations

import contextlib
import datetime as dt
import functools
import html
import json
import sqlite3
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, ClassVar

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PrivateAttr,
    RootModel,
    SecretStr,
    TypeAdapter,
    computed_field,
    field_serializer,
    model_serializer,
)
from pydantic.dataclasses import dataclass as checked_dataclass
from pydantic.v1 import BaseModel as OldModel
from pydantic.v1 import Field as OldField
from typing_extensions import TypeAliasType, TypedDict

from keel import (
    FakeMessages,
    RunSuspended,
    Step,
    Tool,
    approve,
    durable_tool,
    pending_approvals,
    run,
    wait_for_approval,
    wrap_messages,
)
from keel.ops.approval import ApprovedForOtherArguments, hidden_note, tool_call_asked
from keel.ops.cli import main
from keel.runtime.arguments import arguments_digest, bound_arguments, digest
from keel.runtime.covered import HIDDEN, PARTLY, look, seal, whole
from keel.runtime.keys import wait_key
from keel.serve.app import Service
from keel.store.db import Store


class To(BaseModel):
    to: str


class Pay(To):
    amount: int


class Card(BaseModel):
    to: str
    cvv: str = Field(exclude=True)


class Order(BaseModel):
    pay: To
    more: list[To] = []
    by_name: dict[str, To] = {}


class Open(BaseModel):
    model_config = ConfigDict(extra="allow")
    to: str


class Masked(BaseModel):
    card: str

    @field_serializer("card")
    def _stars(self, card: str) -> str:
        return "****"


class Narrowed(BaseModel):
    pay: Annotated[To, PlainSerializer(lambda pay: {"to": pay.to})]


class Whole(BaseModel):
    to: str
    amount: int

    @model_serializer
    def _text(self) -> str:
        return self.to


class Popped(BaseModel):
    pay: Pay

    def model_dump(self, **options: Any) -> dict[str, Any]:  # type: ignore[override]
        dumped = super().model_dump(**options)
        dumped["pay"].pop("amount")
        return dumped


class Key(BaseModel):
    to: str
    key: SecretStr = Field(exclude=True)


class Shown(BaseModel):
    to: str
    key: SecretStr


class OldCard(OldModel):
    to: str
    cvv: str = OldField(exclude=True)


class Many(RootModel[list[To]]):
    pass


@dataclass
class Box:
    pay: Order
    note: str = field(default="", repr=False, compare=False)


@checked_dataclass
class Paid:
    to: str
    cvv: int = Field(exclude=True)


@checked_dataclass
class Starred:
    to: str
    cvv: int

    @field_serializer("cvv")
    def _stars(self, cvv: int) -> str:
        return "***"


@checked_dataclass
class Skips:
    to: str
    cvv: int = Field(exclude_if=lambda cvv: cvv > 0)


class Keyed(BaseModel):
    by_card: dict[
        Annotated[str, PlainSerializer(lambda key: key if key[0] == "[" else "****")], Card
    ]


class Text(BaseModel):
    body: dict[str, Any]

    @field_serializer("body")
    def _body(self, body: dict[str, Any]) -> object:
        return body["text"]


class Row(TypedDict):
    to: To
    cvv: Annotated[int, Field(exclude=True)]


class Rows(BaseModel):
    paid: Paid | None = None
    row: Row | None = None


Named = TypeAliasType("Named", Annotated[To, PlainSerializer(lambda pay: {"to": pay.to})])


class Aliased(BaseModel):
    one: Named
    two: Named


class Charge(BaseModel):
    amount: int = 5


class Refund(BaseModel):
    amount: int = 5


class Same(Charge):
    pass


class Act(BaseModel):
    one: Charge | Refund | None = None
    any: Any = None
    many: list[Charge] = []


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)
    to: str
    cvv: int = Field(exclude=True)


class Empty(BaseModel):
    to: str = "bob"
    pin: Any = Field(default=None, exclude=True)


# Each makes the same visible call twice with one hidden value changed, and names it.
HIDDEN_CASES = [
    pytest.param(lambda n: Card(to="bob", cvv=str(n)), "p.cvv", id="exclude"),
    pytest.param(lambda n: Order(pay=Pay(to="bob", amount=n)), "p.pay.amount", id="subclass"),
    pytest.param(
        lambda n: Order(pay=To(to="a"), more=[Pay(to="bob", amount=n)]),
        "p.more[0].amount",
        id="subclass-in-list",
    ),
    pytest.param(
        lambda n: Order(pay=To(to="a"), by_name={"x": Pay(to="bob", amount=n)}),
        "p.by_name, key 1.amount",
        id="subclass-in-dict",
    ),
    pytest.param(lambda n: Many([Pay(to="bob", amount=n)]), "p.root[0].amount", id="root-model"),
    pytest.param(
        lambda n: Box(Order(pay=Pay(to="bob", amount=n))), "p.pay.pay.amount", id="in-a-dataclass"
    ),
    pytest.param(
        lambda n: {"list": [Card(to="bob", cvv=str(n))]}, "p, key 1[0].cvv", id="exclude-in-json"
    ),
    pytest.param(
        lambda n: Open(to="bob", card=Card(to="x", cvv=str(n))), "p, extra 1.cvv", id="in-an-extra"
    ),
    pytest.param(lambda n: Masked(card=str(n)), "p.card", id="field-serializer"),
    pytest.param(
        lambda n: Narrowed(pay=Pay(to="bob", amount=n)), "p.pay.amount", id="annotated-serializer"
    ),
    pytest.param(lambda n: Whole(to="bob", amount=n), "p", id="model-serializer"),
    pytest.param(lambda n: Popped(pay=Pay(to="bob", amount=n)), "p.pay.amount", id="own-dump"),
    pytest.param(lambda n: Key(to="bob", key=str(n)), "p.key", id="excluded-secret"),
    pytest.param(lambda n: OldCard(to="bob", cvv=str(n)), "p.cvv", id="pydantic-v1"),
    pytest.param(lambda n: Paid("bob", n), "p.cvv", id="pydantic-dataclass"),
    pytest.param(lambda n: Rows(paid=Paid("bob", n)), "p.paid.cvv", id="dataclass-in-a-model"),
    pytest.param(lambda n: Rows(row={"to": To(to="bob"), "cvv": n}), "p.row.cvv", id="typed-dict"),
    pytest.param(
        lambda n: Aliased(one=Pay(to="a", amount=n), two=To(to="b")), "p.one.amount", id="alias"
    ),
    pytest.param(lambda n: {Frozen(to="bob", cvv=n)}, "p item.cvv", id="in-a-set"),
    pytest.param(lambda n: Starred("bob", n), "p.cvv", id="dataclass-serializer"),
    pytest.param(lambda n: Skips("bob", n), "p.cvv", id="dataclass-exclude-if"),
    pytest.param(
        lambda n: Keyed(by_card={str(n): Card(to="b", cvv="1")}), "p.by_card, key 1", id="dict-key"
    ),
    pytest.param(
        lambda n: Text(body={"$type": "x", "text": "hi", "n": n}), "p.body", id="fake-type"
    ),
    pytest.param(lambda n: {Frozen(to="bob", cvv=n): 1}, "p, key 1 itself.cvv", id="in-a-dict-key"),
]


def _run(store: str, call: Callable[[], object]) -> object:
    with wrap_messages(FakeMessages([]), spend_cap=5, store=store, run_id="r"):
        return call()


def _approve(store: str) -> None:
    (asked,) = pending_approvals(store, "r")
    approve(store, "r", asked["step"], by="sam", request=asked["request"])


@pytest.mark.parametrize(("make", "name"), HIDDEN_CASES)
def test_an_approval_holds_for_a_value_its_type_hides(
    tmp_path: Path, make: Callable[[int], Any], name: str
) -> None:
    store, paid = str(tmp_path / "s.sqlite"), []
    tool = durable_tool(lambda p: paid.append(p) or "ok", name="pay", approval="review")

    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(make(1234501)))
    (asked,) = pending_approvals(store, "r")
    assert HIDDEN in json.dumps(asked["arguments"]) and asked["hidden"] == [name]
    with contextlib.closing(sqlite3.connect(store)) as db:
        assert "1234501" not in "\n".join(db.iterdump())

    _approve(store)
    with pytest.raises(ApprovedForOtherArguments) as other:
        _run(store, lambda: tool(make(9999)))
    assert other.value.hidden == (name,) and f"a hidden value changed: {name}." in str(other.value)
    assert "start a new run" in str(other.value) and "1234501" not in str(other.value)
    assert paid == []
    _run(store, lambda: tool(make(1234501)))
    assert paid == [make(1234501)]


def test_a_changed_value_the_approver_saw_is_not_blamed_on_a_hidden_one(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(lambda p: "ok", name="pay", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(Card(to="bob", cvv="1")))
    with contextlib.closing(sqlite3.connect(store)) as db:
        (kept,) = db.execute(
            "SELECT result FROM idempotency WHERE key = ?", (wait_key("r", "review.pay.0", 0),)
        )
    # The older hash is for the next check alone, and is not stored.
    assert set(json.loads(kept[0])["call"]) == {"tool", "arguments", "hidden"}
    with pytest.raises(ApprovedForOtherArguments) as other:
        _run(store, lambda: tool(Card(to="eve", cvv="2")))
    assert other.value.hidden == ()


@pytest.mark.parametrize("first", [None, 0, "", False, []])
def test_an_empty_hidden_value_is_named_and_covered_too(tmp_path: Path, first: object) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(lambda p: "ok", name="pay", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(Empty(pin=first)))
    (asked,) = pending_approvals(store, "r")
    assert asked["arguments"]["p"]["fields"] == {"to": "bob", "pin": HIDDEN}
    _approve(store)
    with pytest.raises(ApprovedForOtherArguments):
        _run(store, lambda: tool(Empty(pin=1)))


@pytest.mark.parametrize(
    ("first", "then", "shown"),
    [
        (Act(one=Charge()), Act(one=Refund()), "Charge"),
        (Act(any=Charge()), Act(any=Refund()), "Charge"),
        (Act(any=Charge()), Act(any={"amount": 5}), "Charge"),
        (Act(many=[Same()]), Act(many=[Charge()]), "Same"),
    ],
    ids=["union", "any", "model-or-dict", "subclass"],
)
def test_a_class_the_field_does_not_name_is_shown_and_covered(
    tmp_path: Path, first: Act, then: Act, shown: str
) -> None:
    store, ran = str(tmp_path / "s.sqlite"), []
    tool = durable_tool(lambda p: ran.append(p) or "ok", name="act", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(first))
    (asked,) = pending_approvals(store, "r")
    assert shown in json.dumps(asked["arguments"]["p"]["fields"])
    _approve(store)
    with pytest.raises(ApprovedForOtherArguments):
        _run(store, lambda: tool(then))
    assert ran == []


def test_each_hidden_value_is_covered_at_its_own_place_in_any_order() -> None:
    def form(*items: tuple[str, int]) -> object:
        return whole({Frozen(to=to, cvv=cvv) for to, cvv in items}, "p")

    many = [(f"to-{n}", n) for n in range(20)]
    assert form(*many) == form(*reversed(many))
    assert form(("a", 1), ("b", 2)) != form(("a", 2), ("b", 1))
    one, two = Card(to="a", cvv="1"), Card(to="b", cvv="2")
    assert digest(whole({"x": one, "y": two}, "p")) == digest(whole({"y": two, "x": one}, "p"))


def test_a_changed_hidden_value_does_not_stop_a_call_that_needs_no_approval_or_has_finished(
    tmp_path: Path,
) -> None:
    store, ran = str(tmp_path / "s.sqlite"), []
    plain = durable_tool(lambda p: ran.append(p) or "ok", name="plain")
    asks = durable_tool(lambda p: ran.append(p) or "ok", name="asks", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: (plain(Key(to="a", key="1")), asks(Key(to="a", key="1"))))
    _approve(store)
    _run(store, lambda: (plain(Key(to="a", key="2")), asks(Key(to="a", key="1"))))
    # Both are finished: a rotated token replays them.
    _run(store, lambda: (plain(Key(to="a", key="3")), asks(Key(to="a", key="3"))))
    assert len(ran) == 2


class Client:
    pass


class Send(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    to: str
    client: Any = Field(exclude=True)


def test_a_hidden_value_with_no_exact_form_is_refused_by_its_name_only(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    asks = durable_tool(lambda p: "ok", name="asks", approval="review")
    with pytest.raises(TypeError, match=r"argument p\.client is a .*Client") as refused:
        _run(store, lambda: asks(Send(to="a", client={"pin-1234": Client()})))
    assert "1234" not in str(refused.value)


class Money:
    def __init__(self, currency: str, amount: int) -> None:
        self.currency, self.amount = currency, amount

    def __eq__(self, other: object) -> Any:
        raise ValueError("compares as an array does")

    __hash__ = None  # type: ignore[assignment]


class Price(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    money: Any

    @field_serializer("money")
    def _money(self, money: Any) -> object:
        return [one.currency for one in money] if isinstance(money, list) else money.currency


def test_a_class_only_a_serializer_can_write_says_how_far_the_approval_goes(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    asks = durable_tool(lambda p: "ok", name="asks", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: asks([Price(money=Money("USD", 5)), Price(money=[Money("USD", 5)])]))
    (asked,) = pending_approvals(store, "r")
    marked = {"$shown": "USD", "$note": PARTLY}
    assert [one["fields"]["money"] for one in asked["arguments"]["p"]] == [marked, [marked]]
    assert (asked["hidden"], asked["partly"]) == ([], ["p[0].money", "p[1].money[0]"])


class Tree(BaseModel):
    inside: list[Tree] = []


class Chain(BaseModel):
    inside: Chain | None = None
    pin: int = Field(default=1, exclude=True)


def test_nested_models_are_as_deep_as_before_and_cost_no_more_with_each_level(
    tmp_path: Path,
) -> None:
    tree, chain = Tree(), Chain()
    for _ in range(14):
        tree = Tree(inside=[tree])
    for _ in range(29):
        chain = Chain(inside=chain)
    began = time.monotonic()
    asked = tool_call_asked(lambda p, q: None, (tree, chain), {}, "t", injected=(), secrets=[])
    assert time.monotonic() - began < 5
    assert len(asked["hidden"]) == 30 and len(json.dumps(asked)) < 20_000


class Rich(BaseModel):
    model_config = ConfigDict(extra="allow")
    to: str
    amount: int = Field(alias="amountUsd")
    cvv: str = Field(default="", alias="cardCvv", exclude=True)


@pytest.mark.parametrize("name", ["amount", "cvv"])
@pytest.mark.parametrize(
    "make", [lambda one: one, lambda one: {"list": [one]}, lambda one: Send(to="a", client=one)]
)
def test_an_extra_field_cannot_stand_in_for_a_real_one(name: str, make: Any) -> None:
    given = {"to": "bob", "amountUsd": 9999, "cardCvv": "1", name: "5"}
    with pytest.raises(TypeError, match=f"extra field '{name}' beside its own"):
        _asked(make(Rich.model_validate(given)))
    assert _asked(Rich.model_validate({"to": "bob", "amountUsd": 1, "note": "x"}))["hidden"]


@checked_dataclass(config=ConfigDict(extra="allow"))
class OpenCard:
    to: str


class Labelled(BaseModel):
    model_config = ConfigDict(extra="allow")
    kind: str = Field(default="", serialization_alias="type")


class Cents(Labelled):
    LIMIT: ClassVar[int] = 9999
    cents: int
    _spent: int = PrivateAttr(default=0)

    @property
    def amount(self) -> float:
        return self.cents / 100

    @functools.cached_property
    def total(self) -> float:
        return self.cents / 100

    def pay(self) -> int:
        return self.cents


class CentsToo(Cents):
    pass


@pytest.mark.parametrize("name", ["amount", "total", "LIMIT", "pay", "_spent", "type"])
@pytest.mark.parametrize("kind", [Cents, CentsToo])
@pytest.mark.parametrize("make", [lambda one: one, lambda one: Send(to="a", client=[one])])
def test_an_extra_field_cannot_stand_in_for_what_the_class_defines(
    name: str, kind: Any, make: Any
) -> None:
    with pytest.raises(TypeError, match=f"extra field '{name}' beside its own"):
        _asked(make(kind.model_validate({"cents": 999900, name: 5})))


def test_an_extra_field_named_like_a_method_of_pydantic_is_shown() -> None:
    honest = {"copy": 1, "json": "x", "schema": {"a": 2}, "note": "hi"}
    asked = _asked(CentsToo.model_validate({"cents": 1, **honest}))
    assert honest.items() <= asked["arguments"]["p"]["fields"].items()
    assert "hidden" not in asked


def test_an_extra_field_of_a_pydantic_dataclass_is_named_and_covered() -> None:
    def ask(note: object) -> dict[str, Any]:
        return _asked(TypeAdapter(OpenCard).validate_python({"to": "bob", "note": note}))

    assert ask(1)["hidden"] == ["p, extra 1"]
    assert "note" not in json.dumps(ask(1)["arguments"])
    assert ask(1)["args_hash"] == ask(1)["args_hash"] != ask(2)["args_hash"]


def test_no_two_hidden_values_of_a_call_share_a_hash() -> None:
    """Each value is hashed once, by its id, so it must stay alive while the call is read."""

    class Fresh:
        def __init__(self, n: int) -> None:
            self.n = n

        def get_secret_value(self) -> list[int]:
            return [self.n]  # a new list each time, freed right after

    done: dict[int, tuple[object, Any]] = {}
    forms = [whole(Fresh(n), "p", done, strict=True) for n in range(400)]
    assert len({json.dumps(form) for form in forms}) == 400


def _asked(value: object) -> dict[str, Any]:
    return tool_call_asked(lambda p: None, (value,), {}, "t", injected=(), secrets=[])


def test_a_parameter_named_like_a_secret_is_asked_for_and_not_stored() -> None:
    def pay(password: Send) -> None:
        """Never called."""

    card = Send(to="a", client=[1])
    asked = tool_call_asked(pay, (card,), {}, "t", injected=(), secrets=["password"])
    assert asked["hidden"] == ["[redacted].client"]
    assert "password" not in json.dumps(asked)


def test_a_place_never_holds_the_text_of_a_key() -> None:
    key = Frozen(to="bob", cvv=1234501)
    for client in ({key: Send(to="a", client=Client())}, {key: Client()}):
        with pytest.raises(TypeError) as refused:
            _asked(client)
        assert "p, key 1" in str(refused.value) and "1234501" not in str(refused.value)
    # A dict that has the label already keeps its own entry.
    held = _asked(Keyed(by_card={"1234501": Card(to="b", cvv="1")}))["arguments"]["p"]["fields"]
    assert held["by_card"] == {"****": {"to": "b"}, "[key 1]": HIDDEN}
    two = Keyed(by_card={"12": Card(to="b", cvv="1"), "[key 1]": Card(to="c", cvv="1")})
    held = _asked(two)["arguments"]["p"]["fields"]["by_card"]
    assert held["[[key 1]]"] == HIDDEN and held["[key 1]"]["to"] == "c"


def _page(store: str) -> str:
    service = Service(store, tasks={})
    _host, port = service.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ui/runs/r", timeout=20) as page:
            return html.unescape(page.read().decode())
    finally:
        service.stop()


def test_every_view_names_the_marks_that_are_real(tmp_path: Path, capsys: Any) -> None:
    store = str(tmp_path / "s.sqlite")
    tool = durable_tool(lambda p, note: "ok", name="pay", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: tool([Card(to="bob", cvv="1"), Price(money=Money("USD", 5))], HIDDEN))
    (asked,) = pending_approvals(store, "r")
    assert asked["arguments"]["note"] == HIDDEN  # only text, so it is not in the list
    said = (
        "Hidden by its type: 1 value (p[0].cvv). A decision covers it. Shown only in part: "
        "1 value (p[1].money). A decision does not cover the rest of it."
    )
    assert hidden_note(asked) == said
    assert main(["show", "r", "--store", store]) == 0
    assert said in capsys.readouterr().out
    # The waiting banner, the approval panel and the request's Input tab.
    page = _page(store)
    assert page.count(said) == 3 and page.index(said) < page.index("Call: <code>pay")
    many = hidden_note({"hidden": [f"p[{n}]" for n in range(30)]})
    assert many is not None and "30 values" in many and "p[19]; and 10 more" in many


def test_a_hidden_value_with_a_shared_part_or_half_a_character_is_covered() -> None:
    shared: list[Any] = [1]
    for _ in range(40):
        shared = [shared, shared]
    began = time.monotonic()
    first = _asked(Send(to="a", client=shared))["args_hash"]
    assert time.monotonic() - began < 5
    assert first != _asked(Send(to="a", client=[shared]))["args_hash"]
    assert _asked(Send(to="a", client="\udc80"))["args_hash"].startswith("v1:")


def test_a_hidden_shared_part_in_a_default_is_read_once() -> None:
    shared: list[Any] = [1]
    for _ in range(40):
        shared = [shared, shared]

    def pay(to: str, by: Send = Send(to="a", client=shared)) -> None:  # noqa: B008
        """Never called."""

    began = time.monotonic()
    tool_call_asked(pay, ("bob",), {}, "t", injected=(), secrets=[])
    assert time.monotonic() - began < 5


def test_a_hidden_cycle_is_refused(tmp_path: Path) -> None:
    loop: list[Any] = []
    loop += [loop, loop]
    with pytest.raises(TypeError, match=r"p\.client"):
        tool_call_asked(
            lambda p: None, (Send(to="a", client=loop),), {}, "t", injected=(), secrets=[]
        )


def test_the_stored_hash_says_how_it_was_made() -> None:
    # Kept as it is by every release: a change makes each waiting approval ask again.
    made = "79a99b95cbecc39c85141b0fc5734f15687efbb36e57be840b00379e905bdd0a"
    assert seal({"a": 1}) == f"v1:pbkdf2-sha256:200000:{made}"


def test_a_hidden_value_in_a_default_in_shows_and_beside_reads_is_covered(tmp_path: Path) -> None:
    store, ran = str(tmp_path / "s.sqlite"), []

    def default(cvv: str) -> Any:
        def pay(to: str, card: Card = Card(to="x", cvv=cvv)) -> str:  # noqa: B008
            ran.append(cvv)
            return "ok"

        return durable_tool(pay, name="pay", approval="review")

    for cvv in ("1", "2"):  # another default is asked again, as any default is
        with pytest.raises(RunSuspended):
            _run(store, lambda cvv=cvv: default(cvv)("bob"))
        _approve(store)
    with pytest.raises(RunSuspended):
        _run(store, lambda: default("3")("bob"))
    assert ran == []

    shown = str(tmp_path / "shows.sqlite")
    for cvv in ("1", "2"):
        with pytest.raises(RunSuspended):
            _run(shown, lambda cvv=cvv: wait_for_approval("ok", shows={"c": Card(to="x", cvv=cvv)}))
        (asked,) = pending_approvals(shown, "r")
        assert asked["shows"] == {
            "c": {"$type": "test_hidden_fields.Card", "fields": {"to": "x", "cvv": HIDDEN}}
        }
        _approve(shown)

    def steps(cvv: str) -> Any:
        return run(
            name="t",
            goal="g",
            steps=[
                Step("plan"),
                Step("pay", tool="pay", system="bank", args={"card": Card(to="x", cvv=cvv)}),
            ],
            tools=[Tool("pay", lambda card, prior: ran.append(cvv), approval="review")],
            model=lambda step: "text",
            store=str(tmp_path / "steps.sqlite"),
            run_id="r",
            tool_allow={"bank"},
        )

    assert steps("1").status == "waiting"
    _approve(str(tmp_path / "steps.sqlite"))
    with pytest.raises(ApprovedForOtherArguments, match="card.cvv"):
        steps("2")
    assert ran == []


def test_a_request_an_earlier_version_asked_is_asked_again_with_the_hidden_value_named(
    tmp_path: Path,
) -> None:
    """What 0.4.0 stored for the call, approved: the hashes of what the model writes out."""

    store, ran = str(tmp_path / "s.sqlite"), []
    tool = durable_tool(lambda p: ran.append(p) or "ok", name="pay", approval="review")
    card = Card(to="bob", cvv="1")
    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(card))
    bound = bound_arguments(lambda p: None, (card,), {})
    plain = {"$type": "test_hidden_fields.Card", "fields": {"to": "bob"}}
    key = wait_key("r", "review.pay.0", 0)
    with Store(store, policy=None) as db, db.transaction() as conn:
        row = conn.execute("SELECT result FROM idempotency WHERE key = ?", (key,)).fetchone()
        body = json.loads(row["result"])
        body["call"]["arguments"] = {"p": plain}
        body["call_hash"] = digest({"approval": {"p": plain}})
        body["given_hash"] = arguments_digest(bound, (card,), {})
        conn.execute("UPDATE idempotency SET result = ? WHERE key = ?", (json.dumps(body), key))
    _approve(store)
    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(card))
    assert ran == [] and HIDDEN in json.dumps(pending_approvals(store, "r")[0]["arguments"])
    _approve(store)
    _run(store, lambda: tool(card))
    assert ran == [card]


class Priced(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    to: str = Field(serialization_alias="recipient")
    price: Decimal
    when: dt.date

    @field_serializer("price")
    def _price(self, price: Decimal) -> str:
        return str(price)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> int:
        return 3


@dataclass
class Plain:
    a: int
    b: str = field(default="z", repr=False)


# The approval's hash and the hash of the passed arguments, as 0.4.0 stored them.
UNCHANGED = [
    (
        {"to": "sam", "n": [1, 2.5, None, True]},
        (
            "c0a7881b260442778035214ed6f4fcea841312fdedc15805d1e65b0799759f81",
            "350c8a5c76228006d71475d1daf5915826801c2617dcf6deb045a8cc1fa05ee3",
        ),
    ),
    (
        Plain(1),
        (
            "ef181cdbad43ae53f39b3608c7b5aded0710b19ff3947e8d87e600c5c18388e3",
            "4588b828c29c6e5af31de3bee95acedfa78980be4e89327f8629ba6d93941594",
        ),
    ),
    (
        Order(pay=To(to="bob"), more=[To(to="x")]),
        (
            "c7fa29370b0b23af2c14e6a02d3f1594c4fd0b28ab389ac61beda6c21b5255b7",
            "acbb2c569f24b5cc160a8caf533f0699bf931d19a68834e9c76e20432b382809",
        ),
    ),
    (
        Open(to="bob", amount=5),
        (
            "a3a675ec4112f66989fddefdc94b6a9f6cba1b06634f6bc600f8ade907a7ea03",
            "13a1551427f53fb07d9a66b1e6e26c996a5d1859467fd6aff7c81a8a0bb276d6",
        ),
    ),
    (
        Priced(to="bob", price=Decimal("1.50"), when=dt.date(2026, 1, 2)),
        (
            "51444985b42ceab953a6fe46ebd0a9daca22be3559602c38c98a92ddcfaef704",
            "d54d80f54875398dd6dcd4b3d91ec3aaaa404b1a987172bc6c27f9740892673f",
        ),
    ),
    (
        Many([To(to="bob")]),
        (
            "2658d8d072484eed0b6402a8866b8d704df431cff881495685b33db4c26a77ae",
            "80cc47ec470a1e02bd12c9880208a20314af670f1ceb0793f93639d20dcf4cdb",
        ),
    ),
    (
        OldCard.construct(to="bob"),
        (
            "59e9557e72c3ca588a73c6fd6b9308e5e0cf3952cdb6d161483ee52ed697ac44",
            "a9fdd31a9256ac7b9a309f218bed6b70f9ec2d8cf5bcfe8fbe233f5723fd9d82",
        ),
    ),
]


@pytest.mark.parametrize(("value", "stored"), UNCHANGED)
def test_a_call_that_hides_nothing_keeps_the_hash_0_4_0_stored(value: object, stored: Any) -> None:
    def tool(p: object, amount: int = 5) -> None: ...

    asked = tool_call_asked(tool, (value,), {}, "tool", injected=(), secrets=[])
    seen = look(value, "p")
    assert (asked["args_hash"], asked["given_hash"]) == stored and not seen.hidden
