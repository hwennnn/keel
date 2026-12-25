"""An approval and a replay cover what an argument's type keeps out of its own output."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    RootModel,
    SecretStr,
    computed_field,
    field_serializer,
    model_serializer,
)
from pydantic.v1 import BaseModel as OldModel
from pydantic.v1 import Field as OldField
from tests.support import asked_request

from keel import FakeMessages, RunSuspended, approve, durable_tool, pending_approvals, wrap_messages
from keel.errors import StepMismatch
from keel.ops.approval import ApprovedForOtherArguments
from keel.runtime.arguments import (
    HIDDEN,
    approval_form,
    arguments_digest,
    bound_arguments,
    digests,
    repeat_digest,
)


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


class Attrs:
    """What ``attrs.define`` makes of a class with ``amount: int = field(repr=False)``."""

    __attrs_attrs__ = (
        SimpleNamespace(name="to", repr=True),
        SimpleNamespace(name="amount", repr=False),
    )

    def __init__(self, to: str, amount: int) -> None:
        self.to, self.amount = to, amount

    def __repr__(self) -> str:
        return f"Attrs(to={self.to!r})"


# Each makes the same visible call twice with one hidden value changed. The third says what of
# the value the approver may see: its text, or None when it must be named and not printed.
HIDDEN_CASES = [
    pytest.param(lambda n: Card(to="bob", cvv=str(n)), "cvv", None, id="exclude"),
    pytest.param(lambda n: Order(pay=Pay(to="bob", amount=n)), "amount", "{}", id="subclass"),
    pytest.param(
        lambda n: Order(pay=To(to="a"), more=[Pay(to="bob", amount=n)]),
        "amount",
        "{}",
        id="subclass-in-list",
    ),
    pytest.param(
        lambda n: Order(pay=To(to="a"), by_name={"x": Pay(to="bob", amount=n)}),
        "amount",
        "{}",
        id="subclass-in-dict",
    ),
    pytest.param(lambda n: Many([Pay(to="bob", amount=n)]), "amount", "{}", id="root-model"),
    pytest.param(
        lambda n: Box(Order(pay=Pay(to="bob", amount=n))), "amount", "{}", id="in-a-dataclass"
    ),
    pytest.param(
        lambda n: {"list": [Card(to="bob", cvv=str(n))]}, "cvv", None, id="exclude-in-json"
    ),
    pytest.param(
        lambda n: Open(to="bob", card=Card(to="x", cvv=str(n))), "cvv", None, id="in-an-extra"
    ),
    pytest.param(lambda n: Masked(card=str(n)), "card", None, id="field-serializer"),
    pytest.param(
        lambda n: Narrowed(pay=Pay(to="bob", amount=n)), "pay", None, id="annotated-serializer"
    ),
    pytest.param(lambda n: Whole(to="bob", amount=n), "amount", None, id="model-serializer"),
    pytest.param(lambda n: Popped(pay=Pay(to="bob", amount=n)), "pay", None, id="own-model-dump"),
    pytest.param(lambda n: Key(to="bob", key=str(n)), "key", None, id="excluded-secret"),
    pytest.param(lambda n: OldCard(to="bob", cvv=str(n)), "cvv", None, id="pydantic-v1"),
]


def _run(store: str, call: Callable[[], object]) -> object:
    with wrap_messages(FakeMessages([]), spend_cap=5, store=store, run_id="r"):
        return call()


@pytest.mark.parametrize(("make", "name", "shown"), HIDDEN_CASES)
def test_an_approval_holds_for_a_value_its_type_hides(
    tmp_path: Path, make: Callable[[int], Any], name: str, shown: str | None
) -> None:
    store, paid = str(tmp_path / "s.sqlite"), []
    tool = durable_tool(lambda p: paid.append(p) or "ok", name="pay", approval="review")

    with pytest.raises(RunSuspended):
        _run(store, lambda: tool(make(1234501)))
    (asked,) = pending_approvals(store, "r")
    text = json.dumps(asked["arguments"])
    assert f'"{name}"' in text
    if shown is None:
        assert HIDDEN in text and "1234501" not in text
        assert "1234501" not in "\n".join(sqlite3.connect(store).iterdump())
    else:
        assert HIDDEN not in text and "1234501" in text

    approve(store, "r", "review", by="sam", request=asked_request(store, "r"))
    with pytest.raises(ApprovedForOtherArguments):
        _run(store, lambda: tool(make(9999)))
    assert paid == []
    _run(store, lambda: tool(make(1234501)))
    assert paid == [make(1234501)]


@pytest.mark.parametrize(
    "make",
    [
        *(case.values[0] for case in HIDDEN_CASES),
        lambda n: Shown(to="bob", key=str(n)),
        lambda n: SecretStr(str(n)),
        lambda n: Attrs(to="bob", amount=n),
        lambda n: Box(Order(pay=To(to="a")), note=str(n)),
        lambda n: Open(to="bob", amount=n),
    ],
)
def test_a_replay_with_another_hidden_value_is_a_mismatch(
    tmp_path: Path, make: Callable[[int], Any]
) -> None:
    store, paid = str(tmp_path / "s.sqlite"), []
    tool = durable_tool(lambda p: paid.append(p) or "ok", name="pay")
    _run(store, lambda: tool(make(1)))
    _run(store, lambda: tool(make(1)))
    assert len(paid) == 1
    with pytest.raises(StepMismatch):
        _run(store, lambda: tool(make(9999)))
    assert len(paid) == 1


class Client:
    pass


class Send(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    to: str
    client: Any = Field(exclude=True)


def test_a_hidden_field_with_no_exact_form_refuses_an_approval_and_replays_without_one(
    tmp_path: Path,
) -> None:
    store, sent = str(tmp_path / "s.sqlite"), []
    asks = durable_tool(lambda p: sent.append(p.to), name="asks", approval="review")
    with pytest.raises(TypeError, match=r"argument p\.client is a .*Client"):
        _run(store, lambda: asks(Send(to="a", client=Client())))
    plain = durable_tool(lambda p: sent.append(p.to), name="plain")
    for _ in range(2):  # a new client at another address each start
        _run(store, lambda: plain(Send(to="a", client=Client())))
    assert sent == ["a"]


class Array(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    rows: Any

    @field_serializer("rows")
    def _rows(self, rows: Any) -> list[int]:
        return [1, 2]


def test_a_value_only_its_serializer_can_write_is_approved_as_written(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    asks = durable_tool(lambda p: "ok", name="asks", approval="review")
    with pytest.raises(RunSuspended):
        _run(store, lambda: asks(Array(rows=Client())))
    (asked,) = pending_approvals(store, "r")
    assert asked["arguments"]["p"]["fields"] == {"rows": [1, 2]}


class Priced(BaseModel):
    model_config = ConfigDict(serialize_by_alias=True)
    to: str = Field(serialization_alias="recipient")
    price: Decimal
    when: dt.date
    note: str | None = Field(default=None, exclude=True)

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


# What 0.4.0 stored for each call. A call that hides nothing keeps its hash.
UNCHANGED = [
    (
        {"to": "sam", "n": [1, 2.5, None, True]},
        (
            "c0a7881b260442778035214ed6f4fcea841312fdedc15805d1e65b0799759f81",
            "350c8a5c76228006d71475d1daf5915826801c2617dcf6deb045a8cc1fa05ee3",
            "d4296cbdd57a9d09cab0173f4c29d990d7efc291f7e5b7c55c832e4d6fe0228b",
        ),
    ),
    (
        Plain(1),
        (
            "ef181cdbad43ae53f39b3608c7b5aded0710b19ff3947e8d87e600c5c18388e3",
            "4588b828c29c6e5af31de3bee95acedfa78980be4e89327f8629ba6d93941594",
            "015b6ea17fb0102bbf02d5460f39ba830ac07f2adff85827a5d92c43045a8e3b",
        ),
    ),
    (
        Order(pay=To(to="bob"), more=[To(to="x")]),
        (
            "c7fa29370b0b23af2c14e6a02d3f1594c4fd0b28ab389ac61beda6c21b5255b7",
            "acbb2c569f24b5cc160a8caf533f0699bf931d19a68834e9c76e20432b382809",
            "d6eedfe8b0f90b0031e6ce4e4069867e704932a3c82ee8248e544b23925cdebc",
        ),
    ),
    (
        Open(to="bob", amount=5),
        (
            "a3a675ec4112f66989fddefdc94b6a9f6cba1b06634f6bc600f8ade907a7ea03",
            "13a1551427f53fb07d9a66b1e6e26c996a5d1859467fd6aff7c81a8a0bb276d6",
            "3db034444b06d0222cafa38ebcea94443b58e10cb6897719c70e6c415f3a5f89",
        ),
    ),
    (
        Priced(to="bob", price=Decimal("1.50"), when=dt.date(2026, 1, 2)),
        (
            "51444985b42ceab953a6fe46ebd0a9daca22be3559602c38c98a92ddcfaef704",
            "d54d80f54875398dd6dcd4b3d91ec3aaaa404b1a987172bc6c27f9740892673f",
            "2301a0156bd87025b715a463015256874e666a5fc6dd74e35fed2a16ad98d521",
        ),
    ),
    (
        Many([To(to="bob")]),
        (
            "2658d8d072484eed0b6402a8866b8d704df431cff881495685b33db4c26a77ae",
            "80cc47ec470a1e02bd12c9880208a20314af670f1ceb0793f93639d20dcf4cdb",
            "ad008242a1fbe2d6dae162b14efe7c2b3b2db2e2b82cedeb261ae8beb02433b0",
        ),
    ),
    (
        OldCard.construct(to="bob"),
        (
            "59e9557e72c3ca588a73c6fd6b9308e5e0cf3952cdb6d161483ee52ed697ac44",
            "a9fdd31a9256ac7b9a309f218bed6b70f9ec2d8cf5bcfe8fbe233f5723fd9d82",
            "8d8ac9c7ea4c1448741e05f7953c6566de4dcca78b79a965778a952592d38995",
        ),
    ),
]


def _hashes(value: object) -> tuple[Any, Any, str]:
    def tool(p: object, amount: int = 5) -> None: ...

    bound = bound_arguments(tool, (value,), {})
    return (
        digests(approval_form(bound, (value,), {}, "tool"), lambda form: {"approval": form}),
        arguments_digest(bound, (value,), {}),
        repeat_digest(bound, (value,), {}),
    )


@pytest.mark.parametrize(("value", "stored"), UNCHANGED)
def test_a_call_that_hides_nothing_keeps_the_hash_0_4_0_stored(value: object, stored: Any) -> None:
    asked, given, repeat = _hashes(value)
    assert (asked.now, given.now, repeat) == stored
    assert asked.before is None and given.before is None
