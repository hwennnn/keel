"""Calls whose arguments hide something, by the interpreter of either version.

``python hidden_fields.py MODE STORE AMOUNT``. ``finish`` runs a tool with no approval,
``ask`` one that asks for an approval, and ``approve`` answers what waits. The run is the same
each time, so a second start replays or goes on. It prints one JSON object: the amounts the
tool ran with on this start, or the name of the error.
"""

import json
import sys

from pydantic import BaseModel, Field

from keel import (
    FakeMessages,
    KeelError,
    approve,
    durable_tool,
    pending_approvals,
    wrap_messages,
)


class To(BaseModel):
    to: str


class Pay(To):
    amount: int


class Order(BaseModel):
    pay: To
    pin: str = Field(exclude=True)


def main(mode: str, store: str, amount: int) -> object:
    if mode == "approve":
        (asked,) = pending_approvals(store, "r")
        approve(store, "r", asked["step"], by="sam", request=asked["request"])
        return asked["arguments"]
    paid = []
    pay = durable_tool(
        lambda order: paid.append(order.pay.amount) or "ok",
        name="pay",
        approval="review" if mode == "ask" else None,
    )
    try:
        with wrap_messages(FakeMessages([]), store=store, run_id="r", spend_cap=5):
            pay(Order(pay=Pay(to="bob", amount=amount), pin=str(amount)))
    except KeelError as err:
        return type(err).__name__
    return paid


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
