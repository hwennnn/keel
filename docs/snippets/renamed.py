"""A write step renamed while a run waits: the start is refused, nothing changes."""

from keel import Step, TaskChanged, Tool, run, signal

ORDERS: dict[str, str] = {}


def create_po(key: str) -> dict:
    ORDERS.setdefault(key, f"PO-{len(ORDERS) + 1}")
    return {"po": ORDERS[key]}


def find_po(key: str) -> dict | None:
    return {"po": ORDERS[key]} if key in ORDERS else None


def renewal(write: str, **extra):
    return run(
        name="renewal",
        goal="Renew the contract",
        steps=(
            Step(
                write,
                tool="create_po",
                args={"key": "contract-2027"},
                system="purchasing",
            ),
            Step("countersigned", wait=True),
        ),
        tools=(Tool("create_po", create_po, reconcile=find_po),),
        store="renewal.sqlite",
        run_id="renewal-1",
        tool_allow={"purchasing"},
        **extra,
    )


print(renewal("create_po").status)

# The new release calls the step raise_po. The run already wrote a PO as create_po.
try:
    renewal("raise_po")
except TaskChanged as err:
    print(type(err).__name__, err.missing)

# The run finishes on the step list it started with; the new list starts under a
# new run id.
signal("renewal.sqlite", "renewal-1", "countersigned", {"by": "vendor"})
done = renewal("create_po")
print(done.status, done.replayed, len(ORDERS))
