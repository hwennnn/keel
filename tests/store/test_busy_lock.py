"""Another writer holds the store's write lock for longer than a lease, as a paused process does.

A call that returns meanwhile cannot renew its lease in time. Nobody took it over, so its result
is stored and it is charged once: only the row says whose the call is.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.paid_calls import CASES, Call, first_faults, later_faults

from keel.store.db import Store
from postgres_dsn import require_postgres

LEASE = 0.9


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    path = str(tmp_path / "store.sqlite") if request.param == "sqlite" else require_postgres()
    Store(path, policy=None).close()
    return path


@pytest.fixture
def holders() -> Iterator[list[threading.Thread]]:
    made: list[threading.Thread] = []
    yield made
    for thread in made:
        thread.join(10)


@pytest.mark.parametrize("case", CASES)
def test_a_lease_that_ran_out_behind_a_busy_lock_does_not_cost_the_result(
    store: str, holders: list[threading.Thread], case: str
) -> None:
    start, answer, charges = CASES[case]

    def hold_the_lock() -> None:
        held = threading.Event()

        def hold() -> None:
            with Store(store, policy=None) as other, other.transaction():
                held.set()
                time.sleep(LEASE * 1.5)

        holders.append(threading.Thread(target=hold))
        holders[-1].start()
        assert held.wait(10)

    call = Call(store, hold_the_lock, lease=LEASE)
    found = first_faults(call, start, answer, charges)
    assert not found + later_faults(call, start, answer, charges)
