"""The built-in account cap, held only while no account cap is given: $10 per UTC day."""

import multiprocessing
import pickle
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tests.store.test_catalog_migrate import pg_db  # noqa: F401
from tests.store.test_spend_totals import _as_0_1_x, _charge, _run_sql

from keel import App, BudgetExceeded, Cap, FakeMessages, Step, durable_tool, run, wrap_messages
from keel.ops.tick import tick
from keel.spend.caps import window_end
from keel.spend.guard import DEFAULT_ACCOUNT_CAP, account_cap_for, env_account_cap
from keel.spend.ledger import SpendLedger
from keel.testing import FakeClock, fake_clock

EVENING = datetime(2026, 12, 23, 21, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _no_cap_given(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("KEEL_ACCOUNT_CAP", "KEEL_POLICY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def clock() -> Iterator[FakeClock]:
    with fake_clock(EVENING) as clock:
        yield clock


def _spend(layout: tuple[str, str | None], run_id: str, cost: float = 6.0, **more: Any) -> Any:
    store, schema = layout
    return run(
        name="note",
        goal="g",
        steps=(Step("answer"),),
        model=lambda step: "hi",
        store=store,
        schema=schema,
        run_id=run_id,
        call_cost=cost,
        spend_cap=1000,
        **more,
    )


def test_ten_dollars_a_day_and_room_again_after_midnight_utc(layout, clock: FakeClock) -> None:
    assert _spend(layout, "one").status == "done"
    # An exact fit passes, and then not a cent more.
    assert _spend(layout, "two", 4.0).status == "done"
    with pytest.raises(BudgetExceeded) as refused:
        _spend(layout, "three", 0.01)
    assert (
        "account spend a day (UTC) $10.00 plus $0.01 exceeds the built-in account cap $10.00 per "
        "day (no account cap is set, so the built-in one holds. It resets at 2026-12-24 00:00 "
        "UTC. To set your own, set KEEL_ACCOUNT_CAP, account_cap in the policy or account_cap="
    ) in str(refused.value)
    assert (refused.value.kind, refused.value.window, refused.value.limit) == (
        "account",
        "day",
        10.0,
    )
    clock.move_to(datetime(2026, 12, 23, 23, 59, 30, tzinfo=UTC))
    with pytest.raises(BudgetExceeded):
        _spend(layout, "four")
    clock.move_to(datetime(2026, 12, 24, 0, 0, 1, tzinfo=UTC))
    assert _spend(layout, "five").status == "done"
    with pytest.raises(BudgetExceeded, match="resets at 2026-12-25 00:00 UTC"):
        _spend(layout, "six")


@pytest.mark.parametrize("database", ["sqlite", "postgres"])
def test_a_priced_tool_is_held_to_it_and_has_room_after_midnight(
    tmp_path: Path, request: pytest.FixtureRequest, clock: FakeClock, database: str
) -> None:
    # The wrappers take no schema, so this has a database to itself.
    path = str(tmp_path / "s.sqlite")
    store = path if database == "sqlite" else request.getfixturevalue("pg_db")
    assert _spend((store, None), "one").status == "done"

    def paid(run_id: str) -> Any:
        tool = durable_tool(lambda: "ok", name="paid", cost=5.0)
        with wrap_messages(FakeMessages([]), store=store, spend_cap=8, run_id=run_id):
            return tool()

    with pytest.raises(BudgetExceeded, match=r"the built-in account cap \$10\.00 per day"):
        paid("two")
    clock.advance(hours=4)
    assert paid("three") == "ok"


@pytest.mark.parametrize("written_by", ["this release", "0.1.x"])
def test_spend_from_earlier_days_does_not_count(layout, clock: FakeClock, written_by: str) -> None:
    store, schema = layout
    SpendLedger(store, schema=schema).close()
    if written_by == "0.1.x":
        _as_0_1_x(store, schema)
    _run_sql(
        store,
        schema,
        _charge(500.0, "2026-11-02T10:00:00.5+00:00"),
        _charge(70.0, "2026-12-22T23:59:59.999999+00:00"),
        _charge(5.0, "2026-12-23T00:00:00+00:00"),
    )
    with pytest.raises(BudgetExceeded, match=r"\$5\.00 plus \$6\.00 exceeds the built-in"):
        _spend(layout, "one")
    assert _spend(layout, "two", 5.0).status == "done"


def test_the_variable_with_no_window_is_a_cap_on_everything(
    layout, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEEL_ACCOUNT_CAP", "10")
    assert _spend(layout, "one").status == "done"
    clock.advance(days=40)
    with pytest.raises(BudgetExceeded, match=r"account spend \$6\.00 .* KEEL_ACCOUNT_CAP \$10"):
        _spend(layout, "two")


def test_a_run_it_stopped_goes_on_after_midnight(layout, clock: FakeClock) -> None:
    store, schema = layout
    app = App(
        name="note",
        goal="g",
        steps=[Step("answer")],
        model=lambda step: "hi",
        call_cost=6.0,
        spend_cap=100,
        store=store,
        schema=schema,
    )
    assert app.run("one").status == "done"
    with pytest.raises(BudgetExceeded):
        app.run("two")
    assert [found.outcome for found in tick({"note": app})] == ["skipped"]
    clock.advance(hours=4)
    assert [found.outcome for found in tick({"note": app})] == ["done"]


def test_no_way_to_read_the_cap_drops_its_window(tmp_path) -> None:
    wanted = (10.0, "day")
    chosen = account_cap_for(str(tmp_path / "s.sqlite"))
    # A cap handed on, as run() does to what it wraps, or to another process.
    again = account_cap_for(argument=chosen)
    copied = pickle.loads(pickle.dumps(chosen))
    for cap in (DEFAULT_ACCOUNT_CAP, env_account_cap(), env_account_cap({}), chosen, again, copied):
        assert isinstance(cap, Cap) and (float(cap), cap.per) == wanted
    assert not isinstance(env_account_cap({"KEEL_ACCOUNT_CAP": "10"}), Cap)


def test_when_a_window_ends() -> None:
    leap = datetime(2028, 2, 29, 23, 59, 59, tzinfo=UTC)
    assert window_end("day", leap) == window_end("month", leap) == datetime(2028, 3, 1, tzinfo=UTC)
    assert window_end("month", datetime(2026, 12, 31, tzinfo=UTC)) == datetime(
        2027, 1, 1, tzinfo=UTC
    )
    assert window_end("lifetime") is None


def _until_refused(layout: tuple[str, str | None], start: Any, out: Any, name: str) -> None:
    with fake_clock(EVENING):
        start.wait(60)
        done = 0
        try:
            for n in range(15):
                _spend(layout, f"{name}-{n}", 1.0)
                done += 1
        except BudgetExceeded as err:
            out.put((done, "the built-in account cap" in str(err)))


def test_two_processes_share_the_ten_dollars(layout, clock: FakeClock) -> None:
    store, schema = layout
    SpendLedger(store, schema=schema).close()
    _run_sql(store, schema, _charge(90.0, "2026-12-22T12:00:00+00:00"))
    spawn = multiprocessing.get_context("spawn")
    start, out = spawn.Barrier(2), spawn.Queue()
    workers = [
        spawn.Process(target=_until_refused, args=(layout, start, out, name)) for name in "ab"
    ]
    for worker in workers:
        worker.start()
    results = [out.get(timeout=90) for _ in workers]
    for worker in workers:
        worker.join(30)
        assert worker.exitcode == 0
    assert sum(done for done, _ in results) == 10
    assert all(named for _, named in results)
