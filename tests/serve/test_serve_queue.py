"""keel serve --queue: claims, the worker pool and finishing work."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import signal
import socket
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.serve_cases import _cancel, _job_row, _post_status, _settled, _spend_rows
from tests.serve_support import (
    _APP,
    _TOKEN,
    _bearer,
    _call,
    _catalog_hash,
    _child,
    _exchange,
    _get,
    _has_reserved,
    _hold_claims,
    _insert_row,
    _pool,
    _post,
    _reserved_count,
    _serve_refuses,
    _served,
    _stop_proc,
    _until,
    _until_file,
)
from tests.serve_tasks import DemoService as Service
from tests.serve_tasks import all_tasks
from tests.support import reserve_hold, store_case

import keel.serve.app as serve
from keel import App, FakeLLM, ScriptedTurn, Step, UnknownStore, run
from keel.api import RunResult
from keel.errors import HoldLost, PolicyError, UnknownRun
from keel.ops.actions import cancel_run
from keel.ops.cli import main as runs_main
from keel.ops.health import check_health
from keel.ops.report import run_view
from keel.ops.tick import tick
from keel.runtime.control import bind_fence, fence_for, operator_status, reset_fence
from keel.runtime.drain import request_drain
from keel.runtime.queue import Claims, Job, enqueue, job_key, job_view, queued, stamp_served
from keel.runtime.status import run_status
from keel.runtime.steps import _hand_off
from keel.serve.app import Call
from keel.serve.app import Service as PlainService
from keel.serve.handler import bind
from keel.spend.ledger import SpendLedger, held_holds
from keel.store.db import Store
from keel.store.readonly import open_readonly
from keel.testing import fake_clock

_PAST = "1970-01-01T00:00:00+00:00"
_BUSY = b'{"error": "Busy"}'
# The same refusal from a route, which says why: no free worker, or a full queue.
_NO_WORKER = (
    b'{"error": "Busy", "detail": "every worker is busy. Post again later, or start keel '
    b'serve with --queue."}'
)
_QUEUE_FULL = (
    b'{"error": "Busy", "detail": "the queue holds 1 runs, which is --queue-size. Post again '
    b'later."}'
)


def _hold(store: str, run_id: str) -> None:
    ledger = SpendLedger(store)
    try:
        reserve_hold(
            ledger,
            run_id=run_id,
            model="scripted",
            step_key=f"{run_id}:hold",
            owner_token=uuid.uuid4().hex,
            lease_seconds=30,
        )
    finally:
        ledger.close()


def _reserved(store: str, run_id: str) -> list:
    ledger = SpendLedger(store)
    try:
        return ledger._conn.execute(
            "SELECT id FROM spend WHERE run_id = ? AND status = 'reserved'", (run_id,)
        ).fetchall()
    finally:
        ledger.close()


def test_one_thread_keeps_both_runs(tmp_path: Path, backend: str) -> None:
    store, prefix = store_case(tmp_path, backend, "both")
    run_a, run_b = f"{prefix}-a", f"{prefix}-b"
    _hold(store, run_a)
    _hold(store, run_b)
    token_a = bind_fence("owner-a", 1, run_a)
    bind_fence("owner-b", 2, run_b)
    reset_fence(token_a)
    assert fence_for(run_a) is None
    assert fence_for(run_b) == ("owner-b", 2)
    # A's hand-off releases A's hold and leaves B's hold and fence.
    _hand_off(store, run_a)
    assert _reserved(store, run_a) == []
    assert len(_reserved(store, run_b)) == 1
    _hand_off(store, run_b)
    assert _reserved(store, run_b) == []


def test_an_asyncio_task_does_not_see_another_tasks_holds(tmp_path: Path, backend: str) -> None:
    store, prefix = store_case(tmp_path, backend, "async")
    run_a = f"{prefix}-a"

    async def main() -> None:
        _hold(store, run_a)
        bind_fence("owner-a", 1, run_a)
        seen: dict[str, object] = {}

        async def child() -> None:
            seen["fence"] = fence_for(run_a)
            seen["holds"] = held_holds(store, run_a)
            _hand_off(store, run_a)

        await asyncio.create_task(child())
        assert seen == {"fence": None, "holds": []}
        assert len(_reserved(store, run_a)) == 1
        _hand_off(store, run_a)
        assert _reserved(store, run_a) == []

    asyncio.run(main())


def test_a_recycled_task_id_does_not_keep_the_dead_fence() -> None:
    # The dead task's ``id()`` is injected as ``recycled_id``: the stamp is the task object,
    # so a new task running the dead one's copied context must not see its fence.
    from tests import claim_reuse

    claim_reuse.STATE.clear()
    claim_reuse.STATE["run"] = "reuse-old"

    async def main() -> None:
        await asyncio.create_task(claim_reuse.reuse_victim())
        await asyncio.create_task(claim_reuse.reuse_probe())

    asyncio.run(main())
    assert claim_reuse.STATE["recycled_id"] == claim_reuse.STATE["task_id"]
    assert claim_reuse.STATE["saw"] is None


def test_a_recycled_thread_ident_does_not_keep_the_dead_fence() -> None:
    run_id = "tident-old"
    held: dict[str, object] = {}

    def victim() -> None:
        bind_fence("owner-old", 1, run_id)
        held["ctx"] = contextvars.copy_context()
        held["ident"] = threading.get_ident()

    thread = threading.Thread(target=victim)
    thread.start()
    thread.join()

    def hunt(box: dict[str, bool]) -> None:
        if threading.get_ident() == held["ident"]:
            held["ctx"].run(lambda: held.__setitem__("saw", fence_for(run_id)))
            box["ok"] = True

    for _ in range(20000):
        box = {"ok": False}
        worker = threading.Thread(target=hunt, args=(box,))
        worker.start()
        worker.join()
        if box["ok"]:
            break
    assert box["ok"], "the thread ident was not reused"
    assert held["saw"] is None


def test_an_idle_queue_server_takes_no_write_lock_and_backs_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "idle.sqlite"
    Store(path, migrate="create", policy=None).close()
    count = {"opens": 0, "writes": 0}
    real_init, real_transaction = Store.__init__, Store.transaction

    def counted_init(self: Store, *args: Any, **kwargs: Any) -> None:
        count["opens"] += 1
        real_init(self, *args, **kwargs)

    def counted_transaction(self: Store) -> Any:
        count["writes"] += 1
        return real_transaction(self)

    monkeypatch.setattr(Store, "__init__", counted_init)
    monkeypatch.setattr(Store, "transaction", counted_transaction)
    with _served(path, queue=True, workers=1, tasks={}):
        time.sleep(1.0)
        before, began = dict(count), time.monotonic()
        time.sleep(2.0)
        after, lasted = dict(count), time.monotonic() - began
    assert after["writes"] - before["writes"] == 0
    # A poll every 0.8 seconds, where a busy queue is polled 20 times a second.
    assert after["opens"] - before["opens"] < 5 * lasted


def test_an_idle_server_still_claims_a_job_another_server_queued(tmp_path: Path) -> None:
    path = tmp_path / "peer.sqlite"
    with _served(path, queue=True, workers=1, tasks={}) as (service, _base):
        time.sleep(1.5)
        # Queued as a peer server would: this server's dispatcher is not woken.
        assert enqueue(str(path), task="unknown", run_id="peer", data={}, limit=10) == "accepted"
        # A task this server does not have is claimed, then left for a peer.
        assert _until(lambda: bool(service._skipped_tasks), 30)


class _Held:
    """A task whose runs wait until the test lets them go, one ``go.release()`` for each."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.go = threading.Semaphore(0)

    def __call__(self, call: Call) -> RunResult:
        self.started.append(call.run_id)
        assert self.go.acquire(timeout=60)
        return run(
            name="held",
            goal="g",
            steps=(Step("a"),),
            model=lambda step: "ok",
            store=call.store,
            schema=call.schema,
            run_id=call.run_id,
        )


def _put(layout: tuple[str, str | None], run_id: str) -> Job:
    """Queue a job as another server would: nothing wakes the dispatcher of this one."""

    store, schema = layout
    said = enqueue(store, task="held", run_id=run_id, data={}, schema=schema, limit=99)
    assert said == "accepted"
    job = job_view(store, run_id, schema=schema)
    assert job is not None
    return job


def _one_worker(layout: tuple[str, str | None], task: Any, **more: Any) -> Any:
    return _served(layout[0], schema=layout[1], queue=True, workers=1, tasks={"held": task}, **more)


def test_a_server_with_no_free_worker_does_not_read_the_queue(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    looks: list[str] = []
    monkeypatch.setattr(
        serve, "queued", lambda *args, **more: looks.append("look") or queued(*args, **more)
    )
    for run_id in ("a", "b", "c"):
        _put(layout, run_id)
    held = _Held()
    with _one_worker(layout, held) as (service, _base):
        assert _until(lambda: held.started == ["a"], 20)
        time.sleep(0.2)
        looks.clear()
        # A new job does not make it look either.
        service._queue_wake.set()
        time.sleep(1.0)
        assert looks == []
        held.go.release(3)
        assert _until(lambda: not queued(layout[0], schema=layout[1]), 20)
    assert held.started == ["a", "b", "c"]


def test_a_job_starts_when_a_worker_is_free_and_not_at_the_next_look(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, schema = layout
    # The dispatcher looks by itself every minute only: what wakes it here is the free worker.
    monkeypatch.setattr(serve, "_BUSY_POLL_SECONDS", 60.0)
    monkeypatch.setattr(serve, "_IDLE_POLL_SECONDS", 60.0)
    held = _Held()
    _put(layout, "a")
    with _one_worker(layout, held) as (service, _base):
        service._queue_wake.set()
        assert _until(lambda: held.started == ["a"], 20)
        # What happens to the queue while the server is full is seen at the next start.
        jobs = [_put(layout, run_id) for run_id in ("cancelled", "a-peers", "b")]
        assert cancel_run(store, "cancelled", by="ops", schema=schema, allow_unknown=True)
        assert Claims(store, schema, 30.0).take(jobs[1]) is True
        held.go.release(2)
        assert _until(lambda: held.started == ["a", "b"], 20)
        left = ["a-peers"]
        assert _until(lambda: [job.run_id for job in queued(store, schema=schema)] == left, 20)
    assert held.started == ["a", "b"]


def test_a_server_with_no_free_worker_still_stamps_the_store(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    # ``keel runs tick`` takes the jobs of a store that no queue server has stamped for a minute.
    stamps: list[bool] = []

    def stamp(*args: Any, **more: Any) -> bool:
        stamps.append(stamp_served(*args, **more))
        return stamps[-1]

    monkeypatch.setattr(serve, "stamp_served", stamp)
    monkeypatch.setattr(serve, "STAMP_SECONDS", 0.1)
    monkeypatch.setattr(serve, "_IDLE_POLL_SECONDS", 0.05)
    held = _Held()
    _put(layout, "a")
    with _one_worker(layout, held):
        assert _until(lambda: held.started == ["a"], 20)
        before = len(stamps)
        assert _until(lambda: len(stamps) >= before + 3, 20)
        held.go.release()


def test_a_server_with_no_free_worker_forgets_why_a_cancelled_run_waited(
    layout: tuple[str, str | None],
) -> None:
    store, schema = layout
    held = _Held()
    waits = _put(layout, "waits")
    with _one_worker(layout, held) as (service, _base):
        service._wait_for_store(waits, OSError("away"))
        service._not_before["waits"] = time.monotonic() + 60
        _put(layout, "a")
        assert _until(lambda: held.started == ["a"], 20)
        assert service.store_wait("waits") is not None
        assert cancel_run(store, "waits", by="ops", schema=schema, allow_unknown=True)
        assert _until(lambda: service.store_wait("waits") is None, 20)
        held.go.release()


def test_a_start_that_gives_up_at_once_is_not_made_again_without_a_pause(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    def gives_up(call: Call) -> RunResult:
        called.append(call.run_id)
        raise HoldLost("another worker took the call over")

    monkeypatch.setattr(serve, "_BUSY_POLL_SECONDS", 60.0)
    _put(layout, "a")
    service = Service(layout[0], schema=layout[1], queue=True, tasks={"held": gives_up})

    def turn() -> None:
        service._pump()
        for worker in list(service._workers):
            worker.join(20)

    turn()
    turn()
    assert called == ["a"]
    # The job stays, and its next turn comes after the pause.
    service._not_before.clear()
    turn()
    assert called == ["a", "a"]


def test_the_pool_and_the_queue_have_defaults(tmp_path: Path) -> None:
    with _served(tmp_path / "pool.sqlite") as (_service, base):
        status, body, _headers = _pool(base)
        assert (status, body) == (200, {"workers": 8, "busy": 0, "draining": False})
        posted, posted_body = _post(base, {"task": "note", "run_id": "sync", "input": {}})
        assert posted == 200 and _settled(base, posted_body) == 1
    for kwargs in ({"workers": 0}, {"lease_seconds": 1}, {"queue_size": 0}, {"queue": "yes"}):
        with pytest.raises(ValueError):
            Service(str(tmp_path / "bad.sqlite"), **kwargs)
    with _child(tmp_path / "default-cli.sqlite") as child:
        assert b"workers=8  lease=30" in child.banner and b"queue=" not in child.banner
        assert _pool(child.base)[1]["workers"] == 8
    with _child(tmp_path / "q.sqlite", workers=3, queue=True) as child:
        assert b"workers=3" in child.banner and b"lease=30" in child.banner
        assert b"queue=256" in child.banner
        status, body, _headers = _pool(child.base)
        assert (status, body) == (200, {"workers": 3, "busy": 0, "draining": False, "queued": 0})
    with _child(tmp_path / "q3.sqlite", queue=True, queue_size=3) as child:
        assert b"queue=3" in child.banner


_WORKERS = "workers must be an integer from 1 to 256"
_LEASE = "lease-seconds must be a finite number from 2 to 3600"
_QUEUE_SIZE = "queue-size must be an integer from 1 to 10000"


@pytest.mark.parametrize(
    ("args", "said"),
    [
        *(
            pytest.param(("--workers", value), _WORKERS, id=f"workers-{index}")
            for index, value in enumerate(
                ("0", "-1", "1.5", "abc", "257", "²", "٣", "３", "1" * 5000)
            )
        ),
        *(
            pytest.param(("--lease-seconds", value), _LEASE, id=f"lease-{index}")
            for index, value in enumerate(("1.9", "nan", "inf", "3601", "abc", "١٠", "1_0", " 5 "))
        ),
        pytest.param(("--queue-size", "3"), "--queue-size requires --queue", id="size-no-queue"),
        *(
            pytest.param(("--queue", "--queue-size", value), _QUEUE_SIZE, id=f"size-{index}")
            for index, value in enumerate(
                ("0", "-1", "10001", "abc", "1.5", "1_0", " 5 ", "1" * 6, "٣")
            )
        ),
    ],
)
def test_a_bad_pool_or_queue_flag_exits_with_one_line(
    tmp_path: Path, args: tuple[str, ...], said: str, monkeypatch, capfd
) -> None:
    store = str(tmp_path / "flag.sqlite")
    err = _serve_refuses(monkeypatch, capfd, *_APP, "--store", store, *args)
    assert err == f"keel serve: {said}\n"


def _in_thread(target, *args) -> threading.Thread:
    thread = threading.Thread(target=target, args=args)
    thread.start()
    return thread


def test_a_full_pool_answers_503_and_a_duplicate_answers_409(tmp_path: Path) -> None:
    store = tmp_path / "full.sqlite"
    holder: dict[str, tuple[int, dict]] = {}
    with _child(store, workers=1) as child:
        base = child.base

        def hold() -> None:
            payload = {"task": "slow", "run_id": "held", "input": {"sleep": 3}}
            holder["out"] = _post(base, payload, timeout=15)

        thread = _in_thread(hold)
        try:
            assert _until(lambda: _pool(base)[1].get("busy") == 1, 8)
            assert _until(lambda: _post_status(base, "/runs/held")[1].get("status") == "running", 8)
            assert _until(lambda: _has_reserved(store), 8), "the step did not reserve"
            # The held run still renews its own reservation. Only its rows may move.
            before = _catalog_hash(store, skip="'held'")
            other = json.dumps({"task": "note", "run_id": "other", "input": {}}).encode()
            status, body, headers = _exchange(base + "/runs", other)
            assert (status, body) == (503, _NO_WORKER)
            assert headers["Retry-After"] == "1" and headers["Connection"] == "close"
            assert _pool(base)[1]["busy"] == 1
            assert _catalog_hash(store, skip="'held'") == before
            same = _post(base, {"task": "note", "run_id": "held", "input": {}})
            assert (same[0], same[1]["error"]) == (409, "LeaseHeld")
            for path in ("/runs/held", "/", "/healthz", "/pool"):
                assert _call(base + path)[0] == 200, path
            thread.join(15)
            assert holder["out"][0] == 200
            assert _until(lambda: _pool(base)[1].get("busy") == 0, 8)
            again, again_body = _post(base, {"task": "note", "run_id": "other", "input": {}})
            assert again == 200 and _settled(base, again_body) == 1
            assert _pool(base)[1]["busy"] == 0
        finally:
            thread.join(2)


def test_slots_return_on_every_exit(tmp_path: Path) -> None:
    store = tmp_path / "exit.sqlite"
    with _served(store, workers=2, account_cap=0.001, tasks=all_tasks()) as (_service, base):
        for index in range(3):
            status, body = _post(base, {"task": "boom", "run_id": f"boom-{index}", "input": {}})
            assert (status, body["error"]) == (500, "InternalError")
            assert _pool(base)[1]["busy"] == 0
            for _ in range(2):
                refused = _post(base, {"task": "note", "run_id": f"cap-{index}", "input": {}})
                assert (refused[0], refused[1]["error"]) == (402, "BudgetExceeded")
                assert _pool(base)[1]["busy"] == 0
        request_drain()
        for index in range(2):
            status, body = _post(base, {"task": "note", "run_id": f"drain-{index}", "input": {}})
            assert (status, body["error"]) == (503, "Busy")
            assert _pool(base)[1]["busy"] == 0
    box: dict[str, tuple[int, dict]] = {}
    with _served(tmp_path / "after.sqlite", workers=2, tasks=all_tasks()) as (_service, base):

        def one(name: str) -> None:
            box[name] = _post(base, {"task": "slow", "run_id": name, "input": {"sleep": 1}}, 10)

        threads = [_in_thread(one, name) for name in ("a", "b")]
        try:
            assert _until(lambda: _pool(base)[1].get("busy") == 2, 8)
            for thread in threads:
                thread.join(10)
            assert box["a"][0] == 200 and box["b"][0] == 200
            assert _pool(base)[1]["busy"] == 0
        finally:
            for thread in threads:
                thread.join(2)


def test_a_burst_of_connections_waits_for_accept_instead_of_being_reset(tmp_path: Path) -> None:
    service = Service(str(tmp_path / "burst.sqlite"))
    httpd = bind("127.0.0.1", 0, service._handler(), service)
    port = httpd.server_address[1]
    clients: list[socket.socket] = []
    refused: list[str] = []
    serving = threading.Thread(target=httpd.serve_forever)
    try:
        # Nothing accepts yet, so every connection waits in the listen queue.
        for _ in range(32):
            try:
                client = socket.create_connection(("127.0.0.1", port), timeout=1)
                client.sendall(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            except OSError as exc:
                refused.append(type(exc).__name__)
                continue
            clients.append(client)
        serving.start()
        answers = []
        for client in clients:
            try:
                answers.append(client.recv(64).split(b"\r\n", 1)[0])
            except OSError as exc:
                answers.append(type(exc).__name__.encode())
    finally:
        for client in clients:
            client.close()
        if serving.is_alive():
            httpd.shutdown()
            serving.join(5)
        httpd.server_close()
    assert refused == []
    assert answers == [b"HTTP/1.1 200 OK"] * 32


def test_peak_concurrency_is_the_worker_count(tmp_path: Path) -> None:
    store = tmp_path / "peak.sqlite"
    peak_path = tmp_path / "peak.txt"
    results: list[tuple[int, dict]] = []
    lock = threading.Lock()
    with _child(store, workers=3) as child:
        base = child.base

        def one(index: int) -> None:
            payload = {"sleep": 2, "peak_path": str(peak_path)}
            answer = _post(base, {"task": "peak", "run_id": f"p{index}", "input": payload}, 15)
            with lock:
                results.append(answer)

        threads = [_in_thread(one, index) for index in range(12)]
        try:
            assert _until(lambda: _pool(base)[1].get("busy") == 3, 8)
            seen = 0
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and len(results) < 12:
                seen = max(seen, int(_pool(base)[1]["busy"]))
                time.sleep(0.02)
            for thread in threads:
                thread.join(15)
            assert len(results) == 12 and seen <= 3
            assert peak_path.read_text(encoding="utf-8") == "3"
            oks = [body for status, body in results if status == 200]
            busy = [body for status, body in results if status == 503]
            assert oks and busy and len(oks) + len(busy) == 12
            for body in oks:
                assert _settled(base, body) == 1
            won = {body["run_id"] for body in oks}
            for index in range(12):
                found = run_status(str(store), f"p{index}", spend_cap=1.0)
                assert found.settled == (1 if f"p{index}" in won else 0)
        finally:
            for thread in threads:
                thread.join(1)


def _beside(store: str, schema: str | None, name: str) -> tuple[str, str | None]:
    """Another empty store next to ``store``: a sibling SQLite file, or another schema."""

    if schema is None:
        return str(Path(store).with_name(f"{name}.sqlite")), None
    return store, f"{schema}_{name}"


def _status(store: str, run_id: str, schema: str | None, cap: float = 1.0):
    return run_status(store, run_id, spend_cap=cap, schema=schema)


def _reserved_now(store: str, run_id: str, schema: str | None) -> int:
    """How many rows the run holds reserved; 0 until the server has created the store."""

    try:
        return _status(store, run_id, schema).reserved
    except UnknownStore:
        return 0


def _settled_steps(store: str, run_id: str, schema: str | None) -> list[str]:
    """The step names of the run's settled rows, after checking they add up to its charge."""

    rows = [row for row in _spend_rows(store, run_id, schema) if row["status"] == "settled"]
    found = _status(store, run_id, schema)
    assert abs(found.charged_usd - sum(float(row["cost_usd"]) for row in rows)) < 1e-9
    return sorted(str(row["step_key"]).split(":", 1)[-1] for row in rows)


def _measure_reservation(store: str, schema: str | None) -> tuple[float, float]:
    """The most a metered run holds reserved at once, and its smallest reserved row."""

    box: dict[str, tuple[int, dict]] = {}
    with _child(store, workers=1, schema=schema) as child:
        payload = {"task": "meter", "run_id": "measure", "input": {"sleep": 2.0}}
        thread = _in_thread(lambda: box.__setitem__("out", _post(child.base, payload, 15)))
        try:
            assert _until(lambda: _reserved_now(store, "measure", schema) >= 2, 8)
            reserved = small = 0.0
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                current = _status(store, "measure", schema)
                if current.reserved >= 2:
                    reserved = max(reserved, current.reserved_usd)
                    costs = [
                        float(row["cost_usd"])
                        for row in _spend_rows(store, "measure", schema)
                        if row["status"] == "reserved"
                    ]
                    if len(costs) >= 2:
                        small = min(costs) if small == 0 else min(small, min(costs))
                time.sleep(0.05)
            thread.join(15)
            assert box["out"][0] == 200
            assert reserved > small > 0
            return reserved, small
        finally:
            thread.join(1)


def _cap_wave(
    store: str,
    schema: str | None,
    gate: Path,
    *,
    workers: int,
    account_cap: float,
    admitted: int,
    launched: int,
    late: float = 0.0,
) -> None:
    """Post ``launched`` metered runs at once, the last one ``late`` seconds after the rest."""

    results: list[tuple[int, int, dict]] = []
    lock = threading.Lock()
    live: list[float] = []
    busy_seen: list[int] = []
    # The admitted runs hold their slots and reservations until every refusal is back, so a
    # request that reaches the server late still finds them running.
    refusals = launched - min(workers, admitted)
    with _child(store, workers=workers, account_cap=account_cap, schema=schema) as child:
        base = child.base

        def one(index: int) -> None:
            if index == launched - 1:
                time.sleep(late)
            payload = {"task": "meter", "run_id": f"m{index}", "input": {"gate": str(gate)}}
            status, body = _post(base, payload, timeout=40)
            with lock:
                results.append((index, status, body))

        threads = [_in_thread(one, index) for index in range(launched)]
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and len(results) < launched:
                if len(results) >= refusals:
                    gate.touch()
                held = 0.0
                for index in range(launched):
                    try:
                        current = _status(store, f"m{index}", schema, account_cap)
                    except UnknownStore:
                        break
                    held += current.reserved_usd + current.settled_usd
                live.append(held)
                busy_seen.append(int(_pool(base)[1]["busy"]))
                time.sleep(0.05)
            gate.touch()
            for thread in threads:
                thread.join(40)
            codes = [item[1] for item in results]
            assert max(live or [0.0]) <= account_cap + 1e-6, (max(live), account_cap)
            if workers >= admitted:
                assert codes.count(200) == admitted, results
                assert codes.count(402) == launched - admitted, results
            else:
                assert max(busy_seen or [0]) <= workers, busy_seen
                assert codes.count(200) == workers, results
                assert codes.count(503) == launched - workers, results
                # Retry the refused ids once the slots are free.
                for index, code, _body in results:
                    if code == 503:
                        payload = {"task": "meter", "run_id": f"m{index}", "input": {"sleep": 0.2}}
                        status, body = _post(base, payload, timeout=15)
                        assert status == 200 and _settled(base, body) == 1
            assert _pool(base)[1]["busy"] == 0
            for index in range(launched):
                assert _status(store, f"m{index}", schema, account_cap).settled <= 1
        finally:
            gate.touch()
            for thread in threads:
                thread.join(1)


def test_account_cap_admits_only_what_it_can_pay(layout, tmp_path: Path) -> None:
    store, schema = layout
    full, small = _measure_reservation(*_beside(store, schema, "measure"))
    # Six requests reserve the small row before any of them reserves the rest. The cap has to
    # hold two full reservations plus the four small rows, and still refuse a third.
    _cap_wave(
        store,
        schema,
        tmp_path / "cap-go",
        workers=8,
        account_cap=2 * full + 4 * small,
        admitted=2,
        launched=6,
    )
    # The last request reaches the server 1.5 seconds after the rest, as one can on a loaded
    # runner. The admitted runs are still held, so it finds both slots busy.
    _cap_wave(
        *_beside(store, schema, "throttle"),
        tmp_path / "throttle-go",
        workers=2,
        account_cap=6 * full,
        admitted=6,
        launched=6,
        late=1.5,
    )


def test_a_killed_process_is_reclaimed_after_its_lease(layout) -> None:
    store, schema = layout

    def past_first(name: str) -> bool:
        try:
            found = _status(store, name, schema)
        except UnknownStore:
            return False
        return found.settled >= 1 and found.reserved >= 1

    with _child(store, workers=2, lease_seconds=3, schema=schema) as child:

        def one(name: str) -> None:
            with contextlib.suppress(Exception):
                _post(child.base, {"task": "slow", "run_id": name, "input": {"sleep": 2}}, 15)

        threads = [_in_thread(one, name) for name in ("k1", "k2")]
        try:
            assert _until(lambda: past_first("k1") and past_first("k2"), 12)
            child.proc.kill()
            child.proc.wait(timeout=5)
        finally:
            for thread in threads:
                thread.join(2)
    with _child(store, workers=2, lease_seconds=3, schema=schema) as resumed:
        for name in ("k1", "k2"):
            payload = {"task": "slow", "run_id": name, "input": {"sleep": 0.2}}
            status, body = _post(resumed.base, payload, timeout=8)
            assert (status, body["error"]) == (409, "LeaseHeld"), body
        deadline = time.monotonic() + 20
        done: dict[str, dict] = {}
        while time.monotonic() < deadline and len(done) < 2:
            for name in {"k1", "k2"} - set(done):
                payload = {"task": "slow", "run_id": name, "input": {"sleep": 0.2}}
                status, body = _post(resumed.base, payload, timeout=10)
                if status == 200:
                    done[name] = body
            time.sleep(0.2)
        assert set(done) == {"k1", "k2"}
        for name, body in done.items():
            assert "answer" in body["replayed"]
            assert _settled_steps(store, name, schema) == ["answer", "next"]
    with _child(store, workers=2, schema=schema) as restart:
        status, body, _headers = _pool(restart.base)
        assert (status, body["busy"]) == (200, 0)


def test_two_processes_share_one_queue(layout, tmp_path: Path) -> None:
    store, schema = layout
    queue = {"workers": 1, "queue": True, "schema": schema}
    hold = str(tmp_path / "a-hold")
    with _child(store, hold=hold, **queue) as left, _child(store, **queue) as right:
        status, body = _post(left.base, {"task": "note", "run_id": "shared", "input": {}})
        assert (status, body["status"]) == (202, "queued")
        # The model call is settled a moment before the step lets its own reservation go.
        assert _until(
            lambda: _post_status(right.base, "/runs/shared")[1].get("status") == "done", 8
        )
        assert _post_status(left.base, "/runs/shared")[1]["settled"] == 1
        assert len(_settled_steps(store, "shared", schema)) == 1


def test_a_killed_queue_worker_is_reclaimed(layout) -> None:
    store, schema = layout
    queue = {"workers": 1, "queue": True, "schema": schema}
    with _child(store, lease_seconds=3, **queue) as child:
        assert _post(child.base, {"task": "slow", "run_id": "k1", "input": {"sleep": 2}})[0] == 202
        assert _until(
            lambda: (
                _status(store, "k1", schema).settled >= 1
                and _status(store, "k1", schema).reserved >= 1
            ),
            12,
        )
        child.proc.kill()
        child.proc.wait(timeout=5)
    with _child(store, lease_seconds=3, **queue):
        assert _until(lambda: _status(store, "k1", schema).settled >= 2, 20)
        assert _settled_steps(store, "k1", schema) == ["answer", "next"]
    with _child(store, **queue) as restart:
        assert _pool(restart.base)[1]["busy"] == 0


def test_queue_cap_admits_only_what_it_can_pay(layout) -> None:
    store, schema = layout
    full, small = _measure_reservation(*_beside(store, schema, "measure"))
    account_cap = 2 * full + 4 * small
    with _child(
        store, workers=8, queue=True, queue_size=20, account_cap=account_cap, schema=schema
    ) as child:
        base = child.base
        for index in range(6):
            payload = {"task": "meter", "run_id": f"m{index}", "input": {"sleep": 0.6}}
            status, body = _post(base, payload)
            assert status == 202, body
        seen = 0.0
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            held = 0.0
            for index in range(6):
                current = _status(store, f"m{index}", schema, account_cap)
                held += current.reserved_usd + current.settled_usd
            seen = max(seen, held)
            pool = _pool(base)[1]
            if (pool.get("busy"), pool.get("queued")) == (0, 0) and all(
                _post_status(base, f"/runs/m{index}")[1].get("status") != "queued"
                for index in range(6)
            ):
                break
            time.sleep(0.05)
        assert seen <= account_cap + 1e-6
        spent = 0
        for index in range(6):
            current = _status(store, f"m{index}", schema, account_cap)
            assert current.reserved == 0
            spent += bool(current.settled)
        assert spent == 2


def _idempotency_row(store: str, key: str, schema: str | None) -> tuple:
    with Store(store, migrate="off", schema=schema, policy=None) as db:
        row = db.fetchone("SELECT token, status, result FROM idempotency WHERE key = ?", (key,))
    assert row is not None, key
    return row["token"], row["status"], row["result"]


def test_queue_jobs_do_not_match_step_checkpoints(layout) -> None:
    store, schema = layout
    foreign = {
        "r1:serve-job": '{"kind":"checkpoint","name":"serve-job"}',
        "r1:serve.job": '{"kind":"checkpoint","name":"serve.job"}',
        "r1:servexjob": '{"kind":"checkpoint","name":"servexjob"}',
    }
    for key, result in foreign.items():
        _insert_row(store, key, result, schema=schema, token="checkpoint")
    run(
        name="note",
        goal="checkpoint",
        steps=(Step("serve_job"),),
        store=store,
        model=FakeLLM([ScriptedTurn(content="Noted: checkpoint")]),
        run_id="r1",
        spend_cap=1.0,
        call_cost=0.01,
        schema=schema,
    )
    poison = job_key("poison")
    _insert_row(store, poison, "not-json", schema=schema, token="poison")
    watched = [*foreign, "r1:serve_job", poison]
    assert queued(store, schema=schema) == []
    before = {key: _idempotency_row(store, key, schema) for key in watched}
    assert enqueue(store, task="note", run_id="r2", data={}, schema=schema, limit=1) == "accepted"
    assert [job.run_id for job in queued(store, schema=schema)] == ["r2"]
    assert {key: _idempotency_row(store, key, schema) for key in watched} == before
    assert enqueue(store, task="note", run_id="r1", data={}, schema=schema, limit=4) == "accepted"
    assert [job.run_id for job in queued(store, schema=schema)] == ["r2", "r1"]
    assert _idempotency_row(store, "r1:serve_job", schema) == before["r1:serve_job"]


def test_a_peer_without_the_task_leaves_the_job(layout, tmp_path: Path) -> None:
    store, schema = layout
    hold = tmp_path / "hold"
    queue = {"workers": 1, "queue": True, "schema": schema}
    # The demo tasks alone: the second server does not know "slow", so it must not claim it.
    with (
        _child(store, hold=str(hold), **queue) as owner,
        _child(store, app="examples.serve_tasks:TASKS", **queue),
    ):
        payload = {"task": "slow", "run_id": "kept", "input": {"sleep": 0.2}}
        status, body = _post(owner.base, payload)
        assert (status, body["status"]) == (202, "queued")
        time.sleep(0.6)
        assert _idempotency_row(store, job_key("kept"), schema)[:2] == ("", "waiting")
        hold.write_text("go", encoding="utf-8")
        assert _until(lambda: _status(store, "kept", schema).settled >= 1, 8)


def test_lease_seconds_reaches_the_task_and_run(tmp_path: Path, monkeypatch) -> None:
    import examples.serve_tasks as examples

    seen: dict[str, float] = {}
    real = examples.run

    def spy(**kwargs):
        seen["lease"] = kwargs["lease_seconds"]
        return real(**kwargs)

    monkeypatch.setattr(examples, "run", spy)
    with _served(tmp_path / "lease.sqlite") as (_service, base):
        assert _post(base, {"task": "note", "run_id": "lease"})[0] == 200
        assert seen["lease"] == 30.0
    with _child(tmp_path / "lease-cli.sqlite", lease_seconds=3) as child:
        payload = {"task": "slow", "run_id": "lease-3", "input": {"sleep": 0.2}}
        status, body = _post(child.base, payload, timeout=10)
    assert status == 200
    assert body["outputs"]["answer"]["text"].endswith("lease=3")
    assert body["charged_usd"] > 0


def _assert_pool_is_quiet(base: str) -> bytes:
    """``/pool`` without the token, with a wrong one, or with one in the query: the same 401."""

    status, quiet, headers = _exchange(base + "/pool")
    assert (status, json.loads(quiet)) == (401, {"error": "Unauthorized"})
    assert headers["WWW-Authenticate"] == "Bearer"
    wrong, wrong_raw, wrong_headers = _exchange(base + "/pool", headers=_bearer("nope"))
    assert (wrong, wrong_raw) == (401, quiet)
    assert wrong_headers["WWW-Authenticate"] == "Bearer"
    query, query_raw, _headers = _exchange(base + "/pool?token=" + _TOKEN)
    assert (query, query_raw) == (401, quiet)
    assert _TOKEN.encode() not in quiet
    return quiet


def test_pool_auth_does_not_reveal_fullness(tmp_path: Path) -> None:
    auth = _bearer()
    holder: dict[str, tuple[int, dict]] = {}
    with _child(tmp_path / "auth-pool.sqlite", workers=1, token=_TOKEN) as child:
        base = child.base
        quiet = _assert_pool_is_quiet(base)
        payload = {"task": "slow", "run_id": "held", "input": {"sleep": 2}}
        thread = _in_thread(lambda: holder.__setitem__("out", _post(base, payload, 15, auth)))
        try:
            assert _until(lambda: _pool(base, auth)[1].get("busy") == 1, 8)
            assert _assert_pool_is_quiet(base) == quiet
            status, body, _headers = _pool(base, auth)
            assert (status, body["busy"]) == (200, 1)
            assert set(body) == {"workers", "busy", "draining"}
            assert _TOKEN not in json.dumps(body)
            other = json.dumps({"task": "note", "run_id": "other", "input": {}}).encode()
            code, raw, headers = _exchange(base + "/runs", other, headers=auth)
            assert (code, raw) == (503, _NO_WORKER)
            assert headers["Retry-After"] == "1" and headers["Connection"] == "close"
            assert _get(base + "/healthz") == (200, {"ok": True})
            thread.join(15)
        finally:
            thread.join(1)
        out, err = _stop_proc(child.proc)
    assert _TOKEN.encode() not in out + err


def test_queue_auth_does_not_reveal_fullness(tmp_path: Path) -> None:
    gate = tmp_path / "gate"
    auth = _bearer()
    queue = {"workers": 1, "queue": True, "queue_size": 1}
    with _child(tmp_path / "auth.sqlite", token=_TOKEN, hold=str(gate), **queue) as child:
        base = child.base
        quiet = _assert_pool_is_quiet(base)
        payload = {"task": "gate", "run_id": "g1", "input": {"gate": str(gate)}}
        assert _post(base, payload, headers=auth)[0] == 202
        assert _until(lambda: _pool(base, auth)[1].get("queued") == 1, 8)
        assert _assert_pool_is_quiet(base) == quiet
        unauthorized = (401, {"error": "Unauthorized"})
        assert _get(base + "/runs/g1") == unauthorized
        posted, posted_raw = _call(
            base + "/runs", json.dumps({"task": "note", "run_id": "g2", "input": {}}).encode()
        )
        assert (posted, json.loads(posted_raw)) == unauthorized
        assert _TOKEN.encode() not in posted_raw
        assert _get(base + "/healthz") == (200, {"ok": True})
        out, err = _stop_proc(child.proc)
    assert _TOKEN.encode() not in out + err


def test_sigterm_with_a_full_pool_does_not_answer_503(tmp_path: Path) -> None:
    store = tmp_path / "drain-pool.sqlite"
    box: dict[str, tuple[int, dict]] = {}
    with _child(store, workers=2) as child:

        def one(name: str) -> None:
            payload = {"task": "slow", "run_id": name, "input": {"sleep": 3}}
            box[name] = _post(child.base, payload, timeout=15)

        threads = [_in_thread(one, name) for name in ("d1", "d2")]
        try:
            assert _until(lambda: _pool(child.base)[1].get("busy") == 2, 8)
            # Open marks are written before a step is reserved. A signal in that gap drains
            # the run as queued and settles nothing.
            assert _until(lambda: _reserved_count(store) == 2, 8)
            child.proc.send_signal(signal.SIGTERM)
            for thread in threads:
                thread.join(15)
            for name in ("d1", "d2"):
                assert box[name][0] == 503 and box[name][1]["status"] == "interrupted"
            child.proc.wait(timeout=15)
            assert child.proc.returncode == 0
            for name in ("d1", "d2"):
                assert run_status(str(store), name, spend_cap=1.0).settled == 1
        finally:
            for thread in threads:
                thread.join(1)
    with _child(store, workers=2) as resumed:
        for name in ("d1", "d2"):
            payload = {"task": "note", "run_id": name, "input": {}}
            status, body = _post(resumed.base, payload, timeout=10)
            assert status == 200 and "answer" in body["replayed"]
            assert run_status(str(store), name, spend_cap=1.0).settled == 1


def test_a_draining_server_with_a_full_pool_does_not_answer_503_inprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The listener stays up here: the subprocess drain test cannot post into the few
    # milliseconds before ``httpd.shutdown`` closes it.
    monkeypatch.setattr(PlainService, "_stop_when_draining", lambda self: None)
    store = tmp_path / "serve.sqlite"
    box: dict[str, tuple[int, dict]] = {}
    with _served(store, workers=1, tasks=all_tasks()) as (_service, base):
        payload = {"task": "slow", "run_id": "held", "input": {"sleep": 2}}
        thread = _in_thread(lambda: box.__setitem__("held", _post(base, payload, 15)))
        try:
            assert _until(lambda: _pool(base)[1].get("busy") == 1, 8)
            assert _until(lambda: _reserved_count(store) == 1, 8)
            refused = _post(base, {"task": "note", "run_id": "full", "input": {}})
            assert (refused[0], refused[1]["error"]) == (503, "Busy")
            request_drain()
            late = _post(base, {"task": "note", "run_id": "late", "input": {}}, timeout=10)
            assert (late[0], late[1]["error"]) == (503, "Busy")
            pool_status, pool_body, _headers = _pool(base)
            assert (pool_status, pool_body["draining"]) == (200, True)
            thread.join(15)
            assert (box["held"][0], box["held"][1]["status"]) == (503, "interrupted")
        finally:
            thread.join(1)


def _queue(tmp_path: Path, *, hold: Path | None = None, **kwargs):
    _hold_claims(None if hold is None else str(hold))
    kwargs = {"workers": 1, "queue_size": 8, **kwargs}
    return _served(tmp_path / "queue.sqlite", queue=True, tasks=all_tasks(), **kwargs)


def _busy_queued(base: str) -> tuple[int, int]:
    pool = _pool(base)[1]
    return pool.get("busy"), pool.get("queued")


def _view(base: str, run_id: str) -> dict:
    return _post_status(base, f"/runs/{run_id}")[1]


def test_queue_accepts_before_the_task_starts_and_a_retry_is_the_same_job(tmp_path: Path) -> None:
    store = tmp_path / "queue.sqlite"
    gate = tmp_path / "gate"
    gated = {"task": "gate", "run_id": "g1", "input": {"gate": str(gate)}}
    with _queue(tmp_path, hold=gate) as (_service, base):
        assert _post_status(base, "/runs/missing") == (404, {"error": "not found"})
        assert not store.exists()
        assert _post(base, gated) == (202, {"run_id": "g1", "status": "queued"})
        assert store.is_file()
        got, view = _post_status(base, "/runs/g1")
        assert (got, view["status"], view["settled"]) == (200, "queued", 0)
        conn = sqlite3.connect(store)
        try:
            keys = [row[0] for row in conn.execute("SELECT key FROM idempotency")]
        finally:
            conn.close()
        assert job_key("g1") in keys and "g1:drain" not in keys
        assert _post(base, gated)[0] == 202
        assert _busy_queued(base) == (0, 1)
        changed = {**gated, "task": "note"}
        status, conflict = _post(base, changed)
        assert (status, conflict["error"]) == (409, "Conflict")
        assert _pool(base)[1]["queued"] == 1
        gate.write_text("go", encoding="utf-8")
        assert _until(
            lambda: _view(base, "g1").get("settled") == 1 and _busy_queued(base)[0] == 0, 8
        )
        assert _view(base, "g1")["status"] == "done"
        again, again_body = _post(base, {"task": "note", "run_id": "g1", "input": {}})
        assert (again, again_body["status"]) == (202, "queued")
        assert _until(lambda: _busy_queued(base) == (0, 0), 8)
        assert _view(base, "g1")["settled"] == 1


def test_a_full_queue_answers_503_and_a_busy_worker_does_not(tmp_path: Path) -> None:
    gate = tmp_path / "gate"
    store = tmp_path / "queue.sqlite"
    with _queue(tmp_path, queue_size=1, hold=gate) as (_service, base):
        assert _post(base, {"task": "gate", "run_id": "g1", "input": {"gate": str(gate)}})[0] == 202
        assert _until(lambda: _pool(base)[1].get("queued") == 1, 8)
        before = _catalog_hash(store)
        note = json.dumps({"task": "note", "run_id": "g2", "input": {}}).encode()
        status, raw, headers = _exchange(base + "/runs", note)
        assert (status, raw) == (503, _QUEUE_FULL)
        assert headers["Retry-After"] == "1" and headers["Connection"] == "close"
        assert _catalog_hash(store) == before
        gate.write_text("go", encoding="utf-8")
        assert _until(
            lambda: _view(base, "g1").get("settled") == 1 and _busy_queued(base) == (0, 0), 8
        )
        status, body = _post(base, {"task": "note", "run_id": "g2", "input": {}})
        assert (status, body["status"]) == (202, "queued")
        assert _until(lambda: _view(base, "g2").get("settled") == 1, 8)


def test_a_busy_worker_holds_its_run_and_queues_the_next_and_a_failure_frees_it(
    tmp_path: Path,
) -> None:
    gate = tmp_path / "gate"
    gated = {"task": "gate", "run_id": "g1", "input": {"gate": str(gate)}}
    with _queue(tmp_path) as (_service, base):
        assert _post(base, gated)[0] == 202
        assert _until(lambda: _pool(base)[1]["busy"] == 1, 8)
        # The same body again while a worker runs it is accepted, as it is while it is queued;
        # another body for the running run is not.
        assert _post(base, gated) == (202, {"run_id": "g1", "status": "running"})
        status, body = _post(base, {**gated, "input": {"gate": "elsewhere"}})
        assert (status, body["error"]) == (409, "Conflict") and "g1" in body["detail"]
        assert _post(base, {"task": "slow", "run_id": "s2", "input": {"sleep": 0.5}})[0] == 202
        assert _until(lambda: _busy_queued(base) == (1, 1), 8)
        gate.write_text("go", encoding="utf-8")
        assert _until(
            lambda: (
                _view(base, "g1").get("settled") == 1 and _view(base, "s2").get("settled", 0) >= 1
            ),
            8,
        )
        assert _post(base, {"task": "boom", "run_id": "bad", "input": {}})[0] == 202
        assert _until(lambda: _view(base, "bad").get("status") != "queued", 8)
        # The run reads failed before the worker settles the job and hands its slot back.
        assert _until(lambda: _pool(base)[1]["busy"] == 0, 8)
        assert _post(base, {"task": "note", "run_id": "after", "input": {}})[0] == 202
        assert _until(lambda: _view(base, "after").get("settled") == 1, 8)


def test_queue_peak_is_the_worker_count(tmp_path: Path) -> None:
    peak_path = tmp_path / "peak.txt"
    with _child(tmp_path / "peak.sqlite", workers=3, queue=True, queue_size=20) as child:
        for index in range(12):
            payload = {"sleep": 0.4, "peak_path": str(peak_path)}
            status, body = _post(
                child.base, {"task": "peak", "run_id": f"p{index}", "input": payload}
            )
            assert status == 202, body
        assert _until(lambda: peak_path.is_file() and _busy_queued(child.base) == (0, 0), 15)
        assert peak_path.read_text(encoding="utf-8") == "3"


def test_a_run_a_peer_is_running_is_not_started_again(tmp_path: Path) -> None:
    store = tmp_path / "live.sqlite"
    # A 6-second lease and a task of two 5-second steps. Both servers see the job the whole
    # time; the run's own step lease keeps the second from starting it.
    queue = {"workers": 1, "queue": True, "lease_seconds": 6}
    with _child(store, **queue) as left, _child(store, **queue) as right:

        def busy() -> int:
            return sum(int(_pool(one.base)[1].get("busy") or 0) for one in (left, right))

        assert _post(left.base, {"task": "slow", "run_id": "live", "input": {"sleep": 5}})[0] == 202
        assert _until(lambda: busy() >= 1, 8)
        time.sleep(7.0)
        # The queue is the store's, so either server may be the one that took the job. Past
        # the first lease one of them is running it and the other is not: a server that asks
        # for the job is busy only for the moment it takes to be refused.
        assert _until(lambda: busy() == 1, 2)
        assert _until(lambda: run_status(str(store), "live", spend_cap=1.0).settled >= 2, 20)
        assert _settled_steps(str(store), "live", None) == ["answer", "next"]


def test_queue_drain_leaves_the_waiting_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(PlainService, "_stop_when_draining", lambda self: None)
    hold = tmp_path / "drain-hold"
    monkeypatch.setattr(serve, "_claims_held", _until_file(str(hold)))
    store = tmp_path / "drain.sqlite"
    with _served(store, queue=True, workers=2, queue_size=8, tasks=all_tasks()) as (_s, base):
        assert _post(base, {"task": "note", "run_id": "wait", "input": {}})[0] == 202
        assert _until(lambda: _pool(base)[1].get("queued") == 1, 8)
        request_drain()
        hold.write_text("go", encoding="utf-8")
        refused, refused_body = _post(base, {"task": "note", "run_id": "late", "input": {}})
        assert (refused, refused_body["error"]) == (503, "Busy")
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            row = _job_row(store, "wait", None)
            assert row is not None and (row[0], row[1]) == ("", "waiting")
            time.sleep(0.02)
        assert run_status(str(store), "wait", spend_cap=1.0).settled == 0


def test_a_peer_picks_up_a_job_after_the_holder_drains(tmp_path: Path) -> None:
    store = tmp_path / "drain-peer.sqlite"
    with _child(store, workers=1, queue=True) as holder:
        base = holder.base
        assert _post(base, {"task": "slow", "run_id": "busy", "input": {"sleep": 2}})[0] == 202
        assert _post(base, {"task": "note", "run_id": "wait", "input": {}})[0] == 202
        assert _until(lambda: _busy_queued(base) == (1, 1), 8)
        assert _until(lambda: run_status(str(store), "busy", spend_cap=1.0).reserved >= 1, 8)
        holder.proc.send_signal(signal.SIGTERM)
        with _child(store, workers=1, queue=True) as peer:
            assert _until(lambda: _view(peer.base, "wait").get("settled") == 1, 15)
        holder.proc.wait(timeout=15)
        assert holder.proc.returncode == 0


def test_two_processes_accept_one_queue_row(tmp_path: Path) -> None:
    store = tmp_path / "race.sqlite"
    results: list[int] = []
    lock = threading.Lock()
    queue = {"workers": 1, "queue": True}
    with _child(store, **queue) as left, _child(store, **queue) as right:

        def post(base: str) -> None:
            status, _body = _post(base, {"task": "note", "run_id": "race", "input": {}})
            with lock:
                results.append(status)

        for thread in [_in_thread(post, left.base), _in_thread(post, right.base)]:
            thread.join(15)
        assert sorted(results) in ([202, 202], [202, 409])
        # The model call is settled a moment before the step lets its own reservation go.
        assert _until(lambda: run_status(str(store), "race", spend_cap=1.0).status == "done", 8)
        assert len(_settled_steps(str(store), "race", None)) == 1


def _idem(conn, key: str, result: str, lease: str = _PAST) -> None:
    conn.execute(
        "INSERT INTO idempotency(key, token, status, result, lease_expires_at) "
        "VALUES (?, 'control', 'completed', ?, ?)",
        (key, result, lease),
    )


def _plant_status(conn, run: str, lease: str | None, case: tuple) -> None:
    _open, failed, done, cancel, cap, wait, span = case
    _idem(conn, f"{run}:z:cancel", '{"kind":"cancel","reason":""}')
    if lease is not None:
        _idem(conn, f"{run}:open", "{}", lease)
    for flag, suffix, result in (
        (failed, "failed", '{"kind":"failed"}'),
        (done, "done", '{"kind":"done"}'),
        (cancel, "cancel", '{"kind":"cancel","reason":""}'),
        (cap, "spend_cap", '{"kind":"spend_cap"}'),
    ):
        if flag:
            _idem(conn, f"{run}:{suffix}", result)
    if wait != "none":
        _idem(
            conn,
            f"{run}:wait:reply:0",
            json.dumps({"kind": "wait", "status": wait, "name": "reply"}),
        )
    for owner, status in ((f"{run}:z", "ok"), *([(run, span)] if span != "none" else [])):
        conn.execute(
            "INSERT INTO spans(span_id, trace_id, parent_id, kind, name, status, detail, ordinal) "
            "VALUES (?, ?, '', 'run', 'run', ?, '', 0)",
            (f"{owner}:run", owner, status),
        )


def test_status_inside_the_cancel_transaction_matches(tmp_path: Path) -> None:
    from itertools import product

    path = tmp_path / "parity.sqlite"
    Store(str(path), migrate="create", policy=None).close()
    future = datetime.now(UTC) + timedelta(hours=1)
    leases = {
        "none": None,
        "live": future.isoformat(),
        "expired": _PAST,
        "naive": future.replace(tzinfo=None).isoformat(),
    }
    flags = (0, 1)
    axes = product(
        leases,
        flags,
        flags,
        flags,
        flags,
        ("none", "pending", "timed_out"),
        ("none", "ok", "error"),
    )
    db = Store(str(path), migrate="off", policy=None)
    try:
        for n, case in enumerate(axes):
            run_id = f"c{n}"
            with db.transaction() as conn:
                _plant_status(conn, run_id, leases[case[0]], case)
            outside = operator_status(str(path), run_id)
            with db.transaction() as conn:
                inside = operator_status(str(path), run_id, conn=conn)
            assert inside == outside, case
            if case == ("naive", 0, 0, 0, 0, "none", "none"):
                assert inside == "interrupted"
            if case == ("live", 0, 0, 0, 0, "none", "none"):
                assert inside == "running"
        assert n == 575
        # The status on the open transaction sees a mark it has not committed.
        with db.transaction() as conn:
            _idem(conn, "r1:done", '{"kind":"done"}')
            assert operator_status(str(path), "r1", conn=conn) == "done"
            assert operator_status(str(path), "r1") is None
    finally:
        db.close()


def test_a_job_cancelled_as_a_drain_begins_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release, real = threading.Event(), threading.Event(), PlainService._run_job

    def hold(self, job):
        entered.set()
        assert release.wait(5)
        return real(self, job)

    monkeypatch.setattr(PlainService, "_stop_when_draining", lambda self: None)
    monkeypatch.setattr(PlainService, "_run_job", hold)
    path = tmp_path / "claim-start.sqlite"
    # Claims may be held by a test that ran before in this process.
    _hold_claims(None)
    with _served(path, queue=True, workers=1) as (_service, base):
        try:
            assert _post(base, {"task": "note", "run_id": "held", "input": {}})[0] == 202
            assert entered.wait(8)
            assert _cancel(base, "held") == (200, {"run_id": "held", "status": "cancelled"})
            request_drain()
            release.set()
            assert _until(lambda: _job_row(path, "held", None) is None, 8)
            seen = _view(base, "held")
            assert (seen["status"], seen["settled"]) == ("cancelled", 0)
        finally:
            release.set()


@pytest.mark.parametrize(
    ("rows", "before"),
    [
        pytest.param(
            lambda conn: _plant_status(conn, "r", _PAST, ("expired", 0, 0, 0, 1, "none", "none")),
            "interrupted",
            id="attempt-died",
        ),
        pytest.param(
            lambda conn: _idem(conn, "r:spend_cap", '{"kind":"spend_cap"}'),
            "failed",
            id="spend-cap-only",
        ),
    ],
)
def test_a_stopped_run_is_still_cancelled(tmp_path: Path, rows, before: str) -> None:
    path = tmp_path / "stopped.sqlite"
    with Store(str(path), migrate="create", policy=None) as db, db.transaction() as conn:
        rows(conn)
    with _served(path) as (_service, base):
        assert _view(base, "r")["status"] == before
        assert _cancel(base, "r") == (200, {"run_id": "r", "status": "cancelled"})
        assert _view(base, "r")["status"] == "cancelled"


def _delay_drop(
    monkeypatch: pytest.MonkeyPatch, nth: int
) -> tuple[threading.Event, threading.Event]:
    """Hold the ``nth`` ``drop_job`` call until the returned release is set."""

    entered, release = threading.Event(), threading.Event()
    real = serve.drop_job
    calls = {"n": 0}

    def delayed(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == nth:
            entered.set()
            release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(serve, "drop_job", delayed)
    return entered, release


def test_a_slow_drop_does_not_cancel_and_a_repost_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = _delay_drop(monkeypatch, 1)
    path = tmp_path / "gap.sqlite"
    note = {"task": "note", "run_id": "ok1", "input": {}}
    with _served(path, queue=True, workers=1, tasks=all_tasks()) as (service, base):
        try:
            assert _post(base, note)[0] == 202
            assert entered.wait(8)
            assert _view(base, "ok1").get("status") == "done"
            status, refused = _cancel(base, "ok1")
            assert (status, refused["error"]) == (409, "Finished") and "ok1" in refused["detail"]
            assert _view(base, "ok1")["status"] == "done"
            before = len(service.models["note"].requests)
            # The worker still holds the run while it drops the job. The same body again is
            # accepted, and its job outlives the drop, so the run is started once more.
            assert _post(base, note) == (202, {"run_id": "ok1", "status": "running"})
            release.set()
            assert _until(
                lambda: (
                    _job_row(path, "ok1", None) is None
                    and (_view(base, "ok1").get("settled"), _view(base, "ok1").get("status"))
                    == (1, "done")
                ),
                8,
            )
            # The replay called no model.
            assert len(service.models["note"].requests) == before
        finally:
            release.set()


def test_a_failed_run_is_cancelled_while_its_job_is_being_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = _delay_drop(monkeypatch, 2)
    path = tmp_path / "refresh.sqlite"
    boom = {"task": "boom", "run_id": "bad", "input": {}}
    with _served(path, queue=True, workers=1, tasks=all_tasks()) as (_service, base):
        try:
            assert _post(base, boom)[0] == 202
            assert _until(lambda: _job_row(path, "bad", None) is None, 8)
            assert _post(base, boom)[0] == 202
            assert entered.wait(8)
            assert _view(base, "bad").get("status") == "failed"
            assert _cancel(base, "bad") == (200, {"run_id": "bad", "status": "cancelled"})
            assert _view(base, "bad").get("status") == "cancelled"
        finally:
            release.set()


@contextlib.contextmanager
def _repost_held_before_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int):
    """A failed run, posted again, whose new start a worker holds before the attempt opens.

    Yields ``(base, store path, task calls, claims, release)``.
    """

    entered, release = threading.Event(), threading.Event()
    calls, claims, block = {"n": 0}, {"n": 0}, {"on": False}
    real = Service._run_job

    def wrapped(self, job):
        claims["n"] += 1
        if block["on"]:
            entered.set()
            release.wait(30)
        return real(self, job)

    def counting(_call):
        calls["n"] += 1
        raise RuntimeError("test task failed")

    monkeypatch.setattr(Service, "_run_job", wrapped)
    path = tmp_path / "stale.sqlite"
    boom = {"task": "boom", "run_id": "bad", "input": {}}
    with _served(path, queue=True, workers=workers, tasks=all_tasks()) as (service, base):
        service.tasks["boom"] = counting
        try:
            assert _post(base, boom)[0] == 202
            assert _until(lambda: _view(base, "bad").get("status") == "failed", 8)
            assert _until(lambda: _job_row(path, "bad", None) is None, 8)
            block["on"] = True
            assert _post(base, boom)[0] == 202
            assert entered.wait(8)
            yield base, path, calls, claims, release
        finally:
            release.set()


def test_a_cancelled_repost_is_not_run(tmp_path: Path, monkeypatch) -> None:
    with _repost_held_before_open(tmp_path, monkeypatch, workers=1) as (base, _p, calls, _c, go):
        assert _cancel(base, "bad") == (200, {"run_id": "bad", "status": "cancelled"})
        go.set()
        assert _until(lambda: _view(base, "bad").get("status") == "cancelled", 8)
        assert calls["n"] == 1


def test_a_repost_while_a_worker_holds_the_run_is_accepted_and_started_again(
    tmp_path: Path, monkeypatch
) -> None:
    with _repost_held_before_open(tmp_path, monkeypatch, workers=2) as (
        base,
        path,
        calls,
        claims,
        go,
    ):
        assert claims["n"] == 2
        # Accepted, as the same body is while it is queued. The worker that took the older
        # job leaves it to the newer one, which another claim starts: the task runs once.
        assert _post(base, {"task": "boom", "run_id": "bad", "input": {}}) == (
            202,
            {"run_id": "bad", "status": "running"},
        )
        go.set()
        assert _until(lambda: calls["n"] == 2 and _job_row(path, "bad", None) is None, 8)
        assert _view(base, "bad").get("status") == "failed"
        assert claims["n"] == 3


def _refused_before_the_run(call):
    raise PolicyError(
        "the CRM refused the push: Authorization: Bearer sk-live-SECRET123456 for this hire"
    )


def test_a_job_refused_before_its_run_opened_reads_failed_with_why(tmp_path: Path) -> None:
    store = tmp_path / "queue.sqlite"
    with _served(store, queue=True, tasks={"push": _refused_before_the_run}) as (_service, base):
        assert _post(base, {"task": "push", "run_id": "push-1", "input": {}})[0] == 202
        assert _until(lambda: _get(base + "/runs/push-1")[1].get("status") == "failed", 10)
        looked, body = _get(base + "/runs/push-1")
    assert looked == 200
    assert body["failed"]["error"] == "PolicyError"
    assert "the CRM refused the push" in body["failed"]["message"]
    assert "SECRET123456" not in body["failed"]["message"]


def _enqueue(store: str, run_id: str = "r1") -> None:
    assert enqueue(store, task="t", run_id=run_id, data={"x": 1}, limit=10) == "accepted"


def _run_here(service: Service, job: Job) -> None:
    """What ``_pump`` does for one job: take a slot and the run's lock, then run it here."""

    assert service._acquire_slot()
    assert service._try_lock(job.run_id)
    service._run_job(job)


def test_a_failed_drop_keeps_the_job_and_the_next_turn_only_drops_it(
    tmp_path: Path, monkeypatch
) -> None:
    ran: list[str] = []

    def task(call):
        ran.append(call.run_id)
        return RunResult(call.run_id, "done", {}, (), ())

    service = Service(str(tmp_path / "q.sqlite"), queue=True, tasks={"t": task})
    _enqueue(service.store)
    real = serve.drop_job
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(serve, "drop_job", flaky)
    (job,) = queued(service.store)
    _run_here(service, job)
    assert ran == ["r1"]
    assert job_view(service.store, "r1") is not None
    assert not service._held("r1")
    _run_here(service, job)
    assert ran == ["r1"]
    assert job_view(service.store, "r1") is None


def test_an_interrupted_run_keeps_its_job(tmp_path: Path) -> None:
    def task(call):
        return RunResult(call.run_id, "interrupted", {}, (), ())

    service = Service(str(tmp_path / "q.sqlite"), queue=True, tasks={"t": task})
    _enqueue(service.store)
    (job,) = queued(service.store)
    _run_here(service, job)
    assert job_view(service.store, "r1") == job


def test_the_queue_is_empty_only_for_a_store_with_no_queue_yet(tmp_path: Path) -> None:
    missing = tmp_path / "missing.sqlite"
    assert queued(str(missing)) == []
    assert not missing.exists()
    bare = tmp_path / "bare.sqlite"
    sqlite3.connect(bare).close()
    assert queued(str(bare)) == []
    _enqueue(str(tmp_path / "one.sqlite"))
    assert [job.run_id for job in queued(str(tmp_path / "one.sqlite"))] == ["r1"]
    broken = tmp_path / "broken.sqlite"
    broken.write_bytes(b"not a database " * 100)
    with pytest.raises(sqlite3.DatabaseError):
        queued(str(broken))


# --- a run the queue accepted is never out of sight ----------------------------------------


def _tenanted(seen: list[tuple[str, dict]]):
    """A task function that runs for the tenant its ``Call`` names, and records each call."""

    def task(call: Call) -> Any:
        seen.append((call.tenant, dict(call.input)))
        return run(
            name="tenanted",
            goal="Write a note",
            steps=(Step("answer"),),
            store=call.store,
            model=lambda step: "ok",
            run_id=call.run_id,
            input=call.input or None,
            tenant_id=call.tenant,
        )

    return task


@contextlib.contextmanager
def _plain_service(store: Path, tasks: dict[str, Any]):
    service = PlainService(str(store), tasks=tasks)
    _host, port = service.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        service.stop()


def _health_of(store: str):
    with open_readonly(store) as reader:
        return check_health(reader)


def test_an_accepted_run_with_no_server_is_shown_flagged_and_started_by_tick(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "queue.sqlite")
    seen: list[tuple[str, dict]] = []
    tasks = {"tenanted": _tenanted(seen)}
    with fake_clock() as clock:
        # What a ``--queue`` server stores for a 202, and then it is killed: no server is left.
        given = {"task": "tenanted", "run_id": "q1", "data": {"who": "Dana"}, "tenant": "acme"}
        assert enqueue(store, limit=8, **given) == "accepted"
        assert stamp_served(store)

        view = run_view(store, "q1")
        assert (view["status"], view["task"], view["tenant"]) == ("queued", "tenanted", "acme")
        assert (view["input"], view["steps"], view["ready"]) == ({"who": "Dana"}, [], False)
        assert runs_main(["show", "q1", "--store", store]) == 0
        assert "status queued" in capsys.readouterr().out
        assert runs_main(["list", "--status", "queued", "--json", "--store", store]) == 0
        (listed,) = json.loads(capsys.readouterr().out)["runs"]
        assert (listed["run_id"], listed["task"], listed["tenant"]) == ("q1", "tenanted", "acme")

        # A server stamped the store a moment ago: the run is its to start, and health is ok.
        found = _health_of(store)
        assert (found.ok, found.queued, found.unserved) == (True, 1, ())
        assert tick(tasks, store) == [] and seen == []

        clock.advance(minutes=2)
        found = _health_of(store)
        assert (found.ok, found.queued, found.unserved) == (False, 1, ("q1",))
        assert found.body()["unserved_runs"] == ["q1"]
        assert "1 queued run(s) have no server" in found.words()
        assert runs_main(["health", "--store", store]) == 1
        capsys.readouterr()

        (ticked,) = tick(tasks, store)
        assert (ticked.run_id, ticked.task, ticked.outcome) == ("q1", "tenanted", "done")
        assert seen == [("acme", {"who": "Dana"})]
        assert job_view(store, "q1") is None
        done = run_view(store, "q1")
        assert (done["status"], done["tenant"]) == ("done", "acme")
        found = _health_of(store)
        assert (found.ok, found.queued, found.unserved) == (True, 0, ())
        assert tick(tasks, store) == []


def test_a_run_tick_finishes_after_its_queue_server_died_in_it_reads_done(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "queue.sqlite")
    dying = [False]

    def model(step) -> str:
        if step.step == "second" and dying[0]:
            os._exit(9)  # kill -9 of the queue server, inside the run
        return "ok"

    def slow(call: Call) -> RunResult:
        steps = (Step("first"), Step("second"))
        return run(
            name="slow", goal="g", steps=steps, store=call.store, model=model, run_id=call.run_id
        )

    tasks = {"slow": slow}
    with fake_clock() as clock:
        assert enqueue(store, limit=8, task="slow", run_id="z1", data={}) == "accepted"
        assert stamp_served(store)
        # The server's worker took the job, started the run and died in its second step.
        child = os.fork()
        if child == 0:
            dying[0] = True
            try:
                slow(Call(store=store, run_id="z1", input={}, spend_cap=1.0, account_cap=None))
            finally:
                os._exit(1)
        assert os.waitpid(child, 0)[1] >> 8 == 9
        assert run_view(store, "z1")["status"] == "running"
        clock.advance(seconds=40)  # past the lease, and still under the minute of ``unserved``
        (ticked,) = tick(tasks, store)
        assert (ticked.run_id, ticked.outcome) == ("z1", "done")
        # The start that finished the run was the job's: the run reads done everywhere.
        assert job_view(store, "z1") is None
        assert run_view(store, "z1")["status"] == "done"
        assert run_status(store, "z1").status == "done"
        assert runs_main(["list", "--json", "--store", store]) == 0
        (listed,) = json.loads(capsys.readouterr().out)["runs"]
        assert (listed["run_id"], listed["status"]) == ("z1", "done")
        clock.advance(minutes=2)
        found = _health_of(store)
        assert (found.ok, found.queued, found.unserved) == (True, 0, ())
        assert tick(tasks, store) == []


def test_tick_leaves_a_queued_run_it_has_no_task_for_and_stores_why_one_was_refused(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "queue.sqlite")

    def refuses(call: Call) -> Any:
        raise PolicyError("the policy rejected the run")

    with fake_clock() as clock:
        assert enqueue(store, task="gone", run_id="q1", data={}, limit=8) == "accepted"
        assert enqueue(store, task="refuses", run_id="q2", data={}, limit=8) == "accepted"
        clock.advance(minutes=2)
        first, second = tick({"refuses": refuses}, store)
    assert (first.run_id, first.outcome) == ("q1", "skipped")
    assert "no task named 'gone'" in first.detail
    assert job_view(store, "q1") is not None
    assert (second.run_id, second.outcome) == ("q2", "error")
    assert job_view(store, "q2") is None
    view = run_view(store, "q2")
    assert view["status"] == "failed"
    assert view["failed"]["error"] == "PolicyError"


def test_a_run_a_worker_starts_while_it_is_viewed_is_still_found(
    layout: tuple[str, str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    import keel.ops.report as report

    store, schema = layout
    said = enqueue(store, task="note", run_id="q1", data={}, schema=schema, limit=8)
    assert said == "accepted"
    look, looks = report.queued_in, []

    def worker_starts_before_the_queue_is_read(reader: Any) -> Any:
        looks.append(reader)
        if len(looks) == 1:
            # The view found no run; before it looks for the job, a worker runs it and
            # drops the job.
            with fake_clock() as clock:
                clock.advance(minutes=2)
                (ticked,) = tick(all_tasks(), store, schema=schema)
            assert ticked.outcome == "done" and job_view(store, "q1", schema=schema) is None
        return look(reader)

    monkeypatch.setattr(report, "queued_in", worker_starts_before_the_queue_is_read)
    # Postgres shows the moment the view began, SQLite reads it all again.
    first = run_view(store, "q1", schema=schema)["status"]
    assert first == ("queued" if store.startswith("postgresql") else "done")
    assert run_view(store, "q1", schema=schema)["status"] == "done"
    # A run with no job and no record is still unknown.
    with pytest.raises(UnknownRun):
        run_view(store, "nobody", schema=schema)


def test_a_server_without_the_queue_reads_a_queued_run_as_queued(tmp_path: Path) -> None:
    store = tmp_path / "queue.sqlite"
    assert enqueue(str(store), task="note", run_id="q1", data={}, limit=8) == "accepted"
    with _served(store, tasks=all_tasks()) as (_service, base):
        status, body = _get(base + "/runs/q1")
        assert (status, body["status"], body["task"]) == (200, "queued", "note")
        assert _get(base + "/health")[1]["queued_runs"] == 1
        assert _cancel(base, "q1") == (200, {"run_id": "q1", "status": "cancelled"})
    assert job_view(str(store), "q1") is None


@pytest.mark.parametrize("queue", [pytest.param(False, id="sync"), pytest.param(True, id="queue")])
def test_post_runs_names_the_tenant_and_refuses_a_field_it_does_not_know(
    tmp_path: Path, queue: bool
) -> None:
    seen: list[tuple[str, dict]] = []
    store = tmp_path / "tenant.sqlite"
    with _served(store, queue=queue, tasks={"tenanted": _tenanted(seen)}) as (_service, base):
        body = {"task": "tenanted", "run_id": "t1", "input": {"who": "Dana"}, "tenant": "acme"}
        assert _post(base, body)[0] == (202 if queue else 200)
        assert _until(lambda: _view(base, "t1").get("status") == "done", 8)
        view = _view(base, "t1")
        assert (view["tenant"], view["task"]) == ("acme", "tenanted")
        assert seen[0] == ("acme", {"who": "Dana"})
        # Until the worker has dropped the job, another body for its run is a Conflict.
        assert _until(lambda: _busy_queued(base)[0] == 0, 8)
        # A later start that names none gets the run's own; another tenant's is refused.
        assert _post(base, {"task": "tenanted", "run_id": "t1"})[0] == (202 if queue else 200)
        assert _until(lambda: len(seen) == 2, 8) and seen[1][0] == "acme"
        if not queue:
            status, refused = _post(base, {**body, "input": {}, "tenant": "other"})
            assert (status, refused["error"]) == (409, "InputMismatch")
            assert "tenant 'acme'" in refused["detail"]

        status, unknown = _post(base, {"task": "tenanted", "run_id": "t2", "tenent": "acme"})
        assert (status, unknown["error"]) == (400, "unknown field 'tenent'")
        assert "task, run_id, input and tenant" in unknown["detail"]
        assert _post(base, {"task": "tenanted", "run_id": "t2", "tenant": 7})[0] == 400
        assert _post(base, {"task": "tenanted", "run_id": "t2", "tenant": "  "})[0] == 400
        assert _get(base + "/runs/t2")[0] == 404


def test_an_app_task_refuses_another_tenant_in_the_body(tmp_path: Path) -> None:
    store = tmp_path / "app.sqlite"
    app = App(
        name="onboard",
        goal="Onboard a hire",
        steps=(Step("draft"),),
        model=lambda step: "ok",
        store=str(store),
        tenant_id="acme",
    )
    with _plain_service(store, {"onboard": app}) as base:
        status, refused = _post(base, {"task": "onboard", "run_id": "a1", "tenant": "other"})
        assert (status, refused["error"]) == (400, "tenant does not match the task")
        assert "tenant 'acme'" in refused["detail"]
        assert _get(base + "/runs/a1")[0] == 404
        assert _post(base, {"task": "onboard", "run_id": "a1", "tenant": "acme"})[0] == 200
