"""A deploy that changes the step list while a run is in flight: work is stored under step
names, so a start that drops a step with stored work is refused and changes nothing."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from tests.serve_support import _get, _post
from tests.support import request_of, store_case

from keel import (
    KeelError,
    Step,
    StepInput,
    TaskChanged,
    Tool,
    approve,
    current_step_key,
    run,
    run_report,
    run_status,
)
from keel.runtime.tasks import Call
from keel.serve.app import Service


class _Purchasing:
    """A purchasing system that cannot dedupe: each create makes a new order."""

    def __init__(self) -> None:
        self.orders: dict[str, str] = {}
        self.lookups: list[str] = []
        self.lose_reply = False
        self._lock = threading.Lock()

    def create(self) -> dict:
        with self._lock:
            po_id = f"PO-{len(self.orders) + 1}"
            self.orders[po_id] = current_step_key()
        if self.lose_reply:
            self.lose_reply = False
            raise TimeoutError("the purchasing system stored the order, then timed out")
        return {"po_id": po_id}

    def find(self) -> dict | None:
        ref = current_step_key()
        self.lookups.append(ref)
        for po_id, stored_ref in self.orders.items():
            if stored_ref == ref:
                return {"po_id": po_id}
        return None


def _steps(write: str = "create_po", wait: str = "countersigned") -> tuple[Step, ...]:
    return (
        Step("draft", prompt="Draft the renewal."),
        Step("payment_ok", approval=True),
        Step(write, tool="create_po", system="purchasing"),
        Step(wait, wait=True),
    )


def _draft(step: StepInput) -> str:
    return f"draft for {step.step}"


def _start(store: str, run_id: str, systems: _Purchasing, steps: tuple[Step, ...], **extra):
    return run(
        name="renewal",
        goal="Renew the contract and raise the purchase order.",
        steps=steps,
        tools=(Tool("create_po", systems.create, reconcile=systems.find),),
        store=store,
        run_id=run_id,
        model=_draft,
        tool_allow={"purchasing"},
        **extra,
    )


def _waiting_for_signature(store: str, run_id: str, systems: _Purchasing) -> None:
    _start(store, run_id, systems, _steps())
    approve(store, run_id, "payment_ok", by="cfo", request=request_of(store, run_id, "payment_ok"))
    result = _start(store, run_id, systems, _steps())
    assert result.status == "waiting" and result.waiting_on is not None
    assert result.waiting_on.step == "countersigned"
    assert len(systems.orders) == 1


def _step_names(store: str, run_id: str) -> list[str]:
    return [step["name"] for step in run_report(store, run_id)["steps"]]


def test_a_start_that_drops_a_step_with_stored_work_is_refused_and_changes_nothing(
    tmp_path: Path, backend: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "refused")
    systems = _Purchasing()
    _waiting_for_signature(store, run_id, systems)
    before = run_report(store, run_id)

    with pytest.raises(TaskChanged) as refused:
        _start(store, run_id, systems, _steps(write="raise_po"))
    # A start that only replays, since every step it lists has work, still may not leave out
    # steps that have work too.
    with pytest.raises(TaskChanged, match="create_po, countersigned"):
        _start(store, run_id, systems, _steps()[:2])

    assert isinstance(refused.value, KeelError) and isinstance(refused.value, ValueError)
    assert refused.value.missing == ["create_po"]
    assert "create_po" in str(refused.value) and "new run id" in str(refused.value)
    assert len(systems.orders) == 1
    assert run_report(store, run_id) == before
    assert run_status(store, run_id).status == "waiting"
    assert _step_names(store, run_id) == [step.name for step in _steps()]


def test_a_start_that_leaves_out_an_open_wait_is_refused(tmp_path: Path, backend: str) -> None:
    """A wait the run reached is stored work, even with no signal: leaving it out is refused."""

    store, run_id = store_case(tmp_path, backend, "open-wait")
    steps = (Step("a"), Step("b"), Step("c", wait=True))

    def start(listed: tuple[Step, ...]):
        model = lambda step: step.step.upper()  # noqa: E731
        return run(name="t", goal="g", steps=listed, store=store, run_id=run_id, model=model)

    assert start(steps).status == "waiting"
    before = run_report(store, run_id)

    with pytest.raises(TaskChanged) as caught:
        start(steps[:2])

    assert caught.value.missing == ["c"]
    assert run_report(store, run_id) == before
    assert run_status(store, run_id).status == "waiting"
    assert _step_names(store, run_id) == ["a", "b", "c"]


def test_new_steps_and_unstarted_removed_steps_are_admitted(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "added")
    systems = _Purchasing()
    _start(store, run_id, systems, _steps())
    approve(store, run_id, "payment_ok", by="cfo", request=request_of(store, run_id, "payment_ok"))
    # A step added before the passed approval, and the unstarted wait taken out.
    steps = (_steps()[0], Step("summary", prompt="Summarise."), *_steps()[1:3])

    result = _start(store, run_id, systems, steps)

    assert result.status == "done"
    assert result.outputs["summary"] == {"text": "draft for summary"}
    assert len(systems.orders) == 1


def test_reordered_steps_replay_by_name(tmp_path: Path, backend: str) -> None:
    store, run_id = store_case(tmp_path, backend, "order")
    systems = _Purchasing()
    _waiting_for_signature(store, run_id, systems)
    swapped = (_steps()[1], _steps()[0], *_steps()[2:])

    result = _start(store, run_id, systems, swapped)

    assert result.status == "waiting"
    assert list(result.replayed) == ["payment_ok", "draft", "create_po"]
    assert len(systems.orders) == 1
    listed = [step["name"] for step in run_report(store, run_id)["steps"]]
    assert listed == ["payment_ok", "draft", "create_po", "countersigned"]


class _Deploy:
    """A task table whose step list a test changes, as a deploy would."""

    def __init__(self) -> None:
        self.systems = _Purchasing()
        self.steps = _steps()

    def renewal(self, call: Call):
        lease = call.lease_seconds
        return _start(call.store, call.run_id, self.systems, self.steps, lease_seconds=lease)


def test_http_start_answers_409(tmp_path: Path) -> None:
    store, deploy = str(tmp_path / "serve.sqlite"), _Deploy()
    _waiting_for_signature(store, "web", deploy.systems)
    deploy.steps = _steps(write="raise_po")
    service = Service(store, tasks={"renewal": deploy.renewal})
    _host, port = service.start()
    base = f"http://127.0.0.1:{port}"
    try:
        refused, body = _post(base, {"task": "renewal", "run_id": "web"})
    finally:
        service.stop()
    assert refused == 409 and body["error"] == "TaskChanged" and "create_po" in body["detail"]
    assert len(deploy.systems.orders) == 1


def _parked(store: str, run_id: str, names: list[str], **extra):
    def step(name: str) -> Step:
        if name.startswith("w_"):
            return Step(name, wait=True)
        if name.startswith("ap_"):
            return Step(name, approval=True)
        return Step(name)

    steps = tuple(step(name) for name in names)
    return run(
        name="parked",
        goal="Wait for people.",
        steps=steps,
        store=store,
        run_id=run_id,
        model=lambda step: step.step,
        **extra,
    )


def _readers(store: str, run_id: str) -> dict[str, set[str | None]]:
    """The status and the waited-on step each surface reports, as sets."""

    service = Service(store, tasks={})
    _host, port = service.start()
    try:
        code, http = _get(f"http://127.0.0.1:{port}/runs/{run_id}")
    finally:
        service.stop()
    assert code == 200

    def keel(*args: str) -> dict:
        argv = [sys.executable, "-m", "keel", "runs", *args, "--store", store, "--json"]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60, check=True)
        return json.loads(done.stdout)

    row = next(r for r in keel("list")["runs"] if r["run_id"] == run_id)
    show = keel("show", run_id)
    status = run_status(store, run_id)

    def step(on: dict | None, field: str = "step") -> str | None:
        return None if on is None else str(on[field])

    return {
        "status": {status.status, http["status"], row["status"], show["status"]},
        "waiting_on": {
            status.wait_name or None,
            step(http["waiting_on"]),
            step(row["waiting_on"]),
            step(show["waiting_on"]),
            step(show["wait"], "name"),
        },
    }


def test_readers_name_the_first_open_wait_in_task_order(tmp_path: Path, backend: str) -> None:
    """A deploy put a new wait before the one the run reached, so two waits are open."""

    store, run_id = store_case(tmp_path, backend, "order-waits")
    assert _parked(store, run_id, ["a", "w_b"]).status == "waiting"

    result = _parked(store, run_id, ["a", "w_c", "w_b"])

    assert result.waiting_on is not None and result.waiting_on.step == "w_c"
    assert _readers(store, run_id) == {"status": {"waiting"}, "waiting_on": {"w_c"}}
