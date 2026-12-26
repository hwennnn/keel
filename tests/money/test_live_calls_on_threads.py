"""``live_complete`` on a thread or a pool job that a wrapped loop or a ``durable_tool`` started.
It counts toward the loop as on the loop's own thread, or it is refused before it is sent."""

import asyncio
import contextvars
import gc
import subprocess
import sys
import textwrap
import threading
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.support import store_case

import keel
from keel import Step, Tool, durable_tool, note_tool_cost, run, run_status
from keel.errors import BudgetExceeded
from keel.llm.factory import live_complete
from keel.llm.fake import FakeLLM
from keel.llm.types import Completion, CompletionRequest, Message
from keel.runtime.tool_run import tool_run
from keel.spend.caps import CapSource, holding_account_cap
from keel.spend.ledger import SpendLedger

Work = Callable[[], Any]


class _Live(FakeLLM):
    """Each reply costs $0.30, or ``cost``."""

    def __init__(self, cost: float = 0.3) -> None:
        super().__init__([], call_cost=cost)
        self.sent = 0
        self.cost = cost

    async def complete(self, request: Any) -> Completion:
        self.sent += 1
        return Completion(content="reply", priced_usd=self.cost, price_measured=True)


@pytest.fixture(autouse=True)
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "elsewhere.sqlite"
    monkeypatch.setenv("KEEL_LEDGER_PATH", str(path))
    monkeypatch.delenv("KEEL_THREAD_HOOK", raising=False)
    return path


def _spent_elsewhere(path: Path) -> float:
    if not path.exists():
        return 0.0
    with SpendLedger(str(path)) as ledger:
        return ledger.total("live")


def _start(work: Work) -> "Future[Any]":
    """``work`` on a plain thread."""

    done: Future[Any] = Future()

    def go() -> None:
        try:
            done.set_result(work())
        except BaseException as exc:
            done.set_exception(exc)

    threading.Thread(target=go).start()
    return done


def _on_thread(work: Work) -> Any:
    return _start(work).result(20)


def _on_pool(work: Work) -> Any:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(work).result(20)


def _on_map(work: Work) -> Any:
    with ThreadPoolExecutor(1) as pool:
        return list(pool.map(lambda _: work(), [1]))[0]


def _on_thread_of_a_thread(work: Work) -> Any:
    return _on_thread(lambda: _on_thread(work))


def _on_thread_of_a_job(work: Work) -> Any:
    return _on_pool(lambda: _on_thread(work))


def _on_job_of_a_thread(work: Work) -> Any:
    return _on_thread(lambda: _on_pool(work))


def _to_thread(work: Work) -> Any:
    async def go() -> Any:
        return await asyncio.to_thread(work)

    return asyncio.run(go())


STARTED = [
    _on_thread,
    _on_pool,
    _on_map,
    _on_thread_of_a_thread,
    _on_thread_of_a_job,
    _on_job_of_a_thread,
]
ALL = pytest.mark.parametrize("how", [*STARTED, _to_thread])


def _loop(store: str, run_id: str, cap: float = 0.7, **more: Any) -> Any:
    return keel.wrap(_Live(), spend_cap=cap, store=store, run_id=run_id, **more).as_run()


@ALL
@pytest.mark.parametrize("where", ["block", "tool", "lone"])
def test_a_call_on_a_thread_is_held_to_the_cap_of_the_loop(
    tmp_path: Path, backend: str, elsewhere: Path, how: Callable[[Work], Any], where: str
) -> None:
    store, run_id = store_case(tmp_path, backend, "threads-cap")
    client = _Live()

    def ask_three_times() -> None:
        for _ in range(3):
            how(lambda: live_complete("hi", client=client))

    if where == "lone":
        with _loop(store, run_id):
            pass
        with pytest.raises(BudgetExceeded):
            durable_tool(ask_three_times, name="look", store=store, run_id=run_id)()
    else:
        with pytest.raises(BudgetExceeded), _loop(store, run_id):
            if where == "tool":
                durable_tool(ask_three_times, name="look")()
            else:
                ask_three_times()
    assert client.sent == 2
    assert run_status(store, run_id).charged_usd == pytest.approx(0.6)
    assert not elsewhere.exists()


def test_calls_on_many_threads_at_once_stay_within_the_cap(
    tmp_path: Path, backend: str, elsewhere: Path
) -> None:
    store, run_id = store_case(tmp_path, backend, "threads-many")
    client = _Live()
    with pytest.raises(BudgetExceeded), _loop(store, run_id):
        jobs = [_start(lambda: live_complete("hi", client=client)) for _ in range(6)]
        for job in jobs:
            job.exception(20)
        jobs[0].result()
        raise next(exc for exc in (job.exception() for job in jobs) if exc)
    assert client.sent == 2
    assert run_status(store, run_id).charged_usd == pytest.approx(0.6)
    assert not elsewhere.exists()


@pytest.mark.parametrize("hook", ["1", "0"], ids=["hook-on", "hook-off"])
def test_a_pool_made_before_the_block(
    tmp_path: Path, elsewhere: Path, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    store, client = str(tmp_path / "s.sqlite"), _Live()

    def ask() -> str:
        return live_complete("hi", client=client)

    monkeypatch.setenv("KEEL_THREAD_HOOK", hook)
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda: None).result()
        with _loop(store, "r"):
            job = pool.submit(ask)
            if hook == "0":
                with pytest.raises(RuntimeError, match="did not inherit the run"):
                    job.result()
            else:
                job.result()
        inside = client.sent
        assert not elsewhere.exists()
        # The same worker, for work that has nothing to do with the loop.
        pool.submit(ask).result()
    assert inside == (0 if hook == "0" else 1)
    assert _spent_elsewhere(elsewhere) == pytest.approx(0.3)
    assert run_status(store, "r").charged_usd == pytest.approx(0.3 * inside)


@pytest.mark.parametrize("hook", ["1", "0"], ids=["hook-on", "hook-off"])
def test_a_worker_born_in_a_block_serves_others_after_it(
    tmp_path: Path, elsewhere: Path, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    client = _Live()
    monkeypatch.setenv("KEEL_THREAD_HOOK", hook)

    def ask() -> str:
        return live_complete("hi", client=client)

    async def go(pool: ThreadPoolExecutor) -> None:
        asyncio.get_running_loop().set_default_executor(pool)
        with _loop(str(tmp_path / "s.sqlite"), "r"):
            await asyncio.to_thread(ask)
        assert not elsewhere.exists()
        await asyncio.to_thread(ask)

    pool = ThreadPoolExecutor(1)
    asyncio.run(go(pool))
    assert client.sent == 2
    assert run_status(str(tmp_path / "s.sqlite"), "r").charged_usd == pytest.approx(0.3)
    assert _spent_elsewhere(elsewhere) == pytest.approx(0.3)


@pytest.mark.parametrize("how", STARTED)
def test_the_hook_turned_off_refuses_the_call(
    tmp_path: Path, elsewhere: Path, monkeypatch: pytest.MonkeyPatch, how: Callable[[Work], Any]
) -> None:
    monkeypatch.setenv("KEEL_THREAD_HOOK", "0")
    client = _Live()
    with _loop(str(tmp_path / "s.sqlite"), "r"):
        with pytest.raises(RuntimeError, match="did not inherit the run"):
            how(lambda: live_complete("hi", client=client))
        _to_thread(lambda: live_complete("hi", client=client))
    assert client.sent == 1
    assert run_status(str(tmp_path / "s.sqlite"), "r").charged_usd == pytest.approx(0.3)
    assert not elsewhere.exists()


@pytest.mark.parametrize("hook", ["1", "0"], ids=["hook-on", "hook-off"])
@pytest.mark.parametrize("how", ["thread", "pool", "to_thread"])
@pytest.mark.parametrize("where", ["block", "lone", "pinned"])
def test_a_thread_that_outlives_its_loop_makes_no_call(
    tmp_path: Path,
    elsewhere: Path,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    how: str,
    hook: str,
) -> None:
    store, client, ended = str(tmp_path / "s.sqlite"), _Live(), threading.Event()
    monkeypatch.setenv("KEEL_THREAD_HOOK", hook)

    def late() -> str:
        assert ended.wait(20)
        return live_complete("hi", client=client)

    async def go() -> None:
        with ThreadPoolExecutor(1) as pool:
            jobs: list[Any] = []

            def begin() -> None:
                if how == "thread":
                    jobs.append(asyncio.wrap_future(_start(late)))
                elif how == "pool":
                    jobs.append(asyncio.wrap_future(pool.submit(late)))
                else:
                    jobs.append(asyncio.ensure_future(asyncio.to_thread(late)))

            async def look() -> None:
                begin()
                await asyncio.sleep(0.05)

            tool = durable_tool(look, name="look", store=store, run_id="r")
            with _loop(store, "r"):
                if where == "block":
                    await look()
                elif where == "pinned":
                    await tool()
            if where == "lone":
                await tool()
            ended.set()
            if how == "to_thread":
                await jobs[0]
            else:
                with pytest.raises(RuntimeError, match="Wait for the thread inside the block"):
                    await jobs[0]

    asyncio.run(go())
    # ``asyncio.to_thread`` carries the context, not the thread: it stays as it was. The run that
    # a tool names goes on paying, and a block that ended does not.
    assert client.sent == (1 if how == "to_thread" else 0)
    paid = 0.3 * client.sent
    assert run_status(store, "r").charged_usd == pytest.approx(0 if where == "block" else paid)
    assert _spent_elsewhere(elsewhere) == pytest.approx(paid if where == "block" else 0)


def test_a_thread_that_outlives_its_tool_is_charged_to_the_open_loop(
    tmp_path: Path, elsewhere: Path
) -> None:
    store, client, returned = str(tmp_path / "s.sqlite"), _Live(), threading.Event()
    jobs: list[Future[Any]] = []

    def late() -> str:
        assert returned.wait(20)
        return live_complete("hi", client=client)

    with _loop(store, "r"):
        durable_tool(lambda: jobs.append(_start(late)), name="look")()
        returned.set()
        jobs[0].result(20)
    assert run_status(store, "r").charged_usd == pytest.approx(0.3)
    assert not elsewhere.exists()


@ALL
@pytest.mark.parametrize("hook", ["1", "0"], ids=["hook-on", "hook-off"])
def test_a_priced_tool_is_not_charged_again_for_its_threads(
    tmp_path: Path,
    elsewhere: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: Callable[[Work], Any],
    hook: str,
) -> None:
    monkeypatch.setenv("KEEL_THREAD_HOOK", hook)
    store, client = str(tmp_path / "s.sqlite"), _Live()

    def paid() -> None:
        how(lambda: live_complete("hi", client=client))
        note_tool_cost(0.3)

    with _loop(store, "r"):
        durable_tool(paid, name="paid", cost=0.3)()
    assert run_status(store, "r").charged_usd == pytest.approx(0.3)
    assert _spent_elsewhere(elsewhere) == pytest.approx(0.3)


@pytest.mark.parametrize("outer", ["tool", "model"])
@pytest.mark.parametrize("how", [_on_thread, _on_pool])
def test_a_thread_of_a_loop_inside_a_step_keeps_who_pays(
    tmp_path: Path, elsewhere: Path, how: Callable[[Work], Any], outer: str
) -> None:
    store, client = str(tmp_path / "s.sqlite"), _Live()

    def work() -> str:
        with _loop(store, "inner"):
            return str(how(lambda: live_complete("hi", client=client)))

    given: dict[str, Any] = {"steps": [Step("go", prompt="Write.")], "model": lambda step: work()}
    if outer == "tool":
        step = Step("go", tool="work", system="mail")
        given = {"steps": [step], "tools": [Tool("work", work)], "tool_allow": "mail"}
    run(name="t", goal="g", store=store, run_id="outer", spend_cap=1.0, **given)
    # A pool job has the loop in its context, a plain thread has the step alone.
    loop_pays = outer == "tool" and how is _on_pool
    assert run_status(store, "inner").charged_usd == pytest.approx(0.3 if loop_pays else 0)
    assert run_status(store, "outer").charged_usd == pytest.approx(0 if loop_pays else 0.3)
    assert not elsewhere.exists()


@pytest.mark.parametrize("how", [None, _on_thread, _on_pool])
def test_a_tool_that_still_runs_when_a_cap_stops_the_loop_makes_no_call(
    tmp_path: Path, backend: str, elsewhere: Path, how: Callable[[Work], Any] | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "threads-beside")
    client, cheap = _Live(), _Live(0.01)
    finished: list[int] = []

    def go(cap: float, ended: threading.Event | None) -> None:
        def look() -> str:
            assert ended is None or ended.wait(20)
            # It would fit under the cap, but the loop has stopped.
            ask: Work = lambda: live_complete("hi", client=cheap)  # noqa: E731
            ask() if how is None else how(ask)
            finished.append(1)
            return "seen"

        async def loop() -> None:
            with ThreadPoolExecutor(1) as pool:
                jobs: list[Future[Any]] = []
                try:
                    with _loop(store, run_id, cap):
                        tool = durable_tool(look, name="look")
                        asyncio.get_running_loop().set_default_executor(pool)
                        job = asyncio.ensure_future(asyncio.to_thread(tool))
                        jobs.append(job)  # type: ignore[arg-type]
                        if ended is None:
                            await job
                            return
                        await asyncio.sleep(0.3)
                        for _ in range(3):
                            live_complete("stop", client=client)
                finally:
                    if ended is not None:
                        ended.set()
                        with pytest.raises(BudgetExceeded):
                            await jobs[0]  # type: ignore[misc]

        asyncio.run(loop())

    with pytest.raises(BudgetExceeded):
        go(0.7, threading.Event())
    assert (client.sent, cheap.sent, finished) == (2, 0, [])
    assert run_status(store, run_id).charged_usd == pytest.approx(0.6)
    # Nothing was stored for the tool, so a start with room runs it.
    go(2.0, None)
    assert (client.sent, cheap.sent, finished) == (2, 1, [1])
    assert run_status(store, run_id).charged_usd == pytest.approx(0.61)
    assert not elsewhere.exists()


@pytest.mark.parametrize("how", [None, _on_thread, _on_pool])
def test_a_tool_that_still_runs_when_its_loop_ends_is_charged_to_the_run(
    tmp_path: Path, backend: str, elsewhere: Path, how: Callable[[Work], Any] | None
) -> None:
    store, run_id = store_case(tmp_path, backend, "threads-ends")
    client, begun, ended = _Live(), threading.Event(), threading.Event()

    def look() -> None:
        begun.set()
        assert ended.wait(20)
        for _ in range(3):
            ask: Work = lambda: live_complete("hi", client=client)  # noqa: E731
            ask() if how is None else how(ask)

    async def go() -> None:
        with _loop(store, run_id):
            job = asyncio.ensure_future(asyncio.to_thread(durable_tool(look, name="look")))
            await asyncio.to_thread(begun.wait, 20)
        ended.set()
        with pytest.raises(BudgetExceeded):
            await job

    asyncio.run(go())
    assert client.sent == 2
    assert run_status(store, run_id).charged_usd == pytest.approx(0.6)
    assert not elsewhere.exists()


@pytest.mark.parametrize("how", [_on_thread, _on_pool])
@pytest.mark.parametrize("where", ["block", "tool"])
@pytest.mark.parametrize("cap", ["tenant", "account"])
def test_the_tenant_and_account_caps_hold_on_a_thread(
    tmp_path: Path, backend: str, cap: str, where: str, how: Callable[[Work], Any]
) -> None:
    store, run_id = store_case(tmp_path, backend, f"threads-{cap}")
    policy = keel.Policy(
        tenant_caps={"acme": 0.2}, spend_cap=5.0, account_cap=9.0, tools=frozenset({"look"})
    )
    more = {"tenant_id": "acme", "policy": policy} if cap == "tenant" else {}
    client = _Live()

    def ask() -> None:
        how(lambda: live_complete("hi", client=client))

    # ``keel serve --account-cap`` holds what each task spends this way.
    source = CapSource("argument", "--account-cap", "raise it")
    held = holding_account_cap(store, None, 0.2 if cap == "account" else None, source)
    with held, pytest.raises(BudgetExceeded, match=cap), _loop(store, run_id, 5.0, **more):
        durable_tool(ask, name="look", system="look")() if where == "tool" else ask()
    assert client.sent == 0


@contextmanager
def _script(tmp_path: Path, body: str) -> Iterator[str]:
    """The output of ``body`` in a process of its own, which has not wrapped ``threading``."""

    head = """
        import sys, threading
        from concurrent.futures import ThreadPoolExecutor
        import keel
        from keel.llm.fake import FakeLLM
        from keel.llm.types import Completion

        class Live(FakeLLM):
            async def complete(self, request):
                return Completion(content="reply", priced_usd=0.3, price_measured=True)

        def loop(run_id="r"):
            wrapped = keel.wrap(
                Live([], call_cost=0.3), spend_cap=1.0, store="s.sqlite", run_id=run_id
            )
            return wrapped.as_run()
    """
    code = textwrap.dedent(head) + textwrap.dedent(body)
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    yield done.stdout


@pytest.mark.parametrize("step_first", [False, True])
@pytest.mark.parametrize("loaded", ["before", "in-the-block"])
def test_the_run_pays_whether_or_not_the_process_ran_a_step(
    tmp_path: Path, step_first: bool, loaded: str
) -> None:
    body = f"""
        if {step_first}:
            keel.run(name="t", goal="g", steps=[keel.Step("go", tool="work", system="mail")],
                     tools=[keel.Tool("work", lambda: 1)], tool_allow="mail",
                     store="first.sqlite", run_id="first")
        if {loaded == "before"}:
            import keel.llm.factory
        with loop():
            from keel.llm.factory import live_complete
            ask = lambda: live_complete("hi", client=Live([], call_cost=0.3))
            thread = threading.Thread(target=ask); thread.start(); thread.join()
            with ThreadPoolExecutor(1) as pool:
                pool.submit(ask).result()
        print(round(keel.run_status("s.sqlite", "r").charged_usd, 2))
    """
    with _script(tmp_path, body) as said:
        assert said.split() == ["0.6"]


def test_a_loop_wraps_threading_only_for_live_complete_and_leaves_tools_in_a_pool_alone(
    tmp_path: Path,
) -> None:
    # A tool with no run id has no run in a pool job. Were it given one now, a run that a release
    # before started would find other step names for its tools, and could run one again.
    body = """
        init, submit = threading.Thread.__init__, ThreadPoolExecutor.submit
        with loop():
            pass
        print("keel.llm.factory" in sys.modules, threading.Thread.__init__ is init,
              ThreadPoolExecutor.submit is submit)
        import keel.llm.factory
        print(threading.Thread.__init__ is init)
        with loop("other"), ThreadPoolExecutor(1) as pool:
            tool = keel.durable_tool(lambda: 1, name="look")
            print(type(pool.submit(tool).exception()).__name__)
    """
    with _script(tmp_path, body) as said:
        assert said.split() == ["False", "True", "True", "False", "ValueError"]


class _Asking(_Live):
    """A model client that does ``work`` before each reply. Its own part is free."""

    def __init__(self, work: Work) -> None:
        super().__init__(0.0)
        self.work = work

    async def complete(self, request: Any) -> Completion:
        self.work()
        return await super().complete(request)


@pytest.mark.parametrize("how", STARTED)
def test_a_thread_that_a_models_client_starts_is_held_to_the_cap_of_the_turn(
    tmp_path: Path, backend: str, elsewhere: Path, how: Callable[[Work], Any]
) -> None:
    store, run_id = store_case(tmp_path, backend, "threads-client")
    guard = _Live()

    def ask_twenty_times() -> None:
        for _ in range(20):
            how(lambda: live_complete("is this safe?", client=guard))

    question = CompletionRequest(messages=[Message(role="user", content="hi")])
    model = keel.wrap(_Asking(ask_twenty_times), spend_cap=1.0, store=store, run_id=run_id)
    with pytest.raises(BudgetExceeded), model.as_run():
        asyncio.run(model.complete(question))
    assert guard.sent == 3
    assert run_status(store, run_id).charged_usd == pytest.approx(0.9)
    assert not elsewhere.exists()


@pytest.mark.parametrize("turn_on", ["the-block", "the-thread"])
def test_a_turn_of_another_run_pays_for_the_calls_its_client_makes(
    tmp_path: Path, backend: str, elsewhere: Path, turn_on: str
) -> None:
    store, outer = store_case(tmp_path, backend, "threads-outer")
    inner, guard = f"{outer}-inner", _Live()

    def ask() -> str:
        return live_complete("is this safe?", client=guard)

    # The client asks on a thread of its own, or the whole turn runs on a thread.
    client = _Asking(ask if turn_on == "the-thread" else lambda: _on_thread(ask))
    model = keel.wrap(client, spend_cap=1.0, store=store, run_id=inner)
    question = CompletionRequest(messages=[Message(role="user", content="hi")])

    def turn() -> object:
        return asyncio.run(model.complete(question))

    with _loop(store, outer), model:
        _on_thread(turn) if turn_on == "the-thread" else turn()
    assert guard.sent == 1
    assert run_status(store, inner).charged_usd == pytest.approx(0.3)
    assert run_status(store, outer).charged_usd == pytest.approx(0)
    assert not elsewhere.exists()


def test_a_shared_worker_born_in_a_model_step_does_not_keep_the_step(tmp_path: Path) -> None:
    # In a process of its own: once a tool step ran, a pool job gets a copy of the context.
    body = """
        from keel.llm.factory import live_complete
        from keel.llm.types import Completion
        import contextvars
        with loop("first"):
            pass
        pool, client = ThreadPoolExecutor(1), Live([], call_cost=0.3)
        def ask():
            return pool.submit(lambda: live_complete("hi", client=client)).result()
        class Client(Live):
            async def complete(self, request):
                pool.submit(int).result()
                outside = threading.Thread(target=contextvars.Context().run, args=(ask,))
                outside.start()
                outside.join()
                return Completion(content="x", priced_usd=0.0, price_measured=True)
        keel.run(name="t", goal="g", store="s.sqlite", run_id="step", spend_cap=1.0,
                 steps=[keel.Step("go", prompt="Write.")], model=Client([], call_cost=0.0))
        with loop("later"):
            ask()
        ask()
        for run_id in ("step", "later"):
            print(round(float(keel.run_status("s.sqlite", run_id).charged_usd), 2))
        from keel.spend.ledger import SpendLedger
        print(round(SpendLedger("elsewhere.sqlite").total("live"), 2))
    """
    with _script(tmp_path, body) as said:
        assert said.split() == ["0.0", "0.3", "0.6"]


@pytest.mark.parametrize("ended", [False, True], ids=["block-open", "block-over"])
def test_work_brought_to_a_thread_of_a_block_is_not_the_blocks(
    tmp_path: Path, elsewhere: Path, ended: bool
) -> None:
    """A web server's worker threads and a background event loop run each caller's work in the
    caller's own context, whichever block started the thread."""

    store, client = str(tmp_path / "s.sqlite"), _Live()
    events = asyncio.new_event_loop()

    async def ask() -> str:
        return live_complete("hi", client=client)

    def bring() -> str:
        return asyncio.run_coroutine_threadsafe(ask(), events).result(20)

    try:
        with _loop(store, "r"):
            worker = threading.Thread(target=events.run_forever)
            worker.start()
            bring()
            if not ended:
                contextvars.Context().run(bring)
        if ended:
            bring()
        with _loop(store, "other"):
            bring()
    finally:
        events.call_soon_threadsafe(events.stop)
        worker.join(20)
        events.close()
    assert client.sent == 3
    assert run_status(store, "r").charged_usd == pytest.approx(0.3)
    assert run_status(store, "other").charged_usd == pytest.approx(0.3)
    assert _spent_elsewhere(elsewhere) == pytest.approx(0.3)


@pytest.mark.parametrize("hook", ["1", "0"], ids=["hook-on", "hook-off"])
def test_a_refusal_names_no_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook: str) -> None:
    # The worker of one tenant's block can serve another tenant after it.
    monkeypatch.setenv("KEEL_THREAD_HOOK", hook)
    ended, jobs = threading.Event(), []

    def late() -> str:
        assert ended.wait(20)
        return live_complete("hi", client=_Live())

    with _loop(str(tmp_path / "s.sqlite"), "tenant-a-run"):
        jobs.append(_start(late))
        if hook == "0":
            now = _start(lambda: live_complete("hi", client=_Live())).exception(20)
            assert "KEEL_THREAD_HOOK" in str(now) and "tenant-a-run" not in str(now)
    ended.set()
    said = str(jobs[0].exception(20))
    assert "Wait for the thread inside the block" in said and "tenant-a-run" not in said


@pytest.mark.parametrize("how", [_on_thread, _on_pool, _to_thread])
def test_the_client_sees_the_threads_own_context_variables(
    tmp_path: Path, how: Callable[[Work], Any]
) -> None:
    span: contextvars.ContextVar[str] = contextvars.ContextVar("span", default="none")
    seen: list[str] = []

    def work() -> str:
        span.set("the thread's")
        return live_complete("hi", client=_Asking(lambda: seen.append(span.get())))

    span.set("the block's")
    with _loop(str(tmp_path / "s.sqlite"), "r"):
        how(work)
    assert seen == ["the thread's"]


@pytest.mark.parametrize("start", ["thread", "pool"])
def test_a_chain_of_blocks_keeps_no_earlier_block(tmp_path: Path, start: str) -> None:
    """Each block starts the thread or the job that opens the next one."""

    blocks: list[weakref.ref[Any]] = []
    threads: list[threading.Thread] = []
    read: Future[list[int]] = Future()

    def alive() -> list[int]:
        # A thread keeps the block it was started in until it ends, so each earlier one has to
        # have ended. The last one reads this itself: a chain that is kept hangs on it.
        while threads:
            threads.pop().join(20)
        gc.collect()
        return [number for number, block in enumerate(blocks) if block() is not None]

    def link(number: int, pool: ThreadPoolExecutor) -> None:
        try:
            if number == 6:
                read.set_result(alive())
                return
            if start == "thread":
                threads.append(threading.current_thread())
            with _loop(str(tmp_path / "s.sqlite"), f"r{number}"):
                blocks.append(weakref.ref(tool_run.get()))
                if start == "pool":
                    pool.submit(link, number + 1, pool)
                else:
                    threading.Thread(target=link, args=(number + 1, pool)).start()
        except BaseException as exc:
            read.set_exception(exc)

    with ThreadPoolExecutor(1) as pool:
        _start(lambda: link(0, pool)).result(20)
        kept = read.result(60)
    # The last thread or job keeps the block that started it, and in a pool the one before too.
    # The pool's worker keeps the block it was born in.
    assert not set(kept) & {1, 2, 3}, kept
