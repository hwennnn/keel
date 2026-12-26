"""Two prompts asked at once under an agent SDK, a killed process, and what the next start does."""

import asyncio
import os
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from tests import two_prompts
from tests.chaos_run import expire_leases
from tests.support import store_case
from tests.two_prompts import POINTS, World

from keel import LeaseHeld, StepMismatch, run_status
from keel.ops.report import run_report
from keel.store.db import Store
from keel.wrappers.store_layers import ASKED_SUFFIX, beside, note_failed_try

_PACKAGES = {"pydantic_ai": "pydantic_ai", "langgraph": "langchain", "openai_agents": "agents"}
_ROOT = Path(__file__).resolve().parents[2]
Killed = Callable[[Sequence[int]], "list[Case]"]
# Each prompt's own answer.
_BOTH = {"ann": "mailed ann", "bob": "mailed bob"}
_SECOND_MAILED = POINTS.index("the second mail's result is stored")
_BOTH_REPLIED = POINTS.index("both replies are stored")
_AHEAD = POINTS.index("the second prompt has its last reply, and the first mail is not out")
_ORDERS = pytest.mark.parametrize("order", [("ann", "bob"), ("bob", "ann")], ids="-".join)


class Case(NamedTuple):
    sdk: str
    store: str
    run_id: str
    world: World

    def ends(self, *people: str, **options: Any) -> dict[str, Any]:
        """Start the run. How each prompt ended: its answer or its error."""

        return two_prompts.start(self.sdk, self.store, self.run_id, self.world, people, **options)

    def start(self, *people: str, **options: Any) -> dict[str, Any]:
        """``ends``, with the type of each error."""

        ends = self.ends(*people, **options)
        return {to: end if isinstance(end, str) else type(end) for to, end in ends.items()}

    def mails(self) -> Counter[str]:
        return Counter(to for to, _ in self.world.mails)

    def notes(self) -> list[str]:
        """The keys of the rows that say which prompts were asked at once."""

        with Store(self.store, policy=None) as db:
            rows = db.fetchall(
                "SELECT key FROM idempotency WHERE key LIKE ? AND key LIKE ?",
                (f"{self.run_id}:%", f"%{ASKED_SUFFIX}"),
            )
        return [str(row["key"]) for row in rows]

    def forget(self) -> None:
        """Leave the store as Keel 0.6.1 and earlier would have, without those rows."""

        notes = self.notes()
        assert notes
        with Store(self.store, policy=None) as db, db.transaction() as conn:
            for key in notes:
                conn.execute("DELETE FROM idempotency WHERE key = ?", (key,))


@pytest.fixture(params=sorted(_PACKAGES))
def sdk(request: pytest.FixtureRequest) -> str:
    pytest.importorskip(_PACKAGES[request.param])
    return str(request.param)


@pytest.fixture
def killed(sdk: str, backend: str, tmp_path: Path) -> Killed:
    """``killed(points)``: a run for each, whose process was killed there with ``kill -9``."""

    def kill(points: Sequence[int]) -> list[Case]:
        store, name = store_case(tmp_path, backend, "two")
        runs = [f"{name}-{n}-{point}" for n, point in enumerate(points)]
        path = os.pathsep.join(map(str, (_ROOT / "src", _ROOT / "tests", _ROOT)))
        died = subprocess.run(
            [sys.executable, two_prompts.__file__, sdk, store, str(tmp_path), *runs],
            env={**os.environ, "PYTHONPATH": path, "PYDANTIC_AI_NO_BANNER": "1"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert died.returncode == -signal.SIGKILL, died.stderr
        for run_id in runs:
            expire_leases(store, run_id)
        return [Case(sdk, store, run_id, World(tmp_path / run_id)) for run_id in runs]

    return kill


@_ORDERS
def test_a_kill_at_any_point_sends_each_mail_once(killed: Killed, order: tuple[str, str]) -> None:
    """Whichever prompt the next start asks first. A mail that went out before its result was
    stored is sent again under the key it had, as with one prompt: the mail service sees it."""

    points = [point for point in POINTS if POINTS.index(point) != _AHEAD]
    for case, point in zip(killed([POINTS.index(p) for p in points]), points, strict=True):
        said = {to for to, _ in case.world.mails}
        ends = case.start(*order)
        assert ends == _BOTH, (point, ends)
        for to in order:
            keys = [key for sent_to, key in case.world.mails if sent_to == to]
            assert len(set(keys)) == 1, (point, to, keys)
            again = "is not stored" in point and to in said
            assert len(keys) <= 1 + again, (point, to, keys)
        asked = len(case.world.asked)
        assert case.start(*order[::-1]) == _BOTH, point
        assert len(case.world.asked) == asked, point
        assert run_status(case.store, case.run_id).status == "done"


_VERSIONS = pytest.mark.parametrize("old", [False, True], ids=["this version", "0.6.1 and earlier"])


@_VERSIONS
@pytest.mark.parametrize(
    ("changed", "order"),
    [("bob", ("ann", "bob")), ("bob", ("bob", "ann")), ("ann", ("ann", "bob"))],
)
def test_a_changed_prompt_is_refused_while_a_stored_reply_waits_for_its_own(
    killed: Killed, changed: str, order: tuple[str, str], old: bool
) -> None:
    """The second prompt's mail is out. A prompt the run does not know may be that one with
    another text, so nothing is sent for it. The prompts the run was started with go on."""

    (case,) = killed([_SECOND_MAILED])
    if old:
        case.forget()
    texts = {changed: f"please mail {changed}"}
    for _ in range(2):
        asked = case.world.asked.count(changed)
        assert case.start(*order, texts=texts, at_once=False)[changed] is StepMismatch
        assert case.world.asked.count(changed) == asked
    assert case.mails()["bob"] == 1
    # The one that is ahead goes first: see the known limit below.
    known = ("ann", "bob") if case.mails()["ann"] else ("bob", "ann")
    assert case.start(*known, at_once=False) == _BOTH
    assert case.mails() == {"ann": 1, "bob": 1}


def test_a_store_of_an_older_version_goes_on_where_the_prompts_can_be_told_apart(
    killed: Killed,
) -> None:
    """It does not say which prompts were asked. The one with a stored reply gets it. The other
    is refused before that, and it goes on once no stored reply waits."""

    (case,) = killed([_SECOND_MAILED])
    case.forget()
    sent = len(case.world.asked)
    with pytest.raises(StepMismatch, match="ask the ones with a stored reply first"):
        raise case.ends("ann")["ann"]
    assert len(case.world.asked) == sent
    assert case.start("bob", "ann", at_once=False) == _BOTH
    # Now the run knows the other one too, and their order is free.
    assert len(case.notes()) == 1
    asked = len(case.world.asked)
    assert case.start("ann", "bob", at_once=False) == _BOTH
    assert len(case.world.asked) == asked
    assert case.mails() == {"ann": 1, "bob": 1}


def test_a_changed_prompt_is_refused_after_both_replies_were_stored(killed: Killed) -> None:
    (case,) = killed([_BOTH_REPLIED])
    for order in (("ann", "bob"), ("bob", "ann")):
        ends = case.start(*order, texts={"bob": "please mail bob"}, at_once=False)
        assert ends["bob"] is StepMismatch
    # ``ann`` is ahead now and goes first: see the known limit below.
    assert case.start("ann", "bob", at_once=False) == _BOTH
    assert case.mails() == {"ann": 1, "bob": 1}


def test_a_third_prompt_the_run_never_asked_goes_on_after_the_known_ones(killed: Killed) -> None:
    (case,) = killed([_SECOND_MAILED])
    assert case.start("cat", "bob", "ann", at_once=False)["cat"] is StepMismatch
    for _ in range(2):
        assert case.start("bob", "ann", "cat", at_once=False) == {**_BOTH, "cat": "mailed cat"}
    assert case.mails() == {"ann": 1, "bob": 1, "cat": 1}


def test_three_prompts_at_once_go_on_in_any_order(killed: Killed) -> None:
    """The third one waited for its reply too, and is asked again under its own name."""

    (case,) = killed([0])
    for order in (("cat", "bob", "ann"), ("bob", "ann", "cat"), ("ann", "cat", "bob")):
        assert case.start(*order) == {**_BOTH, "cat": "mailed cat"}
    assert case.mails() == {"ann": 1, "bob": 1, "cat": 1}


def test_a_prompt_that_only_failed_leaves_no_reply_that_waits(backend: str, tmp_path: Path) -> None:
    store, run_id = store_case(tmp_path, backend, "failed")
    note_failed_try(db := Store(store), f"{run_id}:turn-0~abc", RuntimeError("no"))
    with db:
        assert beside(db, run_id, "turn-0~") == (frozenset(), {}, {})


def _fresh(sdk: str, backend: str, tmp_path: Path) -> Case:
    store, run_id = store_case(tmp_path, backend, "fresh")
    return Case(sdk, store, run_id, World(tmp_path / f"{run_id}.log", _slowly))


async def _slowly(who: str, stage: str) -> None:
    """Every reply takes long enough for the other prompt to go out meanwhile."""

    await asyncio.sleep(0.2 if stage.startswith("reply") else 0)


def test_one_prompt_at_a_time_writes_nothing_more(sdk: str, backend: str, tmp_path: Path) -> None:
    case = _fresh(sdk, backend, tmp_path)
    for order in (("ann", "bob"), ("ann", "bob"), ("bob", "ann")):
        assert case.start(*order, at_once=False) == _BOTH
        assert case.notes() == []
    assert len(case.world.asked) == 4
    assert case.mails() == {"ann": 1, "bob": 1}


def test_the_same_prompt_asked_twice_at_once_is_one_turn_and_one_mail(
    sdk: str, backend: str, tmp_path: Path
) -> None:
    """The second asker is told that the turn is held. A later start gives both the reply."""

    both = {"ann": "mailed ann", "bob": "mailed ann"}
    case = _fresh(sdk, backend, tmp_path)
    texts = {"bob": "mail ann"}
    ends = case.start("ann", "bob", texts=texts)
    assert ends == {**both, "bob": LeaseHeld}
    assert case.start("ann", "bob", texts=texts) == both
    assert len(case.world.asked) == 2
    assert case.mails() == {"ann": 1}
    assert case.notes() == []


def test_the_rows_that_say_what_was_asked_are_no_step(
    sdk: str, backend: str, tmp_path: Path
) -> None:
    """No view shows them, and they hold no text of a prompt."""

    case = _fresh(sdk, backend, tmp_path)
    assert case.start("ann", "bob") == _BOTH
    assert case.notes()
    with_rows = [one(case.store, case.run_id) for one in (run_status, run_report)]
    with Store(case.store, policy=None) as db:
        for key in case.notes():
            row = db.fetchone("SELECT result FROM idempotency WHERE key = ?", (key,))
            assert "mail" not in str(row["result"])
    case.forget()
    assert [one(case.store, case.run_id) for one in (run_status, run_report)] == with_rows


def test_known_limit_the_prompt_that_was_behind_is_refused_at_its_second_turn(
    killed: Killed,
) -> None:
    """The page on crash cases says so. Asked first, ``ann`` finds ``bob``'s second reply at
    its second turn. It gets an error and not that reply, and nothing is written or sent again,
    on any start in that order. The order that asks ``bob`` first finishes."""

    (case,) = killed([_AHEAD])
    for start in range(2):
        ends = case.start("ann", "bob", at_once=False)
        assert ends["ann"] is StepMismatch
        assert ends["bob"] in ("mailed bob", StepMismatch)
        assert case.mails() == {"ann": 1, "bob": 1}
        assert len(case.world.asked) == 3, start
    assert case.start("bob", "ann", at_once=False) == _BOTH
    assert case.mails() == {"ann": 1, "bob": 1}


def test_known_limit_a_later_prompt_with_another_text_is_a_new_turn(
    sdk: str, backend: str, tmp_path: Path
) -> None:
    """Of a loop that asks one prompt at a time, only the first is held to what is stored. The
    page on crash cases says so."""

    case = _fresh(sdk, backend, tmp_path)
    assert case.start("ann", "bob", at_once=False) == _BOTH
    texts = {"bob": "please mail bob"}
    assert case.start("ann", "bob", texts=texts, at_once=False) == _BOTH
    assert case.mails() == {"ann": 1, "bob": 2}
