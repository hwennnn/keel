"""The dashboard over a store of thousands of runs: every count and list is the store's."""

import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.serve_support import _exchange, _served

from keel import RunSuspended, Step, list_runs, run
from keel.ops.cli import main
from keel.ops.health import check_health
from keel.ops.overview import detail, scan, search
from keel.ops.pause import pause_run
from keel.ops.tick import _startable, ready_runs
from keel.serve.page import LIST_LIMIT, overview_lines
from keel.store.readonly import ReadStore, open_readonly
from keel.testing import fake_clock

# More than the 2,000 runs the overview read before 0.2.0.
RUNS = 2600
# Every 50th run stops at an approval, the newest runs too.
ASKED = [f"m{n:05d}" for n in range(0, RUNS, 50)]
NEWEST = f"m{RUNS - 1:05d}"
COST = 0.01


def _draft(step: object) -> str:
    return "Dear customer, hello."


def _start(store: str, run_id: str, review: bool) -> None:
    try:
        run(
            name="follow_up",
            goal=f"Write to customer {run_id}",
            steps=(
                Step("draft", prompt="Write the mail"),
                Step("review", approval=True, when=lambda input: bool(input.get("review"))),
                Step("close", prompt="Close"),
            ),
            model=_draft,
            call_cost=COST,
            store=store,
            run_id=run_id,
            input={"customer": run_id, "review": review},
            tenant_id="acme" if int(run_id[1:]) % 2 else "bolt",
        )
    except RunSuspended:
        pass


def _copies(store: str, template: str, run_ids: list[str]) -> None:
    """Store each of ``run_ids`` as a copy of the run ``template``: every row that names it,
    with the id replaced. Starting each run would take most of a minute."""

    with closing(sqlite3.connect(store)) as db, db:
        tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            columns = [
                (row[1], bool(row[5]) and row[2].upper() == "INTEGER")
                for row in db.execute(f"PRAGMA table_info({table})")
            ]
            # A row id of the table's own is left for SQLite to give.
            names = [name for name, own_id in columns if not own_id]
            rows = [
                row
                for row in db.execute(f"SELECT {', '.join(names)} FROM {table}")
                if any(isinstance(value, str) and template in value for value in row)
            ]
            marks = ", ".join("?" for _ in names)
            db.executemany(
                f"INSERT INTO {table} ({', '.join(names)}) VALUES ({marks})",
                [
                    tuple(
                        value.replace(template, run_id) if isinstance(value, str) else value
                        for value in row
                    )
                    for run_id in run_ids
                    for row in rows
                ],
            )


def _seed(store: str, numbers: range) -> None:
    """Runs ``m{n}`` for ``numbers``: one of each shape started, the rest copied from it."""

    shapes: dict[tuple[bool, bool], list[int]] = {}
    for n in numbers:
        shapes.setdefault((n % 50 == 0, bool(n % 2)), []).append(n)
    for (review, _odd), group in shapes.items():
        first = f"m{group[0]:05d}"
        _start(store, first, review)
        _copies(store, first, [f"m{n:05d}" for n in group[1:]])


@pytest.fixture(scope="module")
def big(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, str, datetime]]:
    """A served store of ``RUNS`` runs made in id order, the last 600 of them today:
    ``(base url, store path, noon today)``. Run ids sort oldest first, as dated ids do."""

    store = str(tmp_path_factory.mktemp("big") / "big.sqlite")
    noon = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("KEEL_TOOL_ALLOW", raising=False)
        patch.delenv("KEEL_POLICY", raising=False)
        # The store's runs spend more than the built-in $10 account cap between them.
        patch.setenv("KEEL_ACCOUNT_CAP", "1000")
        with fake_clock(noon - timedelta(days=2)):
            _seed(store, range(RUNS - 600))
        with fake_clock(noon):
            _seed(store, range(RUNS - 600, RUNS - 1))
        with fake_clock(noon + timedelta(minutes=1)):
            _start(store, NEWEST, False)
            with _served(store, tasks={}) as (_service, base):
                yield base, store, noon


def _get(base: str, path: str) -> str:
    status, raw, _reply = _exchange(base + path, timeout=60)
    assert status == 200, (path, status)
    return raw.decode()


def _tile(page: str, status: str) -> int:
    found = re.search(rf"<strong>(\d+)</strong>\s*<span class='badge s-{status}'", page)
    assert found is not None, status
    return int(found[1])


def test_the_overview_counts_every_run_and_lists_every_waiting_approval(
    big: tuple[str, str, datetime],
) -> None:
    base, store, _noon = big
    page = _get(base, "/")
    assert f"{RUNS} runs in this store" in page
    assert "reading the" not in page
    waiting = [line["run_id"] for line in list_runs(store) if line["status"] == "waiting"]
    assert sorted(waiting) == ASKED
    assert _tile(page, "waiting") == len(ASKED)
    assert _tile(page, "done") == RUNS - len(ASKED)
    needs = page.split("<h2>Needs a person", 1)[1].split("<section", 1)[0]
    for run_id in ASKED:
        assert f"/ui/runs/{run_id}'" in needs, run_id


def test_the_overview_adds_up_todays_spend_from_every_run(
    big: tuple[str, str, datetime],
) -> None:
    _base, store, noon = big
    with open_readonly(store) as reader:
        found = scan(reader, now=noon, brief=True)
        full = scan(reader, now=noon)
    assert len(found.runs) == found.total == RUNS
    today: dict[str, float] = {}
    for line in found.runs:
        today[line.tenant] = today.get(line.tenant, 0.0) + line.today_usd
    # 600 runs today, half for each tenant: two calls each, one for a run at its approval.
    asked_today = [run_id for run_id in ASKED if int(run_id[1:]) >= RUNS - 600]
    spent = (600 * 2 - len(asked_today)) * COST
    assert today["acme"] + today["bolt"] == pytest.approx(spent)
    assert today["acme"] == pytest.approx(300 * 2 * COST)
    # The brief lines say what the full ones say, for everything a count or a filter reads.
    for brief, whole in zip(found.runs, full.runs, strict=True):
        assert brief.brief and not whole.brief
        for name in ("run_id", "status", "tenant", "task", "last", "waiting_kind", "ready"):
            assert getattr(brief, name) == getattr(whole, name), (brief.run_id, name)
        assert brief.charged_usd == pytest.approx(whole.charged_usd)
        assert brief.today_usd == pytest.approx(whole.today_usd)
    assert found.tenant_totals == full.tenant_totals


def test_the_run_list_starts_at_the_newest_run_and_pages_to_the_oldest(
    big: tuple[str, str, datetime],
) -> None:
    base, _store, _noon = big
    first = _get(base, "/ui/runs")
    assert f"showing 1–{LIST_LIMIT} of {RUNS} runs" in first
    assert "reading the" not in first
    seen: list[str] = []
    for offset in (0, LIST_LIMIT, RUNS - LIST_LIMIT):
        page = _get(base, f"/ui/runs?offset={offset}")
        seen.extend(re.findall(r"href='/ui/runs/(m\d{5})'", page))
    # Today's runs come first, the newest of all on the first page.
    assert seen[0] == NEWEST
    assert all(int(run_id[1:]) >= RUNS - 600 for run_id in seen[: 2 * LIST_LIMIT])
    assert "m00000" in seen
    last = _get(base, f"/ui/runs?offset={RUNS - LIST_LIMIT}")
    assert ">Next<" not in last and ">Previous<" in last


def test_the_run_list_finds_the_newest_run_by_id_and_filters_the_whole_store(
    big: tuple[str, str, datetime],
) -> None:
    base, _store, _noon = big
    page = _get(base, f"/ui/runs?q={NEWEST}")
    assert f"/ui/runs/{NEWEST}'" in page and "No run matches" not in page
    assert "showing 1–1 of 1 matching runs" in page
    waiting = _get(base, "/ui/runs?status=waiting&offset=50")
    assert f"showing 51–{len(ASKED)} of {len(ASKED)} matching runs" in waiting
    tenant = _get(base, "/ui/runs?tenant=acme")
    assert f"of {RUNS // 2} matching runs" in tenant
    # A goal is searched as it is shown.
    goal = _get(base, "/ui/runs?q=customer+m00007")
    assert "showing 1–1 of 1 matching runs" in goal


def test_a_search_reads_in_full_only_the_runs_whose_text_matches(
    big: tuple[str, str, datetime],
) -> None:
    _base, store, noon = big
    with open_readonly(store) as reader:
        found = scan(reader, now=noon, brief=True)
        hits = search(reader, found, found.runs, "M0123")
        shown = detail(reader, overview_lines(found))
    assert sorted(line.run_id for line in hits) == [f"m0123{n}" for n in range(10)]
    assert all(not line.brief and line.input["customer"] == line.run_id for line in hits)
    # The overview reads in full what it shows: the approvals and a handful more.
    assert len(ASKED) <= len(shown) <= len(ASKED) + 20
    assert all(not line.brief for line in shown)


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[ReadStore]:
    """The connection of every statement read from a store in this process, one for each."""

    sent: list[ReadStore] = []
    real = ReadStore._execute

    def execute(self: ReadStore, sql: str, params: object) -> object:
        sent.append(self)
        return real(self, sql, params)  # type: ignore[arg-type]

    monkeypatch.setattr(ReadStore, "_execute", execute)
    return sent


def test_a_brief_scan_asks_no_more_of_a_large_store_than_of_a_small_one(
    big: tuple[str, str, datetime], asked: list[ReadStore], tmp_path: Path
) -> None:
    """Counted, not timed: a busy machine changes how long a read takes, not what it asks."""

    _base, store, noon = big
    small = str(tmp_path / "small.sqlite")
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("KEEL_TOOL_ALLOW", raising=False)
        patch.delenv("KEEL_POLICY", raising=False)
        with fake_clock(noon):
            # One run at its approval, and a finished one for each of the two tenants.
            _seed(small, range(3))
    counts = {}
    for path in (small, store):
        with open_readonly(path) as reader:
            scan(reader, now=noon, brief=True)
        counts[path] = sum(one is reader for one in asked)
    assert counts[store] == counts[small] < 30
    with open_readonly(store) as reader:
        scan(reader, now=noon)
    # A full scan asks for a hundred runs at a time.
    assert sum(one is reader for one in asked) < RUNS / 5


@pytest.mark.parametrize("path", ["/", "/ui/runs", f"/ui/runs/{NEWEST}"])
def test_a_page_asks_for_the_runs_it_shows_together(
    big: tuple[str, str, datetime], asked: list[ReadStore], path: str
) -> None:
    """Each run shown took nine statements or more of its own, a second on a Postgres server a
    millisecond away for the hundred runs beside a run."""

    base, _store, _noon = big
    _get(base, path)
    assert len(asked) < 80


def test_a_step_lists_the_last_steps_before_it_and_says_how_many_more(tmp_path: Path) -> None:
    store = str(tmp_path / "long.sqlite")
    steps = tuple(Step(f"s{n}") for n in range(30))
    run(name="long", goal="Many steps", steps=steps, model=_draft, store=store, run_id="long")
    with _served(store, tasks={}) as (_service, base):
        page = _get(base, "/ui/runs/long")

    def seen(step: int) -> str:
        panel = page.split(f"<section class='panel' id='n-s{step}'", 1)[1].split("</section>", 1)[0]
        return (
            panel.split("<ul class='seen'>", 1)[1].split("</ul>", 1)[0] if "seen" in panel else ""
        )

    def names(first: int, last: int) -> list[str]:
        return [f"s{n}" for n in range(first, last)]

    assert seen(0) == ""
    # One more than ten is shown as it is, not said in a line of its own.
    assert re.findall(r">(s\d+)<", seen(11)) == names(0, 11) and "steps from" not in seen(11)
    assert "<li>2 steps from <a href='#n-s0'>s0</a> on, all in the trace</li>" in seen(12)
    assert re.findall(r">(s\d+)<", seen(29)) == ["s0", *names(19, 29)]
    # The trace has a row for each.
    assert all(f"data-node='n-s{n}' data-parent" in page for n in range(30))


def test_looking_at_every_run_asks_no_more_of_a_large_store_than_of_a_small_one(
    big: tuple[str, str, datetime],
    asked: list[ReadStore],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``list_runs``, what ``tick`` starts, the health check and ``keel runs list --limit``."""

    _base, store, noon = big
    small = str(tmp_path / "small.sqlite")
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("KEEL_TOOL_ALLOW", raising=False)
        patch.delenv("KEEL_POLICY", raising=False)
        with fake_clock(noon):
            _seed(small, range(3))

    def health(path: str) -> None:
        with open_readonly(path) as reader:
            check_health(reader)

    looks: dict[str, Callable[[str], object]] = {
        "list_runs": list_runs,
        "ready_runs": ready_runs,
        "tick": lambda path: _startable(path, None),
        "health": health,
        "runs list": lambda path: main(["list", "--limit", "3", "--store", path]),
    }
    for name, look in looks.items():
        counts = []
        for path in (small, store):
            asked.clear()
            look(path)
            counts.append(len(asked))
        # ``runs list`` prints three runs of each store and reads those in full.
        assert counts[1] == counts[0] < 60, (name, counts)
    capsys.readouterr()


def test_a_page_of_a_store_this_size_reads_only_the_runs_it_shows(
    big: tuple[str, str, datetime], asked: list[ReadStore]
) -> None:
    base, _store, _noon = big
    for path in ("/", "/ui/runs", f"/ui/runs?q={NEWEST}", "/ui/runs?status=waiting"):
        asked.clear()
        _get(base, path)
        # Reading each of the store's runs, by even one statement, would be more.
        assert 0 < len(asked) < RUNS, (path, len(asked))


def test_a_brief_scan_says_what_a_full_scan_says_on_each_store(
    layout: tuple[str, str | None],
) -> None:
    """The dashboard's one read of all runs agrees with reading each run, on SQLite and on
    Postgres: a waiting approval, a finished run, a failed one and a paused tenant."""

    store, schema = layout

    def broken(step: object) -> str:
        raise RuntimeError("the model is down")

    def start(run_id: str, **more: object) -> None:
        options: dict[str, object] = {
            "name": "follow_up",
            "goal": f"Write to {run_id}",
            "steps": (Step("draft"), Step("review", approval=True), Step("close")),
            "model": _draft,
            "call_cost": COST,
            "store": store,
            "schema": schema,
            "run_id": run_id,
            "input": {"customer": run_id},
            "tenant_id": "acme",
        }
        options.update(more)
        try:
            run(**options)  # type: ignore[arg-type]
        except (RunSuspended, RuntimeError):
            pass

    start("asks")
    start("ends", steps=(Step("draft"),))
    start("fails", steps=(Step("draft"),), model=broken, tenant_id="bolt")
    pause_run(store, tenant="bolt", by="ops", schema=schema)
    with open_readonly(store, schema=schema) as reader:
        now = datetime.now(UTC)
        brief = scan(reader, now=now, brief=True)
        full = scan(reader, now=now)
        read = detail(reader, brief.runs, now=now)
    assert {line.run_id: line.status for line in brief.runs} == {
        "asks": "waiting",
        "ends": "done",
        "fails": "failed",
    }
    by_id = {line.run_id: line for line in brief.runs}
    assert by_id["asks"].waiting_kind == "approval" and not by_id["asks"].ready
    assert by_id["fails"].problem_kind == "failed" and by_id["fails"].paused
    assert read == list(full.runs)
    for short, whole in zip(brief.runs, full.runs, strict=True):
        assert replace(
            whole,
            title="",
            input={},
            spend_cap=None,
            waiting_call=None,
            waiting_on=None,
            totals=short.totals,
            brief=True,
        ) == replace(short, settled_usd=whole.settled_usd, reserved_usd=whole.reserved_usd)
        assert short.charged_usd == pytest.approx(whole.charged_usd)
    assert brief.tenant_totals == full.tenant_totals
