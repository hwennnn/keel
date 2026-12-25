"""Cut the suite into parts that take the same time, for ``KEEL_TEST_SHARD`` in ci.yml.

``tests/seconds.json`` has the seconds each test file took on a CI runner, and each test that
took a second or more. ``scripts/test_seconds.py`` writes it from the logs of a CI run. It
only says where a test runs, never whether: a file or a test it does not name is run too.

A shard opens only its own files, since reading all of them takes a worker 10 to 20 seconds. A
file too long for one shard is cut, and its tests are dealt out to several.
"""

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SECONDS = Path(__file__).with_name("seconds.json")
# The names pytest opens as test files.
_NAMES = ("test_*.py", "*_test.py")
# For a file no run has measured yet.
_NEW_FILE = 5.0


@cache
def measured() -> dict[str, dict[str, float]]:
    """The seconds, less those of the Postgres tests in a run that skips them."""

    seconds = json.loads(_SECONDS.read_text(encoding="utf-8"))
    if os.environ.get("KEEL_TEST_POSTGRES", "").strip():
        return seconds
    files, tests = seconds["files"], {}
    for name, took in seconds["tests"].items():
        if "postgres" in name:
            file = name.partition("::")[0]
            files[file] = max(0.1, files[file] - took)
        else:
            tests[name] = took
    return {"files": files, "tests": tests}


def is_test_file(path: Path) -> bool:
    return any(path.match(name) for name in _NAMES)


@cache
def test_files(under: tuple[str, ...] = ("tests",)) -> tuple[str, ...]:
    """Every test file in or below the paths pytest was given."""

    found = set()
    for path in (_ROOT / name.partition("::")[0] for name in under):
        found |= {path} if path.is_file() else {f for n in _NAMES for f in path.rglob(n)}
    return tuple(sorted(path.relative_to(_ROOT).as_posix() for path in found))


def numbers(shard: str) -> tuple[int, int]:
    """``2/4`` as its two numbers."""

    number, _, count = shard.partition("/")
    if not (number.isdigit() and count.isdigit() and 1 <= int(number) <= int(count)):
        raise ValueError(f"KEEL_TEST_SHARD is {shard!r}: write 2/4 for the second part of four.")
    return int(number), int(count)


def _slow(file: str) -> list[tuple[str, float]]:
    """The file's measured tests, the slowest first."""

    tests = [(name, s) for name, s in measured()["tests"].items() if name.startswith(file + "::")]
    return sorted(tests, key=lambda one: (-one[1], one[0]))


def _parts(file: str, parts: int) -> tuple[dict[str, int], list[float]]:
    """The part each slow test of ``file`` is in, and the seconds of those tests by part."""

    loads = [0.0] * parts
    place = {}
    for name, seconds in _slow(file):
        place[name] = loads.index(min(loads))
        loads[place[name]] += seconds
    return place, loads


def split(file: str, tests: Sequence[str], parts: int) -> list[int]:
    """The part, from 0, that each of the file's collected ``tests`` runs in."""

    place, loads = _parts(file, parts)
    rest = [name for name in tests if name not in place]
    left = measured()["files"].get(file, _NEW_FILE) - sum(loads)
    each = max(left / max(len(rest), 1), 0.001)
    for name in rest:
        place[name] = loads.index(min(loads))
        loads[place[name]] += each
    return [place[name] for name in tests]


def plan(files: Iterable[str], count: int) -> list[dict[str, tuple[int, int]]]:
    """For each shard, its files, and which of how many parts of the file it runs."""

    seconds: Mapping[str, float] = measured()["files"]
    wanted = sorted(files)
    share = sum(seconds.get(file, _NEW_FILE) for file in wanted) / count
    units = []
    for file in wanted:
        whole = seconds.get(file, _NEW_FILE)
        parts = max(1, min(count, math.ceil(whole / (share / 2)))) if share else 1
        loads = _parts(file, parts)[1]
        # The other tests go to whichever part is shortest, as ``split`` deals them.
        left = max(0.0, whole - sum(loads))
        for _ in range(100):
            loads[loads.index(min(loads))] += left / 100
        units += [(load, file, part, parts) for part, load in enumerate(loads)]
    shards: list[dict[str, tuple[int, int]]] = [{} for _ in range(count)]
    total = [0.0] * count
    for load, file, part, parts in sorted(units, key=lambda unit: (-unit[0], unit[1:])):
        # Two parts of one file never meet, so each shard is a plain table of its files.
        free = [n for n in range(count) if file not in shards[n]]
        number = min(free, key=lambda n: (total[n], n))
        shards[number][file] = (part, parts)
        total[number] += load
    return shards


@cache
def own_files(shard: str, under: tuple[str, ...] = ("tests",)) -> dict[str, tuple[int, int]]:
    number, count = numbers(shard)
    return plan(test_files(under), count)[number - 1]


def in_order(tests: Sequence[str], workers: int) -> list[int]:
    """The places of ``tests``, so that each worker starts with its share of the slow ones.

    pytest-xdist gives each worker one stretch of the list to begin with. A slow test that
    starts last keeps the shard waiting for it alone.
    """

    seconds = measured()["tests"]
    slow = sorted(
        (place for place, name in enumerate(tests) if name in seconds),
        key=lambda place: (-seconds[tests[place]], place),
    )
    known = set(slow)
    rest = [place for place in range(len(tests)) if place not in known]
    size = math.ceil(len(tests) / workers)
    ordered: list[int] = []
    for worker in range(workers):
        mine = slow[worker::workers]
        fill = size - len(mine) if worker < workers - 1 else len(rest)
        ordered += mine + rest[: max(fill, 0)]
        rest = rest[max(fill, 0) :]
    return ordered
