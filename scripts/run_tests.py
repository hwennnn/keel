"""Run the tests a change needs, and never the same tests twice on the same files.

    python scripts/run_tests.py            # the quick tests, and every test of what changed
    python scripts/run_tests.py --all      # the whole suite: once, on the commit you push

Arguments after ``--`` go to pytest: ``python scripts/run_tests.py -- -x``.

A sixth of the tests take five sixths of the suite's time: they start servers, kill processes
or wait for a lease. The first run is the whole suite and stores how long each test took. From
then on a test that took under ``QUICK_SECONDS`` always runs, and a slower one runs when a file
of its area changed since the branch left ``origin/main``. A test nobody has timed runs.

Each run that passed is remembered with a hash of every file it could read, the Python version,
the installed packages and the ``KEEL_`` and ``PYTEST_`` variables. The same run on the same
files ends at once and says so; ``--again`` runs it anyway. Times and hashes are kept in the
clone's ``.git``, which all its worktrees share. CI does not use this script: it runs every test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QUICK_SECONDS = 0.2
_SKIP_FILE = "KEEL_RUN_TESTS_SKIP"
# The test folders whose slow tests a change under src/keel/<folder> needs. The quick tests of
# every folder run anyway. What is not listed is used everywhere and needs every test: the
# modules that lie directly in src/keel, and the two folders in EVERYWHERE.
EVERYWHERE = {"runtime", "store"}
AREAS = {
    "integrations": ("loop", "money"),
    "llm": ("loop", "money"),
    "ops": ("ops", "guarantees", "masking"),
    "serve": ("serve", "crash", "masking"),
    "spend": ("money", "soak"),
    "telemetry": ("ops",),
    "temporal": ("temporal",),
    "wrappers": ("loop", "money", "tools"),
}
# The tests that read the pages, the examples, the scripts and the workflow files.
_PAGES = ("docs", "examples", "packaging")


def slow_tests_for(changed: Iterable[str], root: Path = ROOT) -> set[str] | None:
    """The test folders and files, as prefixes of a test's id, whose slow tests ``changed``
    needs. ``None`` is every test."""

    needed: set[str] = set()
    for path in changed:
        top, _, rest = path.partition("/")
        if top == "src":
            area = rest.removeprefix("keel/").partition("/")[0]
            if area not in AREAS:
                return None
            needed.update(f"tests/{folder}/" for folder in AREAS[area])
        elif top == "tests":
            if re.fullmatch(r"tests/\w+/test_\w+\.py", path):
                needed.add(path)
                continue
            # A helper: the tests that name it. conftest.py is every test's.
            name = Path(path).stem
            users = {
                str(test.relative_to(root))
                for test in root.glob("tests/*/test_*.py")
                if re.search(rf"\b{re.escape(name)}\b", test.read_text(encoding="utf-8"))
            }
            if name == "conftest" or not users:
                return None
            needed |= users
        elif path == "pyproject.toml":
            return None
        else:
            needed.update(f"tests/{folder}/" for folder in _PAGES)
    return needed


def left_out(times: dict[str, float], needed: set[str] | None) -> list[str]:
    """The slow tests that ``needed`` does not name."""

    if needed is None:
        return []
    keep = tuple(needed)
    return [
        test
        for test, seconds in times.items()
        if seconds >= QUICK_SECONDS and not test.startswith(keep)
    ]


def fingerprint(root: Path, extra: Iterable[str]) -> str:
    """A hash of every file git would add, and of ``extra``."""

    listed = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    total = hashlib.sha256()
    for name in sorted(set(listed.split("\0")) - {""}):
        path = root / name
        content = path.read_bytes() if path.is_file() else b"gone"
        total.update(f"{name}\0{hashlib.sha256(content).hexdigest()}\0".encode())
    total.update("\0".join(extra).encode())
    return total.hexdigest()


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def _changed(root: Path) -> list[str] | None:
    """The files that differ from where this branch left ``origin/main``, untracked ones too.
    ``None`` when this clone cannot tell: it is shallow, or has no ``origin/main``."""

    try:
        base = _git(root, "merge-base", "HEAD", "origin/main").strip()
    except subprocess.CalledProcessError:
        return None
    changed = _git(root, "diff", "--name-only", "--no-renames", "-z", base)
    new = _git(root, "ls-files", "-z", "--others", "--exclude-standard")
    return sorted(set((changed + new).split("\0")) - {""})


def _surroundings() -> list[str]:
    """What a result depends on besides the files."""

    packages = sorted(f"{one.name}=={one.version}" for one in metadata.distributions())
    switches = sorted(
        f"{name}={value}"
        for name, value in os.environ.items()
        if name.startswith(("KEEL_", "PYTEST_"))
    )
    return [sys.version, *packages, *switches]


def _load(path: Path) -> dict[str, Any]:
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def _save(path: Path, value: dict[str, Any]) -> None:
    """Replace ``path`` in one step: two worktrees may finish at the same time."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as written:
        json.dump(value, written)
    os.replace(written.name, path)


class _Times:
    """The pytest plugin that adds up what each test took, setup and teardown included."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    def pytest_runtest_logreport(self, report: Any) -> None:
        self.seconds[report.nodeid] = self.seconds.get(report.nodeid, 0.0) + report.duration


def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:
    """Leave the tests out that ``main`` listed. This module is a plugin in every worker."""

    listed = os.environ.get(_SKIP_FILE)
    if not listed:
        return
    skip = set(json.loads(Path(listed).read_text(encoding="utf-8")))
    config.hook.pytest_deselected(items=[item for item in items if item.nodeid in skip])
    items[:] = [item for item in items if item.nodeid not in skip]


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    split = arguments.index("--") if "--" in arguments else len(arguments)
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--all", action="store_true", help="the whole suite")
    parser.add_argument("--again", action="store_true", help="even if this very run passed")
    options = parser.parse_args(arguments[:split])
    passed_on = arguments[split + 1 :]

    kept = Path(_git(ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    times_file, passes_file = kept / "keel-tests/times.json", kept / "keel-tests/passes.json"
    times: dict[str, float] = _load(times_file)
    changed = None if options.all or not times else _changed(ROOT)
    skip = [] if changed is None else left_out(times, slow_tests_for(changed))

    key = fingerprint(ROOT, [*_surroundings(), *passed_on, *sorted(skip)])
    passes = _load(passes_file)
    # KEEL_TEST_DIST names built packages, which are not in the hash.
    if key in passes and not options.again and "KEEL_TEST_DIST" not in os.environ:
        print(f"These tests passed on these files on {passes[key]}. Run them again with --again.")
        return 0
    if passes.pop(key, None):
        _save(passes_file, passes)  # Only the newest run of these tests counts.

    import pytest

    if skip:
        print(f"Leaving out {len(skip)} slow tests of parts that did not change. --all runs them.")
    recorder = _Times()
    with tempfile.TemporaryDirectory() as folder:
        listed = Path(folder) / "skip.json"
        listed.write_text(json.dumps(skip), encoding="utf-8")
        outer = os.environ.get(_SKIP_FILE)  # Set when a test of this script calls it.
        os.environ[_SKIP_FILE] = str(listed)
        try:
            code = pytest.main(
                ["-q", "-n", "4", "--dist", "worksteal", "-p", "scripts.run_tests", *passed_on],
                plugins=[recorder],
            )
        finally:
            del os.environ[_SKIP_FILE]
            if outer is not None:
                os.environ[_SKIP_FILE] = outer
    _save(times_file, {**_load(times_file), **recorder.seconds})
    if code == 0:
        passes = _load(passes_file)
        passes[key] = time.strftime("%Y-%m-%d at %H:%M")
        _save(passes_file, dict(list(passes.items())[-200:]))
    return int(code)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
