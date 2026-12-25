"""Write tests/seconds.json, which cuts the suite into even shards, from the logs of a CI run.

    gh run view RUN --log | python scripts/test_seconds.py

The sharded jobs print each test that took 0.03 seconds or more. A file the log does not
name keeps the times it had, so the log of an upgrade run can be read as well. Do it when one shard is much
slower than the others. A run where every shard passed is the one to take.
"""

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "tests" / "seconds.json"
_LINE = re.compile(r"\s(\d+\.\d+)s (?:call|setup|teardown) +((tests/[\w/]+\.py)::.+?)\s*$")
_SLOW = 1.0


def read(lines: Iterable[str]) -> dict[str, dict[str, float]]:
    """Seconds by file, and by test for the slow ones, of the jobs that ran a shard."""

    files: dict[str, float] = defaultdict(float)
    tests: dict[str, float] = defaultdict(float)
    for line in lines:
        if found := _LINE.search(line):
            files[found[3]] += float(found[1])
            tests[found[2]] += float(found[1])
    return {
        "files": {name: max(0.1, round(took, 1)) for name, took in files.items()},
        "tests": {name: round(took, 1) for name, took in tests.items() if took >= _SLOW},
    }


def merged(old: dict[str, dict[str, float]], new: dict[str, dict[str, float]]) -> dict:
    """``new``, and what ``old`` has of the test files that ``new`` does not name."""

    kept = {file for file in old["files"] if file not in new["files"] and (_ROOT / file).exists()}
    files = {file: old["files"][file] for file in kept} | new["files"]
    tests = {n: s for n, s in old["tests"].items() if n.partition("::")[0] in kept} | new["tests"]
    return {"files": dict(sorted(files.items())), "tests": dict(sorted(tests.items()))}


if __name__ == "__main__":
    seconds = read(sys.stdin)
    if not seconds["files"]:
        raise SystemExit("no test times in the input: pass the log of a ci or an upgrade run")
    seconds = merged(json.loads(_OUT.read_text(encoding="utf-8")), seconds)
    _OUT.write_text(json.dumps(seconds, indent=1) + "\n", encoding="utf-8")
    print(f"{len(seconds['files'])} files, {len(seconds['tests'])} slow tests")
