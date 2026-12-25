"""Write tests/seconds.json, which cuts the suite into even shards, from the logs of a CI run.

    gh run view RUN --log | python scripts/test_seconds.py

The suite's jobs print each test that took 0.1 seconds or more. Do it when one shard is much
slower than the others. A run where every shard passed is the one to take.
"""

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

_OUT = Path(__file__).resolve().parents[1] / "tests" / "seconds.json"
_LINE = re.compile(r"\s(\d+\.\d+)s (?:call|setup|teardown) +((tests/[\w/]+\.py)::.+?)\s*$")
_SLOW = 0.5


def read(lines: Iterable[str]) -> dict[str, dict[str, float]]:
    """Seconds by file, and by test for the slow ones, of the jobs that ran a shard."""

    files: dict[str, float] = defaultdict(float)
    tests: dict[str, float] = defaultdict(float)
    for line in lines:
        if found := _LINE.search(line):
            files[found[3]] += float(found[1])
            tests[found[2]] += float(found[1])
    slow = {name: round(took, 1) for name, took in sorted(tests.items()) if took >= _SLOW}
    return {
        "files": {name: max(0.1, round(took, 1)) for name, took in sorted(files.items())},
        "tests": slow,
    }


if __name__ == "__main__":
    seconds = read(sys.stdin)
    if not seconds["files"]:
        raise SystemExit("no test times in the input: pass the log of a ci run")
    _OUT.write_text(json.dumps(seconds, indent=1) + "\n", encoding="utf-8")
    print(f"{len(seconds['files'])} files, {len(seconds['tests'])} slow tests")
