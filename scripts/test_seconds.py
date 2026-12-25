"""Write tests/seconds.json, which cuts the suite into even shards, from the logs of a CI run.

    gh run view RUN --log | python scripts/test_seconds.py

The sharded jobs print each step of a test that took 0.01 seconds or more. Do it when one shard
is much slower than the others, from a run where every shard passed.
"""

import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

_OUT = Path(__file__).resolve().parents[1] / "tests" / "seconds.json"
_LINE = re.compile(r"\s(\d+\.\d+)s (?:call|setup|teardown) +((tests/[\w/]+\.py)::.+?)\s*$")
_SLOW = 1.0


def read(lines: Iterable[str]) -> dict[str, dict[str, float]]:
    """Seconds by file, and by test for the slow ones, of the jobs that ran a shard."""

    files: dict[str, float] = defaultdict(float)
    tests: dict[str, float] = defaultdict(float)
    for line in lines:
        if found := _LINE.search(line):
            files[found[3]] += float(found[1])
            # A masking test's parameters are made-up credentials, which must not be copied.
            if not (found[3].startswith("tests/masking/") and "[" in found[2]):
                tests[found[2]] += float(found[1])
    return {
        "files": {name: max(0.1, round(took, 1)) for name, took in sorted(files.items())},
        "tests": {name: round(took, 1) for name, took in sorted(tests.items()) if took >= _SLOW},
    }


if __name__ == "__main__":
    seconds = read(sys.stdin)
    if not seconds["files"]:
        raise SystemExit("no test times in the input: pass the log of a ci run")
    _OUT.write_text(json.dumps(seconds, indent=1) + "\n", encoding="utf-8")
    print(f"{len(seconds['files'])} files, {len(seconds['tests'])} slow tests")
