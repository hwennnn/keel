"""Write tests/seconds.json, which cuts the suite into even shards, from the logs of a CI run.

    gh api repos/OWNER/REPO/actions/runs/RUN/logs > logs.zip
    python scripts/test_seconds.py logs.zip

RUN is a ``ci`` run on main where every shard passed: it has the suite with Postgres (the
postgres job) and without (the test job, once for each Python, of which this takes the mean).
Both print each step of a test that took 0.01 seconds or more. Do it when one shard is much
slower than the others.
"""

import json
import re
import sys
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

_OUT = Path(__file__).resolve().parents[1] / "tests" / "seconds.json"
_LINE = re.compile(r"\s(\d+\.\d+)s (?:call|setup|teardown) +((tests/[\w/]+\.py)::.+?)\s*$")
# The logs of one job: "12_postgres (10_16).txt", "10_test (3.11, 4_4).txt".
_JOB = re.compile(r"\d+_(postgres|test) \((?:([\d.]+), )?\d+_\d+\)\.txt")
_SLOW = 1.0


def read(lines: Iterable[str], runs: int = 1) -> dict[str, dict[str, float]]:
    """Seconds by file, and by test for the slow ones, in the mean of ``runs`` suites."""

    files: dict[str, float] = defaultdict(float)
    tests: dict[str, float] = defaultdict(float)
    for line in lines:
        if found := _LINE.search(line):
            files[found[3]] += float(found[1]) / runs
            # A masking test's parameters are made-up credentials, which must not be copied.
            if not (found[3].startswith("tests/masking/") and "[" in found[2]):
                tests[found[2]] += float(found[1]) / runs
    return {
        "files": {name: max(0.1, round(took, 1)) for name, took in sorted(files.items())},
        "tests": {name: round(took, 1) for name, took in sorted(tests.items()) if took >= _SLOW},
    }


def from_logs(logs: zipfile.ZipFile) -> dict[str, dict[str, dict[str, float]]]:
    lines: dict[str, list[str]] = {"postgres": [], "test": []}
    pythons = set()
    for name in logs.namelist():
        if job := _JOB.fullmatch(name):
            lines[job[1]] += logs.read(name).decode("utf-8", "replace").splitlines()
            pythons |= {job[2]} - {None}
    both = read(lines["postgres"])
    sqlite = read(lines["test"], len(pythons) or 1)
    if not both["files"] or not sqlite["files"]:
        raise SystemExit("no test times for one of the two jobs: pass the logs of ci on main")
    # A file whose every test needs Postgres takes no time without it.
    sqlite["files"] = dict(sorted((dict.fromkeys(both["files"], 0.1) | sqlite["files"]).items()))
    return {"postgres": both, "sqlite": sqlite}


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as given:
        seconds = from_logs(given)
    _OUT.write_text(json.dumps(seconds, indent=1) + "\n", encoding="utf-8")
    for kind, took in seconds.items():
        print(f"{kind}: {len(took['files'])} files, {len(took['tests'])} slow tests")
