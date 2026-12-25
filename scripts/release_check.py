"""What has to be true before ``release.yml`` uploads a version, which cannot be taken back.

    python scripts/release_check.py version v0.4.0
    python scripts/release_check.py runs COMMIT

``version``: the tag names the version in ``pyproject.toml``, and the first heading of
``CHANGELOG.md`` is that version with the day the tag was made.

``runs``: the commit's own workflow runs are green, as GitHub's API lists them. The rule:

- ``ci``, ``lowest`` and ``upgrade`` must have run on the commit. A path filter can leave one
  out, and that is refused too: an empty list does not say why it is empty. Each has a manual
  trigger to run it on the tag.
- Any other workflow (``pages``, ``docs``) counts when it ran on the commit. When its path
  filter left it out, nothing it reads changed. By the time ``ci`` has ended, a push's other
  runs are listed.
- Only the newest run of a workflow counts, by its latest attempt: a rerun that went green
  replaces the red attempt before it.
- A run that has not ended is waited for, up to ``WAIT_SECONDS``. One that ended as anything
  but a success stops the release at once, and so does an answer of the API that is an error
  or not complete.

Needs only the standard library. Reads ``GITHUB_REPOSITORY`` and ``GITHUB_TOKEN``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import tomllib
import urllib.request
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REQUIRED = ("ci", "lowest", "upgrade")
# The slowest run on main has taken 19 minutes. release.yml's job limit is a little longer.
WAIT_SECONDS = 30 * 60
POLL_SECONDS = 60
PER_PAGE = 100

Get = Callable[[str], Any]


class Refused(Exception):
    """The release must not go on; the message says why."""


def check_version(tag: str, version: str, changelog: str, days: set[str]) -> str:
    """Refuse unless ``tag``, ``version`` and the changelog's first heading agree.

    ``days`` is the day the tag was made, where it was made and in UTC.
    """

    if tag != f"v{version}":
        raise Refused(f"tag {tag} does not match version {version} in pyproject.toml")
    heading = next((line for line in changelog.splitlines() if line.startswith("## ")), "")
    found = re.fullmatch(r"## (\S+) - (\d{4}-\d{2}-\d{2})", heading.rstrip())
    if found is None or found[1] != version:
        raise Refused(
            f"the first heading of CHANGELOG.md is {heading!r}, not '## {version} - YYYY-MM-DD'"
        )
    if found[2] not in days:
        raise Refused(
            f"CHANGELOG.md dates {version} {found[2]}, and the tag was made on "
            f"{' or '.join(sorted(days))}"
        )
    return f"{tag}, pyproject.toml and CHANGELOG.md agree: {version}, {found[2]}"


def tag_days(tag: str) -> set[str]:
    """The day ``tag`` was made (a lightweight tag: its commit), there and in UTC."""

    made = subprocess.run(
        ["git", "for-each-ref", "--format=%(creatordate:iso-strict)", f"refs/tags/{tag}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not made:
        raise Refused(f"there is no tag {tag} here")
    moment = datetime.fromisoformat(made)
    return {moment.date().isoformat(), moment.astimezone(UTC).date().isoformat()}


def all_runs(get: Get, repository: str, commit: str) -> list[dict[str, Any]]:
    """Every workflow run of ``commit``, from as many pages as the API needs."""

    runs: dict[int, dict[str, Any]] = {}
    page = 1
    while True:
        answer = get(
            f"/repos/{repository}/actions/runs?head_sha={commit}&per_page={PER_PAGE}&page={page}"
        )
        try:
            total, found = int(answer["total_count"]), answer["workflow_runs"]
            runs |= {int(run["id"]): run for run in found}
        except (KeyError, TypeError, ValueError) as error:
            raise Refused(f"GitHub's list of runs cannot be read: {error!r}") from error
        if len(runs) >= total:
            return list(runs.values())
        if not found:
            raise Refused(f"GitHub listed {len(runs)} of {total} runs")
        page += 1


def newest_on_commit(runs: list[dict[str, Any]], commit: str) -> dict[str, dict[str, Any]]:
    """The run that counts for each workflow: ``{"ci": run, ...}``.

    A push to main, or a run started by hand. A pull request's run may have skipped its jobs
    and tests a merge, and the release's own run is a push of the tag: neither counts.
    """

    newest: dict[str, dict[str, Any]] = {}
    for run in runs:
        by_hand = run["event"] == "workflow_dispatch"
        if run["head_sha"] != commit or not (
            by_hand or (run["event"] == "push" and run["head_branch"] == "main")
        ):
            continue
        # The file, not the name: a name is free text.
        name = Path(run["path"].split("@")[0]).stem
        # A rerun keeps the run's id and moves when it started.
        if name not in newest or _started(run) > _started(newest[name]):
            newest[name] = run
    return newest


def _started(run: Mapping[str, Any]) -> tuple[str, int]:
    return str(run["run_started_at"]), int(run["id"])


def running(newest: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The workflows whose run has not ended. Refuses one that is missing or not green."""

    bad = [f"{name} did not run on this commit" for name in REQUIRED if name not in newest]
    waiting = []
    for name, run in sorted(newest.items()):
        if run["status"] != "completed":
            waiting.append(name)
        elif run["conclusion"] != "success":
            bad.append(f"{name} ended as {run['conclusion']}: {run['html_url']}")
    if bad:
        raise Refused("; ".join(bad))
    return waiting


def check_runs(
    get: Get,
    repository: str,
    commit: str,
    *,
    sleep: Callable[[float], object] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Return once every run that counts is green; ``Refused`` when one is not, or is late."""

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Refused(f"{commit!r} is not a full commit id")
    until = clock() + WAIT_SECONDS
    while True:
        try:
            newest = newest_on_commit(all_runs(get, repository, commit), commit)
            waiting = running(newest)
        except KeyError as error:
            raise Refused(f"a run GitHub listed has no {error}") from error
        if not waiting:
            return f"green on {commit}: {', '.join(sorted(newest))}"
        if clock() >= until:
            raise Refused(f"still running after {WAIT_SECONDS // 60} minutes: {waiting}")
        print(f"waiting for {', '.join(waiting)}", flush=True)
        sleep(POLL_SECONDS)


def github(path: str) -> Any:
    """GET ``path`` from GitHub's API. Any failure refuses the release."""

    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request("https://api.github.com" + path, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.load(reply)
    except (OSError, ValueError) as error:  # an HTTP status, no connection, or not JSON
        raise Refused(f"GitHub did not answer {path}: {error}") from error


def main(argv: list[str]) -> int:
    try:
        match argv:
            case ["version", tag]:
                project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
                changelog = Path("CHANGELOG.md").read_text(encoding="utf-8")
                print(check_version(tag, project["project"]["version"], changelog, tag_days(tag)))
            case ["runs", commit]:
                print(check_runs(github, os.environ["GITHUB_REPOSITORY"], commit))
            case _:
                print(__doc__, file=sys.stderr)
                return 2
    except Refused as error:
        print(f"release stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
