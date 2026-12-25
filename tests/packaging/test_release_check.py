"""``scripts/release_check.py``: a version is uploaded only from a commit whose runs are green.

The answers are GitHub's own shapes, cut to the fields the check reads.
"""

import io
import json
import subprocess
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from scripts import release_check
from scripts.release_check import Refused, check_runs, check_version

COMMIT = "d967532e" + "0" * 32
OTHER = "99c497da" + "0" * 32
GREEN = ("ci", "lowest", "upgrade")


def _run(name: str, conclusion: str | None = "success", **more: Any) -> dict[str, Any]:
    """One entry of ``GET /repos/{owner}/{repo}/actions/runs``."""

    run = {
        "id": 51598971443 + sum(map(ord, name)),
        "name": name,
        "path": f".github/workflows/{name}.yml",
        "event": "push",
        "head_branch": "main",
        "head_sha": COMMIT,
        "status": "completed" if conclusion else "in_progress",
        "conclusion": conclusion,
        "run_attempt": 1,
        "run_started_at": "2026-12-24T13:53:58Z",
        "html_url": f"https://github.com/hwennnn/keel/actions/runs/{name}",
    }
    return run | more


class _GitHub:
    """Answers each poll with the next list of runs (the last one again), in pages."""

    def __init__(self, *polls: list[dict[str, Any]], size: int = 100) -> None:
        self.polls, self.size = list(polls), size
        self.asked: list[str] = []
        self.now = 0.0

    def get(self, path: str) -> dict[str, Any]:
        self.asked.append(path)
        page = int(path.rsplit("&page=", 1)[1])
        if page == 1 and len(self.asked) > 1 and len(self.polls) > 1:
            self.polls.pop(0)
        runs = self.polls[0]
        cut = runs[(page - 1) * self.size : page * self.size]
        return {"total_count": len(runs), "workflow_runs": cut}

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def check(self) -> str:
        return check_runs(
            self.get, "hwennnn/keel", COMMIT, sleep=self.sleep, clock=lambda: self.now
        )


def _green(**more: Any) -> list[dict[str, Any]]:
    return [_run(name, **more) for name in GREEN]


def test_a_commit_with_every_run_green_is_released_without_a_wait() -> None:
    hub = _GitHub([*_green(), _run("docs"), _run("pages")])
    assert hub.check() == f"green on {COMMIT}: ci, docs, lowest, pages, upgrade"
    assert hub.now == 0 and len(hub.asked) == 1
    assert f"/repos/hwennnn/keel/actions/runs?head_sha={COMMIT}&" in hub.asked[0]


def test_a_workflow_that_only_counts_when_it_ran_may_be_missing() -> None:
    assert "ci, lowest, upgrade" in _GitHub(_green()).check()


@pytest.mark.parametrize("name", [*GREEN, "docs", "pages"])
@pytest.mark.parametrize(
    "conclusion", ["failure", "cancelled", "timed_out", "skipped", "startup_failure", "neutral"]
)
def test_one_run_that_is_not_green_stops_the_release_at_once(name: str, conclusion: str) -> None:
    runs = [run for run in _green() if run["name"] != name]
    # Another is still running: the answer is known already, so nothing is waited for.
    hub = _GitHub([*runs, _run(name, conclusion), _run("more", None)])
    with pytest.raises(Refused, match=f"{name} ended as {conclusion}: https://"):
        hub.check()
    assert hub.now == 0


@pytest.mark.parametrize("name", GREEN)
def test_a_required_run_that_is_missing_stops_the_release(name: str) -> None:
    with pytest.raises(Refused, match=f"{name} did not run on this commit"):
        _GitHub([run for run in _green() if run["name"] != name]).check()
    with pytest.raises(Refused, match="ci did not run"):
        _GitHub([]).check()


@pytest.mark.parametrize(
    "elsewhere",
    [
        {"event": "pull_request", "head_branch": "fix"},
        # The release's own kind of run: a push of the tag.
        {"head_branch": "v0.4.0"},
        {"event": "schedule"},
        {"event": "dynamic"},
        {"head_sha": OTHER},
    ],
    ids=["pull-request", "tag", "schedule", "dynamic", "another-commit"],
)
def test_a_run_that_is_not_mains_own_does_not_count(elsewhere: dict[str, str]) -> None:
    others = [run for run in _green() if run["name"] != "ci"]
    with pytest.raises(Refused, match="ci did not run"):
        _GitHub([*others, _run("ci", **elsewhere)]).check()
    # Nor does it stop a release whose own runs are green.
    _GitHub([*_green(), _run("ci", "failure", **elsewhere | {"id": 1})]).check()


@pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending", "requested"])
def test_a_run_still_going_is_waited_for(status: str) -> None:
    going = [*_green()[1:], _run("ci", None, status=status)]
    hub = _GitHub(going, going, _green())
    assert hub.check().startswith("green")
    assert hub.now == 2 * release_check.POLL_SECONDS
    hub = _GitHub(going, [*_green()[1:], _run("ci", "failure")])
    with pytest.raises(Refused, match="ci ended as failure"):
        hub.check()


def test_a_run_that_never_ends_is_refused_after_the_limit() -> None:
    hub = _GitHub([*_green()[1:], _run("ci", None)])
    with pytest.raises(Refused, match=r"still running after 30 minutes: \['ci'\]"):
        hub.check()
    assert hub.now == release_check.WAIT_SECONDS


def test_only_the_newest_attempt_of_a_workflow_counts() -> None:
    early, late = "2026-12-24T13:53:58Z", "2026-12-24T14:13:24Z"
    rest = _green()[1:]
    # A rerun is the same run, listed once with its latest attempt.
    _GitHub([*rest, _run("ci", run_attempt=2, run_started_at=late)]).check()
    # A run started by hand is another run, on main or on the tag. In either order in the list.
    red = _run("ci", "failure", id=1, run_started_at=early)
    by_hand = _run("ci", id=2, event="workflow_dispatch", head_branch="v0.4.0", run_started_at=late)
    _GitHub([red, by_hand, *rest]).check()
    _GitHub([by_hand, red, *rest]).check()
    # Green first, then red.
    pair = [red | {"run_started_at": late}, by_hand | {"run_started_at": early}]
    for runs in (pair, pair[::-1]):
        with pytest.raises(Refused, match="ci ended as failure"):
            _GitHub([*runs, *rest]).check()


def test_every_page_of_runs_is_read() -> None:
    noise = [_run("ci", event="pull_request", id=n) for n in range(4)]
    hub = _GitHub([*noise, *_green()], size=2)
    assert hub.check().startswith("green")
    assert [path.rsplit("=", 1)[1] for path in hub.asked] == ["1", "2", "3", "4"]
    with pytest.raises(Refused, match="docs ended as failure"):
        _GitHub([*noise, *_green(), _run("docs", "failure")], size=2).check()


@pytest.mark.parametrize(
    "answer",
    [
        {},
        [],
        None,
        {"message": "Not Found"},
        {"total_count": 3, "workflow_runs": None},
        {"total_count": 3, "workflow_runs": []},
        {"total_count": 1, "workflow_runs": [{"id": 1}]},
    ],
)
def test_an_answer_that_is_no_full_list_stops_the_release(answer: Any) -> None:
    with pytest.raises(Refused):
        check_runs(lambda path: answer, "hwennnn/keel", COMMIT)


@pytest.mark.parametrize("commit", ["", "main", COMMIT[:12], COMMIT + "\n", "$(id)"])
def test_only_a_full_commit_id_is_looked_up(commit: str) -> None:
    with pytest.raises(Refused, match="not a full commit id"):
        check_runs(_GitHub(_green()).get, "hwennnn/keel", commit)


def _http_error(request: Any, timeout: float) -> Any:
    error = urllib.error.HTTPError(request.full_url, 403, "rate limit exceeded", {}, None)  # type: ignore[arg-type]
    # Python 3.14 warns of one that nobody closed.
    error.close()
    raise error


def _no_connection(request: Any, timeout: float) -> Any:
    raise urllib.error.URLError("no route to host")


def _no_json(request: Any, timeout: float) -> Any:
    return io.BytesIO(b"<html>")


def _all_green(request: Any, timeout: float) -> Any:
    assert request.get_header("Authorization") == "Bearer t"
    return io.BytesIO(json.dumps({"total_count": 3, "workflow_runs": _green()}).encode())


@pytest.mark.parametrize(
    ("answer", "code", "said"),
    [
        (_http_error, 1, "release stopped: GitHub did not answer"),
        (_no_connection, 1, "release stopped: GitHub did not answer"),
        (_no_json, 1, "release stopped: GitHub did not answer"),
        (_all_green, 0, "green on"),
    ],
)
def test_the_command_exits_0_only_when_the_runs_are_green(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: Callable[..., Any],
    code: int,
    said: str,
) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "hwennnn/keel")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setattr("urllib.request.urlopen", answer)
    assert release_check.main(["runs", COMMIT]) == code
    printed = capsys.readouterr()
    assert said in (printed.err if code else printed.out)
    assert release_check.main([]) == 2


# --- The version -------------------------------------------------------------------------------

LOG = "# Changelog\n\nWords.\n\n## 0.4.0 - 2027-01-05\n\n- A line.\n\n## 0.3.0 - 2026-12-24\n"


def test_the_tag_the_version_and_the_changelog_agree() -> None:
    assert "agree" in check_version("v0.4.0", "0.4.0", LOG, {"2027-01-05"})
    # Made just after midnight in Asia: the day there and the day in UTC are both its day.
    assert "agree" in check_version("v0.4.0", "0.4.0", LOG, {"2027-01-05", "2027-01-04"})


@pytest.mark.parametrize(
    ("tag", "version", "log", "said"),
    [
        ("v0.4.1", "0.4.0", LOG, "does not match version 0.4.0"),
        ("0.4.0", "0.4.0", LOG, "does not match version 0.4.0"),
        ("v0.4.1", "0.4.1", LOG, "the first heading of CHANGELOG.md is '## 0.4.0 - 2027-01-05'"),
        ("v0.4.0", "0.4.0", LOG.replace("## 0.4", "## Unreleased\n\n## 0.4"), "'## Unreleased'"),
        ("v0.4.0", "0.4.0", LOG.replace(" - 2027-01-05", ""), "'## 0.4.0'"),
        ("v0.4.0", "0.4.0", "# Changelog\n", "is ''"),
        ("v0.4.0", "0.4.0", LOG.replace("01-05", "01-03"), "dates 0.4.0 2027-01-03, and the tag"),
    ],
    ids=["tag", "no-v", "changelog", "unreleased", "no-date", "no-heading", "another-day"],
)
def test_a_version_that_does_not_agree_stops_the_release(
    tag: str, version: str, log: str, said: str
) -> None:
    with pytest.raises(Refused) as refused:
        check_version(tag, version, log, {"2027-01-05"})
    assert said in str(refused.value)


def test_the_day_of_a_tag_is_the_day_it_was_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{name}_NAME", "t")
        monkeypatch.setenv(f"GIT_{name}_EMAIL", "t@example.com")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.4.0"\n')
    (tmp_path / "CHANGELOG.md").write_text(LOG)

    def git(*args: str, at: str) -> None:
        monkeypatch.setenv("GIT_COMMITTER_DATE", at)
        subprocess.run(["git", "-c", "commit.gpgsign=false", *args], check=True)

    git("init", "-q", at="2027-01-01T12:00:00+00:00")
    git("commit", "-q", "--allow-empty", "-m", "c", at="2027-01-01T12:00:00+00:00")
    # The commit is older than the tag: the tag's own date counts.
    git("tag", "--no-sign", "-a", "v0.4.0", "-m", "t", at="2027-01-05T00:30:00+08:00")
    assert release_check.tag_days("v0.4.0") == {"2027-01-05", "2027-01-04"}
    assert release_check.main(["version", "v0.4.0"]) == 0
    with pytest.raises(Refused, match="no tag"):
        release_check.tag_days("v0.4.1")
    git("tag", "--no-sign", "v0.4.1", at="2027-01-05T00:30:00+08:00")
    assert release_check.main(["version", "v0.4.1"]) == 1
    assert "does not match" in capsys.readouterr().err
