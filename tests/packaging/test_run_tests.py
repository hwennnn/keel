"""``scripts/run_tests.py`` leaves out only slow tests of parts that did not change."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from scripts import run_tests
from scripts.run_tests import AREAS, ROOT, fingerprint, left_out, slow_tests_for

_TIMES = {
    "tests/serve/test_a.py::test_slow": 3.0,
    "tests/serve/test_a.py::test_quick": 0.01,
    "tests/money/test_b.py::test_slow": 3.0,
}


def test_every_folder_of_the_package_names_test_folders_that_exist() -> None:
    folders = {path.parent.name for path in (ROOT / "src" / "keel").glob("*/__init__.py")}
    assert folders == set(AREAS)
    for area in AREAS.values():
        assert all((ROOT / "tests" / folder).is_dir() for folder in area)


def test_a_change_runs_the_quick_tests_and_the_slow_ones_of_its_area() -> None:
    needed = slow_tests_for(["src/keel/serve/app.py"])
    assert left_out(_TIMES, needed) == ["tests/money/test_b.py::test_slow"]
    # With nothing changed the quick tests are left.
    assert len(left_out(_TIMES, slow_tests_for([]))) == 2


@pytest.mark.parametrize("path", ["src/keel/_clock.py", "tests/conftest.py", "pyproject.toml"])
def test_a_file_every_test_uses_leaves_nothing_out(path: str) -> None:
    assert slow_tests_for(["src/keel/serve/app.py", path]) is None
    assert left_out(_TIMES, None) == []


def test_a_test_file_and_a_helper_need_the_tests_that_use_them() -> None:
    assert slow_tests_for(["tests/run/test_waits.py"]) == {"tests/run/test_waits.py"}
    users = slow_tests_for(["tests/killed.py"])
    assert users is not None and "tests/ops/test_tool_between_starts.py" in users


def test_the_fingerprint_changes_with_any_file_and_any_switch(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("1")
    first = fingerprint(tmp_path, ["x"])
    assert fingerprint(tmp_path, ["x"]) == first
    assert fingerprint(tmp_path, ["y"]) != first
    (tmp_path / "new.py").write_text("")  # Untracked files are read too.
    second = fingerprint(tmp_path, ["x"])
    assert second != first
    (tmp_path / "a.py").write_text("2")
    assert fingerprint(tmp_path, ["x"]) not in (first, second)


def test_a_run_that_passed_is_not_repeated_and_one_that_failed_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    codes = [1, 0, 0]
    monkeypatch.setattr(run_tests, "_git", lambda *_: str(tmp_path))
    monkeypatch.setattr(run_tests, "fingerprint", lambda *_: "same files")
    monkeypatch.setattr(pytest, "main", lambda *_, **__: codes.pop(0))
    assert run_tests.main(["--all"]) == 1
    assert run_tests.main(["--all"]) == 0
    assert run_tests.main(["--all"]) == 0  # Not run.
    assert "passed on these files" in capsys.readouterr().out
    assert len(codes) == 1
    assert run_tests.main(["--all", "--again"]) == 0
    assert codes == []
