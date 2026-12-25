"""``scripts/gate.sh`` reaches its summary table under the bash the machine has.

macOS ships bash 3.2, where expanding an empty array is an error under ``set -u``.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Every version the gate looks for: one left out is found on a machine that has it, and the
# gate then runs the whole suite there.
_VERSIONS = ("3.11", "3.12", "3.13", "3.14")
# Stands in for an interpreter and for each program of the virtual environment it makes.
_STUB = """#!/bin/sh
case "$1 $2" in
  "-c import"*) echo VERSION.0 ;;
  "-m venv") mkdir -p "$3/bin"
    for name in python pip ruff mypy; do cp "$0" "$3/bin/$name"; done ;;
  "venv -q")
    [ "$3" = --python ] || exit 1
    "$4" -m venv "$5" && rm "$5/bin/pip" ;;
  "pip install") [ "$4" = --python ] && [ -x "$5" ] || exit 1 ;;
  "-m pytest"|"-X "*) echo "3 passed in 0.10s" ;;
esac
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a bash script")
@pytest.mark.parametrize("postgres", ["postgresql://example/db", ""], ids=["postgres", "blank"])
@pytest.mark.parametrize("packaging", ["1", ""], ids=["packaging", "no-packaging"])
@pytest.mark.parametrize("uv", [True, False], ids=["uv", "pip"])
def test_the_gate_reports_every_run(
    tmp_path: Path, postgres: str, packaging: str, uv: bool
) -> None:
    programs = tmp_path / "bin"
    programs.mkdir()
    for version in _VERSIONS:
        stub = programs / f"python{version}"
        stub.write_text(_STUB.replace("VERSION", version))
        stub.chmod(0o755)
    if uv:  # one with no pip in it, as uv makes them
        (programs / "uv").write_text(_STUB)
        (programs / "uv").chmod(0o755)
    (programs / "python3").symlink_to(sys.executable)
    bash = "/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")
    ran = subprocess.run(
        [str(bash), str(_ROOT / "scripts" / "gate.sh")],
        env={
            "PATH": f"{programs}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "KEEL_TEST_POSTGRES": postgres,
            "KEEL_TEST_PACKAGING": packaging,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    rows = [line.split() for line in ran.stdout.splitlines()]
    for version in _VERSIONS:
        assert [f"{version}.0", "3", "0", "0"] in rows, ran.stdout
