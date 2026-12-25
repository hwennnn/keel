"""Run every docs snippet offline and write what it prints next to it.

The website includes ``docs/snippets/<name>.py`` as code and
``docs/snippets/<name>.out`` as that code's output. A snippet that prints a
line ``::part <part>`` also gets ``<name>.<part>.out``: what it printed from
that line to the next marker or ``::end``. Marker lines are left out of every file. Run
``python -m scripts.gen_snippet_outputs [NAME ...]`` from the repo root after changing
a snippet or a text one prints. It runs a few snippets at a time, and leaves a file alone
when only a clock time or a request id in it would change, so what ``git status`` shows
afterwards is what to commit. ``tests/docs/test_docs.py`` fails when a snippet exits
non-zero or prints something other than its committed ``.out`` file.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNIPPETS = ROOT / "docs" / "snippets"

# Each snippet is a process that mostly waits: on a lease, a server, or its own children.
WORKERS = 6

_FIRST_AGENT = (str(SNIPPETS / "first_agent.py"),)
_EMAIL = ("-m", "examples.email_agent")
_APPROVE_NOTE = (
    *("-m", "keel", "runs", "approve", "note-1", "send_ok"),
    *("--request", "{request of note-1 in my-agent.sqlite}"),
    *("--by", "dana", "--store", "my-agent.sqlite"),
)

# Shell commands the pages show: output name, then the commands after `python`, run in order
# in one directory. The output is the last command's; the earlier ones prepare the store.
COMMANDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "email": (_EMAIL,),
    "email-report": (
        (*_EMAIL, "--dir", "agent"),
        ("-m", "keel", "runs", "report", "email-cy", "--store", "agent/agent.sqlite"),
    ),
    "email-traces": (
        (*_EMAIL, "--dir", "agent"),
        ("-m", "keel", "traces", "email-ben", "--store", "agent/agent.sqlite"),
    ),
    "email-loop": (("-m", "examples.email_loop"),),
    "email-loop-report": (
        ("-m", "examples.email_loop", "--dir", "agent"),
        ("-m", "keel", "runs", "report", "email-ana", "--store", "agent/agent.sqlite"),
    ),
    "pending-show": (
        (str(SNIPPETS / "pending.py"),),
        ("-m", "keel", "runs", "show", "email-pat", "--store", "pending.sqlite"),
    ),
    "first-agent-approve": (_FIRST_AGENT, _APPROVE_NOTE),
    "first-agent-again": (_FIRST_AGENT, _APPROVE_NOTE, _FIRST_AGENT),
}

# Outputs that need an optional agent SDK: output name, then the module that must import.
# Where it does not, the output is neither made nor checked; the adapter job installs the SDKs.
NEEDS: dict[str, str] = {"sdk_email": "agents", "telemetry_start": "opentelemetry"}


def missing(name: str) -> str | None:
    """The module the output ``name`` needs and this environment lacks, or None."""

    module = NEEDS.get(name)
    return module if module and importlib.util.find_spec(module) is None else None


_PART = re.compile(r"^::(?:part (\S+)|end)$")
_CLOCK = re.compile(
    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})? UTC|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+\+00:00"
    r"|\b\d+ s ago"
)
# An approval request's id is random. The committed output shows this one, so a rerun writes
# the same file and compares equal.
_REQUEST = re.compile(r"(\brequest\b\"?:? \"?)[0-9a-f]{12}\b")
SHOWN_REQUEST = "5f0c2a9e41b7"
_SCRUBBED = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "KEEL_ALLOW_NETWORK",
    "KEEL_ACCOUNT_CAP",
    "KEEL_ENV",
    "KEEL_LIVE",
    "KEEL_POLICY",
    "KEEL_SPEND_CAP",
    "KEEL_RUN_ID",
    "KEEL_STORE",
    "KEEL_TOOL_ALLOW",
)


def snippets() -> list[Path]:
    return sorted(SNIPPETS.glob("*.py"))


def env(workdir: Path) -> dict[str, str]:
    """The process environment with no provider key, policy, or operator list."""

    out = {k: v for k, v in os.environ.items() if k not in _SCRUBBED}
    out["HOME"] = str(workdir)
    out["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
    out["KEEL_LEDGER_PATH"] = str(workdir / "spend.sqlite")
    return out


def run(args: list[str], workdir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=workdir,
        env=env(workdir),
        capture_output=True,
        text=True,
        timeout=120,
    )


def names() -> list[str]:
    """Every output name: each snippet's stem, then each shell command's name."""

    return [*(path.stem for path in snippets()), *COMMANDS]


# An argument written ``{request of RUN in STORE}`` is the id of the request RUN waits on, as
# ``keel runs show`` prints it, read when the command runs: a decision must name it.
_REQUEST_OF = re.compile(r"^\{request of (\S+) in (\S+)\}$")


def filled(args: tuple[str, ...], workdir: Path) -> list[str]:
    """``args`` with each ``{request of RUN in STORE}`` replaced by that request's id."""

    out = []
    for arg in args:
        found = _REQUEST_OF.match(arg)
        if found is not None:
            code = (
                "import sys; from keel import pending_approvals; "
                "print(pending_approvals(sys.argv[1], sys.argv[2])[0]['request'])"
            )
            asked = run(["-c", code, found.group(2), found.group(1)], workdir)
            arg = asked.stdout.strip()
        out.append(arg)
    return out


def output(name: str) -> subprocess.CompletedProcess[str]:
    """The process that produced the output ``name``, run in a fresh directory."""

    commands = COMMANDS.get(name) or ((str(SNIPPETS / f"{name}.py"),),)
    with tempfile.TemporaryDirectory() as tmp:
        for args in commands:
            done = run(filled(args, Path(tmp)), Path(tmp))
            if done.returncode:
                break
    return done


def _tried(name: str) -> subprocess.CompletedProcess[str]:
    """``output(name)``, with one that hangs told as a failure, so the others are written."""

    try:
        return output(name)
    except subprocess.TimeoutExpired as err:
        return subprocess.CompletedProcess(err.cmd, 124, "", f"{err}\n")


def outputs() -> dict[str, subprocess.CompletedProcess[str]]:
    """Each output name and the process that produced it."""

    return {name: output(name) for name in names() if not missing(name)}


def files(name: str, stdout: str) -> dict[str, str]:
    """The ``.out`` files one output becomes, keyed by file name."""

    whole: list[str] = []
    parts: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in stdout.splitlines(keepends=True):
        marker = _PART.match(line.rstrip("\n"))
        if marker:
            current = parts.setdefault(marker.group(1), []) if marker.group(1) else None
            continue
        whole.append(line)
        if current is not None:
            current.append(line)
    found = {f"{name}.out": "".join(whole)}
    found.update({f"{name}.{part}.out": "".join(lines) for part, lines in parts.items()})
    return found


def steady(text: str) -> str:
    """Output with each approval request's random id written as ``SHOWN_REQUEST``."""

    return _REQUEST.sub(lambda found: found.group(1) + SHOWN_REQUEST, text)


def comparable(text: str) -> str:
    """Output with wall-clock times blanked and request ids made steady, so a rerun on another
    day compares equal."""

    return steady(_CLOCK.sub("YYYY-MM-DD HH:MM UTC", text))


def main(argv: list[str] | None = None) -> int:
    """Write every output that changed, or only those named on the command line."""

    wanted = set(sys.argv[1:] if argv is None else argv)
    failed = False
    todo = []
    for name in names():
        if wanted and name not in wanted:
            continue
        if missing(name):
            print(f"{name}: skipped, {missing(name)} is not installed", file=sys.stderr)
            continue
        todo.append(name)
    with ThreadPoolExecutor(WORKERS) as pool:
        finished = list(zip(todo, pool.map(_tried, todo), strict=True))
    for name, done in finished:
        if done.returncode:
            failed = True
            print(f"{name}: exit {done.returncode}\n{done.stderr}", file=sys.stderr)
            continue
        for file_name, text in files(name, done.stdout).items():
            target = SNIPPETS / file_name
            if target.exists() and comparable(target.read_text(encoding="utf-8")) == comparable(
                text
            ):
                continue
            target.write_text(steady(text), encoding="utf-8")
            print(target.relative_to(ROOT))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
