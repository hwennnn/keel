"""The `keel runs` commands the CLI reference shows, each with what it prints.

Run as a script, it runs the email agent example into ``agent/``, then runs each
command against that store and prints the command and its output.
"""

import os
import shlex
import subprocess
import sys

STORE = "agent/agent.sqlite"  # every command reads it from KEEL_STORE


def _python(*args: str) -> str:
    done = subprocess.run(
        [sys.executable, *args],
        env={**os.environ, "KEEL_STORE": STORE, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    return done.stdout + done.stderr


def _keel(*args: str) -> None:
    print("$ keel " + shlex.join(args))
    print(_python("-m", "keel", *args), end="")


if __name__ == "__main__":
    _python("-m", "examples.email_agent", "--dir", "agent")  # one run per contact
    print("::part list")
    _keel("runs", "list")
    print("::part show")
    _keel("runs", "show", "email-cy")
    print("::part label")
    _keel(
        "runs", "label", "email-ben", "miss", "--by", "dana", "--note", "too long"
    )
    print("::part pause")
    _keel("runs", "pause", "email-cy", "--by", "dana")
    _keel("runs", "list", "--status", "paused")
    _keel("runs", "resume", "email-cy", "--by", "dana")
    print("::part retry")
    _keel("runs", "retry", "email-ben", "draft", "--by", "dana")
    _keel("runs", "list", "--limit", "2")
    print("::part cancel")
    _keel("runs", "cancel", "email-ben", "--by", "dana")
    print("::part signal")
    _keel("runs", "signal", "email-fay", "reply", "--payload", '{"ok": true}')
    print("::part missing")
    _keel("runs", "show", "email-zed")
    print("::end")
