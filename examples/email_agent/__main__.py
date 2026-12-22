"""``python -m examples.email_agent``: five contacts, each showing what Keel adds.

1. ana: a process dies right after the mail server took the approved email. The next
   start does not send it again, and does not ask the reviewer again.
2. ben: we have written before, so no review is needed.
3. cy: the reviewer denies the email, and the run stops before anything is sent.
4. di: a tenant whose grants do not include sending mail is refused before any step.
5. ed: a tenant's spend cap stops a run before the model is called.

Add ``--dir PATH`` to keep the store and the mock systems' file.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from examples.email_agent.agent import follow_up
from examples.email_agent.systems import Systems, email_of
from keel import BudgetExceeded, PermissionDenied, approve, deny
from keel.testing import fake_clock

ROOT = Path(__file__).resolve().parents[2]


def sent_to(store: Path, contact: str) -> int:
    return sum(
        1 for row in Systems.beside(store).sent() if row["to"] == email_of(contact)
    )


def crash_and_resume(store: Path) -> None:
    print(
        "ana, first contact: "
        "a person reviews the email, then the process dies after sending"
    )
    result = follow_up("ana", store)
    waiting = result.waiting_on.step if result.waiting_on else None
    print(f"  {result.status} on {waiting}; sam approves")
    approve(
        str(store),
        "email-ana",
        "review",
        by="sam",
        request=result.waiting_on.request,
    )
    path = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    child = subprocess.run(
        [sys.executable, "-m", "examples.email_agent", "--crash-child", str(store)],
        env={**os.environ, "PYTHONPATH": path},
        check=False,
    )
    sent = sent_to(store, "ana")
    print(
        f"  process exited with {child.returncode} after sending; "
        f"emails sent: {sent}"
    )
    # Rather than wait out the dead process's 30-second lease, move Keel's clock on.
    with fake_clock() as clock:
        clock.advance(seconds=60)
        result = follow_up("ana", store)
    print(f"  restart: {result.status}, replayed {', '.join(result.replayed)}")
    print(f"  emails sent: {sent_to(store, 'ana')} (reconcile found the first one)")


def crash_child(store: str) -> int:
    """Go on with ana's run in a process that dies right after the email is sent."""

    systems = Systems.beside(store)
    systems.crash_after_send = True
    follow_up("ana", store, systems=systems)
    return 0


def no_review(store: Path) -> None:
    print("ben, written to before: no review needed")
    result = follow_up("ben", store)
    skipped = ", ".join(result.skipped)
    print(
        f"  {result.status}, skipped {skipped}; "
        f"emails sent: {sent_to(store, 'ben')}"
    )


def denied(store: Path) -> None:
    print("cy, first contact: the reviewer says no, and the run stops")
    asked = follow_up("cy", store).waiting_on
    deny(
        str(store),
        "email-cy",
        "review",
        by="sam",
        request=asked.request,
        note="wrong tone",
    )
    result = follow_up("cy", store)
    print(
        f"  denied by sam, so the run is {result.status}; "
        f"emails sent: {sent_to(store, 'cy')}"
    )


def not_allowed(store: Path) -> None:
    print("di, tenant trial: may read and draft, not send mail")
    try:
        follow_up("di", store)
    except PermissionDenied as err:
        print(f"  refused before any step: {err.missing}")
    print(f"  emails sent: {sent_to(store, 'di')}")


def over_cap(store: Path) -> None:
    print("ed, tenant north: the tenant's $0.07 cap is spent")
    try:
        follow_up("ed", store)
    except BudgetExceeded as err:
        print(f"  the model was not called: {err}")
    print(f"  emails sent: {sent_to(store, 'ed')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--dir", default="", help="keep the store and the systems' file here"
    )
    parser.add_argument("--crash-child", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.crash_child:
        return crash_child(args.crash_child)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(args.dir or scratch).resolve()
        store = folder / "agent.sqlite"
        # these run ids are finished there, so nothing would happen
        if store.exists():
            print(
                f"{store} already holds these runs. "
                f"Delete {folder} or pass another --dir."
            )
            return 1
        folder.mkdir(parents=True, exist_ok=True)
        crash_and_resume(store)
        no_review(store)
        denied(store)
        not_allowed(store)
        over_cap(store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
