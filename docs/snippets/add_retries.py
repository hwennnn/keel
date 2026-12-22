"""Make a write safe to retry: a plain send, then the send asked about first."""

import tempfile
from pathlib import Path

from keel import FakeMessages, current_step_key, durable_tool, wrap_messages
from keel.testing import fake_clock

STORE = str(Path(tempfile.mkdtemp()) / "agent.sqlite")
ANA = ("ana@oakline.example", "A quick note for Ana")


class MailServer:
    """A mail server that does not dedupe. Once, the process dies on a delivery."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.die_once = True

    def deliver(self, **email: str) -> None:
        self.sent.append(email)
        if self.die_once:
            self.die_once = False
            raise SystemExit("the process died")


MAIL = MailServer()


# region before
def send(to: str, subject: str) -> str:
    MAIL.deliver(to=to, subject=subject)
    return "sent"


TOOLS = {"send": send}
# endregion

try:
    TOOLS["send"](*ANA)
except SystemExit:
    TOOLS["send"](*ANA)  # the retry cannot know the first call got through
print(f"plain tool, retried after the process died: {len(MAIL.sent)} emails sent")
MAIL = MailServer()


# region after
def send(to: str, subject: str) -> str:
    # the reference is the same on every retry
    MAIL.deliver(to=to, subject=subject, reference=current_step_key())
    return "sent"


def find_sent(to: str, subject: str) -> str | None:  # asked before send runs again
    found = [
        email for email in MAIL.sent if email["reference"] == current_step_key()
    ]
    return "sent" if found else None  # None: it is not there, so send runs


TOOLS = {"send": durable_tool(send, system="mail", reconcile=find_sent)}
# endregion


# one start of the agent: here, the one tool call a model asked for
def start() -> str:
    with wrap_messages(
        FakeMessages([]), store=STORE, spend_cap=0.10, run_id="email-ana"
    ):
        return TOOLS["send"](*ANA)


try:
    start()
except SystemExit:
    # Rather than wait out the dead process's 30-second lease, move Keel's clock on.
    with fake_clock() as clock:
        clock.advance(seconds=60)
        start()
print(f"durable_tool with reconcile, started again: {len(MAIL.sent)} email sent")
