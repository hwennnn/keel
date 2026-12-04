"""The approval view, decided in one place.

The approval view is what a person deciding a waiting approval request reads: the tool call's
arguments and the earlier outputs it reads, as they will run, less exact registered secrets and
whole tokens of a known credential format (``keel.runtime.secret_names.mask_for_approval``).
Nothing is masked by its name there and no text is parsed, so ``{"password": "Welcome1"}`` and
``postgres://app:Welcome1@db`` are shown. Every other way out masks broadly (``mask_secrets``).

These ways out, and no others, show it (``APPROVAL_VIEW``), and each only for the request that
waits for a decision now:

- ``pending_approvals(store, run_id)``;
- ``keel runs show RUN``, as text and with ``--json`` (``waiting_on.call``);
- ``GET /runs/<id>`` (``waiting_on.call``);
- the run page, ``GET /ui/runs/<id>``: the waiting banner, the approval panel and the
  request's Input tab;
- the approval-request telemetry event.

``keel runs start``, ``keel runs tick``, ``keel runs list``, the report, traces, the run list
pages and every other route and command mask broadly, a request that waits included: their
output is kept in logs. A decided request is shown as the report shows it, broadly.

``approval_view`` is the one function that makes a value the approver's view.
``tests/masking/test_approval_view.py`` holds the rest to it: only ``SOURCES`` call it, only the
functions it lists reach those, and a run that waits on a request with a password in its
arguments shows the password on the ways out above and on no other route or command.
"""

from __future__ import annotations

from typing import Any

from keel.runtime.secret_names import mask_for_approval

# The ways out that show the approver's view, as the docs list them.
APPROVAL_VIEW: tuple[str, ...] = (
    "pending_approvals()",
    "keel runs show RUN",
    "keel runs show RUN --json",
    "GET /runs/<id>",
    "GET /ui/runs/<id>",
    "the approval-request telemetry event",
)


def approval_view(value: Any) -> Any:
    """``value``, part of a request that waits for a decision now, as the person deciding it
    sees it (``mask_for_approval``). Only for the ways out in ``APPROVAL_VIEW``."""

    return mask_for_approval(value)
