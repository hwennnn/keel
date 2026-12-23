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

The view hides little, and never silently. A token is hidden only when the whole of it is the
token's own alphabet and shape, so text between a ``-----BEGIN PRIVATE KEY-----`` line and its
END line that is not a key is shown. And a request says how many values the view hid, by
argument (``masked``, beside ``cut``): every way out above prints ``masked_note`` next to the
call, so a person never decides on a call part of which is hidden without being told.

``approval_view`` and ``approval_call`` are the two functions that make a value the approver's
view: the first one value, the second a request's whole call with its ``masked`` counts.
``tests/masking/test_approval_view.py`` holds the rest to it: only ``SOURCES`` call them, only
the functions it lists reach those, and a run that waits on a request with a password in its
arguments shows the password on the ways out above and on no other route or command.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from keel.runtime.secret_names import mask_call_for_approval, mask_for_approval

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


def approval_call(call: Mapping[str, Any]) -> Any:
    """``call``, the tool call of a request that waits for a decision now (``tool``,
    ``arguments``, ``reads``, ``shows``, ``cut``), as the person deciding it sees it, with
    ``masked`` added when the view hid anything: how many values, by where, such as
    ``{"statement": 1, "reads.report": 2}`` (``mask_call_for_approval``). A place is named as
    ``cut`` names one. Only for the ways out in ``APPROVAL_VIEW``."""

    shown, masked = mask_call_for_approval({k: v for k, v in call.items() if k != "masked"})
    if masked:
        shown["masked"] = masked
    return shown


def masked_note(call: Mapping[str, Any]) -> str | None:
    """One sentence for a view of the approval request ``call`` (or a ``PendingApproval``) that
    names each argument the approval view hid part of, and how many values, or None when it
    hid nothing. Every view of a request says this next to the call, as ``cut_note`` names a
    value too long to show."""

    masked = call.get("masked")
    if not isinstance(masked, Mapping) or not masked:
        return None
    names = ", ".join(
        f"{where} ({count} value{'' if count == 1 else 's'})" for where, count in masked.items()
    )
    return (
        f"Masked: {names}. Keel hides a registered secret and a known credential token here "
        "too, as *** or [redacted]. A decision applies to the whole value, so deny unless you "
        "expect a credential there."
    )
