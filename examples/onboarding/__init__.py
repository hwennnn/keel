"""Onboard a new hire over several days, offline, on the public API.

A fictional employer, Example Co, onboards a fictional hire, Sam Lee.
The run reads HR with a per-tenant credential, opens a laptop ticket,
creates an account (once, even when the reply is lost), waits days for
the laptop to ship, waits for a person to approve admin access, grants
it, messages the manager, and is done only when a check reads every
system and agrees. The first check fails on a config slip. Ops fixes
it and retries from one step. HR labels the miss, a replay shows the
fix holds, and the run report is printed at the end.

Everything is in one process: a temp SQLite store, fake systems backed
by JSON files, and a plain function in place of the model. Nothing
opens a socket or reads a key. Run it from the repository root:

    python -m examples.onboarding
    python -m examples.onboarding --dir /tmp/onboarding   # keep the files

``KEEL_TOOL_ALLOW`` and ``KEEL_POLICY`` narrow what any
run may touch. Leave them unset, or include ``hr``, ``tickets``,
``accounts`` and ``chat``, or the tool steps are refused.

``workflow.py`` is the program: steps, tools, and ``onboard``.
``demo.py`` is the narration. ``systems.py`` holds the fake systems.
"""
