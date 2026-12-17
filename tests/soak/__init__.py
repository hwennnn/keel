"""A chaos soak: many onboarding runs on real worker processes, broken at random, then audited.

Run it from the repository root. It is offline: the model is a ``FakeLLM``, the external
systems are a SQLite file, and no key is read.

    python -m tests.soak --seed 1 --duration 60 --runs 40 --workers 6
    python -m tests.soak --seed 1 --store postgresql://postgres@127.0.0.1:5432/postgres

It prints one ``PASS`` or ``FAIL`` line per invariant and a summary line, and exits 1 when a
check fails. A failure prints the seed and the failing run ids, and keeps the store, the
external systems' record and the worker logs for inspection.

``workflow.py`` is the task, ``external.py`` the systems its tools call, ``driver.py`` the
workers and the chaos, and ``audit.py`` the invariants.

Each run is an onboarding: two model steps, a read with ``Step(retry=)``, a research step that
runs a wrapped agent loop with priced and unpriced ``durable_tool`` calls and one child run, an
account write with a ``reconcile``, a ticket write the system dedupes on the key, a
``wait_for``, an approval, a gated grant, a chat message with no ``reconcile`` and two closing
checks. Runs belong to three tenants under one account cap. The workers are
``keel serve --queue`` processes on one store. The driver sends ``SIGKILL`` and ``SIGTERM``,
stops a worker with ``SIGSTOP`` past its lease and wakes it, stops one inside a model call until
another worker took the step over, starts one run from two processes, and runs cancel, retry,
approve, deny and signal at random. ``--drop-connections`` also ends the store's Postgres
connections. When the time is up the faults stop, every run is driven to rest, and the audit
checks:

- ``settled``: every run ended or waits on a signal nobody sent (R1, R4).
- ``exactly_once``: a write with a ``reconcile``, or one the system dedupes, happened once per
  step key (R3).
- ``outputs_seen``, ``models``, ``replies``: each step saw the stored output of the step before,
  asked the model it names, and stored the model's reply (R1).
- ``spend``, ``paid_calls``, ``holds``, ``child_runs``: every call that answered is billed once,
  late bills included, no hold is left in a done run, and a child run counts in its parent (R1).
- ``decisions``: a ``when`` is decided once and a skipped step is never called (R1).
- ``caps``: no run, tenant or account passes its cap but by a late bill (R7).
- ``cancelled``, ``status_order``: a cancelled run did no work after the cancel beyond the step
  in flight, and the status a poller reads never goes backwards (R9).
- ``denied``: the gated step ran only on a stored approval (R5).
- ``credentials``, ``tenants``: no tenant credential is in the store, a report or a log, and
  every call carried its own tenant's credential (R7).
- ``reports``: ``run_report`` renders for every run and agrees with ``run_status`` (R8).

A seed fixes inputs, decisions, chaos order and faults, but not timing. The chat message has no
``reconcile``, so it can be sent twice; the audit counts that and does not fail on it.
"""
