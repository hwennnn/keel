"""Keel under an agent SDK: the SDK keeps the loop, Keel is the guardrail layer under it.

One module per SDK, each with the same three names:

- ``guarded_model(model, *, store, run_id, spend_cap, tenant_id=None, policy=None)`` wraps the
  SDK's model. Every model turn is reserved against the spend cap before it is sent, billed
  after it, and stored, so a restart replays it. Use it as a ``with`` block around the run:
  leaving the block stores how the run ended.
- ``guarded_tool(fn, *, approval=None, ...)`` makes the SDK's tool from a plain function. Each
  call is a ``durable_tool`` step keyed by the SDK's own tool-call id. ``approval`` names an
  approval the call waits for before it runs.
- ``KeelModel``, the class ``guarded_model`` returns.

The modules are ``keel.integrations.pydantic_ai``, ``keel.integrations.langgraph`` and
``keel.integrations.openai_agents``. Each needs its SDK, which Keel does not install: importing
one without it raises ``keel.MissingExtra`` with the ``pip install`` line. Importing ``keel``
or this package imports no SDK.
"""
