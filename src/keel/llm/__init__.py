"""Model clients: the transcript types, the scripted fake, and the live provider client.

A step needs only ``LLMClient.complete``. ``provider_client`` builds one over the official
``anthropic`` or ``openai`` SDK and makes no network call unless it is turned on; it does not
reserve spend: ``run()`` and ``keel.wrap`` put the ledger in front of it. ``FakeLLM`` plays
scripted turns offline.
"""
