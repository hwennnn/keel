"""One model call inside a ``run()`` step, kept under a name that says what it asked.

A model step that starts again makes its calls again and gets the stored replies. The place of
a call in the step does not say which question it is: a ``durable_tool`` that replays its result
skips the calls it made, and threads make theirs in another order. So the name holds a hash of
the question, and a stored reply goes only to a call that asks the same. A tool's function pays
for its calls again (``LiveStep.name_call``).
"""

from keel._aio import run_sync
from keel.llm.step_bind import LiveStep
from keel.llm.types import CompletionRequest, Message
from keel.wrappers.byo import request_digest
from keel.wrappers.middleware import WrappedModel


def live_reply(step: LiveStep, wrapped: WrappedModel, model: object, asked: list[Message]) -> str:
    """The reply to ``asked``: the stored one, or the model's, charged and stored.

    The model's name is part of the question. A question the step asks twice has two replies:
    a later start gives the first one stored to the first call that asks it.
    """

    named = getattr(model, "model", None)
    digest = request_digest(
        {
            "model": named if isinstance(named, str) else "",
            "messages": [[each.role, each.content] for each in asked],
        }
    )
    request = CompletionRequest(messages=asked, step=step.name_call(digest), request_hash=digest)
    return str(run_sync(wrapped.complete(request)).content)
