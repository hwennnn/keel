"""Two models that call no provider: a function and a FakeLLM keyed by step name."""

from keel import FakeLLM, Step, run

STEPS = (
    Step("classify", prompt="Routine or not?"),
    Step("summary", prompt="Summarise."),
)
REPLIES = {"classify": "routine", "summary": "Renew as is."}


def triage(run_id: str, model) -> None:
    result = run(
        name="triage",
        goal="Triage the renewal",
        steps=STEPS,
        store="triage.sqlite",
        run_id=run_id,
        model=model,
    )
    print(
        {name: output["text"] for name, output in result.outputs.items()},
        result.charged_usd,
    )


# A function gets the StepInput, so it can answer by step name.
triage("with-function", lambda step: REPLIES[step.step])
# A client: each step gets the reply under its name, priced as model "fake" at $0.
triage("with-client", FakeLLM(REPLIES))
