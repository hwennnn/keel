"""Ask the model only when code cannot decide: Step(when=...) skips the step."""

from keel import Step, Tool, run

KNOWN = {"E42": "restart the sync job"}


def diagnose(input: dict) -> dict:
    return {"fix": KNOWN.get(input["error"])}


def no_known_fix(prior: dict) -> bool:
    return prior["diagnose"]["fix"] is None


def apply_fix(prior: dict) -> dict:
    return {"applied": prior["diagnose"]["fix"] or prior["suggest"]["text"]}


# region when
STEPS = (
    Step("diagnose", tool="diagnose", system="logs", access="read"),
    Step("suggest", prompt="Suggest a fix for this error.", when=no_known_fix),
    Step("apply_fix", tool="apply_fix", system="jobs"),
)

for run_id, error in (("fix-1", "E42"), ("fix-2", "E99")):
    result = run(
        name="fix",
        goal="Fix the failed job",
        steps=STEPS,
        tools=(Tool("diagnose", diagnose), Tool("apply_fix", apply_fix)),
        store="when.sqlite",
        model=lambda step: "clear the cache",
        run_id=run_id,
        call_cost=0.01,
        tool_allow={"logs:read", "jobs"},
        input={"error": error},
    )
    print(
        run_id,
        result.outputs["apply_fix"],
        result.skipped,
        f"${result.charged_usd:.2f}",
    )
# endregion
