"""Look up Dana, then draft one line, on a local store.

    python examples/note_agent.py --store note.sqlite

There is no model and no provider call. A second run of the same
``--run-id`` reads the checkpoints and prints which steps it replayed.
When to build an ``App`` instead:

    https://hwennnn.github.io/keel/docs/reference/step-and-run#when-you-need-app
"""

import argparse
from pathlib import Path

from keel import App, Step, Tool

DATA = Path(__file__).resolve().parent / ".data"


def _kept(name: str) -> str:
    """A path in ``examples/.data/`` (ignored by git), the same from any process."""

    DATA.mkdir(exist_ok=True)
    return str(DATA / name)


def get_contact(name: str) -> dict[str, str]:
    return {"name": name, "email": f"{name.lower()}@oakline.example"}


def draft_note(prior: dict) -> dict[str, str]:
    person = prior["lookup"]
    return {"body": f"Hello {person['name']}"}


def build(path: str) -> App:
    """Look up Dana, then draft one line."""

    return App(
        name="email-note",
        goal="Email Dana",
        steps=(
            Step(
                "lookup",
                tool="get_contact",
                args={"name": "Dana"},
                system="directory",
            ),
            Step("draft", tool="draft_note", system="notes"),
        ),
        spend_cap=0.50,
        tools=(
            Tool(
                "get_contact",
                get_contact,
            ),
            Tool("draft_note", draft_note),
        ),
        store=path,
        tool_allow=frozenset({"directory", "notes"}),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the note once. Prints the draft, and which steps were replayed."""

    parser = argparse.ArgumentParser(
        description="Run the note example on a local store."
    )
    parser.add_argument(
        "--store",
        default=None,
        help=(
            "SQLite path. "
            "Defaults to examples/.data/note.sqlite, so a second run replays."
        ),
    )
    parser.add_argument("--run-id", default="note-1")
    args = parser.parse_args(argv)
    path = args.store or _kept("note.sqlite")
    result = build(path).run(args.run_id)
    print(path)
    print(result.outputs["draft"]["body"])
    if result.replayed:
        print("replayed: " + ", ".join(result.replayed))
    else:
        print("ran: " + ", ".join(result.outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
