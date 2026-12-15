"""Rebuild stored errors in a fresh process, as a resume does: read ``[saved, catches]`` pairs
as JSON on stdin, and write what each replay is as JSON on stdout.

The classes of each ``catches`` are imported first, as the program's ``except`` clauses
import them; nothing else is, so a class the tool imported inside itself is not loaded."""

from __future__ import annotations

import importlib
import json
import sys

from keel.runtime.stored_errors import rebuild


def _class(path: str) -> type | None:
    module, _, qualname = path.partition(":")
    loaded = sys.modules.get(module) or importlib.import_module(module)
    found: object = loaded
    for part in qualname.split("."):
        found = getattr(found, part)
    return found if isinstance(found, type) else None


def main() -> None:
    pairs = json.load(sys.stdin)
    handlers = [[_class(path) for path in catches] for _saved, catches in pairs]
    replays = [rebuild(saved) for saved, _catches in pairs]
    lazy_loaded = "replay_lazypkg.errors" in sys.modules
    results = []
    for got, classes in zip(replays, handlers, strict=True):
        results.append(
            {
                "text": str(got),
                "shown": repr(got),
                "caught": [isinstance(got, kind or ()) for kind in classes],
                "mro": [f"{kind.__module__}:{kind.__qualname__}" for kind in type(got).__mro__],
                "lazy_loaded": lazy_loaded,
            }
        )
    json.dump(results, sys.stdout)


if __name__ == "__main__":
    main()
