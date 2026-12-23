"""Run a script or module in a child process with the library's test seams set from the env.

    python tests/hooked.py SCRIPT [ARGS...]
    python tests/hooked.py -m MODULE [ARGS...]   # calls MODULE.main(ARGS)
    python tests/hooked.py -m keel serve ...      # a package: its __main__.main(ARGS)

``HOOK_EXIT_AFTER_CHECKPOINT=1``
    exit 9 once a tool result is stored alone, as a worker of Keel 0.1 could die: its spend
    row is left reserved.
``HOOK_HOLD_AFTER_CHECKPOINT=DIR``
    after a result is stored write ``DIR/ready`` and wait for ``DIR/go``; exit 9 after 8 s.
``HOOK_HOLD_CLAIMS=PATH``
    the serve queue claims no job while ``PATH`` is not a file.

The variables are read here, never by the library.
"""

from __future__ import annotations

import importlib
import os
import runpy
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _exit_after_checkpoint() -> None:
    os._exit(9)


def _hold_after_checkpoint(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "ready").write_text("ready")
    go = directory / "go"
    deadline = time.monotonic() + 8
    while not go.exists():
        if time.monotonic() >= deadline:
            os._exit(9)
        time.sleep(0.05)


def install(env: dict[str, str] | None = None) -> None:
    """Patch the library seams named in ``env`` (default ``os.environ``)."""

    source = os.environ if env is None else env
    hold = source.get("HOOK_HOLD_AFTER_CHECKPOINT")
    exit_after = source.get("HOOK_EXIT_AFTER_CHECKPOINT") == "1"
    if exit_after:
        import pytest

        import keel.runtime.tool_step as tool_step
        from left_by_0_1 import outcome_alone

        # A tool's outcome, not a model call's, which is stored through the same method.
        store_outcome, tools = tool_step.store_outcome, []

        def of_a_tool(*args: object) -> bool:
            tools.append(True)
            return store_outcome(*args)

        tool_step.store_outcome = of_a_tool
        outcome_alone(pytest.MonkeyPatch(), _exit_after_checkpoint, when=lambda: bool(tools))
    if hold:
        import keel.runtime.tool_step as tool_step

        tool_step._after_tool_checkpoint = lambda: _hold_after_checkpoint(Path(hold))
    claims = source.get("HOOK_HOLD_CLAIMS")
    if claims:
        import keel.serve.app as serve

        gate = Path(claims)
        serve._claims_held = lambda: not gate.is_file()


def main(argv: list[str]) -> int:
    install()
    if argv[:1] == ["-m"]:
        # Call main() on the imported module: runpy would run a second copy whose seams are
        # not the patched ones.
        sys.path[0] = str(_ROOT)
        module = importlib.import_module(argv[1])
        if not hasattr(module, "main"):
            module = importlib.import_module(f"{argv[1]}.__main__")
        return module.main(argv[2:])
    script = argv[0]
    sys.argv = [script, *argv[1:]]
    sys.path[0] = str(Path(script).resolve().parent)
    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
