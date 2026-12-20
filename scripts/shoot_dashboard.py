"""Take the dashboard screenshots the docs show, in light and dark, from a seeded demo store.

Run it from the repository root. Playwright is not a dependency of the project, so bring it for
this one run, and drive the installed Chrome:

    uv run --no-project --with playwright python scripts/shoot_dashboard.py

It seeds a new store with ``examples.email_agent.demo``, starts ``keel serve`` on a free port, and
writes the 14 images of ``website/public/img/dashboard`` (or ``--out``): the overview and the run
list as whole pages 1440 wide, each run page in a 1440x1100 window.
The seeding and the server run under ``--python``: the checkout's ``.venv`` when it exists, so
the package and its ``serve`` extra come from there. It fails when a page logs a console error.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website" / "public" / "img" / "dashboard"
VIEWPORT = {"width": 1440, "height": 900}
# The window height for a run page: the banner, the numbers, the actions and the trace.
RUN_HEIGHT = 1100

# Image name, then the path, and for a run's trace the row to select. A trace image is the tabs
# and the trace card only.
PAGES: dict[str, tuple[str, str | None]] = {
    "overview": ("/", None),
    "runs": ("/ui/runs", None),
    "run-done": ("/ui/runs/email-ana", None),
    "run-waiting": ("/ui/runs/email-mia", None),
    "run-spend-cap": ("/ui/runs/email-gus", None),
    "run-trace": ("/ui/runs/email-gus", "company_news #4"),
    "run-detail": ("/ui/runs/email-ana", "turn 2"),
}


# Scroll the run's tabs to just under the sticky header.
_TABS_TO_TOP = "e => window.scrollTo(0, e.getBoundingClientRect().top + window.scrollY - 80)"


def _python() -> str:
    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.is_file() else sys.executable


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if port in (3417, 8765):  # ports other local tools use
        return _free_port()
    return port


def _wait_up(base: str, server: subprocess.Popen, seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"keel serve exited with {server.returncode}")
        try:
            with urllib.request.urlopen(base + "/healthz", timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise SystemExit("keel serve did not answer in time")


def _shoot(base: str, out: Path) -> list[str]:
    from playwright.sync_api import sync_playwright

    problems: list[str] = []
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        for scheme in ("light", "dark"):
            context = browser.new_context(
                viewport=VIEWPORT, color_scheme=scheme, device_scale_factor=1
            )
            page = context.new_page()
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            for name, (path, row) in PAGES.items():
                run_page = path.startswith("/ui/runs/")
                # A run page is taken in a taller window, so the trace shows below the actions.
                page.set_viewport_size({**VIEWPORT, "height": RUN_HEIGHT} if run_page else VIEWPORT)
                page.goto(base + path, wait_until="load")
                target = out / f"{name}-{scheme}.png"
                if row is not None:
                    page.locator(".tr[role=treeitem]", has_text=row).first.click()
                    page.locator("nav.tabs").evaluate(_TABS_TO_TOP)
                    page.mouse.move(0, 0)  # no hover mark on the row under the pointer
                    top = page.locator("nav.tabs").bounding_box()
                    card = page.locator("#tab-trace").bounding_box()
                    assert top and card, f"{name}: no trace on {path}"
                    pad = 12
                    clip = {
                        "x": card["x"] - pad,
                        "y": top["y"] - pad,
                        "width": card["width"] + 2 * pad,
                        "height": card["y"] + card["height"] - top["y"] + 2 * pad,
                    }
                    page.screenshot(path=str(target), clip=clip)
                else:
                    page.screenshot(path=str(target), full_page=not run_page)
                if page.get_by_role("button", name="Undo").count():
                    problems.append(f"{target.name}: shows an Undo button")
                problems += [f"{target.name}: console error: {error}" for error in errors]
                errors.clear()
                print(target.relative_to(ROOT) if target.is_relative_to(ROOT) else target)
            context.close()
        browser.close()
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="where to write the images")
    parser.add_argument("--python", default=_python(), help="the Python that has keel installed")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("KEEL_")}
    env["KEEL_POLICY"] = str(ROOT / "examples" / "email_agent" / "policy.json")
    with tempfile.TemporaryDirectory(prefix="keel-shots-") as tmp:
        store = str(Path(tmp) / "demo.sqlite")
        env["HOME"] = tmp
        env["KEEL_LEDGER_PATH"] = str(Path(tmp) / "spend.sqlite")
        seed = [args.python, "-m", "examples.email_agent.demo", "--store", store]
        subprocess.run(seed, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
        port = _free_port()
        serve = [args.python, "-m", "keel", "serve", "--store", store]
        serve += ["--app", "examples.email_agent:TASKS", "--port", str(port)]
        server = subprocess.Popen(serve, cwd=ROOT, env=env)
        try:
            base = f"http://127.0.0.1:{port}"
            _wait_up(base, server)
            problems = _shoot(base, args.out)
        finally:
            server.terminate()
            server.wait(timeout=30)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
