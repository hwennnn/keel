"""The tutorial pages' short inline blocks run, and their commands paste into a shell.

``test_docs.py`` runs the programs under ``docs/snippets/`` that the pages include. These are
the blocks written in the page itself: each runs here after the few names its page has already
introduced.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from keel import (
    FakeMessages,
    RunSuspended,
    ScriptedTurn,
    Step,
    durable_tool,
    pending_approvals,
    wait_for_approval,
    wrap_messages,
)

_ROOT = Path(__file__).resolve().parents[2]
_SITE = _ROOT / "website" / "content" / "docs"
_PAGES = [
    *(_ROOT / name for name in ("README.md", "PACKAGE.md", "examples/README.md")),
    *sorted(_SITE.glob("*.mdx")),
    *sorted((_SITE / "getting-started").glob("*.mdx")),
    *sorted((_SITE / "add-keel").glob("*.mdx")),
]
_REQUEST = 'model="claude-haiku-5-5", max_tokens=64, messages=[{"role": "user", "content": "Hi"}]'


def _fences(page: Path, lang: str) -> list[str]:
    text = page.read_text(encoding="utf-8")
    return re.findall(rf"^```{lang}\n(.*?)^```", text, re.DOTALL | re.MULTILINE)


class _Client(FakeMessages):
    """A provider client that notes what it was sent, with one method Keel does not guard."""

    def __init__(self) -> None:
        super().__init__([ScriptedTurn(content="Hi.")] * 3)
        self.timeouts: list = []
        self.raw: list = []
        send = self.create

        def create(**request):
            self.timeouts.append(request.pop("timeout", None))
            return send(**request)

        raw = SimpleNamespace(create=lambda **request: self.raw.append(request))
        self.messages = SimpleNamespace(create=create, with_raw_response=raw)


def _unguarded(source: str, store: str) -> None:
    client = _Client()
    names = {
        "anthropic": SimpleNamespace(Anthropic=lambda: client),
        "wrap_messages": wrap_messages,
        "STORE": store,
    }
    exec(source.replace("create(...)", f"create({_REQUEST})"), names)
    assert len(client.timeouts) == 1 and len(client.raw) == 1


def _timeout(source: str, store: str) -> None:
    client = _Client()
    source = source.replace("model=...", 'model="claude-haiku-5-5"')
    source = source.replace("messages=...", 'messages=[{"role": "user", "content": "Hi"}]')
    with wrap_messages(client, store=store, run_id="long", spend_cap=1.0) as wrapped:
        names = {"wrapped": wrapped}
        exec(source, names)
        names["long"].messages.create(
            model="claude-haiku-5-5", max_tokens=64, messages=[{"role": "user", "content": "Go on"}]
        )
    assert client.timeouts == [900, 900]


def _paid_tool(source: str, store: str) -> None:
    names = {"durable_tool": durable_tool, "news_search": lambda company: f"{company}: no news"}
    exec(source, names)
    with wrap_messages(_Client(), store=store, run_id="paid", spend_cap=0.05) as _:
        assert names["search"]("oakline") == "oakline: no news"


def _shown_step(source: str, store: str) -> None:
    step = eval(source, {"Step": Step})
    assert step.shows({"draft": {"text": "Hi Ana"}}) == {"draft": "Hi Ana"}


def _shown_wait(source: str, store: str) -> None:
    draft = SimpleNamespace(title="Spring", text="Hi Ana")
    with pytest.raises(RunSuspended):
        with wrap_messages(_Client(), store=store, run_id="shown", spend_cap=0.05):
            exec(source, {"wait_for_approval": wait_for_approval, "draft": draft})
    (asked,) = pending_approvals(store, "shown")
    assert asked["shows"] == {"title": "Spring", "words": 6}


_INLINE = {
    "index": [_unguarded, _timeout],
    "spend": [_paid_tool],
    "steps": [_shown_step],
    "approval": [_shown_wait],
}


def test_every_inline_python_block_runs(tmp_path: Path) -> None:
    pages = sorted((_SITE / "add-keel").glob("*.mdx")) + sorted(
        (_SITE / "getting-started").glob("*.mdx")
    )
    found = {page.stem: blocks for page in pages if (blocks := _fences(page, "python"))}
    # A new inline block needs a check here, or a file under docs/snippets/.
    assert {name: len(blocks) for name, blocks in found.items()} == {
        name: len(checks) for name, checks in _INLINE.items()
    }
    for name, checks in _INLINE.items():
        for number, (check, source) in enumerate(zip(checks, found[name], strict=True)):
            check(source, str(tmp_path / f"{name}-{number}.sqlite"))


@pytest.mark.parametrize("page", _PAGES, ids=lambda page: str(page.relative_to(_ROOT)))
def test_a_command_has_no_comment_after_it(page: Path) -> None:
    """zsh, the shell of macOS, passes a pasted ``# comment`` to the command as arguments."""

    lines = [line for block in _fences(page, "bash") for line in block.splitlines()]
    assert [line for line in lines if re.search(r"(^|\s)#", line)] == []


_COMMAND = re.compile(r"python -m (examples[\w.]*)")


def test_every_example_the_tutorials_run_exists() -> None:
    named = {name for page in _PAGES for name in _COMMAND.findall(page.read_text(encoding="utf-8"))}
    assert len(named) >= 9
    for name in sorted(named):
        path = _ROOT / name.replace(".", "/")
        assert path.with_suffix(".py").is_file() or (path / "__main__.py").is_file(), name
