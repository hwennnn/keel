"""The docs say what the code does: links, snippets, generated pages and paths."""

import ast
import functools
import importlib
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path

import pytest
from scripts import gen_api_mdx, gen_run_svg, release_check
from scripts.gen_api_mdx import (
    API_DIR,
    EXTRA,
    GROUPS,
    INTERNAL,
    MODULES,
    OUTPUT,
    TYPE_NAMES,
    anchors,
    import_lines,
    import_modules,
    integration_lines,
    own_doc,
    placement,
    public_names,
    render,
    render_pages,
)
from scripts.gen_schema_docs import DOC as SCHEMA_DOC
from scripts.gen_schema_docs import render as render_schema_docs
from scripts.gen_snippet_outputs import (
    SNIPPETS,
    comparable,
    files,
    missing,
    names,
    output,
    snippets,
)
from scripts.gen_spend_svg import OUTPUT as SPEND_SVG
from scripts.gen_spend_svg import ledger
from scripts.gen_spend_svg import render as render_spend_svg
from tests import shards
from tests.support import request_of

import keel
from examples import note_agent
from keel import App, approve
from keel.spend.ledger import SpendLedger
from keel.store.catalog import LATEST, TABLES, TOTALS_TABLE, totals_ddl

_ROOT = Path(__file__).resolve().parents[2]
_SITE = _ROOT / "website" / "content" / "docs"
_REFERENCE = _SITE / "reference"
_CI = _ROOT / ".github" / "workflows" / "ci.yml"
_DOCS_CI = _ROOT / ".github" / "workflows" / "docs.yml"
_RELEASE = _ROOT / ".github" / "workflows" / "release.yml"
_UPGRADE = _ROOT / ".github" / "workflows" / "upgrade.yml"
_LOWEST = _ROOT / ".github" / "workflows" / "lowest.yml"
_PAGES = _ROOT / ".github" / "workflows" / "pages.yml"
_WORKFLOWS = (_CI, _DOCS_CI, _RELEASE, _UPGRADE, _LOWEST, _PAGES)
_SITE_URL = "https://hwennnn.github.io/keel/docs"
_FRONT_PAGES = ("README.md", "PACKAGE.md")


def _read(path: Path | str) -> str:
    """A file's text; a relative path is read from the checkout root."""

    return (_ROOT / path).read_text(encoding="utf-8")


_page = functools.cache(render)
_pages = functools.cache(render_pages)


def test_every_public_name_has_a_docstring() -> None:
    names = public_names()
    assert set(keel.__all__) <= set(names)
    modules = set(MODULES) | {name.rsplit(".", 1)[0] for name in EXTRA}
    assert {name.rsplit(".", 1)[0] for name in names if "." in name} <= modules
    assert sorted(name for name, obj in names.items() if len(own_doc(obj).split()) < 2) == []
    # Every type name the page explains has a meaning, given or in its own docstring.
    for name, meaning in TYPE_NAMES:
        module, short = name.rsplit(".", 1)
        obj = getattr(importlib.import_module(f"keel.{module}"), short)
        assert meaning or len(own_doc(obj).split()) >= 2, name


def test_every_public_name_is_on_exactly_one_page() -> None:
    placed = placement()
    assert set(placed) == set(public_names())
    listed = [name for _, _, _, members, _ in GROUPS for name in members]
    assert len(listed) == len(set(listed))
    for name in ("approve", "deny", "pending_approvals", "PendingApproval", "StaleApproval"):
        assert placed[name] == "approvals", name


def test_a_public_name_on_no_page_fails_the_generator(monkeypatch, capsys) -> None:
    def brand_new() -> None:
        """A new export nobody has placed yet."""

    monkeypatch.setattr(
        gen_api_mdx, "public_names", lambda: {**public_names(), "brand_new": brand_new}
    )
    with pytest.raises(ValueError, match="public names on no page.*brand_new"):
        render_pages()
    assert gen_api_mdx.main() == 1
    assert "brand_new" in capsys.readouterr().err


def test_the_api_pages_are_the_generated_ones_short_and_in_the_nav() -> None:
    pages = _pages()
    assert OUTPUT in pages
    for path, text in pages.items():
        assert path.read_text(encoding="utf-8") == text, (
            f"{path.name} is stale. Run: python -m scripts.gen_api_mdx"
        )
        if path.suffix == ".mdx":
            body = text.split("*/}\n\n", 1)[1]
            assert body.startswith("Use this page to look up "), path.name
            # Each page aims for 250 lines; a page that keeps growing fails at 300.
            assert len(text.splitlines()) <= 300, path.name
    written = set(API_DIR.glob("*.mdx")) | {API_DIR / "meta.json"}
    assert written == set(pages) - {OUTPUT}, "a page under reference/api is not generated"
    meta = json.loads(_read(API_DIR / "meta.json"))
    assert sorted(meta["pages"]) == sorted(path.stem for path in API_DIR.glob("*.mdx"))
    parent = json.loads(_read(API_DIR.parent / "meta.json"))["pages"]
    assert parent.index("api") == parent.index("python-api") + 1


def test_the_index_links_every_name_to_its_heading_and_names_its_module() -> None:
    pages = _pages()
    for name, url in anchors().items():
        assert f"]({url})" in pages[OUTPUT], name
        page, anchor = url.removeprefix(gen_api_mdx.API_ROUTE + "/").split("#")
        short = name.rsplit(".", 1)[-1]
        assert f"### `{short}`" in pages[API_DIR / f"{page}.mdx"], name
        assert anchor.split("-")[0] == short.lower(), name
    index = _read(OUTPUT)
    listed = set(re.findall(r"^\| `\w+` \(`(keel\.[\w.]+)`\)", index, re.MULTILINE))
    used = {module for module, _ in _PAGE_IMPORT.findall(_page())} - {"keel"}
    assert listed == used == set(import_modules()) | {m for m, _ in integration_lines()}
    assert "Public means a name listed here" in index


def test_every_error_is_a_keel_error() -> None:
    errors = [obj for obj in public_names().values() if inspect.isclass(obj)]
    errors = [obj for obj in errors if issubclass(obj, BaseException)]
    assert errors
    assert [obj for obj in errors if not issubclass(obj, keel.KeelError)] == []


def test_the_page_renders_the_same_each_time_and_reads_as_the_docs_do() -> None:
    page = render()
    assert page == render()
    assert " at 0x" not in page
    assert "park" not in page.lower()  # a run waits, as the rest of the docs say
    prose = [
        line
        for part in page.split("```")[::2]
        for line in part.splitlines()
        if not line.startswith("{/*")
    ]
    for line in prose:
        outside = "".join(line.split("`")[::2])
        assert "<" not in outside and "{" not in outside.replace("\\{", ""), line


_PAGE_IMPORT = re.compile(r"^from (keel[\w.]*) import (\w+)$", re.MULTILINE)


def test_the_page_documents_each_name_once() -> None:
    names = public_names()
    assert len({id(obj) for obj in names.values()}) == len(names)
    page = _page()
    lines = _PAGE_IMPORT.findall(page)
    assert len(lines) == len(set(lines)), sorted(line for line in lines if lines.count(line) > 1)
    assert set(lines) == import_lines() | integration_lines()
    start = page.index("### `Store`")
    store = page[start : page.index("\n### ", start + 1)]
    assert "close" in store
    for method in ("transaction", "fetchone", "fetchall"):
        assert method not in store
    # The two decision types have different names.
    assert page.count("### `Decision`") == 1 and "### `DecisionRecord`" in page
    assert ("keel.temporal", "Decision") in import_lines()
    assert ("keel.ops.approval", "DecisionRecord") in import_lines()
    from keel.ops.approval import Decision, DecisionRecord

    assert Decision is DecisionRecord


@pytest.mark.parametrize(
    ("dotted", "plumbing"),
    [
        ("keel.ops.actions.send_back", False),
        ("keel.api.Conn", False),
        ("keel.api.with_retry_clock", False),
        ("keel.wrappers.middleware.Required", False),
        ("keel.spend.ledger.BILLED_TAIL", False),
        ("keel.ops.prune.parse_duration", False),
        ("keel.ops.approval.Decision", False),
        ("keel.ops.actions.consume_retry", True),
        ("keel.ops.actions.record_action", True),
        ("keel.ops.approval.is_decision", True),
        ("keel.wrappers.middleware.wrap_step", True),
    ],
)
def test_unlisted_names_stay_importable_and_off_the_page(dotted: str, plumbing: bool) -> None:
    module, name = dotted.rsplit(".", 1)
    found = getattr(importlib.import_module(module), name)
    assert found is not None
    assert (module, name) not in import_lines()
    assert dotted.removeprefix("keel.") not in public_names()
    if plumbing:
        assert callable(found)
        assert f"### `{name}`" not in _page()


def test_a_new_function_in_a_listed_module_is_not_public(monkeypatch) -> None:
    actions = importlib.import_module("keel.ops.actions")

    def brand_new() -> None:
        """Plumbing."""

    brand_new.__module__ = actions.__name__
    monkeypatch.setattr(actions, "brand_new", brand_new, raising=False)
    assert "ops.actions.brand_new" not in public_names()
    assert "ops.actions" in MODULES
    assert all(entry.rsplit(".", 1)[1] != "wrap_step" for entry in INTERNAL)


def test_the_type_names_come_from_one_public_module() -> None:
    import keel.api as api
    from keel.runtime import tool_hold, tool_step
    from keel.store import types

    for name in ("Clock", "CostEstimate", "Encode", "Decode"):
        assert ("keel.api", name) in import_lines()
    # ``Conn`` is the raw SQL connection: importable, but no public signature takes it.
    assert ("keel.api", "Conn") not in import_lines()
    # The modules that use them still hold the same objects.
    assert tool_hold.Clock is api.Clock and tool_hold.CostEstimate is api.CostEstimate
    assert tool_step.Encode is api.Encode and tool_step.Decode is api.Decode
    assert types.Conn is api.Conn


def _names_a_page(source: Path) -> bool:
    """Whether a test file names a Markdown page of the checkout or a page of the site."""

    for name in re.findall(r"[A-Za-z0-9_./-]+\.mdx?\b", source.read_text(encoding="utf-8")):
        if any((root / name).is_file() for root in (_ROOT, _ROOT / "docs")):
            return True
        if name.endswith(".mdx") and any(_SITE.rglob(name.rsplit("/", 1)[-1])):
            return True
    return False


def _paths(workflow: Path) -> list[str]:
    """The paths that start ``workflow``, which a push and a pull request share."""

    push, pull = _head(workflow).split("\n  pull_request:\n", 1)
    listed = re.compile(r'^      - "(.+)"$', re.MULTILINE)
    assert listed.findall(push) == listed.findall(pull)
    return listed.findall(push)


def test_a_change_to_a_page_runs_every_test_that_reads_one() -> None:
    assert {"**/*.md", "docs/**", "website/**", ".github/**"} <= set(_paths(_PAGES))
    command = _jobs(_PAGES)["pages"].split("- name: Test\n", 1)[1].split("- name:", 1)[0]
    run = [_ROOT / name for name in re.findall(r"\btests/[\w/.]+", command)]
    assert run and all(path.exists() for path in run)
    readers = [path for path in (_ROOT / "tests").rglob("test_*.py") if _names_a_page(path)]
    assert _ROOT / "tests" / "ops" / "test_telemetry.py" in readers
    assert [r for r in readers if not any(r.is_relative_to(path) for path in run)] == []


def test_a_change_to_pages_only_does_not_run_the_whole_suite() -> None:
    paths = _paths(_CI)
    assert paths[0] == "**"
    # The last pattern that matches decides, so the two re-included paths come last.
    assert paths[1:5] == ["!**/*.md", "!docs/**", "!website/**", "!.github/**"]
    assert paths[5:] == ["docs/snippets/**", ".github/workflows/ci.yml"]
    assert _paths(_PAGES)[-1] == "!docs/snippets/**"


def _jobs(path: Path) -> dict[str, str]:
    """Each job's name and its block of the workflow file."""

    body = _read(path).split("\njobs:\n", 1)[1]
    names = re.findall(r"^  ([a-z][\w-]*):$", body, re.MULTILINE)
    blocks = re.split(r"^  [a-z][\w-]*:$", body, flags=re.MULTILINE)[1:]
    return dict(zip(names, blocks, strict=True))


def _head(path: Path) -> str:
    return _read(path).split("\njobs:\n", 1)[0]


def test_every_job_has_a_time_limit_and_runs_on_linux() -> None:
    assert set((_ROOT / ".github" / "workflows").iterdir()) == set(_WORKFLOWS)
    for workflow in _WORKFLOWS:
        jobs = _jobs(workflow)
        assert jobs, workflow.name
        for name, block in jobs.items():
            assert re.search(r"^    timeout-minutes: \d+$", block, re.MULTILINE), name
            runs_on = re.findall(r"^    runs-on: (.+)$", block, re.MULTILINE)
            assert runs_on == ["ubuntu-latest"], name


def _shards(job: str) -> list[str]:
    listed = re.search(r"^        shard: (\[.*\])$", job, re.MULTILINE)
    assert listed is not None
    return json.loads(listed.group(1))


def test_main_runs_every_claimed_python_and_a_pull_request_the_newest_and_the_oldest() -> None:
    jobs = _jobs(_CI)
    test, postgres = jobs["test"], jobs["postgres"]
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    prefix = "Programming Language :: Python :: 3."
    claimed = [
        "3." + c.removeprefix(prefix) for c in project["classifiers"] if c.startswith(prefix)
    ]
    assert claimed == ["3.11", "3.12", "3.13", "3.14"]
    listed = re.search(r"^        python: (\[.*\])$", test, re.MULTILINE)
    assert listed is not None
    assert sorted([*json.loads(listed.group(1)), "3.12"]) == claimed
    assert "    if: github.event_name != 'pull_request'\n" in test
    assert "python-version: ${{ matrix.python }}" in test
    one = f"${{{{ github.event_name == 'pull_request' && '{claimed[-1]}' || '3.12' }}}}"
    assert f"python-version: {one}\n" in postgres
    assert "=trust postgres:16 " in postgres
    assert "KEEL_TEST_POSTGRES: postgresql://postgres@localhost:5432/postgres" in postgres
    for job in (test, postgres):
        # The suite step has no condition: every version and every shard runs it.
        suite = job[job.index("- name: Test") :].split("\n      - ", 1)[0]
        assert "if:" not in suite
        assert "pytest -n 4 --dist worksteal" in suite
        assert "KEEL_TEST_SHARD: ${{ matrix.shard }}" in suite
        extras = '".[dev,serve,temporal,postgres,anthropic,openai,otel]"'
        assert f"uv pip install --system -e {extras}" in job
    assert "run: pytest -m packaging" in jobs["once"]
    assert 'python-version: "3.14"' in jobs["once"]
    assert "python -X thread_inherit_context=1 -m pytest" in jobs["once"]
    # What only the oldest version shows is looked for before the merge, too.
    oldest = jobs["oldest"]
    assert f'python-version: "{claimed[0]}"' in oldest
    assert "pytest --collect-only" in oldest and "tests/examples tests/docs" in oldest


def test_every_shard_of_a_sharded_job_runs() -> None:
    sharded = [
        (workflow.stem, name, _shards(block))
        for workflow in _WORKFLOWS
        for name, block in _jobs(workflow).items()
        if "matrix.shard" in block
    ]
    assert [name for _, name, _ in sharded] == ["postgres", "test", "pages"]
    for _, name, listed in sharded:
        assert listed == [f"{n}/{len(listed)}" for n in range(1, len(listed) + 1)], name


def test_upgrade_yml_has_a_job_for_each_released_version() -> None:
    """Here and not in tests/upgrade: pages.yml runs this for a change to upgrade.yml alone."""

    known = _read(_ROOT / "tests" / "upgrade" / "test_store_upgrade.py")
    (released,) = re.findall(r"^RELEASED = \((.+)\)$", known, re.MULTILINE)
    (listed,) = re.findall(r"^ +version: \[(.+)\]$", _read(_UPGRADE), re.MULTILINE)
    assert listed == released


@pytest.mark.parametrize("name", ["test_late.py", "late_test.py"])
def test_a_shard_opens_a_file_by_either_name_pytest_knows(tmp_path: Path, name: str) -> None:
    (tmp_path / name).touch()
    (tmp_path / "support.py").touch()
    shards.test_files.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shards, "_ROOT", tmp_path)
        assert shards.test_files((".",)) == (name,)
    shards.test_files.cache_clear()
    assert shards.is_test_file(Path("tests/ops") / name)


@pytest.mark.parametrize("count", [1, 2, 4, 14, 40])
def test_the_shards_run_every_file_and_every_part_of_it_once(count: int) -> None:
    files = shards.test_files()
    assert len(files) > 50 and "tests/docs/test_docs.py" in files
    cut: dict[str, list[tuple[int, int]]] = {}
    for table in shards.plan((*files, "tests/test_new.py"), count):
        for file, part in table.items():
            cut.setdefault(file, []).append(part)
    assert sorted(cut) == sorted((*files, "tests/test_new.py"))
    for file, parts in cut.items():
        assert sorted(parts) == [(n, len(parts)) for n in range(len(parts))], file


def test_a_run_without_postgres_is_cut_by_the_times_of_one(monkeypatch) -> None:
    """A test that skips there took hundreds of its seconds in the plan, and shard 4 the longest."""

    file = "tests/store/test_cut_connection.py"  # every test in it needs Postgres
    took = {}
    for dsn in ("", "postgresql://x"):
        monkeypatch.setenv("KEEL_TEST_POSTGRES", dsn)
        shards.measured.cache_clear()
        took[dsn] = shards.measured()["files"][file]
    shards.measured.cache_clear()
    assert took[""] < 1 < took["postgresql://x"]


def test_a_cut_file_deals_each_test_to_one_part_and_the_slow_ones_apart(monkeypatch) -> None:
    file = "tests/t.py"
    tests = [f"{file}::test_{n}" for n in range(20)]
    seconds = {"files": {file: 40.0}, "tests": {tests[3]: 15.0, tests[4]: 14.0}}
    monkeypatch.setattr(shards, "measured", lambda: seconds)
    dealt = shards.split(file, tests, 3)
    assert len(dealt) == 20 and set(dealt) == {0, 1, 2}
    assert dealt[3] != dealt[4]
    order = shards.in_order(tests, 4)
    assert sorted(order) == list(range(20))
    assert (order[0], order[5]) == (3, 4)


@pytest.mark.parametrize("shard", ["0/4", "5/4", "2", "a/b"])
def test_a_shard_that_is_not_there_is_an_error_not_an_empty_run(shard: str) -> None:
    with pytest.raises(ValueError, match="KEEL_TEST_SHARD"):
        shards.own_files(shard)


def test_a_pytest_that_a_test_starts_is_not_split() -> None:
    """A sharded run gave a child pytest its shard too, which then ran nothing."""

    assert "KEEL_TEST_SHARD" not in os.environ


def test_workflows_cancel_a_superseded_pull_request_run_only_and_tests_only_read() -> None:
    for workflow in (_CI, _DOCS_CI, _UPGRADE, _LOWEST, _PAGES):
        assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in _head(workflow)
        assert "github.event.pull_request.number || github.sha" in _head(workflow)
        assert "\n  push:\n    branches: [main]\n" in _head(workflow)
        for name, block in _jobs(workflow).items():
            draft = "if: github.event_name != 'pull_request' || !github.event.pull_request.draft"
            if (workflow, name) == (_CI, "test"):
                draft = "    if: github.event_name != 'pull_request'\n"
            if (workflow, name) == (_CI, "oldest"):
                draft = draft.replace("!= 'pull_request' ||", "== 'pull_request' &&")
            assert draft in block or (workflow, name) == (_DOCS_CI, "deploy"), name


def test_a_pull_request_from_a_fork_gets_a_read_only_token_and_pinned_actions() -> None:
    writers = []
    for workflow in _WORKFLOWS:
        text = _read(workflow)
        assert "\npermissions:\n  contents: read\n" in _head(workflow), workflow.name
        assert "pull_request_target" not in text and "workflow_run" not in text
        assert "secrets." not in text
        for used in re.findall(r"^ +(?:- )?uses: (.+)$", text, re.MULTILINE):
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", used), used
        assert text.count("uses: actions/checkout@") == text.count("persist-credentials: false")
        writers += [(workflow, name) for name, job in _jobs(workflow).items() if ": write" in job]
    # Each of these two jobs runs for a push only, never for a pull request.
    assert writers == [(_DOCS_CI, "deploy"), (_RELEASE, "publish")]
    assert "if: github.event_name != 'pull_request' && " in _jobs(_DOCS_CI)["deploy"]


def test_lint_runs_once_and_no_job_waits_for_another() -> None:
    jobs = _jobs(_CI)
    assert list(jobs) == ["lint", "postgres", "test", "once", "oldest", "adapters"]
    for command in ("ruff check .", "ruff format --check .", "run: mypy\n"):
        assert command in jobs["lint"], command
        assert command not in jobs["test"] + jobs["postgres"] + jobs["oldest"], command
    assert not [name for name, job in jobs.items() if "needs:" in job]


@pytest.mark.parametrize(
    "workflow, job, python, needs",
    [
        (
            _UPGRADE,
            "upgrade",
            "3.12",
            ['-m upgrade -k "${{ matrix.version }}" tests/upgrade', 'KEEL_TEST_UPGRADE: "1"'],
        ),
        (_LOWEST, "lowest", "3.11", ["--resolution lowest-direct", "tests/docs"]),
    ],
    ids=["upgrade", "lowest"],
)
def test_a_side_workflow_is_one_job_that_runs_only_for_the_paths_it_checks(
    workflow: Path, job: str, python: str, needs: list[str]
) -> None:
    listed = _paths(workflow)
    assert "pyproject.toml" in listed and "**" not in listed
    for path in listed:
        assert (_ROOT / path.removesuffix("/**")).exists(), path
    (block,) = _jobs(workflow).values()
    assert list(_jobs(workflow)) == [job]
    assert "!github.event.pull_request.draft" in block
    assert f'python-version: "{python}"' in block
    assert "uv pip install --system" in block
    for text in needs:
        assert text in block, text


def test_the_adapters_job_installs_the_sdks_and_checks_their_types() -> None:
    adapters = _jobs(_CI)["adapters"]
    exclude = tomllib.loads(_read("pyproject.toml"))["tool"]["mypy"]["exclude"]
    extras = "dev,serve,temporal,postgres,anthropic,otel,pydantic-ai,langgraph,openai-agents"
    assert f'uv pip install --system -e ".[{extras}]"' in adapters
    for module in ("pydantic_ai", "langgraph", "openai_agents"):
        # The plain mypy run leaves the module out; this job names it on the command line.
        path = f"src/keel/integrations/{module}.py"
        assert any(re.search(pattern, path) for pattern in exclude)
        assert path in adapters
    assert "tests/loop/test_integrations.py" in adapters
    assert (_ROOT / "tests" / "loop" / "test_integrations.py").is_file()
    sdks = "import pydantic_ai, langgraph, langchain, langchain_core, agents"
    assert f'python -c "{sdks}"' in adapters


def test_a_release_publishes_from_a_tag_through_the_pypi_environment() -> None:
    text, head, jobs = _read(_RELEASE), _head(_RELEASE), _jobs(_RELEASE)
    assert '\non:\n  push:\n    tags: ["v*"]\n\n' in head
    assert "pull_request" not in head and "branches" not in head
    assert "\npermissions:\n  contents: read\n" in head
    assert "cancel-in-progress: false" in head
    assert list(jobs) == ["checks", "build", "publish"]
    checks, build, publish = jobs["checks"], jobs["build"], jobs["publish"]
    for step in ("python -m build", "twine check --strict dist/*", "pytest -m packaging"):
        assert step in build, step
    assert "KEEL_TEST_DIST: ${{ github.workspace }}/dist" in build
    assert "id-token" not in build
    # Only a commit of main whose own runs are green is published. Nothing else may read the
    # runs, and no expression is written into a shell line.
    assert "git merge-base --is-ancestor HEAD origin/main" in checks and "fetch-depth: 0" in checks
    assert 'python3 scripts/release_check.py version "$TAG"' in checks
    assert 'python3 scripts/release_check.py runs "$(git rev-parse HEAD)"' in checks
    assert "    permissions:\n      contents: read\n      actions: read\n" in checks
    assert text.count("actions: read") == 1
    assert "continue-on-error" not in text and "always()" not in text
    for command in re.findall(r"^ +run: (.+(?:\n {10}.+)*)", text, re.MULTILINE):
        assert "${{" not in command, command
    waits = re.search(r"^    timeout-minutes: (\d+)$", checks, re.MULTILINE)
    assert waits is not None and int(waits[1]) * 60 > release_check.WAIT_SECONDS
    # The files are kept before anything that is not the build is installed.
    assert build.index("uses: actions/upload-artifact@") < build.index("pip install -e")
    assert "cache:" not in build
    # Trusted publishing: an OIDC token for this one job, in the pypi environment, and no
    # stored PyPI secret anywhere.
    assert "    needs: checks\n" in build
    assert "    needs: [checks, build]\n" in publish
    assert "    environment:\n      name: pypi\n" in publish
    assert "      id-token: write\n" in publish
    assert "if: vars.PYPI_PUBLISH == 'true' && startsWith(github.ref, 'refs/tags/v')" in publish
    assert "uses: pypa/gh-action-pypi-publish@" in publish
    assert "secrets." not in text and "password" not in text


def test_each_workflow_a_release_requires_runs_on_main_and_can_be_started_by_hand() -> None:
    on_main = {
        path.stem: "\n  workflow_dispatch:\n" in _head(path)
        for path in _WORKFLOWS
        if "\n  push:\n    branches: [main]\n" in _head(path)
    }
    assert set(on_main) == {"ci", "lowest", "upgrade", "pages", "docs"}
    assert all(on_main[name] for name in release_check.REQUIRED)


def test_pages_deploys_take_turns_and_every_docs_commit_on_main_deploys() -> None:
    deploy = _jobs(_DOCS_CI)["deploy"]
    assert (
        "    concurrency:\n      group: pages-deploy\n      cancel-in-progress: false\n" in deploy
    )
    # A head-of-main check skipped a docs commit's deploy for good when a later commit
    # touched no docs path, since that commit starts no docs run.
    assert "id: head" not in deploy and "steps.head.outputs" not in deploy
    action = deploy.index("uses: actions/deploy-pages")
    assert "if:" not in deploy[deploy.index("steps:") : action]
    assert "github.ref == 'refs/heads/main'" in deploy


_LINK = re.compile(r"\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
_ROUTE = r"(/docs(?:/[a-z0-9/-]+)?)"


def _markdown_pages() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=_ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [_ROOT / name for name in listed.splitlines()]


def _prose(page: Path) -> str:
    return re.sub(r"`[^`\n]*`", "", _FENCE.sub("", page.read_text(encoding="utf-8")))


def _site_page(route: str) -> Path | None:
    """The content file Fumadocs builds the route ``/docs/<path>`` from, or None."""

    path = route.strip("/").removeprefix("docs").strip("/")
    candidates = (
        [_SITE / f"{path}.mdx", _SITE / path / "index.mdx"] if path else [_SITE / "index.mdx"]
    )
    return next((c for c in candidates if c.is_file()), None)


def test_every_relative_link_resolves() -> None:
    pages = _markdown_pages()
    assert pages
    broken = [
        f"{page.relative_to(_ROOT)}: {target}"
        for page in pages
        for target in _LINK.findall(_prose(page))
        if not target.startswith(("http://", "https://", "mailto:", "#"))
        and not (page.parent / target.split("#", 1)[0]).resolve().exists()
    ]
    assert broken == []


def test_every_docs_site_link_in_a_markdown_page_names_a_page() -> None:
    site_link = re.compile(re.escape(_SITE_URL) + r"(/[a-z0-9/-]*)?(?:#[\w-]*)?$")
    checked, broken = 0, []
    for page in _markdown_pages():
        prose = _prose(page)
        for url in [*_LINK.findall(prose), *re.findall(r"<(https?://[^>\s]+)>", prose)]:
            if not url.startswith(_SITE_URL):
                continue
            checked += 1
            match = site_link.match(url)
            if match is None or _site_page("/docs" + (match.group(1) or "")) is None:
                broken.append(f"{page.relative_to(_ROOT)}: {url}")
    assert checked >= 10
    assert broken == []
    # The README and the package page link the site, not the mdx source.
    for name in _FRONT_PAGES:
        assert _SITE_URL in _read(name) and ".mdx" not in _read(name), name


def test_every_link_between_site_pages_names_a_page() -> None:
    page_link = re.compile(r"\]\(" + _ROUTE + r"(?:#[\w-]*)?\)|href=\"" + _ROUTE + r"\"")
    pages = sorted(_SITE.rglob("*.mdx"))
    assert pages
    broken = [
        f"{page.relative_to(_ROOT)}: {route}"
        for page in pages
        for groups in page_link.findall(_FENCE.sub("", page.read_text(encoding="utf-8")))
        if _site_page(route := next(g for g in groups if g)) is None
    ]
    assert broken == []


def test_every_test_a_site_page_cites_exists() -> None:
    cited_test = re.compile(
        r"\[`(test_\w+)`\]\(https://github\.com/hwennnn/keel/blob/main/tests/([\w/]+\.py)\)"
    )
    cited = [
        (page, *pair)
        for page in _SITE.rglob("*.mdx")
        for pair in cited_test.findall(page.read_text(encoding="utf-8"))
    ]
    assert cited
    missing = [
        f"{page.relative_to(_ROOT)}: tests/{file}::{name}"
        for page, name, file in cited
        if not (_ROOT / "tests" / file).is_file() or f"def {name}(" not in _read(f"tests/{file}")
    ]
    assert missing == []


def _python_blocks() -> list[tuple[str, int, str]]:
    found = []
    for page in _FRONT_PAGES:
        text, cursor = _read(page), 0
        for index, (info, body) in enumerate(re.findall(r"```([^\n]*)\n(.*?)```", text, re.DOTALL)):
            if info.split()[:1] != ["python"]:
                continue
            start = text.find(body, cursor)
            before = text[max(0, start - 400) : start]
            cursor = start + len(body)
            if "This snippet is not run by the tests." in before:
                continue
            found.append((page, index, body))
    return found


def _env(home: Path) -> dict[str, str]:
    home.mkdir()
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["PYTHONPATH"] = os.pathsep.join((str(_ROOT / "src"), str(_ROOT)))
    env["KEEL_LEDGER_PATH"] = str(home / "spend.sqlite")
    live = ("KEEL_LIVE", "KEEL_ALLOW_NETWORK", "KEEL_ACCOUNT_CAP", "KEEL_SPEND_CAP")
    for name in (*live, "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        env.pop(name, None)
    return env


def test_readme_and_package_python_blocks_run(tmp_path: Path) -> None:
    blocks = _python_blocks()
    assert blocks
    for page, index, source in blocks:
        script = tmp_path / f"{Path(page).stem}-{index}.py"
        script.write_text(source)
        ran = subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            env=_env(tmp_path / f"home-{Path(page).stem}-{index}"),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert ran.returncode == 0, f"{page} block {index}\n{ran.stdout}\n{ran.stderr}"


def test_the_generator_rewrites_only_an_output_that_says_something_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from scripts import gen_snippet_outputs

    printed = {
        "same": "approved 2026-12-24 09:15 UTC request aaaaaaaaaaaa\n",
        "stuck": None,
        "changed": "approved 2026-12-24 09:15 UTC by kim\n",
        "new": "hello\n",
    }
    committed = {
        "same.out": "approved 2020-01-01 00:00 UTC request 5f0c2a9e41b7\n",
        "changed.out": "approved 2020-01-01 00:00 UTC by sam\n",
    }
    for name, text in committed.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(gen_snippet_outputs, "ROOT", tmp_path)
    monkeypatch.setattr(gen_snippet_outputs, "SNIPPETS", tmp_path)
    monkeypatch.setattr(gen_snippet_outputs, "names", lambda: list(printed))

    def output(name: str) -> subprocess.CompletedProcess[str]:
        if printed[name] is None:
            raise subprocess.TimeoutExpired("snippet", 120)
        return subprocess.CompletedProcess([], 0, printed[name], "")

    monkeypatch.setattr(gen_snippet_outputs, "output", output)
    # One that hangs is named and fails the command; the others are written all the same.
    assert gen_snippet_outputs.main([]) == 1
    shown = capsys.readouterr()
    assert shown.out.split() == ["changed.out", "new.out"]
    assert "stuck: exit 124" in shown.err and "timed out after 120 seconds" in shown.err
    assert (tmp_path / "same.out").read_text(encoding="utf-8") == committed["same.out"]
    assert (tmp_path / "changed.out").read_text(encoding="utf-8") == printed["changed"]


def test_there_are_snippets_and_every_committed_output_has_a_source() -> None:
    assert len(snippets()) >= 10
    # `<name>.<part>.out` is told from `<name>.out` by its dots.
    assert [name for name in names() if "." in name] == []
    assert {p.name.split(".")[0] for p in SNIPPETS.glob("*.out")} <= set(names())


@pytest.mark.parametrize("name", sorted(names()))
def test_the_snippet_exits_zero_and_prints_its_committed_output(name: str) -> None:
    if missing(name):
        pytest.skip(f"{name} needs {missing(name)}, which is not installed")
    done = output(name)
    assert done.returncode == 0, f"{name}\n{done.stdout}\n{done.stderr}"
    printed = files(name, done.stdout)
    for file_name, text in printed.items():
        assert comparable(text) == comparable((SNIPPETS / file_name).read_text(encoding="utf-8")), (
            f"docs/snippets/{file_name} is stale. Run: python -m scripts.gen_snippet_outputs"
        )
    # A part the snippet no longer prints leaves a committed file with no source.
    assert {p.name for p in SNIPPETS.glob("*.out") if p.name.split(".")[0] == name} == set(printed)


@pytest.mark.parametrize("path", snippets(), ids=lambda p: p.stem)
def test_a_snippet_imports_only_the_public_api(path) -> None:
    allowed = {"keel", "keel.ops.learning", "keel.telemetry", "keel.testing"}  # public modules
    if path.name == "sdk_tour.py":  # the Lower-level API page shows these modules
        allowed |= {"keel.llm.types", "keel.store.db", "keel.store.grants"}
        allowed.add("keel.wrappers.middleware")
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("keel"):
            assert node.module in allowed, f"{path.name} imports {node.module}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("keel."), path.name


def test_an_example_whose_docs_rerun_it_keeps_its_store_under_examples_data(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(note_agent, "DATA", tmp_path / "data")
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    assert note_agent.main([]) == 0
    assert note_agent.main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == str(tmp_path / "data" / "note.sqlite")
    assert lines[-1] == "replayed: lookup, draft"
    assert list((tmp_path / "cwd").iterdir()) == []
    assert "examples/.data/" in _read(".gitignore").splitlines()


def _top_level_imports(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_no_module_imports_a_provider_sdk_and_the_extras_are_only_the_sdks() -> None:
    importers = {
        str(path.relative_to(_ROOT))
        for path in sorted((_ROOT / "src" / "keel").rglob("*.py"))
        if _top_level_imports(path.read_text(encoding="utf-8")) & {"anthropic", "openai"}
    }
    # The OpenAI Agents SDK adapter reads that SDK's reply items, which are ``openai`` types;
    # only a caller with the ``openai-agents`` extra imports it.
    assert importers == {"src/keel/integrations/openai_agents.py"}
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    extras = project["optional-dependencies"]
    assert [dep.split(">")[0] for dep in extras["anthropic"]] == ["anthropic"]
    assert [dep.split(">")[0] for dep in extras["openai"]] == ["openai"]
    assert any(dep.startswith("httpx") for dep in project["dependencies"])


@pytest.mark.parametrize("page", _FRONT_PAGES)
def test_the_front_pages_say_a_live_call_needs_the_extra(page: str) -> None:
    text = " ".join(_read(page).split())
    assert "needs no extra" not in text
    assert "(`anthropic` or `openai`)" in text or "the `anthropic` or `openai` extra" in text


_CITED = re.compile(r"`(tests/[A-Za-z0-9_/]+\.py)::([A-Za-z0-9_]+)`")


def test_every_cited_test_exists() -> None:
    cited = _CITED.findall(_read("docs/guarantees.md"))
    assert cited

    def defined(path: str) -> set[str]:
        tree = ast.parse(_read(path))
        functions = (ast.FunctionDef, ast.AsyncFunctionDef)
        return {n.name for n in ast.walk(tree) if isinstance(n, functions)}

    missing = [
        f"{path}::{name}"
        for path, name in cited
        if not (_ROOT / path).is_file() or not name.startswith("test_") or name not in defined(path)
    ]
    assert missing == []


def test_each_guarantee_has_one_row_and_a_met_row_names_a_test_file() -> None:
    row = re.compile(r"^\| (R\d+) \| .+? \| (Met|Partial|Missing) \| (.+?) \|$", re.MULTILINE)
    rows = row.findall(_read("docs/guarantees.md"))
    assert [name for name, _, _ in rows] == [f"R{n}" for n in range(1, 11)]
    for name, status, proof in rows:
        if status == "Missing":
            assert proof == "none", name
            continue
        files = re.findall(r"`(tests/[A-Za-z0-9_/]+\.py)`", proof)
        assert files, name
        assert all((_ROOT / path).is_file() for path in files), name


# Test harnesses, not programs to copy: they kill, stall and inspect real workers, so they read
# the runtime's internals on purpose. ``examples/README.md`` says so.
HARNESSES = ("tests/soak/",)

# Internal names an example still imports. The scan fails on any other internal import, and on
# an entry here that the file no longer imports, so this list can only shrink. ``crash_resume.py``
# gives its retry a fake clock with ``with_retry_clock``, which is not a public promise yet.
STILL_INTERNAL: dict[str, set[tuple[str, str]]] = {
    "examples/crash_resume.py": {("keel.api", "with_retry_clock")},
}


def _programs() -> list[tuple[str, str]]:
    """Each example file, each snippet the site includes, and each Python block in the docs."""

    files = [*sorted((_ROOT / "examples").rglob("*.py")), *sorted(SNIPPETS.glob("*.py"))]
    found = [(str(path.relative_to(_ROOT)), path.read_text(encoding="utf-8")) for path in files]
    pages = [_ROOT / "README.md", _ROOT / "PACKAGE.md", _ROOT / "examples" / "README.md"]
    for page in [*pages, *sorted(_SITE.rglob("*.mdx"))]:
        if page == OUTPUT or page.parent == API_DIR:
            continue  # the generated API pages: signatures, not programs
        blocks = re.findall(
            r"^```(?:python|py)\b[^\n]*\n(.*?)^```", _read(page), re.DOTALL | re.MULTILINE
        )
        found += [(f"{page.relative_to(_ROOT)} block {n}", b) for n, b in enumerate(blocks, 1)]
    return found


def _keel_imports(source: str) -> set[tuple[str, str]]:
    """Each ``(module, name)`` the program imports from ``keel``; a bare module has no name."""

    found: set[tuple[str, str]] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "keel" or node.module.startswith("keel."):
                found.update((node.module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "keel" or alias.name.startswith("keel."):
                    found.add((alias.name, ""))
    return found


def _private(module: str) -> bool:
    return any(part.startswith("_") for part in module.split("."))


def test_examples_and_docs_import_only_names_on_the_api_page() -> None:
    # The agent SDK adapters are public and documented in their guide, not rendered on the
    # page: the generator cannot import them without the SDKs.
    public = import_lines() | integration_lines()
    wrong: list[str] = []
    internal: dict[str, set[tuple[str, str]]] = {}
    checked = 0
    for where, source in _programs():
        if where.startswith(HARNESSES):
            continue
        checked += 1
        for module, name in sorted(_keel_imports(source)):
            if (module, name) == ("keel", ""):
                continue  # ``import keel``: its attributes are the root exports
            if _private(module) or name.startswith("_"):
                wrong.append(f"{where}: from {module} import {name}".rstrip())
            elif (module, name) not in public:
                internal.setdefault(where, set()).add((module, name))
                if (module, name) not in STILL_INTERNAL.get(where, set()):
                    wrong.append(f"{where}: from {module} import {name}".rstrip())
    assert checked > 40
    assert internal == STILL_INTERNAL, "STILL_INTERNAL lists an import that is gone: remove it"
    assert wrong == [], (
        "these import a name that is not on the Python API page. Import a public name, or "
        "document the name in scripts/gen_api_mdx.py:\n" + "\n".join(wrong)
    )
    for entry in HARNESSES:
        assert (_ROOT / entry).exists(), f"{entry} is gone: drop it from HARNESSES"


def test_every_snippet_the_site_includes_is_scanned() -> None:
    scanned = {where for where, _ in _programs()}
    include = re.compile(r"<include[^>]*>\s*([^<#\s]+\.py)(?:#[\w-]+)?\s*</include>")
    for page in sorted(_SITE.rglob("*.mdx")):
        for target in include.findall(page.read_text(encoding="utf-8")):
            # An include path is relative to the website folder.
            path = (_ROOT / "website" / target).resolve().relative_to(_ROOT)
            assert str(path) in scanned, f"{page.name} includes {path}, which is not scanned"


def test_the_title_of_an_included_file_is_its_path_and_a_part_says_which() -> None:
    """The site links a title to the file, so a reader who sees one part can open the whole."""

    include = re.compile(
        r"""<include cwd lang="(?:python|json)" meta='title="([^"]*)"[^']*'>"""
        r"\.\./([^<#]+)(#[\w-]+)?</include>"
    )
    wrong, seen = [], 0
    for page in sorted(_SITE.rglob("*.mdx")):
        text = page.read_text(encoding="utf-8")
        seen += len(include.findall(text))
        for title, path, region in include.findall(text):
            named = rf"{re.escape(path)} \(.+\)" if region else re.escape(path)
            if not re.fullmatch(named, title):
                wrong.append(f"{page.name}: {title!r} shows {path}{region}")
    assert seen == sum(
        len(re.findall(r'<include cwd lang="(?:python|json)"', page.read_text(encoding="utf-8")))
        for page in _SITE.rglob("*.mdx")
    )
    assert wrong == []


def test_the_compatibility_page_lists_the_versions_pyproject_allows() -> None:
    page = _read(_REFERENCE / "compatibility.mdx")
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    extras = {k: v for k, v in project["optional-dependencies"].items() if k != "dev"}
    rows = {"Core": project["dependencies"], **{f"`{k}`": v for k, v in extras.items()}}
    for name, needs in rows.items():
        assert f"| {name} | " + ", ".join(f"`{need}`" for need in needs) + " |" in page, name
    pythons = re.findall(r"Python :: (3\.\d+)", "\n".join(project["classifiers"]))
    assert f"Python {', '.join(pythons[:-1])} and {pythons[-1]}." in page
    assert f"catalog {LATEST}." in page


def test_the_scan_sees_a_private_import() -> None:
    assert _keel_imports("from keel._clock import override_clock\nimport keel.store.db\n") == {
        ("keel._clock", "override_clock"),
        ("keel.store.db", ""),
    }
    assert _private("keel._clock") and not _private("keel.api")
    assert ("keel.runtime.control", "mark_done") not in import_lines()


_PROGRAM = _ROOT / "docs" / "snippets" / "first_agent.py"
_SENT = "dana@oakline.example: Hi Dana, a note about the demo on Tuesday and a call on Friday.\n"
_LEASE_SECONDS = 1.0
# Prepended to the program, unchanged: it points the program at the test's store and run id,
# shortens the lease, and holds ``draft`` open until the file at ``DOC_READY`` is gone, so the
# test can kill the process mid-call. It wraps the program's own ``model``, so the draft the
# resumed run writes is the one the page shows.
_CRASH_PRELUDE = f"""
import os as _os
import time as _time
from pathlib import Path as _Path

import keel as _lh

_run, _run_status = _lh.run, _lh.run_status


def _held(model):
    def answer(step):
        ready = _os.environ.get("DOC_READY", "").strip()
        if ready and step.step == "draft":
            _Path(ready).write_text("draft")
            while _Path(ready).exists():
                _time.sleep(0.05)
        return model(step)

    return answer


def _doc_run(**kwargs):
    kwargs.update(
        store=_os.environ["DOC_STORE"],
        run_id=_os.environ["DOC_RUN_ID"],
        lease_seconds={_LEASE_SECONDS},
        model=_held(kwargs["model"]),
    )
    return _run(**kwargs)


def _doc_run_status(store, run_id, **kwargs):
    return _run_status(_os.environ["DOC_STORE"], _os.environ["DOC_RUN_ID"], **kwargs)


_lh.run, _lh.run_status = _doc_run, _doc_run_status
"""
_HOME_LEDGER = Path.home() / ".keel_spend.sqlite"


def _private_imports(source: str) -> list[str]:
    allowed = set(keel.__all__)
    bad: list[str] = []
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "keel":
                    modules.add(alias.asname or alias.name)
                elif alias.name.startswith("keel"):
                    bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "keel":
                bad += [
                    a.name for a in node.names if a.name.startswith("_") or a.name not in allowed
                ]
            elif module.startswith("keel"):
                bad.append(module)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in modules and (node.attr.startswith("_") or node.attr not in allowed):
                bad.append(node.attr)
    return bad


def _ledger_stamp() -> tuple[int, int] | None:
    if not _HOME_LEDGER.is_file():
        return None
    stat = _HOME_LEDGER.stat()
    return (stat.st_mtime_ns, stat.st_size)


def _checkout_env(home: Path) -> dict[str, str]:
    home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(home)
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_ROOT / "src"), current) if p)
    _strip_live(env)
    return env


def _strip_live(env: dict[str, str]) -> None:
    for name in ("KEEL_LIVE", "KEEL_ALLOW_NETWORK", "DOC_READY"):
        env.pop(name, None)


def _run_python(script: Path, env: dict[str, str], python: str | None = None, *args: str) -> str:
    """Run ``script`` (or ``-m keel`` with ``args``) in its folder and return what it printed."""

    command = [python or sys.executable, *((str(script),) if not args else ("-m", "keel", *args))]
    try:
        return subprocess.run(
            command,
            cwd=script.parent,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"timed out after 180s: {command}") from exc


def _quickstart(outside: Path, env: dict[str, str], python: str | None = None) -> list[str]:
    """Run the program, approve its send from the CLI, and run it again: both outputs."""

    script = outside / "agent.py"
    script.write_text(_PROGRAM.read_text())
    first = _run_python(script, env, python)
    assert not (outside / "sent.txt").exists()
    asked = request_of(outside / "my-agent.sqlite", "note-1", "send_ok")
    approve_args = ("runs", "approve", "note-1", "send_ok", "--request", asked)
    _run_python(script, env, python, *approve_args, "--by", "dana", "--store", "my-agent.sqlite")
    return [first, _run_python(script, env, python)]


def test_the_first_agent_uses_public_names() -> None:
    assert _private_imports(_PROGRAM.read_text()) == []
    assert _private_imports("from keel.llm.fake import FakeLLM") == ["keel.llm.fake"]
    assert _private_imports("from keel import _secret") == ["_secret"]
    assert _private_imports("from keel import NotExported") == ["NotExported"]


def test_the_quickstart_agent_runs_outside_the_checkout(tmp_path: Path) -> None:
    before = _ledger_stamp()
    outside = tmp_path / "outside"
    outside.mkdir()
    ran, again = _quickstart(outside, _checkout_env(tmp_path / "home"))
    assert ran.splitlines()[:2] == ["status: waiting", "waiting on: send_ok"]
    assert "replayed: nothing" in ran
    assert again.splitlines()[0] == "status: done"
    assert "replayed: lookup, outline, draft\n" in again
    assert (outside / "sent.txt").read_text() == _SENT
    assert "charged=$0.02" in again and "released=0" in again
    assert _ledger_stamp() == before


def test_the_doc_agent_survives_sigkill(tmp_path: Path, backend: str) -> None:
    """SIGKILL during the model step. After the lease, the side effect runs once."""

    before = _ledger_stamp()
    env = _checkout_env(tmp_path / "home")
    if backend == "sqlite":
        _crash_and_resume(tmp_path, str(tmp_path / "agent.sqlite"), env)
        assert _ledger_stamp() == before
        return
    import psycopg

    from postgres_dsn import require_postgres

    dsn = require_postgres()
    admin = psycopg.connect(dsn, autocommit=True, connect_timeout=2)
    name = f"keel_{uuid.uuid4().hex[:12]}"
    admin.execute(f'CREATE DATABASE "{name}"')
    try:
        _crash_and_resume(tmp_path, f"{dsn.rpartition('/')[0]}/{name}", env)
    finally:
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = %s AND pid <> pg_backend_pid()",
            (name,),
        )
        admin.execute(f'DROP DATABASE "{name}"')
        admin.close()
    assert _ledger_stamp() == before


@pytest.mark.packaging
@pytest.mark.skipif(
    os.environ.get("KEEL_TEST_PACKAGING", "").strip() != "1",
    reason=("offline wheel install (PIP_NO_INDEX=1, --no-deps); set KEEL_TEST_PACKAGING=1"),
)
def test_the_quickstart_agent_runs_from_the_wheel(tmp_path: Path) -> None:
    """The program runs from the wheel, not from the checkout on PYTHONPATH."""

    from tests.packaging.test_packaging import _build, _clean_env, _install, _python

    before = _ledger_stamp()
    venv = _install(tmp_path / "venv", _build("wheel", tmp_path / "dist"))
    outside = tmp_path / "outside"
    outside.mkdir()
    env = _clean_env()
    env["HOME"] = str(tmp_path / "home")
    Path(env["HOME"]).mkdir()
    _strip_live(env)
    ran, again = _quickstart(outside, env, str(_python(venv)))
    assert ran.splitlines()[0] == "status: waiting"
    assert again.splitlines()[0] == "status: done"
    assert (outside / "sent.txt").read_text() == _SENT
    assert _ledger_stamp() == before


def _crash_and_resume(tmp_path: Path, store: str, env: dict[str, str]) -> None:
    outside = tmp_path / "crash"
    outside.mkdir()
    script = outside / "agent_crash.py"
    script.write_text(_CRASH_PRELUDE + _PROGRAM.read_text())
    ready, note = outside / "draft.ready", outside / "sent.txt"
    run_id = f"note-{uuid.uuid4().hex[:8]}"
    resume_env = {**env, "DOC_STORE": store, "DOC_RUN_ID": run_id}
    proc = subprocess.Popen(
        [env.get("PYTHON_EXE", sys.executable), str(script)],
        cwd=outside,
        env={**resume_env, "DOC_READY": str(ready)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 5
        while not ready.is_file():
            if proc.poll() is not None:
                out, err = proc.communicate()
                raise AssertionError(f"child exited before ready\n{out}\n{err}")
            if time.time() > deadline:
                raise AssertionError("the model step never published the ready file")
            time.sleep(0.02)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=5)
    time.sleep(_LEASE_SECONDS + 1)
    resumed = _run_python(script, resume_env, env.get("PYTHON_EXE"))
    assert "status: waiting\n" in resumed
    assert "replayed: lookup, outline\n" in resumed
    assert "released=1" in resumed and "settled=2" in resumed and "charged=$0.02" in resumed
    assert not note.exists()
    approve(store, run_id, "send_ok", by="dana", request=request_of(store, run_id, "send_ok"))
    assert "status: done\n" in _run_python(script, resume_env, env.get("PYTHON_EXE"))
    assert note.read_text() == _SENT
    ledger = SpendLedger(store)
    try:
        released = [row for row in ledger.rows(run_id) if row.status == "released"]
        settled = [row for row in ledger.rows(run_id) if row.status == "settled"]
    finally:
        ledger.close()
    assert len(released) == 1
    assert released[0].cost_usd == pytest.approx(0.01)
    assert len(settled) == 2
    assert sum(row.cost_usd for row in settled) == pytest.approx(0.02)


def _fence(text: str, lang: str, after: str) -> str:
    opening = f"```{lang}\n"
    start = text.index(opening, text.index(after)) + len(opening)
    return text[start : text.index("```", start)]


_README_PROGRAM = _ROOT / "docs" / "snippets" / "readme_loop.py"


def test_the_readme_program_runs_as_written_and_prints_what_the_readme_shows(tmp_path) -> None:
    program = _README_PROGRAM.read_text(encoding="utf-8")
    assert "import" in program.splitlines()[0]  # complete: it starts with its imports
    # A whole tool loop with an approval, and it still fits on one screen.
    assert len(program.splitlines()) <= 55
    script = tmp_path / "program.py"
    script.write_text(program, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(_ROOT / "src")}
    for name in ("KEEL_POLICY", "KEEL_SPEND_CAP", "KEEL_ACCOUNT_CAP", "KEEL_STORE", "KEEL_ROLE"):
        env.pop(name, None)
    env["KEEL_LEDGER_PATH"] = str(tmp_path / "spend.sqlite")
    ran = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout == _fence(_read("README.md"), "text", "# Keel")
    assert (tmp_path / "agent.sqlite").is_file()


def test_the_readme_program_is_the_snippet_with_its_output_on_every_front_page() -> None:
    readme = _read("README.md")
    program = _README_PROGRAM.read_text(encoding="utf-8")
    # The README shows only the Keel lines. Each one is a line of the program it links to.
    lines = {line.strip() for line in program.splitlines()}
    shown_code = [line.strip() for line in _fence(readme, "python", "# Keel").splitlines()]
    assert len(shown_code) <= 8
    for line in shown_code:
        assert not line or line.startswith("from keel import") or line in lines, line
    assert "](docs/snippets/readme_loop.py)" in readme
    shown = _fence(readme, "text", "# Keel")
    assert shown == _README_PROGRAM.with_suffix(".out").read_text(encoding="utf-8")
    # A person decides the waiting send by its request id, as every approval must.
    assert "pending_approvals(" in program
    assert 'request=asked["request"]' in program
    assert "durable_tool(" in program and "wrap_messages(" in program
    package = _read("PACKAGE.md")
    assert _fence(package, "python", "# Keel") == program
    assert _fence(package, "text", "## Quickstart") == shown
    assert "docs/snippets/readme_loop.py" in _read("website/app/(home)/page.tsx")
    quickstart = _read(_SITE / "getting-started" / "quickstart.mdx")
    assert "../docs/snippets/readme_loop.py</include>" in quickstart
    assert "../docs/snippets/readme_loop.out</include>" in quickstart


def test_the_readme_quickstart_runs_the_email_loop_and_tells_what_its_output_shows() -> None:
    readme = _read("README.md")
    assert "python -m examples.email_loop\n" in _fence(readme, "bash", "## Run the full example")
    told = readme[readme.index("## Run the full example") : readme.index("## Status and limits")]
    out = _read("docs/snippets/email-loop.out")
    # The table states in words what the committed output shows.
    assert "emails sent: 1 (send asked the mail server first)" in out and "not two" in told
    assert "spent $0.04 of its $0.05 cap" in out and "spent $0.04 of its $0.05 cap" in told
    assert "searches run: 4" in out and "fifth search is refused" in told
    assert "send refused: mail write is not in tenant trial's tools" in out
    for run in ("ana", "gus", "di"):
        assert f"**{run}**" in told and f"\n{run}, tenant " in "\n" + out


def test_the_configuration_page_lists_exactly_the_env_names_the_code_reads() -> None:
    src = "".join(p.read_text(encoding="utf-8") for p in (_ROOT / "src").rglob("*.py"))
    read = set(re.findall(r"[\"'](KEEL_[A-Z0-9_]+)[\"']", src))
    listed = set(re.findall(r"`(KEEL_[A-Z0-9_]+)`", _read(_REFERENCE / "configuration.mdx")))
    assert listed == read, (sorted(listed - read), sorted(read - listed))


def test_the_http_page_lists_exactly_the_serve_flags() -> None:
    shown = subprocess.run(
        [sys.executable, "-m", "keel", "serve", "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    flags = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", shown)) - {"--help"}
    assert set(re.findall(r"`(--[a-z][a-z0-9-]+)", _read(_REFERENCE / "http.mdx"))) == flags


def test_the_cli_page_has_a_section_for_every_keel_command() -> None:
    from keel.cli import COMMANDS

    page = _read(_REFERENCE / "cli.mdx")
    assert set(re.findall(r"^## `keel ([a-z]+)`$", page, re.M)) == set(COMMANDS)
    for name in COMMANDS:
        assert f"| `keel {name}` |" in page, name


def test_the_committed_run_svg_is_what_the_script_draws_and_the_readme_shows_it() -> None:
    svg = gen_run_svg.render()
    assert gen_run_svg.OUTPUT.read_text(encoding="utf-8") == svg
    assert '<img src="docs/assets/keel-run.svg"' in _read("README.md")
    # A reader who prefers reduced motion sees no animation.
    assert "@media (prefers-reduced-motion: reduce) { .a { animation: none !important; } }" in svg
    assert "@media (prefers-color-scheme: dark)" in svg


def test_the_svg_and_the_landing_animation_tell_the_same_story_in_the_same_words() -> None:
    component = _read("website/components/run-animation.tsx")
    for _name, label, touches, states in gen_run_svg.ROWS:
        assert f"label: '{label}'" in component
        assert f"touches: '{touches}'" in component
        for text, kind, start, end in states:
            to = "LOOP" if end >= gen_run_svg.LOOP else f"{end:g}"
            found = re.search(
                rf"text: '{re.escape(text)}', kind: '{kind}', from: {start:g}(\.0)?, "
                rf"to: {re.escape(to)}(\.0)? }}",
                component,
            )
            assert found, (label, text)
    assert f'const label =\n  "{gen_run_svg.ALT}";' in component
    assert f'aria-label="{gen_run_svg.ALT}"' in gen_run_svg.render()
    # The first frame, before any script runs, is the finished run.
    assert "const [t, setT] = useState(FINAL);" in component


def test_the_schema_page_names_every_event_field_the_source_writes() -> None:
    # An ``Event(field=...)`` in the source is a literal or a module constant.
    written: set[str] = set()
    for path in (_ROOT / "src" / "keel").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        }
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Event"):
                continue
            for keyword in node.keywords:
                if keyword.arg != "field":
                    continue
                if isinstance(keyword.value, ast.Constant):
                    written.add(keyword.value.value)
                elif isinstance(keyword.value, ast.Name) and keyword.value.id in constants:
                    written.add(constants[keyword.value.id])
    # A late bill's event is renamed in place, not appended under this name.
    written.add("step_attempt_folded")
    assert {"retry_started", "run_reopened", "start_refused", "approval_asked_again"} <= written
    table = SCHEMA_DOC.read_text().split("| `field` | `value` holds |", 1)[1].split("\n\n", 1)[0]
    documented = set(re.findall(r"^\| `(\w+)` \|", table, re.MULTILINE))
    assert documented == written


_CREATED = re.compile(r"^\s*CREATE TABLE (?:IF NOT EXISTS )?(\w+)")


def test_the_schema_page_is_generated_with_a_section_for_every_catalog_table() -> None:
    text = SCHEMA_DOC.read_text()
    assert render_schema_docs(text) == text, "run python -m scripts.gen_schema_docs"
    made = {name for one in totals_ddl(postgres=False) for name in _CREATED.findall(one)}
    assert TOTALS_TABLE in made
    expected = {"schema_migrations", *TABLES, *made}
    assert set(re.findall(r"^## `(\w+)`$", text, re.MULTILINE)) == expected
    assert set(re.findall(r"^\[//\]: # \(columns:(\w+)\)$", text, re.MULTILINE)) == expected


def test_the_run_parent_prose_names_the_call_that_writes_the_row() -> None:
    prose = _read(_REFERENCE / "schema.mdx")
    assert "parent_run_id" not in App.__init__.__code__.co_varnames
    assert callable(SpendLedger.link_parent)
    assert "`SpendLedger.link_parent(run_id, parent_run_id)`" in prose
    assert "an `App` names a `parent_run_id`" not in prose


def test_the_prune_flags_list_every_status_a_prune_takes() -> None:
    from keel.ops.prune import PRUNABLE

    (row,) = [
        line for line in SCHEMA_DOC.read_text().splitlines() if line.startswith("| `--status ")
    ]
    listed = re.match(r"\| `--status ([a-z,]+)`", row)
    assert listed is not None and tuple(listed.group(1).split(",")) == PRUNABLE
    assert f"The default is all {('four', 'five', 'six')[len(PRUNABLE) - 4]}" in row


def test_the_spend_svg_is_generated_and_shows_a_reservation_a_release_and_a_refusal() -> None:
    assert SPEND_SVG.read_text(encoding="utf-8") == render_spend_svg(), (
        "website/public/img/spend-cap.svg is stale. Run: python -m scripts.gen_spend_svg"
    )
    data = ledger()
    assert [r.status for r in data.in_flight][-1] == "reserved"
    assert "released" in {r.status for r in data.final}
    settled = sum(r.cost for r in data.final if r.status == "settled")
    assert settled + data.refused_cost > 0.07 >= settled
