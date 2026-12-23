"""The wheel and sdist hold what they should and install offline."""

import ast
import hashlib
import os
import subprocess
import sys
import tarfile
import textwrap
import tomllib
import zipfile
from pathlib import Path

import pytest

from keel import __all__ as root_exports

_ROOT = Path(__file__).resolve().parents[2]
_EXPORTS = """
App Cap FakeLLM FakeMessages FakeOpenAI Policy PendingApproval Recording ReplayResult Retry
RunResult RunStatus ScriptedTurn SpendTotal Step StepInput Ticked Tool ToolCall ToolCost Waiting
ApprovalDenied ApprovalRefused ApprovedForOtherArguments AsyncFunctionError BlockClosed
BudgetExceeded CancelRefused PauseRefused CheckFailed CheckVerdictError CredentialInError Fenced
ForkedStore HoldLost InputMismatch KeelError LeaseHeld LoopLimit MissingExtra MissingProviderConfig
NetworkDisabled NoCatalog NotGuarded NotSent PermissionDenied PolicyError ReplayedError
ReplayMissing RetryRefused RunCancelled RunPruned RunSuspended SchemaMismatch ScriptExhausted
SignalConflict StaleApproval StepMismatch StoreUnavailable StreamRefused TaskChanged
TimeoutRequired ToolResultError ToolsRefused UnknownPrice UnknownRun UnknownStep UnknownStore
WaitTimedOut WrapError approve async_run cancel_run pause_run resume_run current_attempt
current_credential current_step_key deny due_waits durable_tool label labels list_runs
note_tool_cost pending_approvals provider_client recording render_report replay retry_from run
run_report run_status signal start_run tick wait_for wait_for_approval wait_for_approval_async
wait_for_async wrap wrap_async_messages wrap_async_openai wrap_messages wrap_model wrap_openai
""".split()
_COMMAND_TIMEOUT = 180
_PACKAGING = pytest.mark.skipif(
    os.environ.get("KEEL_TEST_PACKAGING", "").strip() != "1",
    reason="offline wheel install (PIP_NO_INDEX=1, --no-deps); set KEEL_TEST_PACKAGING=1",
)


def _checked(cmd: list, **kwargs) -> subprocess.CompletedProcess[str]:
    """Run ``cmd``; a failure, or a stall of 180s, fails the test."""

    cmd = [str(part) for part in cmd]
    try:
        ran = subprocess.run(
            cmd, timeout=_COMMAND_TIMEOUT, capture_output=True, text=True, **kwargs
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"timed out after {_COMMAND_TIMEOUT}s: {' '.join(cmd)}") from exc
    if ran.returncode != 0:
        raise AssertionError(f"{' '.join(cmd)} failed\n{ran.stdout}\n{ran.stderr}")
    return ran


def _clean_env() -> dict[str, str]:
    """No path or install-location overrides, so pip targets the venv, and no package index.

    ``PYTHONUSERBASE`` stays, so this interpreter still imports hatchling with ``HOME`` in a
    temp directory; a venv does not use that site.
    """

    env = os.environ.copy()
    for name in (
        *("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH", "KEEL_LEDGER_PATH", "KEEL_ACCOUNT_CAP"),
        *("PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PIP_CONSTRAINT", "PIP_REQUIREMENT"),
        *("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL"),
    ):
        env.pop(name, None)
    env["PIP_NO_INDEX"] = "1"
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost,::1"
    return env


def _build(target: str, dist: Path, cwd: Path = _ROOT) -> Path:
    command = [sys.executable, "-m", "hatchling", "build", "-t", target, "-d", dist]
    _checked(command, cwd=cwd, env=_clean_env())
    return next(dist.glob("*.whl" if target == "wheel" else "*.tar.gz"))


def _python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _python_fence(text: str) -> str:
    start = text.index("```python\n") + len("```python\n")
    return text[start : text.index("```", start)]


def test_a_wheel_built_from_the_sdist_contains_the_package(tmp_path: Path) -> None:
    sdist = _build("sdist", tmp_path / "dist")
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp_path / "src", filter="data")
        shipped = [
            member.name
            for member in archive.getmembers()
            if member.isfile() and b"acme" in archive.extractfile(member).read().lower()
        ]
    assert shipped == []
    wheel = _build("wheel", tmp_path / "wheels", cwd=next((tmp_path / "src").iterdir()))
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        meta = archive.read(next(name for name in names if name.endswith("/METADATA"))).decode()
        entry = archive.read(next(n for n in names if n.endswith("/entry_points.txt"))).decode()
        sources = {
            name: archive.read(name).decode()
            for name in names
            if name.startswith("keel/") and name.endswith(".py")
        }
    installed = [name for name in names if name.startswith("keel/")]
    assert "keel/runtime/run.py" in names
    assert "keel/py.typed" in names
    for example in ("quickstart.py", "calendar_digest.py", "ingest/ics.py"):
        assert f"keel/{example}" not in names
    assert [name for name in installed if name.endswith(".md")] == []
    demoish = [
        name
        for name in installed
        if "/evals/" in name or name.rsplit("/", 1)[-1].startswith("demo") or "fixture" in name
    ]
    assert demoish == []
    for removed in ("tools", "ingest", "improve", "memory", "org", "outcomes", "workflows"):
        assert not any(name.startswith(f"keel/{removed}/") for name in names)
    assert [name for name, text in sources.items() if "acme" in text.lower()] == []
    assert "Sim" not in meta
    assert "Name: keel-runtime" in meta
    assert "Version: 0.2.0" in meta
    assert "Requires-Python: >=3.11" in meta
    assert "psycopg" in meta and "postgres" in meta
    core = [
        line
        for line in meta.splitlines()
        if line.startswith("Requires-Dist:") and "extra ==" not in line
    ]
    assert all("temporalio" not in line for line in core)
    assert any("temporalio" in line and "temporal" in line for line in meta.splitlines())
    scripts = entry.split("[console_scripts]", 1)[1].split("\n[", 1)[0]
    assert [line.strip() for line in scripts.strip().splitlines()] == ["keel = keel.cli:main"]
    assert "model-gate" not in entry


def test_the_root_exports_are_the_export_list() -> None:
    assert list(root_exports) == _EXPORTS


def test_every_exported_exception_is_a_keel_error() -> None:
    import keel
    from keel.errors import (
        Fenced,
        LeaseHeld,
        PolicyError,
        ReplayMissing,
        StepMismatch,
        UnknownRun,
        WrapError,
    )

    exported = [
        getattr(keel, name)
        for name in root_exports
        if isinstance(getattr(keel, name), type) and issubclass(getattr(keel, name), BaseException)
    ]
    others = [Fenced, LeaseHeld, StepMismatch, WrapError, ReplayMissing, UnknownRun, PolicyError]
    assert len(exported) == 49
    for error in [*exported, *others]:
        assert issubclass(error, keel.KeelError), error
    assert issubclass(keel.BudgetExceeded, RuntimeError)
    assert issubclass(UnknownRun, LookupError)
    assert issubclass(keel.MissingExtra, ImportError)


def test_no_top_level_module_shadows_the_standard_library() -> None:
    package = _ROOT / "src" / "keel"
    names = {path.stem for path in package.glob("*.py")}
    names |= {path.parent.name for path in package.glob("*/__init__.py")}
    assert names & sys.stdlib_module_names == set()


@pytest.mark.parametrize(
    ("script", "printed"),
    [
        pytest.param(
            # The Temporal workflow sandbox re-imports ``keel`` and refuses httpx.
            """
            import sys, keel
            assert 'httpx' not in sys.modules
            from keel import provider_client
            from keel.llm.factory import provider_client as original
            assert provider_client is original
            print("ok")
            """,
            "ok",
            id="provider-client-without-httpx",
        ),
        pytest.param(
            """
            import sys
            import keel
            print(",".join(
                name for name in sorted(sys.modules)
                if name == "keel.ops.cli" or name.startswith("keel.serve")
            ))
            """,
            "",
            id="no-cli-or-dashboard",
        ),
        pytest.param(
            """
            import sys

            class Block:
                def find_spec(self, fullname, path, target=None):
                    if fullname == "psycopg" or fullname.startswith("psycopg."):
                        raise ModuleNotFoundError(fullname)
                    return None

            sys.meta_path.insert(0, Block())
            for name in list(sys.modules):
                if name == "psycopg" or name.startswith(("psycopg.", "keel")):
                    del sys.modules[name]
            from keel.store.db import Store
            from keel.spend.ledger import SpendLedger

            Store(":memory:").close()
            SpendLedger(":memory:").close()
            print("ok")
            """,
            "ok",
            id="store-without-psycopg",
        ),
    ],
)
def test_importing_keel_loads_only_the_core(script: str, printed: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(["src", env.get("PYTHONPATH", "")])
    ran = _checked([sys.executable, "-c", textwrap.dedent(script)], cwd=_ROOT, env=env)
    assert ran.stdout.strip() == printed


def test_an_example_runs_from_a_checkout_with_its_scripted_model(tmp_path: Path) -> None:
    store = tmp_path / "example.sqlite"
    ran = _checked([sys.executable, "examples/note_agent.py", "--store", store], cwd=_ROOT)
    assert "Hello Dana" in ran.stdout
    assert store.is_file()


_PROBE = """
import importlib.resources as resources
import sys
from pathlib import Path

import keel
from keel import (
    App, KeelError, Policy, RunStatus, RunResult, Step, StepInput, Tool, Waiting, async_run,
    run, run_status, wrap, wrap_model,
)
from keel.wrappers.middleware import cap, checkpoint, retry, trace
from keel.errors import Fenced, LeaseHeld, WrapError
from keel.api import ReplyText, SpendMeasure
from keel.runtime.status import fenced_count, measure_spend, spend_rows

assert " ".join(keel.__all__) == sys.argv[2]
assert resources.files("keel").joinpath("py.typed").is_file()
assert "temporalio" not in sys.modules
assert "jinja2" not in sys.modules  # the dashboard's templates need the serve extra
try:
    import keel.temporal
except ModuleNotFoundError as exc:
    assert "temporalio" in str(exc)
else:
    raise SystemExit("worker imported without temporalio")

installed = Path(keel.__file__).resolve()
assert "site-packages" in installed.parts, installed
repo = Path(sys.argv[1]).resolve()
paths = [Path(item).resolve() for item in sys.path if item]
assert repo not in paths
assert all(repo not in path.parents for path in paths)
"""


def test_a_clean_install_imports_the_run_surface(tmp_path: Path) -> None:
    env = _clean_env()
    wheel = _build("wheel", tmp_path / "wheels")
    venv = tmp_path / "venv"
    _checked([sys.executable, "-m", "venv", venv], env=env)
    _checked([_python(venv), "-m", "pip", "install", "--no-deps", wheel], env=env)
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    _checked([_python(venv), probe, _ROOT, " ".join(_EXPORTS)], cwd=tmp_path, env=env)

    # Without the serve extra, keel serve prints its flags and then names the extra.
    keel_bin = str(_python(venv).parent / "keel")
    helped = subprocess.run(
        [keel_bin, "serve", "--help"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert helped.returncode == 0 and "--queue" in helped.stdout, helped.stderr
    served = subprocess.run(
        [keel_bin, "serve", "--store", str(tmp_path / "s.sqlite")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert served.returncode == 1
    assert 'pip install "keel-runtime[serve]"' in served.stderr, served.stderr

    # The App program the Step and run() page shows runs outside the checkout.
    outside = tmp_path / "outside"
    outside.mkdir()
    task = outside / "note_task.py"
    task.write_text((_ROOT / "docs" / "snippets" / "app.py").read_text())
    ran = _checked([_python(venv), task], cwd=outside, env=env)
    assert ran.stdout.splitlines()[-1] == "Noted: note-1:lookup note"
    assert ran.stdout == (_ROOT / "docs" / "snippets" / "app.out").read_text()


def test_the_package_md_quickstart_is_the_readme_program() -> None:
    """PACKAGE.md is read from an install, so its program imports only ``keel``."""

    package = _python_fence((_ROOT / "PACKAGE.md").read_text())
    assert package == (_ROOT / "docs" / "snippets" / "readme_loop.py").read_text()
    assert [line for line in package.splitlines() if "import" in line] == [
        "from keel import FakeMessages, RunSuspended, ScriptedTurn, ToolCall",
        "from keel import approve, durable_tool, pending_approvals, wrap_messages",
    ]


# The release check: ``pytest -m packaging`` with KEEL_TEST_PACKAGING=1.

# Top-level imports that belong to optional extras, not the core install: the provider SDKs,
# the agent SDKs ``keel.integrations`` adapts (``pydantic`` comes with LangChain), the otel
# extra, and the serve extra's templates (markupsafe comes with jinja2).
_EXTRA_DISTRIBUTIONS = frozenset(
    {
        *("opentelemetry", "temporalio", "psycopg", "anthropic", "openai", "pydantic_ai"),
        *("langchain_core", "pydantic", "agents", "jinja2", "markupsafe"),
    }
)


def _import_roots(node: ast.AST) -> set[str]:
    """The top-level names ``node`` imports at module load, outside ``TYPE_CHECKING``."""

    if isinstance(node, ast.Import):
        return {alias.name.split(".", 1)[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return {node.module.split(".", 1)[0]}
    children: list[ast.AST] = []
    if isinstance(node, ast.If):
        test = node.test
        name = test.id if isinstance(test, ast.Name) else getattr(test, "attr", "")
        if name != "TYPE_CHECKING":
            children = [*node.body, *node.orelse]
    elif isinstance(node, ast.Try):
        children = [*node.body, *node.orelse, *node.finalbody]
        children += [child for handler in node.handlers for child in handler.body]
    return {name for child in children for name in _import_roots(child)}


def _imported_core_distributions() -> set[str]:
    found: set[str] = set()
    for path in (_ROOT / "src" / "keel").rglob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            found |= _import_roots(node)
    core = found - _EXTRA_DISTRIBUTIONS - set(sys.stdlib_module_names) - {"keel"}
    if "httpx" not in core:
        raise AssertionError(f"module-load imports did not include httpx: {sorted(core)}")
    return core


def _requirement_key(text: str) -> tuple:
    """Canonical distribution name, its extras, and the ``extra == "name"`` marker, if any."""

    from packaging.requirements import Requirement

    req = Requirement(text)
    found: list[str] = []

    def walk(node: object) -> None:
        # ``packaging`` stores a marker as nested lists of (Variable, Op, Value) tuples.
        if isinstance(node, tuple) and len(node) == 3 and str(node[0]) == "extra":
            found.append(str(node[2]).strip("'\""))
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    if req.marker is not None:
        walk(req.marker._markers)
    return (req.name.lower(), frozenset(extra.lower() for extra in req.extras), ",".join(found))


def _assert_requires_contract(meta: str) -> None:
    """Core deps from imports, and the postgres extra, are pinned. Not the pyproject text."""

    found = {
        _requirement_key(line.split(":", 1)[1].strip())
        for line in meta.splitlines()
        if line.startswith("Requires-Dist:")
    }
    missing = _imported_core_distributions() - {name for name, _, marker in found if not marker}
    if missing:
        raise AssertionError(f"core Requires-Dist missing {sorted(missing)}")
    postgres = [item for item in found if item[2] == "postgres"]
    expected = ("psycopg", frozenset({"binary"}), "postgres")
    if postgres != [expected]:
        raise AssertionError(f"postgres extra must be {expected}, got {postgres}")


def test_a_missing_or_renamed_requires_dist_does_not_match() -> None:
    complete = (
        "Requires-Dist: httpx<1,>=0.27\n"
        'Requires-Dist: psycopg[binary]<4,>=3.2 ; extra == "postgres"'
    )
    _assert_requires_contract(complete)
    with pytest.raises(AssertionError, match="httpx"):
        _assert_requires_contract(complete.replace("Requires-Dist: httpx<1,>=0.27\n", ""))
    renamed = complete.replace("psycopg[binary]<4,>=3.2", "psycopg-not-installed-xyz>=99")
    assert "psycopg" in renamed and "postgres" in renamed
    with pytest.raises(AssertionError, match="psycopg"):
        _assert_requires_contract(renamed)


def _dotenv_name(part: str) -> bool:
    """Secret-shaped names, ``.env.example`` and ``.envrc`` included."""

    return part in (".env", ".envrc") or part.startswith(".env.") or part.endswith(".env")


def _sdist_name_forbidden(name: str) -> bool:
    parts = name.split("/")
    return "tests" in parts or "examples" in parts or any(_dotenv_name(part) for part in parts)


def _wheel_name_allowed(name: str) -> bool:
    if ".dist-info/" in name:
        return True
    return name.startswith("keel/") and not _sdist_name_forbidden(name)


def test_dotenv_variants_are_excluded() -> None:
    for name in (
        "keel/.env",
        "keel/.env.local",
        "keel/config/.env.production",
        "keel/.env.example",
        "keel/.envrc",
        "keel/secrets.env",
    ):
        assert not _wheel_name_allowed(name)
        assert _sdist_name_forbidden(f"keel_runtime-0.1.0/{name}")
    assert _wheel_name_allowed("keel/store/db.py")
    assert not _sdist_name_forbidden("keel_runtime-0.1.0/src/keel/store/db.py")


def _dist(tmp_path: Path) -> Path:
    """The folder holding the wheel and sdist under test.

    ``KEEL_TEST_DIST`` names a folder that already holds them: the release workflow sets it to
    the ``dist/`` it uploads, so the files tested are the files published. Without it, both
    are built from this checkout.
    """

    given = os.environ.get("KEEL_TEST_DIST", "").strip()
    if given:
        dist = Path(given)
        assert len(list(dist.glob("*.whl"))) == 1, f"{dist} must hold one wheel"
        assert len(list(dist.glob("*.tar.gz"))) == 1, f"{dist} must hold one sdist"
        return dist
    for target in ("sdist", "wheel"):
        _build(target, tmp_path / "dist")
    return tmp_path / "dist"


def test_a_given_dist_folder_is_used_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = tmp_path / "given"
    given.mkdir()
    monkeypatch.setenv("KEEL_TEST_DIST", str(given))
    with pytest.raises(AssertionError, match="one wheel"):
        _dist(tmp_path)
    (given / "keel_runtime-0.1.0-py3-none-any.whl").write_bytes(b"")
    (given / "keel_runtime-0.1.0.tar.gz").write_bytes(b"")

    assert _dist(tmp_path) == given
    assert not (tmp_path / "dist").exists()


def _install(venv: Path, artifact: Path) -> Path:
    """Install ``artifact`` with no dependencies and no package index.

    A venv made from another venv does not see that venv's packages, so a ``.pth`` file points
    it at this interpreter's site directories.
    """

    import site

    env = _clean_env()
    _checked([sys.executable, "-m", "venv", "--system-site-packages", venv], env=env)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    paths = [item for item in site.getsitepackages() if Path(item).is_dir()]
    if Path(site.getusersitepackages()).is_dir():
        paths.append(site.getusersitepackages())
    pth = venv / "lib" / version / "site-packages" / "_test_env.pth"
    pth.write_text("".join(f"{item}\n" for item in paths), encoding="utf-8")
    build = ["--no-build-isolation"] if artifact.suffix == ".gz" else []
    _checked([_python(venv), "-m", "pip", "install", *build, "--no-deps", artifact], env=env)
    return venv


def _fingerprint(path: Path) -> tuple[int, str, tuple[str, ...]]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path.stat().st_mtime_ns, digest, tuple(sorted(p.name for p in path.parent.iterdir()))


_INSTALLED = """
import keel
print(keel.__version__)
print(keel.__file__)
"""
_QUICKSTART = """
from importlib.metadata import metadata
found = metadata("keel-runtime")
text = found.get("Description") or found.get_payload()
start = text.index("```python\\n") + len("```python\\n")
print(text[start:text.index("```", start)], end="")
"""
_PAGE = """
import sys
from keel.serve.ui.run import RunPage, render_page
from keel.store.readonly import open_readonly
from keel.ops.overview import run_lines
from keel.ops.readmodel import load_graph
reader = open_readonly(sys.argv[1])
runs = run_lines(reader)
print(render_page(RunPage(tuple(runs)), load_graph(reader, runs[0].run_id)))
reader.close()
"""


def _assert_installed(venv: Path, cwd: Path) -> None:
    """The install is this version, from site-packages, and runs the quickstart in its
    description; the run page reads the store without writing it."""

    env = _clean_env()
    version, where = _checked([_python(venv), "-c", _INSTALLED], cwd=cwd, env=env).stdout.split()
    assert version == tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert "site-packages" in where
    script = cwd / "quickstart.py"
    script.write_text(_checked([_python(venv), "-c", _QUICKSTART], cwd=cwd, env=env).stdout)
    ran = _checked([_python(venv), script], cwd=cwd, env=env)
    assert "waiting on review.send.0" in ran.stdout  # the send waits for a person
    assert ran.stdout.count("mail server: sent to ana@oakline.example") == 1  # sent once
    assert "Model calls in all: 2" in ran.stdout  # the first turn came from the store
    store = cwd / "agent.sqlite"
    assert store.is_file()
    before = _fingerprint(store)
    page = _checked([_python(venv), "-c", _PAGE, store], cwd=cwd, env=env)
    assert "settled" in page.stdout
    assert _fingerprint(store) == before


@pytest.mark.packaging
@_PACKAGING
def test_the_wheel_installs_and_runs_the_readme_quickstart(tmp_path: Path) -> None:
    """The wheel holds only the package, the sdist no checkout extras, the wheel's metadata
    pins what the code imports, and either one installs offline and runs the quickstart."""

    dist = _dist(tmp_path)
    wheel, sdist = next(dist.glob("*.whl")), next(dist.glob("*.tar.gz"))
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        meta = archive.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
    assert [name for name in names if not _wheel_name_allowed(name)] == []
    assert any(name.startswith("keel/") and name.endswith(".py") for name in names)
    with tarfile.open(sdist) as archive:
        files = [member.name for member in archive.getmembers() if member.isfile()]
    assert [name for name in files if _sdist_name_forbidden(name)] == []
    _assert_requires_contract(meta)

    for name, artifact in (("wheel", wheel), ("sdist", sdist)):
        outside = tmp_path / f"outside-{name}"
        outside.mkdir()
        _assert_installed(_install(tmp_path / name, artifact), outside)


def test_every_public_signature_s_type_hints_resolve_at_run_time() -> None:
    # pydantic, FastAPI and doc tools call ``get_type_hints``: a name imported only for type
    # checkers made it raise ``NameError``. Run in a new interpreter, so nothing this test
    # session imported is what makes a name resolve.
    code = textwrap.dedent(
        """
        import inspect, sys, typing
        import keel
        from keel.api import with_retry_clock
        from keel.spend.ledger import SpendLedger
        from keel.wrappers.middleware import RetryLayer, retry
        public = {name: getattr(keel, name) for name in keel.__all__}
        for made in (with_retry_clock, SpendLedger, RetryLayer, retry):
            public[made.__name__] = made
        bad = {}
        for name, made in public.items():
            for target in [made] + ([made.__init__] if inspect.isclass(made) else []):
                try:
                    typing.get_type_hints(target)
                except Exception as err:
                    bad[name] = repr(err)
        assert bad == {}, bad
        assert "httpx" not in sys.modules
        """
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
