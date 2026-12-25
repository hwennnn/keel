# Contributing

Thank you for helping. This page says how to set up a checkout, how to
check a change, and what a pull request needs.

Keel has one maintainer, [@hwennnn](https://github.com/hwennnn), who answers
issues and reviews pull requests in spare time. For anything larger than a small
fix, open an issue first, so that you do not write code that cannot be merged.
[SUPPORT.md](SUPPORT.md) says where to ask a question.

Be kind in issues and reviews. The [code of conduct](CODE_OF_CONDUCT.md)
applies everywhere in this project. Report a security problem privately,
as [SECURITY.md](SECURITY.md) says. Do not open a public issue for it.

## Set up

Python 3.11 or newer.

Use a fresh virtual environment for the checkout, so the editable
install does not mix with another copy of the package:

```bash
uv venv --seed
uv pip install --python .venv -e ".[dev,serve,temporal,postgres,anthropic,openai,otel]"
```

[uv](https://docs.astral.sh/uv/) does this in a few seconds, and its environments share
their files on disk. `--seed` puts pip in too. Without uv, pip takes about half a minute:

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,serve,temporal,postgres,anthropic,openai,otel]"
```

`dev` is pytest, pytest-asyncio, pytest-timeout, pytest-xdist,
hypothesis, ruff, mypy, hatchling, and build. The other extras in that line
are what CI's `test` job installs, and the suite needs them all: some tests
import `temporalio`, the provider SDKs or `pydantic` and fail without them.

The agent SDKs (`pydantic-ai`, `langgraph`, `openai-agents`) are optional.
`tests/loop/test_integrations.py` skips without them. To work on an adapter,
install its extra as well:

```bash
.venv/bin/pip install -e ".[dev,serve,temporal,postgres,anthropic,otel,pydantic-ai,langgraph,openai-agents]"
```

No API key is required. Tests and the examples use a scripted
model and do not call a provider.

## Tests and lint

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/python scripts/run_tests.py
```

`scripts/run_tests.py` runs every quick test and the slow ones of the parts you
changed. It learns how long each test takes from its first run, which is the whole
suite. When the same tests already passed on the same files it says so and stops
(`--again` runs them anyway). Before you push, run the whole suite once with
`scripts/run_tests.py --all`. Plain `pytest` works too, with `-n 4 --dist worksteal`.

The line length is 100. Ruff checks the `E`, `F`, `I`, `UP` and `B`
rules and `ASYNC251` (see `[tool.ruff.lint]` in `pyproject.toml`). `ruff format .` fixes formatting.

`mypy` checks `src/keel` and `tests/typing/usage.py` in strict mode.
The settings are under
`[tool.mypy]` in `pyproject.toml`. The three adapter modules in
`src/keel/integrations/` are left out of that run, because the plain
install has no agent SDKs. With their extras installed, check them by
naming them:

```bash
.venv/bin/mypy src/keel/integrations/pydantic_ai.py \
  src/keel/integrations/langgraph.py src/keel/integrations/openai_agents.py
```

Fix an error in the code or the annotation. A `# type: ignore[code]`, a `cast` or an `Any`
needs a comment beside it that says why the type cannot be written.

`tests/typing/usage.py` calls the public API the way the README does and
states the types a caller gets back with `assert_type`. Nothing runs it.
When you change a public signature, change that file in the same pull
request.

CI (`.github/workflows/ci.yml`) has six jobs, and none waits for another:

| Job | What it runs |
| --- | --- |
| `lint` | `ruff check .`, `ruff format --check .` and `mypy`, once, on Python 3.12. |
| `postgres` | `pytest -n 4 --dist worksteal` against SQLite and Postgres together, in 16 shards: on Python 3.14 for a pull request, on 3.12 on `main`. |
| `test` | On `main` only: the same against SQLite on 3.11, 3.13 and 3.14, in four shards. |
| `once` | On 3.14, `KEEL_TEST_PACKAGING=1 pytest -m packaging`, and `tests/money/test_provider_calls.py` with `-X thread_inherit_context=1`. |
| `oldest` | On a pull request only, on Python 3.11: every file parses, every test module imports, and `tests/examples` and `tests/docs` pass. |
| `adapters` | Installs the three agent SDK extras, runs mypy on the three adapter modules, and runs their tests. |

A shard is a part of the suite: `KEEL_TEST_SHARD=2/4 pytest` runs the second of four.
`tests/shards.py` cuts them so that each takes the same time, from the times in
`tests/seconds.json`. A test that file does not name runs all the same. When one shard is much
slower than the others, write the file again from a green run on main:

```bash
gh api repos/hwennnn/keel/actions/runs/RUN/logs > logs.zip
python scripts/test_seconds.py logs.zip
```

Three more workflows run only when a file they check changes:

| Workflow | What it checks |
| --- | --- |
| `upgrade.yml` | Stores written by each released Keel, from PyPI, go on under this checkout, on SQLite and Postgres. |
| `lowest.yml` | The documented programs and the provider tests pass on the oldest dependency versions `pyproject.toml` allows. |
| `pages.yml` | The tests that read a page, a picture or a workflow file, when only those change. `ci.yml` does not run for such a change. |

After a change to the store, or to how a step, an approval or a wait is named,
run the upgrade test yourself. It installs from PyPI, so the default `pytest`
skips it:

```bash
KEEL_TEST_UPGRADE=1 .venv/bin/pytest -m upgrade tests/upgrade
```

What a release may change is on the
[Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility)
page. A breaking change is marked **Breaking** in the changelog, with what to do,
and a public name raises `DeprecationWarning` for a minor release before it goes.

The Python versions are the classifiers in `pyproject.toml`;
`tests/docs/test_docs.py` fails when the two lists differ.

Most tests wait on a subprocess, a lease or Postgres, so four workers pay
off on two cores too; the same flags work locally. A test that takes more
than a few seconds shows up in the `slowest 15 durations` list at the end
of the log. Give a subprocess test the shortest lease it can state its
case with.

The suite includes a five-second chaos soak on real worker processes
(`tests/soak/test_soak.py`). `KEEL_TEST_SOAK=1 pytest -m soak` runs the long
one: `KEEL_SOAK_SECONDS` seconds (60 by default) with seed
`KEEL_SOAK_SEED`, on SQLite and on Postgres when `KEEL_TEST_POSTGRES`
is set. CI does not run it.

Run the long soak after a change to leases, fencing, the queue or how
spend settles; the docstring of `tests/soak/__init__.py` says what it checks.

The packaging test builds a wheel and pip-installs it, including the
`postgres` extra, so it needs a package index. The default `pytest`
skips it.

## Tests never use the network

A test does not call a model provider, and it does not use a real API
key. Use `FakeLLM` (or `FakeMessages`), from `keel`.
`tests/conftest.py` makes constructing an HTTP client fail the test. It
also points `HOME` and `KEEL_LEDGER_PATH` at temp paths, so a
test cannot write a real spend file.

A live call needs a key and `KEEL_ALLOW_NETWORK=1`. The tests
never set the flag. Do not commit a `.env`.

## Tests do not wait for a lease

A test that needs a lease to run out takes the `clock` fixture and moves
the clock: `clock.advance(31)`, or `clock.move_past(deadline)`. It does
not sleep.

For a lease shorter than a second, call `clock.freeze()` first, so the
lease runs out only when the test moves the clock, however slow the
machine is. `outlive_lease` in `tests/support.py` shows a
renewal keeping a lease past its first deadline.

The fixture uses `keel._clock.override_clock`, which replaces the clock
for this process: `Store`, the spend ledger, the open and draining
marks, the `keel serve` queue and `run_status` all read it. It is for
tests only and is not part of the API.

A subprocess keeps the wall clock. A test where two processes must agree on a lease, or where a
killed `keel serve` is reclaimed, still waits for a real lease of a few
seconds.

## The local gate

Check a change with the local gate. For each of Python 3.11, 3.12,
3.13, and 3.14 that is on `PATH` or available from `uv`, it builds an
isolated venv, installs `.[dev,serve,temporal,postgres,anthropic,openai,otel]`,
and runs `pytest --strict-markers`.

`ruff check`, `ruff format --check` and `mypy` run once. On 3.14 it also runs `tests/money/test_provider_calls.py` with
`-X thread_inherit_context=1`. The script sets `HOME` and
`KEEL_LEDGER_PATH` to a temp directory.

```bash
KEEL_TEST_POSTGRES=postgresql://postgres@127.0.0.1:5432/postgres \
KEEL_TEST_PACKAGING=1 \
  bash scripts/gate.sh
```

The Postgres tests need the `postgres` extra and a server. Set
`KEEL_TEST_POSTGRES` to its admin URL to run them with a plain
`pytest` too. Leave it unset, or set it to blank, and every Postgres
test skips. A server answering on 5432 is not opt-in.

A non-blank value is the admin URL. The pytest header prints `stores:
sqlite` or `stores: sqlite, postgres`. Leave `KEEL_TEST_PACKAGING`
unset and the wheel install skips.

A name like `.env`, `.env.example`, `.envrc`, or `secrets.env` is kept
out of the wheel.

The workflow tests boot Temporal's dev server through
`WorkflowEnvironment.start_local()`. The first run downloads the
Temporal CLI. That needs a network. It does not call a model provider.

## Demos

To watch the demos:

```bash
.venv/bin/python -m examples.crash_resume --store crash.sqlite --crash-after 2
.venv/bin/python -m examples.crash_resume --store crash.sqlite --expire-lease
.venv/bin/python -m examples.production_quickstart
```

## Layout

| Path | What it is |
| --- | --- |
| `src/keel/api.py`, `errors.py` | The values a task is built from and returns, and every exception a caller catches. |
| `src/keel/runtime/` | The in-process runner: the step loop, model and tool steps, waits, control marks, drain, leased jobs. |
| `src/keel/spend/` | The spend ledger, the caps it checks, the pre-call cap check, and pricing. |
| `src/keel/llm/` | The model clients. A scripted fake, and `provider_client()`, which builds the official SDK's client and stays off unless you opt in. |
| `src/keel/wrappers/` | `wrap`, the middleware layers, and the Anthropic and OpenAI loop wrappers. |
| `src/keel/store/` | The database: connection, catalog, idempotency, the audit log, traces, Postgres, migrations. |
| `src/keel/ops/` | Approvals, retry and cancel, the run report, labels and replay, and `keel runs`. |
| `src/keel/serve/` | `keel serve`, its job queue, and the dashboard it returns for `GET /`, whose buttons send the operator actions. |
| `src/keel/integrations/` | The adapters for Pydantic AI, LangGraph and the OpenAI Agents SDK, each behind its own extra. |
| `src/keel/temporal/` | A task as a Temporal workflow (`temporal` extra). |
| `src/keel/cli.py` | The `keel` command. |
| `docs/` | `snippets/`, the tested code samples the site includes; `guarantees.md`, each guarantee and its tests. |
| `website/` | The docs site. |

The module docstrings say what each idea is for, next to the code.

## Pull requests

Keep a pull request small. One change, and a test that proves it. A
test that would pass without the change does not prove it. A bug fix
starts with a test that fails on `main`.

Write the description in four parts:

- **Why.** The problem, in a sentence or two.
- **What changed.** The behaviour that is different now.
- **How the test proves it.** The test name, and what it checks.
- **Verification.** The commands you ran, and what they printed.

The [pull request template](.github/PULL_REQUEST_TEMPLATE.md) has these
headings.

### Keep CI runs few

Run the checks above before you push. CI confirms that a
change works. It is not the place to find out.

- Keep a pull request as a draft while it is changing. CI does not run
  on a draft. Mark it ready once, when it is done.
- Push once per finished piece of work, not once per fixup.
- Do not rebase a green pull request unless there is a real conflict.
  A rebase runs everything again.

## Docs

Write short, plain sentences in the second person. Say what the code
does, not what it hopes to do. One idea per sentence. Name the function,
the flag, or the file. Match the pages on the site.

When a change alters a behaviour a page describes, change the page in
the same pull request. Some tests read the docs:

| What | Must be | Test |
| --- | --- | --- |
| The `PACKAGE.md` program | The whole of `docs/snippets/readme_loop.py`, named in a `<!-- program: ... -->` comment above it, with its output from `docs/snippets/readme_loop.out`; the landing page and the quickstart show the same file | `tests/docs/test_docs.py`, `tests/packaging/test_packaging.py` |
| The README snippet | Each line is a line of `docs/snippets/readme_loop.py`, and the output block is `docs/snippets/readme_loop.out` | `tests/docs/test_docs.py` |
| The README quickstart | `python -m examples.email_loop`, and a table that says in words what `docs/snippets/email-loop.out` shows | `tests/docs/test_docs.py` |
| The table of known key formats on the Masking page | The formats the masking corpus and the detectors hold | `tests/masking/test_masking_corpus.py` |
| The configuration and HTTP reference pages | A list of what the code reads | `tests/docs/test_docs.py` |
| Every link to the site | A page that exists | `tests/docs/test_docs.py` |
| The examples and every Python block in the docs | Imports of names on the Python API page only | `tests/docs/test_docs.py` |

`tests/docs/test_docs.py` fails when a test file that names a page is not in
the command of `pages.yml`.

The README's animated picture, `docs/assets/keel-run.svg`, is drawn by
`python -m scripts.gen_run_svg`; the landing page shows the same story in
`website/components/run-animation.tsx`. Change both together:
`tests/docs/test_docs.py` checks that the SVG is current and that the two
share their steps and timings.

The docs site is a [Fumadocs](https://fumadocs.dev) app in `website/`.
It needs Node 20 or later:

```bash
cd website && npm ci && npm run dev
```

Pages are `.mdx` files in `website/content/docs/`, and the sidebar
order is in each folder's `meta.json`. Every code sample on the site is
a file in `docs/snippets/` or `examples/`, included at build time. After
you change a snippet, regenerate its output and run its test:

```bash
python -m scripts.gen_snippet_outputs
pytest tests/docs/test_docs.py
```

The script runs every snippet, or the ones you name, and rewrites an output only when more
than a time or an id in it changed. Commit what it rewrote.

In a page, the title of an included block is the file's path in the
repository. When the block is one region of the file, add the part's name in
brackets: `docs/snippets/pending.py (read the requests)`. The site links the
title to the file.

Public means a name on the Python API page. To make a name public, add
it to `scripts/gen_api_mdx.py` and regenerate the page; a name that is
not there is internal and can change in any release.

`python -m scripts.gen_api_mdx` regenerates the Python API page from
the docstrings, and `python -m scripts.gen_spend_svg` regenerates the
spend figure. `tests/docs/test_docs.py` fails when either is stale.

After a change to the catalog DDL in
`src/keel/store/catalog.py`, run `python -m scripts.gen_schema_docs` to rewrite
the column tables in `website/content/docs/reference/schema.mdx`;
`tests/docs/test_docs.py` fails until you do.

Before you open a pull request that touches the site, lint and build it
the way CI does (`.github/workflows/docs.yml`, which runs only when the
site, the snippets or the examples it includes change):

```bash
cd website && npm ci && npm run lint && npm run build
```

## Releasing

[docs/RELEASING.md](docs/RELEASING.md) is the ordered checklist: what the release
commit changes, the commands that verify it, and the steps only the owner
can do. A pushed version tag runs `.github/workflows/release.yml`, which
builds and checks the files and publishes them to PyPI. Nobody is asked in between.

## License

By contributing, you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE), the same as the rest of the project.
