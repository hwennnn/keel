# Releasing

How to cut a release of `keel-runtime`. The steps are in order. The first part
is one pull request that anyone can prepare. The second part needs the owner's
accounts. The upload itself is done by `.github/workflows/release.yml` when a
version tag is pushed. Nobody is asked in between: pushing the tag is the
decision to publish.

The one-time setup is done: the repository is public, GitHub Pages is on, the
name `keel-runtime` is ours on PyPI and its trusted publisher is registered.
Those steps are marked "one time"; they stay here for a move or a new package.
A normal release is steps 1 to 8 and step 11. `X.Y.Z` below is the version
being released.

The distribution name is `keel-runtime` (`keel` is taken on PyPI); the import
package and the command are `keel`.

**The release workflow publishes only when asked.** Its `publish` job is
skipped unless the repository variable `PYPI_PUBLISH` is `true`. Without the
variable a pushed tag only builds and checks the files. With it, the files
are uploaded as soon as they pass: the `pypi` environment has no required
reviewer (step 10), so no person approves the upload.

**It publishes only a commit that is green.** Its first job,
`checks`, stops the release unless all of this holds
(`scripts/release_check.py`):

- the tag names the version in `pyproject.toml`, and the first heading of
  `CHANGELOG.md` is that version with the day the tag was made (the tagger's
  day or the day in UTC). An "Unreleased" heading above it stops the release;
- the commit is on `main`;
- `ci`, `lowest` and `upgrade` each ran on the tagged commit and are green.
  Each has a path filter, so a push can leave one out. That stops the release
  too: an empty list of runs does not say why it is empty. Step 11 says how to
  run it by hand;
- `pages` and `docs` are green if they ran on that commit. When their path
  filters left them out, nothing they read changed.

A rerun that went green counts, not the red attempt before it. A run that has
not ended is waited for, 30 minutes at most, and then the release stops. An
error from GitHub's API stops it as well.

## Before the tag

One pull request, the release commit. Keep it a draft until every step below
is done, then mark it ready once.

### 1. Check the version, the date and the install lines

Check each row:

| File | What it must say |
| --- | --- |
| `CHANGELOG.md`, the first heading | `## X.Y.Z - YYYY-MM-DD`, the tag date, in place of `## Unreleased`; the release workflow compares it with the tag. A released part does not change again |
| `pyproject.toml` and `src/keel/__init__.py` | the version; the packaging test compares the two, and holds the version itself too |
| `README.md` and `PACKAGE.md`, the intro and "Status and limits"; `website/content/docs/index.mdx`, `getting-started/quickstart.mdx`, `why-keel.mdx` and `project/index.mdx` | the version and how mature Keel is |
| `SECURITY.md`, "Supported versions" | the newest minor |
| `PACKAGE.md` and `README.md`, "Install" | `pip install keel-runtime`, and `pip install "keel-runtime[serve]"` for an extra |
| `README.md`, the badges | CI, `img.shields.io/pypi/v/keel-runtime`, `/pypi/pyversions/keel-runtime` and `/github/license/hwennnn/keel` |
| `website/app/(home)/page.tsx`, `installCommand` | `python3 -m pip install keel-runtime` |
| `website/content/docs/getting-started/quickstart.mdx`, "Install" | `pip install keel-runtime`; it keeps the `git clone`, which holds the example |
| `website/content/docs/guides/production.mdx` | `pip install "keel-runtime[postgres]"` and `"keel-runtime[serve]"` |
| `website/content/docs/guides/dashboard.mdx` and `getting-started/quickstart.mdx`, the dashboard | `pip install "keel-runtime[serve]"` |
| `website/content/docs/guides/temporal.mdx` | `pip install "keel-runtime[temporal]"` |
| `website/content/docs/guides/integrations.mdx` | `pip install "keel-runtime[pydantic-ai]"`, `"keel-runtime[langgraph]"` and `"keel-runtime[openai-agents]"` |
| `website/content/docs/guides/telemetry.mdx` | `pip install "keel-runtime[otel]"` |

No page says "not on PyPI yet" or "once Keel is on PyPI". The
`git+https://github.com/hwennnn/keel.git` form appears only as the way to
install a commit that is not released yet. `examples/README.md` keeps
`pip install ".[pydantic-ai]"` and the like: the examples are not in the wheel,
so they run from a checkout.

`PACKAGE.md` is the long description PyPI shows. It cannot be edited after
an upload, so read it once more as a stranger would.

`tests/docs/test_docs.py` and `tests/packaging/test_packaging.py` hold the README
and `PACKAGE.md` quickstarts and their sentence about extras together: change both at
once. The hint `keel` prints for a missing extra names `keel-runtime[...]` too.

Find anything the table missed. The first two commands must print nothing, and
the third only the lines for an unreleased commit:

```bash
git grep -n -i "not on pypi\|pypi yet\|Unreleased" -- . ':!docs/RELEASING.md'
git grep -n 'pip install "\.\[' -- README.md PACKAGE.md website/content
git grep -n -i 'git+https\|is on pypi' -- . ':!docs/RELEASING.md'
```

### 2. Check the public surface

Public means a name on the Python API page. Regenerate the page and read the
diff. A name that appears or disappears there is an API change, and belongs in
the CHANGELOG.

Then check the diff against
[Compatibility](https://hwennnn.github.io/keel/docs/reference/compatibility),
which is what users were promised:

- a patch release breaks nothing public;
- every breaking change is marked **Breaking** in the changelog, and the upgrade guide says what to do;
- a public Python name that is gone raised `DeprecationWarning` in a minor
  release before this one;
- the page's table of dependency versions matches `pyproject.toml` (a test
  checks it).

```bash
python -m scripts.gen_api_mdx
git diff --stat website/content/docs/reference/python-api.mdx website/content/docs/reference/api
```

### 3. Run everything locally

CI confirms a release. It is not where you find out. Run the local gate, which
builds a virtual environment for each Python version it finds and runs lint,
mypy, the whole suite on SQLite and Postgres, and the packaging tests.
[CONTRIBUTING.md](../CONTRIBUTING.md#the-local-gate) says what it runs:

```bash
KEEL_TEST_POSTGRES=postgresql://postgres@127.0.0.1:5432/postgres \
KEEL_TEST_PACKAGING=1 \
  bash scripts/gate.sh
```

For a release, also check that:

- stores written by every released version still go on, on SQLite and Postgres.
  The test installs those versions from PyPI, so the gate skips it:
  `KEEL_TEST_UPGRADE=1 KEEL_TEST_POSTGRES=... pytest -m upgrade tests/upgrade`.
  A release that changes the catalog has to convert the older stores first;
- the pytest header prints `stores: sqlite, postgres`. With only `sqlite`, the
  Postgres tests were skipped and the run does not count;
- `tests/loop/test_integrations.py` runs with the three SDK extras installed
  and skips nothing, as the CI `adapters` job does;
- the long soak passed on both stores after any change to leases, the queue or
  how spend settles since the last release:
  `KEEL_TEST_SOAK=1 KEEL_TEST_POSTGRES=... pytest -m soak`.
  On a Mac, run the Postgres half in a container on the database's own Docker network.
  Docker Desktop drops connections on a published port, and the soak then measures that:

  ```bash
  docker network create keel-soak
  docker run -d --name keel-soak-pg --network keel-soak \
    -e POSTGRES_HOST_AUTH_METHOD=trust postgres:16-alpine
  docker run -d --name keel-soak-client --network keel-soak python:3.12-slim sleep 7200
  git archive HEAD | docker exec -i keel-soak-client sh -c 'mkdir /work && tar x -C /work'
  docker exec -w /work keel-soak-client pip install -q -e '.[postgres,serve,dev]'
  docker exec -w /work -e KEEL_TEST_SOAK=1 \
    -e KEEL_TEST_POSTGRES=postgresql://postgres@keel-soak-pg:5432/postgres \
    keel-soak-client python -m pytest -m soak tests/soak
  docker rm -f -v keel-soak-client keel-soak-pg && docker network rm keel-soak
  ```
  To run the upgrade tests there too, add the `openai` extra: ten of them need it.

### 4. Build the files and check them

The release workflow does this again from the tag. Do it here first.

```bash
rm -rf dist
.venv/bin/python -m build
.venv/bin/pip install twine
.venv/bin/twine check --strict dist/*
KEEL_TEST_PACKAGING=1 KEEL_TEST_DIST="$PWD/dist" .venv/bin/pytest -m packaging tests/packaging/test_packaging.py
```

`twine check` must print `PASSED` for both files; with `KEEL_TEST_DIST` set the
packaging tests install them. `unzip -l` the wheel and `tar -tzf` the sdist: the wheel
holds `keel/` with `py.typed` and the license, the sdist `src/keel`, `PACKAGE.md`,
`pyproject.toml`, `LICENSE`, `.gitignore` and `PKG-INFO`. Neither holds tests,
examples, the docs site, a `.env` file or a database file.

### 5. Build the docs site

```bash
cd website && npm ci && npm run build
```

### 6. Search for names that must stay private

A name that must not be public must not be in the release. Do not write the
name in a file, a commit message or a pull request while you check. Put it in
a shell variable for the session only:

```bash
read -r -s NAME        # type the name; nothing is echoed or saved in history
git grep -n -i -- "$NAME"                              # tracked files
git log --all --oneline -i --grep="$NAME"              # commit messages
git log --all --oneline -i -S"$NAME"                   # file contents, all history
git branch -a --list "*$NAME*" -i                      # branch names
unset NAME
```

Every command must print nothing. Step 8 checks the pull request itself.

Scan the release commit for secrets too. Test fixtures build fake keys from
pieces, so a hit is a real finding until shown otherwise:

```bash
gitleaks git --log-opts="-1" .        # or: gitleaks dir .
```

## Owner, by hand

These need the owner's GitHub and PyPI accounts. Do them in this order. Stop
at the first one that fails.

### 7. CI is green on the release commit

The release commit changes the version, code and pages, so it has a `ci` run
(all four jobs: `lint`, `postgres`, the three `test` versions and `adapters`), and a
`lowest`, an `upgrade`, a `pages` and a `docs` run. All five must be green
before it is tagged. The release workflow checks this again. If Actions cannot
run at all, no tag can publish: verify everything locally (step 3), say so in
the pull request, and upload by hand (step 11, item 3). Do not rebase a green
pull request to "refresh" it: a rebase runs everything again.

### 8. Read the pull request as a stranger

A pull request cannot be deleted. Its title, text, comments and branch name stay
public after the merge, and so does the edit history. Look for private names, local
paths, tokens and links that only you can open, in the pull request and in the
release notes you are about to publish.

### 9. Make the repository public and turn on the docs site

One time, done (items 1 to 4). After
each push that changes the site, do items 5 and 6.

1. Check that the account name in `pyproject.toml` `[project.urls]`, `PACKAGE.md`,
   `README.md`, `SECURITY.md` and the site is the one that holds the public repository
   (`git grep -n "github.com/\|github.io"`).
2. Make the repository public.
3. Settings, Code security: enable **Private vulnerability reporting**.
   `SECURITY.md` sends reports there.
4. Settings, Pages: set the source to "GitHub Actions".
5. Run the `docs` workflow on `main` (it has a manual trigger).
6. Open each of these and check that it loads:
   - the `Documentation` URL in `pyproject.toml`;
   - every link in `PACKAGE.md`;
   - the `Homepage`, `Issues` and `Changelog` URLs in `pyproject.toml`.
7. Set the repository description, the homepage (the docs URL) and topics.

Do this before the upload in step 11. PyPI shows these links, and the long
description of an uploaded version cannot be changed.

### 10. Set up trusted publishing and take the name

The release workflow publishes with PyPI trusted publishing: PyPI trusts one
repository, one workflow file and one environment, and GitHub gives the job
a short-lived token. No PyPI token is stored in GitHub.

One time, done: the name is taken and the publisher is registered (items 1 to
3). Before a tag, check that items 4 and 5 still hold.

1. Before the first upload, check the name is still free:
   `https://pypi.org/pypi/keel-runtime/json` must answer `404`.
2. TestPyPI first. Upload the files from step 4 by hand and install from
   there in a fresh virtual environment. This also proves PyPI accepts the
   metadata (hatchling writes metadata version 2.5):

   ```bash
   twine upload --repository testpypi dist/*
   python -m venv /tmp/keel-try && /tmp/keel-try/bin/pip install \
     --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ keel-runtime
   /tmp/keel-try/bin/keel --version
   ```

3. On PyPI, with an account that has two-factor authentication, open
   **Your account, Publishing** and add a pending publisher:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `keel-runtime` |
   | Owner | the account that holds the public repository |
   | Repository name | `keel` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   A pending publisher does not hold the name. The first successful upload
   does: until then anyone can register `keel-runtime`. Do steps 11.1 to
   11.3 soon after this one.
4. In the GitHub repository, Settings, Environments: create an environment
   named `pypi`, and under **Deployment branches and tags** allow only tags
   matching `v*`. It has no required reviewer, so the `publish` job does not
   wait for anyone. To have a person approve each upload, add one under
   **Required reviewers**, and say so here and in `release.yml`. To see the limit:

   ```bash
   gh api repos/hwennnn/keel/environments/pypi --jq .deployment_branch_policy
   ```

   `null` means every branch and tag may use the environment: set the limit
   before the next tag.
5. Settings, Secrets and variables, Actions, Variables: add the repository
   variable `PYPI_PUBLISH` with the value `true`. Without it the `publish`
   job is skipped.

Step 5 comes last: an environment GitHub creates by itself allows every
branch and tag.

### 11. Tag and check

1. Merge the release commit. Wait for its runs to go green (step 7). This is
   the last check a person makes: the tag in item 2 publishes.
2. Tag that commit and push the tag, on the day the changelog names:

   ```bash
   git tag -a vX.Y.Z -m "keel-runtime X.Y.Z" <commit>
   git push origin vX.Y.Z
   ```

   When the `checks` job stops the release, nothing was uploaded and the tag
   can stay. If a run was red, rerun it (`gh run rerun <run id> --failed`). If
   one is missing, start it on the tag:

   ```bash
   gh workflow run upgrade.yml --ref vX.Y.Z      # or ci.yml, lowest.yml
   ```

   Once it is green, choose "Re-run failed jobs" on the `release` run. If the
   version, the changelog or the code was wrong, delete the tag
   (`git push --delete origin vX.Y.Z`), fix it on `main` and tag the new commit.

3. The `release` workflow then builds the sdist and the wheel, runs
   `twine check --strict` and the packaging tests on them, and keeps them
   as the run's `dist` artifact. Its `publish` job then uploads the same
   files to PyPI, without waiting for anyone. Watch the run to its end.

   Without trusted publishing, build from the tag in a clean checkout and
   upload by hand instead:

   ```bash
   git switch --detach vX.Y.Z
   rm -rf dist && python -m build && twine check --strict dist/*
   twine upload dist/*
   ```

4. Check what a user gets. In a fresh virtual environment:

   ```bash
   python -m venv /tmp/keel-check
   /tmp/keel-check/bin/pip install keel-runtime
   /tmp/keel-check/bin/keel --version          # prints: keel X.Y.Z
   /tmp/keel-check/bin/python program.py       # the program in PACKAGE.md
   /tmp/keel-check/bin/pip install "keel-runtime[postgres,temporal]"
   ```

   The program must print what PACKAGE.md shows.

5. Create the GitHub release for `vX.Y.Z`. Paste the CHANGELOG entry as
   its notes.

6. Add `X.Y.Z` to `RELEASED` in `tests/upgrade/test_store_upgrade.py` and to the
   versions in `.github/workflows/upgrade.yml`, in the next pull request, so every
   later version is tested on the stores it wrote.

A version on PyPI cannot be uploaded again. If item 4 finds a fault, fix it
and release the next patch.
