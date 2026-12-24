# Releasing

How to cut a release of `keel-runtime`. The steps are in order. The first part
is one pull request that anyone can prepare. The second part needs the owner's
accounts. The upload itself is done by `.github/workflows/release.yml` when a
version tag is pushed. Nobody is asked in between: pushing the tag is the
decision to publish.

The one-time setup is done: the repository is public, GitHub Pages is on, the
name `keel-runtime` is ours on PyPI and its trusted publisher is registered.
Those steps are marked "one time"; they stay here for a move or a new package.
A normal release is steps 1 to 7 and step 12. `X.Y.Z` below is the version
being released.

The distribution name is `keel-runtime` (`keel` is taken on PyPI); the import
package and the command are `keel`.

**The release workflow publishes only when asked.** Its `publish` job is
skipped unless the repository variable `PYPI_PUBLISH` is `true`. Without the
variable a pushed tag only builds and checks the files. With it, the files
are uploaded as soon as they pass: the `pypi` environment has no required
reviewer (step 11), so no person approves the upload.

## Before the tag

One pull request, the release commit. Keep it a draft until every step below
is done, then mark it ready once.

### 1. Check the version, the date and the install lines

Check each row:

| File | What it must say |
| --- | --- |
| `CHANGELOG.md`, the first heading | `## X.Y.Z - YYYY-MM-DD`, the tag date |
| `pyproject.toml` and `src/keel/__init__.py` | the version; the packaging test compares the two, and holds the version itself too |
| `README.md` and `PACKAGE.md`, the intro and "Status and limits"; `website/content/docs/index.mdx`, `getting-started/quickstart.mdx`, `why-keel.mdx` and `project/index.mdx` | the version and how mature Keel is |
| `SECURITY.md`, "Supported versions" | the newest minor |
| `PACKAGE.md` and `README.md`, "Install" | `pip install keel-runtime`, and `pip install "keel-runtime[serve]"` for an extra |
| `README.md`, the badges | CI, `img.shields.io/pypi/v/keel-runtime`, `/pypi/pyversions/keel-runtime` and `/github/license/hwennnn/keel` |
| `website/app/(home)/page.tsx`, `installCommand` | `pip install keel-runtime` |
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
- every breaking change is under "Changed", with what to do;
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

A name that must not be public, such as a customer's or a partner's, must
not be in the release. Do not write the name in a file, a commit message or
a pull request while you check. Put it in a shell variable for the session
only:

```bash
read -r -s NAME        # type the name; nothing is echoed or saved in history
git grep -n -i -- "$NAME"                              # tracked files
git log --all --oneline -i --grep="$NAME"              # commit messages
git log --all --oneline -i -S"$NAME"                   # file contents, all history
git branch -a --list "*$NAME*" -i                      # branch names
unset NAME
```

Every command must print nothing. The owner checks issues, pull requests
and their comments in step 8.

Scan the release commit for secrets too. Test fixtures build fake keys from
pieces, so a hit is a real finding until shown otherwise:

```bash
gitleaks git --log-opts="-1" .        # or: gitleaks dir .
```

## Owner, by hand

These need the owner's GitHub and PyPI accounts. Do them in this order. Stop
at the first one that fails.

### 7. CI is green on the release commit

The release commit needs one green `ci` run (all three jobs: `lint`, the four
`test` versions and `adapters`) and one green `docs` run before it is
tagged. If Actions cannot run, for example because of a billing block on a
private repository, merge on full local verification (step 3) and say so in
the pull request. Do not rebase a green pull request to "refresh" it: a
rebase runs everything again.

### 8. Remove private names from GitHub

One time, done. This step is for a repository that is still private. Do it before the repository is made public. A public
repository shows its whole history, its issues and its pull requests.

1. Issues. Search the issue titles, bodies and comments, open and closed,
   for the name. Delete each issue that has it. An edit is
   not enough: the edit history stays visible to anyone who can read the
   issue.
2. Pull requests. Search titles, bodies, comments and review comments the
   same way. A pull request cannot be deleted, and its head branch name
   stays on its page after the branch is gone. Only GitHub support can
   remove one.
3. Branches. Delete every remote and local branch whose name has the name
   in it.
4. History. Run the commands in step 6 again on a fresh clone. If a commit
   message on `main` has the name, choose one of these:
   - rewrite `main` from that commit on. This is a force-push, and every
     open branch has to be rebased onto the new history;
   - publish from a new repository with the history squashed. This also
     settles the pull request and issue pages, because they do not come
     along.

### 9. Tidy the repository

One time, done.

A new public repository started from one squashed commit has nothing to tidy: keep
the old one private and skip this step. Otherwise close the open pull requests that
are not Keel work, and delete merged and stale branches.

### 10. Make the repository public and turn on the docs site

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

Do this before the upload in step 12. PyPI shows these links, and the long
description of an uploaded version cannot be changed.

### 11. Set up trusted publishing and take the name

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
   does: until then anyone can register `keel-runtime`. Do steps 12.1 to
   12.3 soon after this one.
4. In the GitHub repository, Settings, Environments: create an environment
   named `pypi`, and under **Deployment branches and tags** allow only tags
   matching `v*`. It has no required reviewer, so the `publish` job does not
   wait for anyone. To have a person approve each upload, add one under
   **Required reviewers**, and say so here and in `release.yml`.
5. Settings, Secrets and variables, Actions, Variables: add the repository
   variable `PYPI_PUBLISH` with the value `true`. Without it the `publish`
   job is skipped.

Step 5 comes last: an environment GitHub creates by itself allows every
branch and tag.

### 12. Tag and check

1. Merge the release commit. Wait for its `ci` and `docs` runs to go
   green. This is the last check a person makes: the tag in item 2 publishes.
2. Tag that commit and push the tag. The tag must be `v` and the version
   in `pyproject.toml`, or the workflow stops:

   ```bash
   git tag -a vX.Y.Z -m "keel-runtime X.Y.Z" <commit>
   git push origin vX.Y.Z
   ```

3. The `release` workflow builds the sdist and the wheel, runs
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

6. Add `X.Y.Z` to `RELEASED` in `tests/upgrade/test_store_upgrade.py`, in the
   next pull request, so every later version is tested on the stores it wrote.

A version on PyPI cannot be uploaded again. If item 4 finds a fault, fix it
and release the next patch.
