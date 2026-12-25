## Why

<!-- The problem, in a sentence or two. Link the issue if there is one. -->

## What changed

<!-- The behaviour that is different now. -->

## How the test proves it

<!-- The test name, and what it checks. A bug fix starts with a test that fails on main. -->

## Verification

- [ ] `python scripts/run_tests.py --all` passes
- [ ] `ruff check .` passes
- [ ] `ruff format --check .` passes
- [ ] No test calls the network or uses a real API key
- [ ] Docs changed in the same pull request, if a page describes this behaviour
- [ ] `bash scripts/gate.sh`, if the change touches the store, the ledger, or packaging

<!-- Paste what the commands printed, such as the pytest summary line. -->
