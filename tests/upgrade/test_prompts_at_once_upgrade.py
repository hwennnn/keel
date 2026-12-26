"""Runs that an older version started with two prompts at once, or with one after the other, and
whose process died. Those versions did not store which prompts were out."""

import json
import os
from pathlib import Path

import pytest
from tests.chaos_run import expire_leases
from tests.upgrade.test_store_upgrade import CHECKOUT, RELEASED, Keel, _needs_pypi
from tests.upgrade.test_store_upgrade import released as released

_SCRIPT = Path(__file__).with_name("prompts_at_once.py")
# 0.1.0 refuses a second prompt at one position, so it leaves no such store.
_FROM = pytest.mark.parametrize("version", [one for one in RELEASED if one != "0.1.0"])
_BOTH = {"ann": "to ann", "bob": "to bob"}


def _killed(keel: Keel, mode: str, store: Path) -> None:
    ran = keel.run(_SCRIPT, mode, store)
    assert ran.returncode == 9, ran.stderr
    expire_leases(os.fspath(store), "r")


def _asks(store: Path, prompts: str) -> tuple[list[str], dict[str, str]]:
    ran = CHECKOUT.run(_SCRIPT, prompts, store)
    assert ran.returncode == 0, ran.stderr
    found = json.loads(ran.stdout)
    return found["sent"], found["ended"]


@_needs_pypi
@_FROM
def test_two_prompts_at_once_go_on_only_where_they_can_be_told_apart(
    released, tmp_path: Path, version: str
) -> None:
    store = tmp_path / "s.sqlite"
    _killed(released(version), "kill", store)
    # ``ann`` may be ``bob`` with another text, and so may a changed ``bob``. Nothing is sent.
    for prompt in ("ann", "bob again"):
        assert _asks(store, prompt) == ([], {prompt: "StepMismatch"})
    # The stored reply goes to its own prompt, and then nothing is left to mix up.
    assert _asks(store, "bob,ann") == (["ann"], _BOTH)
    for prompts in ("ann,bob", "bob,ann"):
        assert _asks(store, prompts) == ([], _BOTH)


@_needs_pypi
@_FROM
def test_a_run_that_asks_one_prompt_at_a_time_goes_on_as_before(
    released, tmp_path: Path, version: str
) -> None:
    store = tmp_path / "s.sqlite"
    _killed(released(version), "queue", store)
    assert _asks(store, "ann,bob") == (["bob"], _BOTH)
    assert _asks(store, "ann,bob") == ([], _BOTH)
    assert _asks(store, "ann again") == ([], {"ann again": "StepMismatch"})
