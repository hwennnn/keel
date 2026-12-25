"""Stores 0.2.0 to 0.4.0 wrote for calls whose arguments hide something: those versions hashed
and showed only what the arguments' types write out."""

import json
from pathlib import Path

import pytest
from tests.upgrade.test_store_upgrade import CHECKOUT, Keel, _needs_pypi
from tests.upgrade.test_store_upgrade import released as released

from keel.runtime.covered import HIDDEN

_SCRIPT = Path(__file__).with_name("hidden_fields.py")
_SHOWN_BEFORE = {"pay": {"to": "bob"}}


def _does(keel: Keel, mode: str, store: Path, amount: int = 1) -> object:
    ran = keel.run(_SCRIPT, mode, store, amount)
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout)


@_needs_pypi
@pytest.mark.parametrize("version", ["0.2.0", "0.3.0", "0.4.0"])
def test_what_an_older_version_finished_replays_and_what_it_only_asked_is_asked_again(
    released, tmp_path: Path, version: str
) -> None:
    old = released(version)

    finished = tmp_path / "finished.sqlite"
    assert _does(old, "finish", finished) == [1]
    assert _does(CHECKOUT, "finish", finished) == []

    # Approved or still waiting there: the approver never saw the amount, so nothing runs on it.
    for name in ("waiting", "approved"):
        store = tmp_path / f"{name}.sqlite"
        assert _does(old, "ask", store) == "RunSuspended"
        if name == "approved":
            assert _does(old, "approve", store)["order"]["fields"] == _SHOWN_BEFORE
        assert _does(CHECKOUT, "ask", store) == "RunSuspended"
        fields = _does(CHECKOUT, "approve", store)["order"]["fields"]
        assert fields["pay"]["fields"] == {"to": "bob", "amount": HIDDEN}
        assert fields["pin"] == HIDDEN
        assert _does(CHECKOUT, "ask", store, 9999) == "ApprovedForOtherArguments"
        assert _does(CHECKOUT, "ask", store) == [1]

    # An approved call that finished there replays here, without asking anybody.
    done = tmp_path / "done.sqlite"
    assert _does(old, "ask", done) == "RunSuspended"
    _does(old, "approve", done)
    assert _does(old, "ask", done) == [1]
    assert _does(CHECKOUT, "ask", done) == []
