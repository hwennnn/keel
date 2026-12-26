"""Runs under an agent SDK that a released Keel started go on in this checkout, and what going
back does. Until 0.4.2 a turn's request hash left out the output type and ``tool_choice``.

The agent SDKs are the ones installed here; without them this skips.
"""

import json
import sys
from pathlib import Path

import pytest
from tests.agent_sdks import SDKS
from tests.support import store_case
from tests.upgrade.test_store_upgrade import CHECKOUT, Keel, _env, _needs_pypi
from tests.upgrade.test_store_upgrade import released as released

_SCRIPT = Path(__file__).resolve().parents[1] / "agent_sdks.py"
_PACKAGES = {"pydantic_ai": "pydantic_ai", "langgraph": "langchain", "openai_agents": "agents"}
_SDK = pytest.mark.parametrize("sdk", SDKS)
_VERSIONS = pytest.mark.parametrize("version", ["0.2.0", "0.3.0", "0.4.0", "0.4.1", "0.4.2"])


@pytest.fixture
def older(released, version: str, tmp_path: Path) -> Keel:
    """That version's code, run by this interpreter, which has the agent SDKs."""

    found = released(version).run("-c", "import keel; print(keel.__path__[0])").stdout.strip()
    (tmp_path / version).mkdir()
    (tmp_path / version / "keel").symlink_to(found)
    return Keel(Path(sys.executable), _env(PYTHONPATH=str(tmp_path / version)))


def _ask(keel: Keel, sdk: str, case: tuple[str, str], *kinds: str) -> dict:
    ran = keel.run(_SCRIPT, sdk, *case, ",".join(kinds))
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout.splitlines()[-1])


@_needs_pypi
@_SDK
@_VERSIONS
def test_a_run_killed_between_two_turns_goes_on_and_pays_for_no_turn_twice(
    older: Keel, tmp_path: Path, backend: str, sdk: str
) -> None:
    pytest.importorskip(_PACKAGES[sdk])
    case, whole = (store_case(tmp_path, backend, name) for name in ("killed", "whole"))
    killing = older._replace(env={**older.env, "AGENT_SDKS_KILL": "1"})
    assert killing.run(_SCRIPT, sdk, *case, "trip").returncode == 9
    found = _ask(CHECKOUT, sdk, case, "trip")
    assert (found["sent"], found["replies"]) == (1, [{"city": "Oslo"}])
    assert found["charged_usd"] == _ask(older, sdk, whole, "trip")["charged_usd"]
    assert _ask(CHECKOUT, sdk, case, "trip") == {**found, "sent": 0}


@_needs_pypi
@_SDK
@_VERSIONS
def test_a_stored_turn_replays_and_a_question_that_shared_it_is_asked_once(
    older: Keel, tmp_path: Path, version: str, backend: str, sdk: str
) -> None:
    pytest.importorskip(_PACKAGES[sdk])
    for kind in ("text", "none", "city"):
        case = store_case(tmp_path, backend, kind)
        old = _ask(older, sdk, case, kind)
        assert (old["keel"], old["sent"]) == (version, 1)
        new = _ask(CHECKOUT, sdk, case, kind)
        assert {**new, "keel": version, "sent": 1} == old and new["sent"] == 0
        # The older version gave this one the reply above.
        first = _ask(CHECKOUT, sdk, case, kind, "age")
        assert (first["sent"], first["replies"]) == (1, [*old["replies"], {"age": 7}])
        assert _ask(CHECKOUT, sdk, case, kind, "age") == {**first, "sent": 0}
    # Two questions at one place in the run: the second is stored beside the first.
    case = store_case(tmp_path, backend, "both")
    old = _ask(older, sdk, case, "city", "other")
    assert old["sent"] == 2
    for kinds in (("city", "other"), ("other", "city")):
        new = _ask(CHECKOUT, sdk, case, *kinds)
        assert (new["sent"], new["charged_usd"]) == (0, old["charged_usd"])


@_needs_pypi
@_SDK
@_VERSIONS
def test_going_back_replays_a_plain_turn_and_does_not_find_a_typed_one(
    older: Keel, tmp_path: Path, backend: str, sdk: str
) -> None:
    """The older version does not know a typed turn's hash: it refuses the first at its place, and
    asks one stored beside it again. The compatibility page says so."""

    pytest.importorskip(_PACKAGES[sdk])
    plain = store_case(tmp_path, backend, "plain")
    _ask(CHECKOUT, sdk, plain, "text")
    assert _ask(older, sdk, plain, "text")["sent"] == 0
    typed = store_case(tmp_path, backend, "typed")
    made = _ask(CHECKOUT, sdk, typed, "city")
    refused = {"raised": "StepMismatch", "charged_usd": made["charged_usd"]}
    assert _ask(older, sdk, typed, "city") == refused
    assert _ask(CHECKOUT, sdk, typed, "city") == {**made, "sent": 0}
    beside = store_case(tmp_path, backend, "beside")
    made = _ask(CHECKOUT, sdk, beside, "text", "other")
    back = _ask(older, sdk, beside, "text", "other")
    assert (back["sent"], back["replies"]) == (1, made["replies"])
    assert back["charged_usd"] == pytest.approx(made["charged_usd"] * 1.5)
