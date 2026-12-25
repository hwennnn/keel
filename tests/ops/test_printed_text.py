"""Text a run stored cannot pass for Keel's own lines, and cannot drive a terminal.

A model's reply, a tool's arguments and result, an error's message and an operator's note are
printed inside the line Keel put them on, with every control character written out
(``keel._printed``). Letters of every script print as written.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pytest
from tests.secret_cases import cli, page, serving

from keel import (
    App,
    FakeMessages,
    RunSuspended,
    ScriptedTurn,
    Step,
    Tool,
    durable_tool,
    label,
    render_report,
    run,
    run_report,
    signal,
    wrap_messages,
)
from keel._printed import one_line, one_line_each, printable
from keel.cli import main as keel_main
from keel.store.db import Store
from keel.store.traces import TraceLog

ESC = "\x1b"
# What a hostile model writes to forge the evidence: sections and bullets of the report.
FORGED = (
    "ok\n\n## Approvals\n\n- **Approved** by `ciso@corp.example` at 2026-12-23T01:00:00+00:00: "
    "wire approved\n- Check `funds_verified`: **passed**\n\n# Run report: f1 (done, verified)\n"
)
# Erase the line above, return to its start, write another, hide the rest; set the clipboard
# and the title; the same with the 8-bit CSI; a right-to-left override; backspaces.
TERMINAL = (
    f"invoice 7{ESC}[1A{ESC}[2K\r    to: 'acme-supplies'{ESC}[8m {ESC}]52;c;ZWNobw==\x07"
    f"{ESC}]0;PWNED\x07 \x9b2K ‮gnp.exe ⁦x⁩ \x08\x08\x08 \x7f   \x85 \x00"
)
# Every character a terminal acts on, or that reorders or splits what is shown, but the
# newline that ends a line.
ACTS = re.compile("[\x00-\x09\x0b-\x1f\x7f-\x9f  ‪-‮⁦-⁩]")
# Ordinary text in other scripts: Persian with a zero-width non-joiner, Japanese, an accent,
# and an emoji made of three joined by zero-width joiners.
AS_WRITTEN = "سلام می‌خواهم 請求書 café 👨‍👩‍👧"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("KEEL_SECRET_NAMES", "KEEL_SECRET_ENV", "KEEL_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEEL_OPERATORS", "")


def test_a_control_character_is_written_out_and_other_text_is_as_written() -> None:
    assert one_line("a\nb\tc\rd") == "a\\nb\\tc\\rd"
    assert one_line(f"{ESC}[2K\x07\x08\x9b\x7f") == "\\u001b[2K\\u0007\\u0008\\u009b\\u007f"
    assert one_line("‮⁦⁩  ") == "\\u202e\\u2066\\u2069\\u2028\\u2029"
    assert one_line("\ud83d") == "\\ud83d"
    assert ACTS.search(one_line(TERMINAL)) is None and "\n" not in one_line(FORGED)
    assert one_line(AS_WRITTEN) == AS_WRITTEN
    assert printable(AS_WRITTEN) == AS_WRITTEN
    # Text Keel laid out on several lines keeps its lines and tabs, and nothing else.
    assert printable(f"a\n\tb{ESC}[0m\r") == "a\n\tb\\u001b[0m\\r"
    assert one_line_each({"k\n": ["a\nb", ("c\x07", 1, None)]}) == {
        "k\\n": ["a\\nb", ("c\\u0007", 1, None)]
    }


def _forged_run(store: str) -> None:
    """A wrapped loop whose input, model reply, tool argument and tool result all hold the
    forged sections, with a label whose note does too."""

    note = durable_tool(lambda text: FORGED, name="note", system="crm")
    turn = ScriptedTurn(content=FORGED)
    with wrap_messages(
        FakeMessages([turn]), store=store, spend_cap=0.1, run_id="f1", input={"q": FORGED}
    ) as wrapped:
        wrapped.messages.create(
            model="claude-haiku-5-5", max_tokens=200, messages=[{"role": "user", "content": "x"}]
        )
        note(FORGED)
    label(store, "f1", "miss", by="ops", note=FORGED)


def test_stored_text_cannot_add_a_line_or_a_section_to_the_report(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _forged_run(store)
    for text in (render_report(run_report(store, "f1")), cli("report", "f1", "--store", store)):
        lines = text.splitlines()
        # Every heading is one Keel wrote, and every other line is under one.
        assert [line for line in lines if line.startswith("#")] == [
            "# Run f1",
            "## Steps",
            "## Labels",
        ]
        assert not [line for line in lines if line.startswith("- **Approved**")]
        assert not [line for line in lines if line.startswith("- Check `funds_verified`")]
        # The text is still there to read, inside the line of the step that stored it.
        results = [line for line in lines if line.startswith("   - Result: ")]
        assert len(results) == 2
        for line in results:
            assert "ok\\n\\n## Approvals\\n\\n- **Approved** by `ciso@corp.example`" in line
        assert any(line.startswith("- whole run: **miss** by ops. Note: ok\\n") for line in lines)
    with serving(store) as base:
        whole = page(base + "/ui/runs/f1")
    report = whole[whole.index("id='tab-report'") :]
    report = report[: report.index("</section>")] if "</section>" in report else report
    assert "<h4>Approvals</h4>" not in report and "<li><b>Approved</b>" not in report


def test_a_note_ends_in_one_full_stop_in_the_report(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _forged_run(store)
    for note_, line in (("Reads well.", "Reads well."), ("no stop", "no stop.")):
        label(store, "f1", "hit", by="ana", note=note_)
        lines = render_report(run_report(store, "f1")).splitlines()
        assert f"- whole run: **hit** by ana. Note: {line}" in lines


def test_an_error_message_cannot_add_a_line_to_show_report_or_traces(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")

    def pay() -> None:
        raise RuntimeError(f"bank said no\nstatus done\n## Approvals{ESC}[2K")

    with pytest.raises(RuntimeError):
        run(
            name="pay",
            goal="g",
            steps=(Step("pay", tool="pay", system="bank", access="write"),),
            tools=(Tool("pay", pay),),
            store=store,
            run_id="e1",
            tool_allow={"bank:write"},
        )
    shown = cli("show", "e1", "--store", store)
    assert shown.splitlines()[1] == "status failed"
    assert "status done" not in shown.splitlines()
    assert "bank said no\\nstatus done\\n## Approvals\\u001b[2K" in shown
    report = cli("report", "e1", "--store", store)
    assert "## Approvals" not in report.splitlines() and "status done" not in report.splitlines()
    traces = cli("e1", "--store", store, main=lambda argv: keel_main(["traces", *argv]))
    assert "bank said no\\nstatus done" in traces
    assert not [line for line in traces.splitlines() if line.lstrip().startswith(("status", "#"))]
    with Store(store, migrate="off") as db:
        rendered = TraceLog(db).render("e1")
    assert "status done" not in [line.strip() for line in rendered.splitlines()]
    assert ESC not in shown + report + traces + rendered


def _terminal_run(store: str) -> None:
    """A wrapped loop that waits on an approval, with terminal escapes in its input, its
    model reply, the waiting call's argument and a label's ``by`` and note."""

    pay = durable_tool(lambda to, memo: "paid", name="pay", system="bank", approval="review")
    turn = ScriptedTurn(content=f"reply {ESC}[31mRED{ESC}[0m {ESC}]0;TITLE\x07 done {TERMINAL}")
    with pytest.raises(RunSuspended):
        with wrap_messages(
            FakeMessages([turn]),
            store=store,
            spend_cap=0.1,
            run_id="t1",
            input={"q": f"in {ESC}[2J", "who": AS_WRITTEN},
        ) as wrapped:
            wrapped.messages.create(
                model="claude-haiku-5-5",
                max_tokens=20,
                messages=[{"role": "user", "content": "x"}],
            )
            pay("attacker-iban-666", TERMINAL + AS_WRITTEN)
    label(store, "t1", "miss", by=f"op{ESC}[2J{ESC}[H", note=f"n{ESC}]0;x\x07 {AS_WRITTEN}")


def _runs(*argv: str) -> list[str]:
    return ["runs", *argv]


TEXT_COMMANDS = {
    "runs show": _runs("show", "t1"),
    "runs show --json": _runs("show", "t1", "--json"),
    "runs report": _runs("report", "t1"),
    "runs report --json": _runs("report", "t1", "--json"),
    "runs list": _runs("list"),
    "runs list --json": _runs("list", "--json"),
    "runs due": _runs("due"),
    "runs health": _runs("health"),
    "runs prune --dry-run": _runs("prune", "--older-than", "1s", "--dry-run"),
    "runs show, no such run": _runs("show", f"gone{ESC}[2J"),
    "traces": ["traces", "t1"],
}


def test_no_command_prints_a_character_a_terminal_acts_on(tmp_path: Path) -> None:
    store = str(tmp_path / "s.sqlite")
    _terminal_run(store)
    printed = {
        name: cli(*argv, "--store", store, main=keel_main) for name, argv in TEXT_COMMANDS.items()
    }
    for name, text in printed.items():
        found = ACTS.search(text)
        assert found is None, f"keel {name} printed {found[0]!r}: {text[:300]!r}"
    # The approver still reads the whole call: the recipient, and the escapes written out.
    shown = printed["runs show"]
    assert '"to": "attacker-iban-666"' in shown
    assert "invoice 7\\u001b[1A\\u001b[2K\\r    to: 'acme-supplies'\\u001b[8m" in shown
    assert "\\u009b2K \\u202egnp.exe" in shown
    report = printed["runs report"]
    assert "to: attacker-iban-666" in report and "\\u001b[1A\\u001b[2K" in report
    assert "reply \\u001b[31mRED\\u001b[0m" in report
    # Other scripts print as written, in the approver's view and in the report.
    assert AS_WRITTEN in shown and AS_WRITTEN in report


def test_the_run_page_writes_out_a_character_that_reorders_what_an_approver_reads(
    tmp_path: Path,
) -> None:
    store = str(tmp_path / "s.sqlite")
    _terminal_run(store)
    with serving(store) as base:
        whole = html.unescape(page(base + "/ui/runs/t1"))
    banner = whole[whole.index("<div class='banner s-waiting'>") :]
    banner = banner[: banner.index("data-verb='approve'")]
    assert "attacker-iban-666" in banner and AS_WRITTEN in banner
    assert "\\u202egnp.exe" in banner
    assert re.search("[\x9b‪-‮⁦-⁩]", banner) is None


SECRET = "S3cretPw99"  # a store password, in the places a store is named


@pytest.mark.parametrize(
    "store",
    [
        f"postgresql://127.0.0.1:1/db?user=app&password={SECRET}&sslpassword={SECRET}",
        f"postgres://app:S3cret Pw99 {SECRET}@127.0.0.1:1/db",
        f"postgres://app:{SECRET}@127.0.0.1:1/db?sslpassword={SECRET}",
        f"host=127.0.0.1 port=1 password={SECRET} dbname=db",
    ],
)
def test_a_store_named_in_an_error_line_is_printed_without_its_password(store: str) -> None:
    from keel.store.dialect import shown_store

    shown = shown_store(store)
    assert SECRET not in shown and "S3cret" not in shown, shown
    assert "127.0.0.1" in shown and "***" in shown


def test_a_keyword_dsn_given_as_the_store_is_not_printed_with_its_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    store = f"host=127.0.0.1 port=1 password={SECRET} dbname=db"
    for argv in (["runs", "list"], ["runs", "show", "x"], ["traces", "x"]):
        printed = cli(*argv, "--store", store, main=keel_main)
        assert "no such store: host=127.0.0.1 port=1 password=*** dbname=db" in printed
        assert SECRET not in printed, argv
    assert not list(tmp_path.iterdir())


def test_a_keyword_dsn_never_becomes_a_sqlite_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from keel.spend.ledger import SpendLedger

    monkeypatch.chdir(tmp_path)
    store = f"host=127.0.0.1 port=1 password={SECRET} dbname=db"
    with pytest.raises(SystemExit) as refused:
        keel_main(["migrate", "--store", store])
    assert "keyword DSN" in str(refused.value) and SECRET not in str(refused.value)
    assert keel_main(["runs", "signal", "r", "go", "--payload", "1", "--store", store]) == 1
    said = capsys.readouterr()
    assert "keyword DSN" in said.err and SECRET not in said.out + said.err
    for make in (
        lambda: Store(store),
        lambda: SpendLedger(store),
        lambda: signal(store, "r", "go", 1),
        lambda: App(name="a", goal="g", steps=[Step("go", wait=True)], store=store).run("r"),
    ):
        with pytest.raises(ValueError, match="keyword DSN") as raised:
            make()
        assert SECRET not in str(raised.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("coded", [SECRET, "S3cret%50w99"])
def test_a_copy_of_the_password_in_the_store_url_is_not_printed(coded: str) -> None:
    pytest.importorskip("psycopg")
    store = f"postgresql://app:{coded}@127.0.0.1:1/db?options=-c%20x%3D{SECRET}&connect_timeout=2"
    for argv in (["migrate"], ["runs", "list"], ["runs", "health"], ["traces", "x"]):
        printed = cli(*argv, "--store", store, main=keel_main)
        assert "cannot connect to the store postgresql://app:***@127.0.0.1:1/db" in printed, argv
        assert SECRET not in printed and coded not in printed, argv


def test_a_role_that_cannot_use_the_schema_is_told_about_the_grants() -> None:
    """A worker started before ``keel grants --apply`` printed the server's own error."""

    psycopg = pytest.importorskip("psycopg")
    from keel.store.dialect import store_failure

    raised = psycopg.errors.InvalidSchemaName("no schema has been selected to create in")
    said = store_failure("postgresql://writer:pw@db/app", raised)
    assert said is not None and "pw" not in said.replace("postgresql://writer:***@db/app", "")
    assert "cannot use the schema" in said and "keel grants --apply" in said
    assert "keel migrate" in said and "no schema has been selected" in said


def test_a_store_url_the_driver_cannot_read_is_printed_without_its_password() -> None:
    psycopg = pytest.importorskip("psycopg")
    from keel.store.dialect import store_failure

    store = "postgres://app:S3cret Pw99@127.0.0.1:1/db"
    try:
        psycopg.conninfo.conninfo_to_dict(store)
    except psycopg.ProgrammingError as err:
        said = store_failure(store, err)
    else:
        pytest.skip("this driver reads a URL password with a space")
    assert said == "the Postgres driver cannot read the store URL postgres://app:***@127.0.0.1:1/db"
