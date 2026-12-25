"""The masking rules, frozen: every row of ``tests/data/masking_corpus.json`` is masked or shown
as it says, by each of the two maskers.

The approval view (``mask_for_approval``) hides only exact registered secrets and whole tokens
of a known credential format. Every other way out masks broadly (``mask_secrets``). A name row
(``name``, ``value``, ``broad``, ``approval``) is one field, ``masked`` or ``shown`` by each. An
input row (``input``, ``broad``, ``approval``) is a whole input, with what each masker ``hides``
and ``keeps``. A name row with a ``format`` is a known credential format, checked in every place
a key is written. A row with a ``why`` records a decision or a listed gap (SECURITY.md, "Known
masking gaps"); one with an ``accepted_change`` says why its expectations changed. A
credential-shaped value is stored in pieces (a list, or ``{"$join": [...]}``), joined here, so a
secret scanner does not take it for a real key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from keel.runtime import secret_names
from keel.runtime.secret_names import (
    KNOWN_FORMATS,
    known_formats,
    mask_for_approval,
    mask_secrets,
)

CORPUS = Path(__file__).parents[1] / "data" / "masking_corpus.json"
# "§" splits a made-up key in the file, so a secret scanner does not report it.
ROWS: list[dict[str, Any]] = json.loads(CORPUS.read_text(encoding="utf-8").replace("§", ""))
NAMED = [row for row in ROWS if "input" not in row]
INPUTS = [row for row in ROWS if "input" in row]
KNOWN = [row for row in NAMED if row.get("format")]
# The format found by reading text: masked broadly only, as the approval view reads no text.
BROAD_ONLY = {"url-password"}


@pytest.fixture(autouse=True)
def _no_user_words(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_SECRET_NAMES", raising=False)
    monkeypatch.delenv("KEEL_SECRET_ENV", raising=False)


def joined(value: Any) -> Any:
    """A corpus value with its split pieces joined."""

    if isinstance(value, dict):
        if set(value) == {"$join"}:
            return "".join(value["$join"])
        return {key: joined(item) for key, item in value.items()}
    if isinstance(value, list):
        return [joined(item) for item in value]
    return value


def _value(row: dict[str, Any]) -> str:
    value = row["value"]
    return "".join(value) if isinstance(value, list) else value


def _id(row: dict[str, Any]) -> str:
    return f"{row['broad']}/{row['approval']}:{row['name']}={_value(row)[:24]}"


def as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def appears(part: str, text: str) -> bool:
    """``part`` is in ``text`` as it is, or as a JSON string writes it."""

    return part in text or json.dumps(part, ensure_ascii=False)[1:-1] in text


def approval(value: Any) -> Any:
    """``value`` as the approval view shows it, with no secret registered."""

    return mask_for_approval(value, secrets=())


def test_the_corpus_is_large_and_covers_both_sides() -> None:
    assert len(NAMED) >= 250
    assert len(INPUTS) >= 400
    for purpose in ("broad", "approval"):
        assert {row[purpose] for row in NAMED} == {"masked", "shown"}, purpose
    assert len({(row["name"], _value(row)) for row in NAMED}) == len(NAMED)
    assert len({json.dumps(row["input"], sort_keys=True) for row in INPUTS}) == len(INPUTS)
    for row in INPUTS:
        for purpose in ("broad", "approval"):
            assert row[purpose]["hides"] or row[purpose]["keeps"], row["source"]


def test_broad_masking_hides_all_the_approval_view_hides() -> None:
    for row in NAMED:
        if row["approval"] == "masked":
            assert row["broad"] == "masked", row["source"]
    for row in INPUTS:
        broad = [json.dumps(item) for item in row["broad"]["hides"]]
        for item in row["approval"]["hides"]:
            assert json.dumps(item) in broad, row["source"]


@pytest.mark.parametrize("row", NAMED, ids=[_id(row) for row in NAMED])
def test_each_row_is_masked_or_shown_as_the_corpus_says(row: dict[str, Any]) -> None:
    name, value = row["name"], _value(row)
    # Broad: through the value's structure, and over the field as JSON text (a page).
    walked = mask_secrets({name: value})[name]
    rendered = mask_secrets(json.dumps({name: value}))
    shown_in_page = json.dumps(value)[1:-1] in rendered
    if row["broad"] == "masked":
        assert walked != value, f"mask_secrets showed it ({row['source']})"
        assert not shown_in_page, f"the page showed it ({row['source']}): {rendered[:200]}"
    else:
        assert walked == value, f"mask_secrets hid it ({row['source']}): {walked!r}"
        assert shown_in_page, f"the page hid it ({row['source']}): {rendered[:200]}"
    # The approval view: through the structure, and over the same field as JSON text.
    seen = approval({name: value})[name]
    seen_text = approval(json.dumps({name: value}))
    if row["approval"] == "masked":
        assert seen != value, f"mask_for_approval showed it ({row['source']})"
        assert json.dumps(value)[1:-1] not in seen_text, row["source"]
    else:
        assert seen == value, f"mask_for_approval hid it ({row['source']}): {seen!r}"
        assert seen_text == json.dumps({name: value}), row["source"]
    # Masking hides the credential and nothing after it.
    for kept in row.get("keeps", ()):
        assert kept in walked, f"mask_secrets hid {kept!r} ({row['source']}): {walked!r}"
        assert json.dumps(kept)[1:-1] in rendered, f"the page hid {kept!r}: {rendered[:300]}"
        if row["approval"] == "masked":
            assert kept in seen, f"mask_for_approval hid {kept!r} ({row['source']}): {seen!r}"


@pytest.mark.parametrize(
    "row", INPUTS, ids=[f"{at}:{row['source'][:48]}" for at, row in enumerate(INPUTS)]
)
def test_each_input_hides_and_keeps_what_the_corpus_says(row: dict[str, Any]) -> None:
    value = joined(row["input"])
    walked = as_text(mask_secrets(value))
    rendered = mask_secrets(as_text(value))
    for hidden in map(joined, row["broad"]["hides"]):
        assert not appears(hidden, walked), f"mask_secrets showed {hidden!r}: {walked[:300]}"
        assert not appears(hidden, rendered), f"the page showed {hidden!r}: {rendered[:300]}"
    for kept in map(joined, row["broad"]["keeps"]):
        assert appears(kept, walked), f"mask_secrets hid {kept!r}: {walked[:300]}"
        assert appears(kept, rendered), f"the page hid {kept!r}: {rendered[:300]}"
    seen = as_text(approval(value))
    seen_text = as_text(approval(as_text(value)))
    for hidden in map(joined, row["approval"]["hides"]):
        assert not appears(hidden, seen), f"mask_for_approval showed {hidden!r}: {seen[:300]}"
        assert not appears(hidden, seen_text), f"as text, showed {hidden!r}: {seen_text[:300]}"
    for kept in map(joined, row["approval"]["keeps"]):
        assert appears(kept, seen), f"mask_for_approval hid {kept!r}: {seen[:300]}"
        assert appears(kept, seen_text), f"as text, hid {kept!r}: {seen_text[:300]}"


def test_every_row_has_one_id() -> None:
    ids = [row["id"] for row in ROWS]
    assert len(set(ids)) == len(ids), "two rows have one id"


def test_every_masked_name_row_names_its_known_format() -> None:
    """With no secret registered, the approval view masks only known formats: each name row it
    masks names its ``format``, and a ``BROAD_ONLY`` format is shown by the approval view."""

    for row in NAMED:
        if row["approval"] == "masked":
            assert row.get("format") and row["format"] not in BROAD_ONLY, row["source"]
        if row.get("format"):
            wanted = "shown" if row["format"] in BROAD_ONLY else "masked"
            assert row["approval"] == wanted and row["broad"] == "masked", row["source"]
    formats = {row["format"] for row in KNOWN}
    for vendor in (
        "sk-<tag>-",
        "stripe-webhook",
        "slack",
        "tavily",
        "langsmith",
        "pinecone",
        "e2b",
        "digitalocean",
        "sentry",
        "supabase",
        "atlassian",
        "square",
        "postman",
        "newrelic",
        "doppler",
        "figma",
        "notion",
        "groq",
        "xai",
        "discord-bot",
        "telegram-bot",
        "azure-entra",
        "meta",
        "heroku",
        "1password",
        "pem-base64",
        "age",
        "grafana",
        "posthog",
        "dynatrace",
        "hubspot",
        "airtable",
        "mapbox",
        "planetscale",
        "neon",
        "elevenlabs",
        "brevo",
        "langfuse",
    ):
        assert vendor in formats, vendor


MASKING_PAGE = Path(__file__).parents[2] / "website/content/docs/reference/masking.mdx"
# The formats the maskers read outside ``KNOWN_FORMATS``.
OTHER_FORMATS = {"jwt", "pem", "url-password"}


def _security_formats() -> dict[str, str]:
    """The table of known formats on the site's masking.mdx page: each row's tag and vendors."""

    text = MASKING_PAGE.read_text(encoding="utf-8")
    start = text.index("{/* known-formats:start")
    end = text.index("{/* known-formats:end")
    rows: dict[str, str] = {}
    for line in text[start:end].splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0].startswith("`") and cells[0].endswith("`"):
            rows[cells[0].strip("`")] = cells[1]
    return rows


def test_every_format_the_masking_page_lists_has_a_corpus_case_and_the_detector_reads_it() -> None:
    table = _security_formats()
    corpus = {row["format"] for row in KNOWN}
    assert len(table) >= 50
    assert set(table) - corpus == set(), "a format in masking.mdx has no corpus case"
    assert corpus - set(table) == set(), "a corpus format is missing from masking.mdx"
    detector = {known.vendor for known in KNOWN_FORMATS} | OTHER_FORMATS
    assert detector == set(table), "masking.mdx and KNOWN_FORMATS differ"


# Where a known-format value is written in practice: under its own name, under a name that
# says nothing, in prose, at the start of a line inside JSON text (an escaped newline, tab or
# CRLF before it), after a percent-escape in a URL, in a ``repr``, after a quote or a bracket,
# and after a terminal colour code.
def _contexts(name: str, value: str) -> dict[str, Any]:
    return {
        "its name": {name: value},
        "a plain name": {"note": value},
        "prose": {"note": f"use {value} now"},
        "JSON text, after \\n": {"body": json.dumps({"content": "# token\n" + value})},
        "JSON text, after \\t": {"body": json.dumps({"content": "col\t" + value})},
        "JSON text, after \\r\\n": {"body": json.dumps({"content": "a\r\n" + value, "n": 5})},
        "JSON text twice": {"body": json.dumps(json.dumps({"content": "a\n" + value}))},
        "a percent-escape": {"url": "https://app.example/cb?text=hello%0A" + value},
        "a percent-escaped =": {"url": "https://app.example/cb?next=%3Ftoken%3D" + value},
        "a repr": {"note": repr("line\n" + value)},
        "quotes and brackets": {"note": f"[\"{value}\"] ('{value}')"},
        "a colour code": {"log": "\x1b[1m" + value + "\x1b[0m"},
    }


# The contexts where the key is glued to other text: no token edge stands before it, so the
# approval view (``known_tokens``) shows it, and broad masking hides it.
GLUED = {"a percent-escape", "a percent-escaped =", "a colour code"}


@pytest.mark.parametrize("row", KNOWN, ids=[f"{row['format']}:{_id(row)}" for row in KNOWN])
def test_every_known_format_is_masked_by_both_maskers_wherever_it_sits(
    row: dict[str, Any],
) -> None:
    """A key glued to a percent-escape or a colour code is no whole token: the approval view
    shows it and broad masking hides it, as it does a ``BROAD_ONLY`` format."""

    value = _value(row)
    # A PEM block is read as itself; the one-line contexts are for keys.
    contexts = _contexts(row["name"], value)
    if "\n" in value:
        contexts = {key: contexts[key] for key in ("its name", "a plain name", "prose")}
    for where, held in contexts.items():
        maskers = [("mask_secrets", as_text(mask_secrets(held)))]
        if row["format"] not in BROAD_ONLY and where not in GLUED:
            maskers.append(("mask_for_approval", as_text(approval(held))))
        for masker, shown in maskers:
            assert not appears(value, shown) and not appears(value, shown.replace("\\\\", "\\")), (
                f"{masker} showed the {row['format']} value in {where}: {shown[:300]}"
            )


def test_the_quick_look_at_a_short_text_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short text is asked at once for the start of most formats, and only the rest are then
    tried. It reads as it does when every format is tried."""

    every = {known.vendor for known in KNOWN_FORMATS}
    few = {known.vendor for known, _pattern in secret_names._SHORT_NEEDLES}
    assert 0 < len(few) < len(every) / 2
    texts = {"", "price", "a.b", "item 3 for order 34"}
    for row in KNOWN:
        value = _value(row)
        other = _value(KNOWN[len(texts) % len(KNOWN)])
        texts |= {
            value,
            value[:12],
            value[5:],
            f"use {value} now",
            value + other,
            f"{other} {value}",
        }
        # On both sides of the length where the quick look ends.
        texts |= {value.rjust(size, ".") for size in (199, 200, 201)}
    quick = {text: known_formats(text) for text in texts}
    assert sum(text != shown for text, shown in quick.items()) > len(KNOWN)
    monkeypatch.setattr(secret_names, "_SHORT_TEXT", -1)
    assert quick == {text: known_formats(text) for text in texts}
