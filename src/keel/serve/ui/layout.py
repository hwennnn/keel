"""The frame of every dashboard page, and the templates the pages are drawn from.

The style and the script are real files, ``static/app.css`` and ``static/app.js``, read once
and put inline in each page. ``page_headers`` names the two by hash, so the browser runs only
them: nothing loads from another host and no attribute carries a style or a handler.

The markup is in ``templates/``, rendered by Jinja2 with every value escaped. Each template
line is stripped and the lines are joined with nothing, so a template can be indented and the
page stays compact: a space between two words must be on one line.
"""

import base64
import hashlib
from functools import cache
from importlib.resources import files
from typing import Any
from urllib.parse import quote

from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup

from keel._money import usd
from keel.runtime.keys import DOT_IDS
from keel.serve.ui.parts import (
    _CODE_CAP,
    _NO_CAP,
    _clip,
    _cls,
    _plural,
    _redact,
    _relative,
    _stamp,
    tokens,
    took,
    usd_cell,
)

# The dashboard's pages. ``/runs/<id>`` is the JSON status route, not a page.
OVERVIEW_PAGE = "/ui"
RUNS_PAGE = "/ui/runs"
RUN_PAGE = "/ui/runs/"


@cache
def static(name: str) -> str:
    """The text of ``static/<name>``, shipped inside the package."""

    return files("keel.serve.ui").joinpath("static", name).read_text(encoding="utf-8")


class _Compact(PackageLoader):
    def get_source(self, environment: Environment, template: str) -> Any:
        source, path, uptodate = super().get_source(environment, template)
        return "".join(line.strip() for line in source.splitlines()), path, uptodate


_ENV = Environment(
    loader=_Compact("keel.serve.ui", "templates"), autoescape=True, undefined=StrictUndefined
)
_ENV.filters.update(
    usd=usd,
    usd_cell=usd_cell,
    stamp=_stamp,
    relative=_relative,
    clip=_clip,
    plural=_plural,
    cls=_cls,
    took=took,
    tokens=tokens,
    masked=_redact,
    pc=lambda x: f"{x:.2f}%",
    q=lambda text: quote(text, safe=""),
)
_ENV.globals.update(
    OVERVIEW_PAGE=OVERVIEW_PAGE,
    RUNS_PAGE=RUNS_PAGE,
    RUN_PAGE=RUN_PAGE,
    # A run an earlier version stored as ``.`` or ``..``: no address reaches it, so it is
    # listed without a link.
    NO_PAGE=DOT_IDS,
    NO_PAGE_HINT="No browser can open this run. Read it with keel runs show, or from Python.",
    NO_CAP=_NO_CAP,
    CODE_CAP=_CODE_CAP,
)


def render(template: str, **values: Any) -> Markup:
    """``templates/<template>`` drawn with ``values``: HTML in which every value is escaped."""

    return Markup(_ENV.get_template(template).render(**values))


def document(template: str, title: str, active: str, payload: str = "null", **values: Any) -> str:
    """One page: ``template``, which extends ``page.html``, under the top bar, with the page's
    data as ``graph`` for the script. ``payload`` is JSON with ``<`` escaped, so it cannot
    close the script."""

    page = render(
        template,
        title=title,
        active=active,
        style=Markup(static("app.css")),
        script=Markup("const graph = " + payload + ";\n" + static("app.js")),
        **values,
    )
    return str(page)


def _hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def page_headers(page: str) -> dict[str, str]:
    """Return the headers that let a browser run only the script and style ``page`` holds.

    The script may call this server's own routes, which the operator buttons and the live
    run page do, and the run list's filter form may be sent to it. Nothing may load from, or
    be sent to, another host.
    """

    style = page.split("<style>", 1)[1].split("</style>", 1)[0]
    script = page.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    policy = (
        f"default-src 'none'; script-src {_hash(script)}; style-src {_hash(style)}; "
        "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )
    return {"Content-Security-Policy": policy, "Referrer-Policy": "no-referrer"}
