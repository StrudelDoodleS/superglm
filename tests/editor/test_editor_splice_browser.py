"""A fitted splice in the browser editor, split and layer, end to end in Chromium.

Each page serves ``splice_session()`` from ``tests.editor.assess_table`` (the stage-5 mock-up's
generator: 24,000 training rows, 6,000 held out, a threshold of 10,000), at 1,278 px wide, the
width at which the feature list opens beside the chart. The card, the arrow and the Explain line
are read against the library and the rows; the requests each gesture sends are counted against
the same gesture on a gamma SuperLSS fitted to the same rows (``gamma_lss_session()``).
"""

from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest
from tests.editor._chart_layout import wait_for_chart_to_fit
from tests.editor.assess_table import (
    fit_splice,
    gamma_lss_session,
    open_report,
    poisson_cv_session,
    splice_session,
    splice_splits,
)

pytestmark = pytest.mark.browser

U = 10_000.0
VIEWPORT = {"width": 1278, "height": 900}
CHECKS = ("check_ae", "check_mean", "check_pit", "check_residuals", "check_calibration", "check_qq")
LONG_MS = 120_000


@dataclass
class Opened:
    """A served session in a page, with every API request the page sent and every error."""

    page: object
    session: object
    calls: list[tuple[str, dict]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    responses: list[tuple[str, int, object]] = field(default_factory=list)
    widget: object = None

    def since(self, start: int) -> list[str]:
        return [name for name, _body in self.calls[start:]]


def _api_name(request) -> str | None:
    """The API route a request names ("drag", "summary"...), None for the page's own files."""
    path = request.url.split("?", 1)[0].rsplit("/", 1)[-1]
    if request.method == "GET" and path != "state":
        return None
    return path


def _post_json(request) -> dict:
    try:
        return request.post_data_json or {}
    except Exception:
        return {}


@contextmanager
def _served(chromium_browser, session) -> Iterator[Opened]:
    with ExitStack() as resources:
        widget = session.widget()
        resources.callback(widget.close)
        page = chromium_browser.new_page(viewport=VIEWPORT)
        resources.callback(page.close)
        resources.callback(page.unroute_all, behavior="ignoreErrors")
        opened = Opened(page, session, widget=widget)

        def on_request(request) -> None:
            if (name := _api_name(request)) is not None:
                opened.calls.append((name, _post_json(request)))

        def on_response(response) -> None:
            if (name := _api_name(response.request)) is None:
                return
            if response.status >= 400:
                opened.errors.append(f"HTTP {response.status} /{name}")
            opened.responses.append((name, response.status, response))

        page.on("request", on_request)
        page.on("response", on_response)
        page.on("pageerror", lambda error: opened.errors.append(f"page error: {error}"))
        page.on(
            "console",
            lambda message: (
                opened.errors.append(f"console: {message.text}")
                if message.type == "error"
                else None
            ),
        )
        page.goto(f"{widget.app_url}&test=1", wait_until="domcontentloaded")
        page.locator("#chart path.edited").first.wait_for(timeout=LONG_MS)
        wait_for_chart_to_fit(page)
        yield opened


@pytest.fixture
def open_splice(chromium_browser):
    """``open_splice(method)`` or ``open_splice(session=...)``: the page, once the card reads."""

    @contextmanager
    def opener(method: str = "layer", *, session=None) -> Iterator[Opened]:
        with _served(chromium_browser, session or splice_session(method)) as opened:
            opened.page.locator(".threshold-card:not([hidden])").wait_for(timeout=LONG_MS)
            yield opened

    return opener


@pytest.fixture
def open_lss(chromium_browser):
    @contextmanager
    def opener() -> Iterator[Opened]:
        with _served(chromium_browser, gamma_lss_session()) as opened:
            yield opened

    return opener


def _quiet(opened: Opened, idle_s: float = 0.6, limit_s: float = 60.0) -> None:
    """Wait until the page has sent no API request for ``idle_s``: a count read after this has
    every request the gesture sent."""
    deadline = time.monotonic() + limit_s
    seen, since = len(opened.calls), time.monotonic()
    while time.monotonic() < deadline:
        opened.page.wait_for_timeout(100)
        if len(opened.calls) != seen:
            seen, since = len(opened.calls), time.monotonic()
        elif time.monotonic() - since >= idle_s:
            return
    raise AssertionError(f"the page kept sending requests: {opened.since(0)[-10:]}")


def _select(opened: Opened, term: str) -> None:
    page = opened.page
    with page.expect_response(lambda response: response.url.split("?", 1)[0].endswith("/select")):
        page.locator(f'#featureList [data-term="{term}"]').click()
    page.wait_for_function(
        "term => document.querySelector('#status')?.dataset.term === term", arg=term
    )
    page.locator("#chart path.edited").first.wait_for()
    wait_for_chart_to_fit(page)


def _drag(opened: Opened, term: str, index: int, dy: float, moves: int = 24):
    """A Move-tool drag of point ``index`` of ``term`` by ``dy`` px, released: the API requests
    sent during the moves, and those sent from the release until the page is quiet."""
    page = opened.page
    if page.locator("#status").get_attribute("data-term") != term:
        _select(opened, term)
    page.get_by_role("radiogroup", name="Chart tools").get_by_role(
        "radio", name="Move", exact=True
    ).click()
    _quiet(opened)
    box = page.locator(f'#chart circle.point[data-index="{index}"]').bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    start = len(opened.calls)
    for step in range(1, moves + 1):
        page.mouse.move(x, y + dy * step / moves)
    during = opened.since(start)
    start = len(opened.calls)
    page.mouse.up()
    _quiet(opened)
    return during, opened.since(start)


def _share(share: float) -> str:
    """A share as the card shows it (``threshold_card.js`` ``sharePercent``)."""
    percent = 100.0 * share
    return f"{percent:.2f}%" if percent == 0 or abs(percent) >= 0.1 else f"{percent:.2g}%"


def _edited_share(session) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _share(session.to_model().summary().fitted_share)


def _arrow(page, root: str = ".threshold-card"):
    return page.locator(f"{root} .threshold-arrow")


def _visible_refit_controls(page) -> list[str]:
    return page.evaluate(
        """() => [...document.querySelectorAll('[data-refits]')]
            .filter((node) => node.getClientRects().length > 0
              && getComputedStyle(node).visibility !== 'hidden')
            .map((node) => node.id || node.getAttribute('aria-label') || node.className)"""
    )


# --------------------------------------------------------------------------------------------- #
# Opening


PARTS = {
    "body": ("Values up to 10,000", "How large ordinary values are · Gamma"),
    "exceedance": ("Chance of passing 10,000", "How often values go above · odds"),
    "tail": ("Values above 10,000", "How far values go above · generalised Pareto"),
}
PIECES = {
    "layer": [(key, *PARTS[key]) for key in ("body", "tail")],
    "split": [(key, *PARTS[key]) for key in ("body", "exceedance", "tail")],
}


@pytest.mark.parametrize("method", ["split", "layer"])
def test_a_splice_opens_with_its_pieces_in_order_and_its_card(open_splice, method):
    (X, y, counts), _held = splice_splits()
    with open_splice(method) as opened:
        page, splice = opened.page, opened.session.to_model()
        pieces = page.locator("#featureList .feature-piece").evaluate_all(
            """(nodes) => nodes.map((node) => [node.dataset.piece,
                node.querySelector('.feature-piece-title').textContent.trim()])"""
        )
        assert [key for key, _title in pieces] == [key for key, *_ in PIECES[method]]
        for (_key, title), (_k, name, note) in zip(pieces, PIECES[method], strict=True):
            assert title.lower().startswith(name.lower()), title
            assert note in title, title
        card = page.locator(".threshold-card").inner_text().split("\n")
        observed = float(np.sum(counts * (y > U)) / np.sum(counts))
        shape = float(np.asarray(splice.tail_.predict_parameters(X.iloc[:1])["shape"])[0])
        label = "From values up to it" if method == "layer" else "Fitted"
        assert card[:4] == ["Threshold", method.capitalize(), "10000", "Above"]
        assert card[4:6] == [_share(observed), "of rows, weighted"]
        assert card[6:8] == [label, _share(splice.summary().fitted_share)]
        assert card[8:10] == ["Tail shape", f"{shape:.2f}"]
        low, high = (float(value) for value in card[10].removeprefix("95% ").split(" to "))
        assert low < shape < high, card  # the generator's shape is 0.30
        assert _arrow(page).count() == 0
        header = page.locator("#summaryPane .splice-summary-header").inner_text()
        assert header == f"Splice · Gamma up to 10,000 · generalised Pareto above · {method}"
        rows = page.locator("#summaryPane .splice-summary-pieces tr[data-piece]").evaluate_all(
            "(rows) => rows.map((row) => row.dataset.piece)"
        )
        assert sorted(rows) == sorted(key for key, *_ in PIECES[method])
        _quiet(opened)
        assert opened.errors == []


def test_a_heading_folds_its_terms_away_and_opening_one_of_them_brings_them_back(open_splice):
    """Clicking a heading would leave its rows visible, reopen its help popover under the pointer,
    or fail to stay pinned at the top while scrolling. Opening a matching term from search would
    also leave its collapsed heading shut."""
    with open_splice("split") as opened:
        page = opened.page
        listed, fold = (
            page.locator("#featureRows [data-term]"),
            page.locator("#featureRows [data-fold]"),
        )
        chance = page.locator('[data-fold="exceedance"]')
        everything = listed.count()
        held = page.locator('#featureRows [data-term^="exceedance:"]').count()

        # The heading above the visible rows stays pinned at the top however far the list scrolls.
        page.locator('#featureRows [data-term^="exceedance:"]').last.evaluate(
            "row => { const list = document.querySelector('#featureRows');"
            " list.style.maxHeight = '180px'; row.scrollIntoView({ block: 'end' }); }"
        )
        offset = "node => node.getBoundingClientRect().top - node.closest('#featureRows').getBoundingClientRect().top"
        assert 0 <= chance.evaluate(offset) < 10
        chance.click()
        assert listed.count() == everything - held
        assert chance.inner_text().split("\n")[-1] == f"{held} terms"
        assert chance.get_attribute("aria-expanded") == "false"
        assert chance.evaluate("node => node === document.activeElement")
        page.wait_for_timeout(600)  # past the popover delay while the pointer stays still
        assert page.locator("#uiPopover").is_hidden()

        page.locator('[data-fold="body"]').press("Enter")
        page.locator('[data-fold="tail"]').press("Enter")
        assert (listed.count(), fold.count()) == (0, 3)

        search = page.get_by_role("searchbox", name="Search features")
        search.fill("region")
        assert listed.evaluate_all("rows => rows.map(row => row.dataset.term)") == [
            "exceedance:region"
        ]
        search.press("Enter")
        page.wait_for_function(
            "() => document.querySelector('#status')?.dataset.term === 'exceedance:region'"
        )
        search.press("Escape")
        assert listed.count() == held
        assert page.locator('#featureRows [aria-current="true"]').get_attribute("data-term") == (
            "exceedance:region"
        )

        # Reopening the active term expands its collapsed heading.
        chance.click()
        assert listed.count() == 0
        search.fill("region")
        search.press("Enter")
        search.press("Escape")
        assert listed.count() == held
        assert opened.errors == []


_PART_TOKENS = {"body": "--part-blue", "exceedance": "--part-teal", "tail": "--part-orange"}
_COLOURS = """() => {
  const rgb = (value) => {
    const probe = document.body.appendChild(document.createElement('i'));
    probe.style.color = value;
    const read = getComputedStyle(probe).color;
    probe.remove();
    return read;
  };
  const token = (name) => rgb(getComputedStyle(document.documentElement).getPropertyValue(name));
  const read = (node, name) => getComputedStyle(node)[name];
  const row = document.querySelector('#featureList .feature-row[aria-current="true"]');
  const piece = row.closest('.feature-piece');
  const chip = document.querySelector('#termPart');
  const point = document.querySelector('#chart .point:not(.selected)');
  const marks = [...row.querySelectorAll('.mini-curve path')].map((node) => read(node, 'stroke'));
  return {
    tokens: Object.fromEntries(['--part-blue', '--part-teal', '--part-orange', '--blue', '--orange']
      .flatMap((name) => [[name, token(name)], [`${name}-text`, token(`${name}-text`)]])),
    chip: chip.hidden ? null : chip.textContent,
    chipGround: read(chip, 'backgroundColor'),
    heading: piece && read(piece.querySelector('.feature-piece-title'), 'color'),
    bar: piece && read(piece, 'boxShadow'),
    edge: read(row, 'boxShadow'),
    curve: read(document.querySelector('#chart path.edited'), 'stroke'),
    legend: read(document.querySelector('#chart line.edited'), 'stroke'),
    point: point && read(point, 'fill'),
    mini: marks[0] ?? null,
  };
}"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_each_part_has_one_name_and_one_colour_in_the_list_and_on_the_chart(open_splice, theme):
    """Opening each part of a split splice in light or dark theme would show the wrong heading,
    chip or curve colour, or lose the orange highlight on a selected point."""
    with open_splice("split") as opened:
        page = opened.page
        page.evaluate("(theme) => { document.documentElement.dataset.theme = theme; }", theme)
        for term, parameter in (
            ("body.mean:age", " · Mean"),
            ("exceedance:age", ""),
            ("tail.scale:age", " · Scale"),
        ):
            page.locator(f'#featureList [data-term="{term}"]').click()
            page.wait_for_function(
                "t => document.querySelector('#status')?.dataset.term === t", arg=term
            )
            piece = term.split(":")[0].split(".")[0]
            seen, token = page.evaluate(_COLOURS), _PART_TOKENS[piece]
            mark, text = seen["tokens"][token], seen["tokens"][f"{token}-text"]
            assert seen["chip"] == PARTS[piece][0] + parameter
            assert (seen["curve"], seen["legend"], seen["mini"]) == (mark, mark, mark), term
            assert (seen["heading"], seen["chipGround"]) == (text, text), term
            assert mark in seen["bar"] and mark in seen["edge"], term
        page.locator('#featureList [data-term="exceedance:group"]').click()
        point = page.locator('#chart .point[data-index="2"]')
        point.click()
        page.locator("#chart .point.selected").first.wait_for()
        seen = page.evaluate(_COLOURS)
        assert seen["point"] == seen["tokens"]["--part-teal"]
        selected = page.locator("#chart .point.selected").first
        assert (
            selected.evaluate("node => getComputedStyle(node).fill") == seen["tokens"]["--orange"]
        )
        assert opened.errors == []


def test_a_superlss_curve_takes_its_parameters_colour_and_a_superglms_has_no_chip(
    open_lss, chromium_browser
):
    """A distributional model's chart would fail to show its parameter chip and colour, or a
    SuperGLM chart would display a stray chip instead of keeping plain blue."""
    with open_lss() as opened:
        page = opened.page
        for term, name, token in (
            ("mean:age", "Mean", "--part-blue"),
            ("scale:group", "CV", "--part-orange"),
        ):
            page.locator(f'#featureList [data-term="{term}"]').click()
            page.wait_for_function(
                "t => document.querySelector('#status')?.dataset.term === t", arg=term
            )
            seen = page.evaluate(_COLOURS)
            assert seen["chip"] == name
            assert seen["curve"] == seen["legend"] == seen["tokens"][token], term
            assert seen["chipGround"] == seen["tokens"][f"{token}-text"], term
    with _served(chromium_browser, poisson_cv_session()) as opened:
        seen = opened.page.evaluate(_COLOURS)
        assert seen["chip"] is None
        assert seen["curve"] == seen["legend"] == seen["tokens"]["--blue"]


# --------------------------------------------------------------------------------------------- #
# Edits, the arrow, Undo and Redo, and the requests each sends


@pytest.mark.parametrize(
    ("method", "term"), [("layer", "body.mean:group"), ("split", "exceedance:group")]
)
def test_a_drag_sends_nothing_while_moving_and_a_superlss_commit_plus_one_summary(
    open_splice, open_lss, method, term
):
    with open_lss() as lss:
        lss_during, lss_release = _drag(lss, "mean:group", 2, -40.0)
    with open_splice(method) as opened:
        during, release = _drag(opened, term, 2, -40.0)
        assert lss_during == [] and during == []
        assert sorted(release) == sorted([*lss_release, "summary"])
        assert release.count("summary") == 1
        arrow = _arrow(opened.page)
        expected = _edited_share(opened.session)
        arrow.wait_for()
        assert arrow.inner_text() == f"→ {expected}"
        assert arrow.get_attribute("aria-label") == f"now {expected}, as edited"
        assert opened.errors == []


def _predictions(session, X) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(session.to_model().predict(X), dtype=np.float64)


def test_undo_and_redo_cross_pieces(open_splice):
    """Edits on the body and on the tail, undone and redone in order: each step puts back the
    whole splice it names, both pieces, and the card follows the body's share."""
    _train, (X, _y, _counts) = splice_splits()
    rows = X.iloc[:200]
    with open_splice("layer") as opened:
        page, session = opened.page, opened.session
        states = [(_predictions(session, rows), None)]
        _drag(opened, "body.mean:group", 2, -40.0)
        states.append((_predictions(session, rows), _edited_share(session)))
        _drag(opened, "tail.scale:group", 3, 40.0)
        states.append((_predictions(session, rows), _edited_share(session)))
        assert not np.allclose(states[1][0], states[2][0], rtol=1e-6)  # the tail moved the means

        def assert_at(step: int) -> None:
            np.testing.assert_allclose(_predictions(session, rows), states[step][0], rtol=1e-12)
            arrow, share = _arrow(page), states[step][1]
            if share is None:
                assert arrow.count() == 0
            else:
                assert arrow.inner_text() == f"→ {share}"
                assert arrow.get_attribute("aria-label") == f"now {share}, as edited"

        for button, step in (
            ("#undoAction", 1),
            ("#undoAction", 0),
            ("#redoAction", 1),
            ("#redoAction", 2),
        ):
            # The page can be quiet between committing the edit and asking for its share.
            with page.expect_response("**/summary"):
                page.locator(button).click()
            page.locator('#summaryFrame[data-freshness="current"]').wait_for(state="attached")
            assert_at(step)
        assert opened.errors == []


def test_a_held_undo_refresh_never_calls_the_earlier_share_current(open_splice):
    """Undo, then the share's refresh held: the card and the Summary tab both mark the share they
    hold as an earlier edit's, updating, and never as the share now; released, they give the
    share in force."""
    with open_splice("layer") as opened:
        page, session = opened.page, opened.session
        _drag(opened, "body.mean:group", 2, -40.0)
        first = _edited_share(session)
        _drag(opened, "body.mean:group", 4, -60.0)
        second = _edited_share(session)
        assert first != second
        held, releasing = [], []

        def hold(route) -> None:
            if releasing:
                route.continue_()
            else:
                held.append(route)

        page.route("**/summary", hold)
        page.locator("#undoAction").click()
        deadline = time.monotonic() + 30
        while not held and time.monotonic() < deadline:
            page.wait_for_timeout(50)
        assert held, "Undo asked no share"
        for root in (".threshold-card", "#summaryPane .splice-summary"):
            arrow = _arrow(page, root)
            arrow.wait_for()
            assert arrow.get_attribute("data-updating") == "true", root
            said = arrow.get_attribute("aria-label")
            assert said == f"{second} for an earlier edit, updating", (root, said)
            assert not said.startswith("now"), root
        releasing.append(True)
        for route in held:
            route.continue_()
        for root in (".threshold-card", "#summaryPane .splice-summary"):
            page.locator(f"{root} .threshold-arrow:not([data-updating])").wait_for()
            arrow = _arrow(page, root)
            assert arrow.inner_text() == f"→ {first}", root
            assert arrow.get_attribute("aria-label") == f"now {first}, as edited", root
        assert opened.errors == []


# --------------------------------------------------------------------------------------------- #
# What a splice does not offer


def test_no_tool_that_refits_is_shown_on_a_splice(open_splice, open_lss):
    with open_lss() as lss:
        _select(lss, "mean:group")
        # The control: on a SuperLSS the same query finds the controls that refit.
        assert _visible_refit_controls(lss.page) != []
    for method, terms in (
        ("split", ["exceedance:group", "body.mean:age"]),
        ("layer", ["body.mean:group", "tail.scale:age"]),
    ):
        with open_splice(method) as opened:
            page = opened.page
            for term in terms:
                _select(opened, term)
                page.locator("#chart circle.point").first.click()
                assert _visible_refit_controls(page) == [], (method, term)
            for tab in ("#assessTab", "#explainTab", "#editorTab"):
                page.locator(tab).click()
                page.wait_for_timeout(300)
                assert _visible_refit_controls(page) == [], (method, tab)
                # The top bar's Refit is one of them: a splice shows no Refit at all.
                assert page.locator("#refitPendingAction").is_hidden(), (method, tab)
            assert opened.errors == []


def _refit_jobs_and_settings_shown(page) -> dict[str, bool]:
    """Whether Cross-validation's two job buttons and Settings' two refit switches are shown."""
    page.locator("#assessTab").click()
    page.locator('#assessCards [data-card="cv"]').click()
    jobs = [f'#reportFrame [data-cv-start="{kind}"]' for kind in ("cv", "final_fit")]
    page.locator(jobs[0]).wait_for(state="attached", timeout=LONG_MS)
    shown = {selector: page.locator(selector).is_visible() for selector in jobs}
    page.locator("#editorTab").click()
    page.locator("#settingsTab").click()
    page.locator("#settingFollowBrowserTheme").wait_for()
    for selector in ("#settingRefitEveryChange", "#settingKeepReference"):
        shown[selector] = page.locator(selector).is_visible()
    return shown


def test_a_splice_offers_run_cv_and_no_final_fit_or_refit_switch(
    chromium_browser, open_splice, open_lss
):
    """A splice shows Run CV in Cross-validation while hiding Final fit and Settings' refit
    switches, whereas SuperLSS and SuperGLM show all four. Without ``data-refits``, a control
    stays visible on a splice."""
    with open_lss() as lss:
        assert all(_refit_jobs_and_settings_shown(lss.page).values())
    with _served(chromium_browser, poisson_cv_session()) as glm:
        assert all(_refit_jobs_and_settings_shown(glm.page).values())
    with open_splice("split") as opened:
        shown = _refit_jobs_and_settings_shown(opened.page)
        assert [control for control, seen in shown.items() if seen] == [
            '#reportFrame [data-cv-start="cv"]'
        ]
        assert opened.errors == []


def test_run_cv_refits_an_edited_splice_on_the_supplied_folds(open_splice):
    """Cross-validation groups a splice's terms by part and keeps Final fit off with its notice.
    After editing an exceedance term, Run CV adds the four updated scores and marks that term
    held."""
    from sklearn.model_selection import KFold
    from tests._splice_editor_cases import split_case

    from superglm import cross_validate
    from superglm.editor import edit

    case = split_case()
    folds = KFold(3, shuffle=True, random_state=0)
    cv = cross_validate(
        case.splice, case.X, case.y, cv=folds, sample_weight=case.counts, return_estimators=True
    )
    with open_splice(session=edit(case.splice, train_data=case.train_data, cv=cv)) as opened:
        page = opened.page
        _drag(opened, "exceedance:group", 1, -40.0)
        open_report(page, "cv")
        page.locator("#reportFrame .cv-card").first.wait_for(timeout=LONG_MS)
        assert page.locator("#reportFrame .feature-group-title").all_text_contents() == [
            "Values up to 10,000 · Mean",
            "Values up to 10,000 · CV",
            "Chance of passing 10,000",
            "Values above 10,000 · Scale",
        ]
        assert (
            "A final fit is not offered for a splice yet."
            in page.locator("#reportFrame .cv-toolbar").inner_text()
        )
        page.locator('#reportFrame [data-cv-start="cv"]').click()
        run = page.locator('#reportFrame .cv-card-row[data-origin="run"]:not([data-live])')
        run.first.wait_for(timeout=LONG_MS)
        assert run.count() == 4
        held = page.locator("#reportFrame .cv-term", has=page.locator(".cv-term-held"))
        assert held.get_attribute("data-cv-term") == "exceedance:group"
        assert held.get_attribute("data-role") == "exceedance"
        assert opened.errors == []


def _help_entries(page) -> dict[str, str]:
    """The Help drawer's Average selection entry and its Cross-validation item on fold curves,
    and the popover the Average selection button shows on hover."""
    page.evaluate(
        """() => document.querySelector('[data-help-operation="average"]')
            .dispatchEvent(new PointerEvent('pointerover', {bubbles: true}))"""
    )
    page.locator("#uiPopover:not([hidden])").wait_for()
    popover = page.locator("#uiPopover [data-popover-description]").inner_text()
    page.locator("#helpAction").click()
    pane = page.locator("#helpPane")
    pane.locator(".help-section").first.wait_for()
    entries = pane.evaluate(
        """(pane) => {
            const terms = [...pane.querySelectorAll('dt')];
            const average = terms.find((dt) => dt.textContent.startsWith('Average selection'));
            const folds = terms.find((dt) => dt.textContent.includes("Each fold's curve is moved"));
            return {average: average.nextElementSibling.textContent, folds: folds.textContent};
        }"""
    )
    return {**entries, "popover": popover}


def test_a_splices_help_speaks_of_rows_where_another_models_speaks_of_exposure(
    open_splice, open_lss
):
    """Help's Average selection and Cross-validation entries, and the Average selection button's
    hover popover, weigh by rows on a splice, as its chart readouts do, and by exposure on a
    SuperLSS. Mutation check: the drawer filled, or the popover bound, without the splice's
    wording says exposure on a splice."""
    with open_lss() as lss:
        entries = _help_entries(lss.page)
        assert all("exposure-weighted" in text for text in entries.values()), entries
    with open_splice("split") as opened:
        entries = _help_entries(opened.page)
        assert entries["average"].startswith("Set selected relativities to their mean weighted by")
        assert entries["popover"] == entries["average"], entries
        assert "weighted by rows" in entries["folds"], entries
        assert not any("exposure" in text for text in entries.values()), entries
        assert opened.errors == []


# --------------------------------------------------------------------------------------------- #
# Assess


def _cards_settled(page) -> None:
    page.wait_for_function(
        """() => {
            const cards = [...document.querySelectorAll('#assessCards [data-card]')];
            return cards.length > 0 && cards.every((card) => !/Loading/.test(card.textContent));
        }""",
        timeout=LONG_MS,
    )


@pytest.mark.parametrize("method", ["split", "layer"])
def test_the_assess_overview_asks_one_report_per_offered_card(open_splice, method):
    with open_splice(method) as opened:
        page = opened.page
        _quiet(opened)
        start = len(opened.calls)
        page.locator("#assessTab").click()
        _cards_settled(page)
        _quiet(opened)
        asked = [body.get("report") for name, body in opened.calls[start:] if name == "report"]
        assert sorted(asked) == sorted(["validation", "cv", "diagnose", *CHECKS])
        assert [name for name in opened.since(start) if name != "report"] == []
        text = page.locator("#assessCards").inner_text()
        assert "No cross-validation" in text and "Cross-validation is not offered" not in text
        assert "A final fit is not offered for a splice yet." in text
        assert "Validation, 6,000 rows" in text
        assert opened.errors == []


def test_the_smoothing_search_keeps_each_fits_name_clear_of_its_result(open_splice):
    """A splice's longest fit name, "Chance of passing 10,000", ends before its result starts.
    Mutation check: a fit column of a fixed 112 px runs the name into "Converged"."""
    with open_splice("split") as opened:
        open_report(opened.page, "diagnose")
        opened.page.locator(".diagnose-fits tbody tr").first.wait_for()
        rows = opened.page.locator(".diagnose-fits tbody tr").evaluate_all(
            """(rows) => rows.map((row) => [row.querySelector(".diagnose-fit").innerText.trim(),
              row.querySelector(".diagnose-fit").getBoundingClientRect().right,
              row.querySelector(".diagnose-icon").getBoundingClientRect().left])"""
        )
        assert "Chance of passing 10,000" in [name for name, _, _ in rows]
        assert all(right <= left for _, right, left in rows), rows


def test_the_smoothing_search_draws_each_part_in_its_own_colour(open_splice):
    """A splice's smoothing search plot would miss its lines or draw parts in the wrong colour if
    fit colours were derived from fold numbers instead of part roles.
    Mutation check: a colour read from a fold's number draws no line at all."""
    with open_splice("split") as opened:
        page = opened.page
        open_report(page, "diagnose")
        page.locator(".diagnose-line").first.wait_for(state="attached")
        dots, lines = (
            page.locator(selector).evaluate_all(
                f"(marks) => marks.map((mark) => getComputedStyle(mark).{field})"
            )
            for selector, field in (
                (".diagnose-swatch", "backgroundColor"),
                (".diagnose-line", "stroke"),
            )
        )
        assert len(set(dots)) == 3, dots
        assert lines and set(lines) <= set(dots), (lines, dots)


def test_calibration_by_threshold_marks_the_splice_threshold(open_splice):
    with open_splice("layer") as opened:
        page = opened.page
        page.locator("#assessTab").click()
        page.locator("#assessCards [data-plus]").click()
        page.locator("#graphPicker").wait_for(state="visible")
        page.locator('#graphPicker [data-pick-kind="check_threshold_calibration"]').click()
        page.locator('#assessCards [data-card="check_threshold_calibration:"]').wait_for()
        page.keyboard.press("Escape")
        page.locator('#assessRows [data-assess-entry="check_threshold_calibration:"]').click()
        page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for(
            state="attached", timeout=LONG_MS
        )
        labels = [
            text
            for text in page.locator("#checkFrame svg.check-plot text").all_text_contents()
            if text.startswith("threshold")
        ]
        assert labels and all(label == "threshold 10,000" for label in labels), labels
        assert opened.errors == []


def _rare_tail_session():
    """A split splice whose threshold, 100,000, lies above every row's 99.9th percentile: one
    row in about 400 of count above it, and the body's amounts near 75."""
    import superglm as sg
    from superglm.editor import edit

    rng = np.random.default_rng(42)
    X = pd.DataFrame({"group": rng.choice(["a", "b", "c"], 1400)})
    u = 100_000.0
    y = np.minimum(rng.gamma(3.0, 25.0 * np.where(X.group == "b", 1.2, 1.0)), u * 0.99)
    above = rng.uniform(size=len(y)) < 0.18
    y[above] = u + rng.pareto(5.0, np.sum(above)) * 1000.0
    counts = np.where(above, 1.0, 400.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice = sg.Splice(sg.GammaLS(), threshold=u, terms=[sg.cat("group")], method="split")
        splice.fit(X, y, counts)
        return edit(splice, train_data=(X, y, counts))


def test_the_distribution_panel_marks_a_threshold_beyond_every_rows_percentiles(open_splice):
    """The panel's amount axis takes in the threshold, so both plots mark it. Mutation check: the
    axis read from the rows' 0.1st to 99.9th percentiles alone ends at 1,000 and marks nothing."""
    with open_splice(session=_rare_tail_session()) as opened:
        page = opened.page
        if page.locator("#status").get_attribute("data-term") != "body.mean:group":
            _select(opened, "body.mean:group")
        panel = page.locator("#distributionPanel")
        panel.locator("svg").first.wait_for(timeout=LONG_MS)
        labels = panel.locator(".dist-threshold text").all_text_contents()
        assert labels == ["threshold 100,000"] * 2, labels
        assert opened.errors == []


# --------------------------------------------------------------------------------------------- #
# Explain


SOURCES = {
    "split": "The chance of passing the threshold comes from its own model.",
    "layer": "The chance of passing the threshold comes from the model for values up to the "
    "threshold: its own chance of an amount above it.",
}


@pytest.mark.parametrize("method", ["split", "layer"])
def test_explain_with_a_typed_layer_shows_its_column_and_its_line(open_splice, method):
    _train, (_X, y, counts) = splice_splits()
    start_at, end_at = 20_000.0, 50_000.0
    observed = float(np.sum(counts * np.clip(y - start_at, 0.0, end_at - start_at)))
    reaching = float(np.sum(counts * (y > start_at)))
    with open_splice(method) as opened:
        page = opened.page
        page.locator("#explainTab").click()
        page.locator("#riskPanel .risk-plots path.risk-line").first.wait_for(timeout=LONG_MS)
        assert page.locator("#riskPanel .risk-splice-source").inner_text() == SOURCES[method]
        _quiet(opened)
        start = len(opened.calls)
        page.locator('#riskPanel input[data-layer="attachment"]').fill("20000")
        page.locator('#riskPanel input[data-layer="attachment"]').press("Tab")
        page.locator('#riskPanel input[data-layer="end"]').fill("50000")
        page.locator('#riskPanel input[data-layer="end"]').press("Enter")
        line = page.locator("#riskPanel .risk-layer-check:not(.risk-splice-source)")
        line.wait_for(timeout=LONG_MS)
        _quiet(opened)
        assert opened.since(start) == ["risk"]
        assert opened.calls[start][1].get("layer") == {"attachment": start_at, "end": end_at}
        headers = page.locator("#riskPanel .risk-table th").all_text_contents()
        assert "In the layer" in headers
        text = line.inner_text()
        assert text.startswith("Validation: observed inside the layer "), text
        assert f"observed inside the layer {observed:,.0f}," in text, text
        assert f"{reaching:,.0f} rows reach 20,000." in text, text
        assert page.locator('#riskPanel [data-mark="layer"]').count() == 2
        assert opened.errors == []


def _body_only_level_session():
    """A split splice whose tail saw no row at the body's level ``body-only``, as saved before."""
    from tests._splice_editor_cases import forget_levels_elsewhere, tail_term

    import superglm as sg
    import superglm.editor as ed

    rng = np.random.default_rng(515)
    group = np.repeat(["body-only", "both-1", "both-2"], [300, 150, 150])
    X = pd.DataFrame({"group": group})
    y = np.minimum(rng.gamma(3.0, 25.0, size=len(X)), 220.0)
    above = (group != "body-only") & (rng.random(len(X)) < 0.3)
    y[above] = 250.0 + rng.pareto(5.0, size=above.sum()) * 1000.0
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.cat("group")), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(tail_term("saved before")), tail.shape()),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("group")]),
        threshold=250.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit_reml(X, y)
    forget_levels_elsewhere(splice)
    return ed.edit(splice, train_data=(X, y), with_se=False)


def test_explain_offers_only_the_levels_every_piece_fitted_and_says_so(open_splice):
    """For a splice that lacks cross-piece level records, Explain's level list holds the levels
    every piece fitted rows at, and the sentence under the risks names the one the tail never
    saw. Mutation check: on the unfiltered levels the list
    offers ``body-only`` and no sentence is shown."""
    from superglm.editor.splice.panel import LEVELS_NOT_DRAWN

    with open_splice(session=_body_only_level_session()) as opened:
        page = opened.page
        page.locator("#explainTab").click()
        select = page.locator('#riskPanel select[data-column="group"]').first
        select.wait_for(timeout=LONG_MS)
        options = select.locator("option").all_text_contents()
        note = page.locator("#riskPanel .risk-levels-note")
        note.wait_for(timeout=LONG_MS)
        assert options == ["both-1", "both-2"], options
        assert note.inner_text() == LEVELS_NOT_DRAWN.format(
            levels="body-only", pieces="values above the threshold"
        )
        assert opened.errors == []


# --------------------------------------------------------------------------------------------- #
# A splice changed outside the editor


def test_a_splice_refitted_outside_the_editor_supersedes_its_check_request(open_splice):
    """The splice the page opened is refitted in place from Python while a check request is on its
    way, after the request captured the fitted splice and found its model in force: that captured
    reading refuses, so the request is answered as superseded, never as a server error. The refit
    is forced into that window, on the first check request, rather than left to timing."""
    splice = fit_splice("split")
    train, _held = splice_splits()
    with open_splice(session=splice_session("split", splice=splice)) as opened:
        page, widget = opened.page, opened.widget
        materialise = widget._current_model_for_evidence
        refitted = []

        def materialise_then_refit(*args, **kwargs):
            # The check request has captured its fit and found its model in force; the refit
            # lands before the request keys its bodies on that captured fit.
            found = materialise(*args, **kwargs)
            if sys._getframe(1).f_code.co_name == "_check_report" and not refitted:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    splice.fit_reml(*train)
                refitted.append(True)
            return found

        widget._current_model_for_evidence = materialise_then_refit
        _quiet(opened)
        start = len(opened.responses)
        page.locator("#assessTab").click()
        page.wait_for_function(
            "() => document.querySelectorAll('#assessCards [data-card]').length > 0"
        )
        checks = []
        deadline = time.monotonic() + LONG_MS / 1000
        while not checks and time.monotonic() < deadline:
            page.wait_for_timeout(100)
            checks = [
                (status, response.json())
                for name, status, response in opened.responses[start:]
                if name == "report"
                and (response.request.post_data_json or {}).get("report") in CHECKS
            ]
        _quiet(opened)
        checks = [
            (status, response.json())
            for name, status, response in opened.responses[start:]
            if name == "report" and (response.request.post_data_json or {}).get("report") in CHECKS
        ]
        assert refitted, "no check request reached the model"
        assert checks and {status for status, _body in checks} == {200}, checks
        assert checks[0][1].get("status") == "superseded"
        assert opened.errors == []
