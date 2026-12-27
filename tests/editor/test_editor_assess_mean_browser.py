"""Assess's mean cards in the browser: Mean reliability on by default, Exceedance reliability
and Edit against fit from "+", the Validation table's ± and the refit's share, read as a user
sees them, at 1,278 px."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pytest
from tests.editor._editor_waits import wait_for_interception
from tests.editor.assess_table import open_report, wait_for_report
from tests.editor.test_editor_assess_add_graph_browser import PICKER, open_graph_page
from tests.editor.test_editor_assess_checks_browser import (
    _ACTIVE,
    _CHECK_WHEEL,
    _TICKS,
    _TOKEN_COLOUR,
    _open_check,
    _open_overview,
    _span,
)
from tests.test_editor_checks import GROUPS, _calm_case
from tests.test_editor_mean_checks import _two_nb_models

from superglm import Categorical, Spline, SuperGLM
from superglm.editor import EditorSession

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

COMPARE = "check_compare:"
MAIN_WINDOW_ONLY = "Change it in the main window."
# The page's own /report answer for a graph, and the face assess_check.js reads from it.
_FACE = """async ([report, inputs]) => {
  const token = new URLSearchParams(location.search).get("token") || "";
  const reply = await fetch("/report", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-SuperGLM-Editor-Token": token },
    body: JSON.stringify(inputs.length ? { report, inputs } : { report }),
  });
  const { checkFace } = await import("/assets/views/assess_check.js");
  return checkFace(report, await reply.json(), "current");
}"""
# The headings of the open reading guide, in order, and its shapes.
_GUIDE = """() => { const panel = document.getElementById("checkGuidePanel");
  return [[...panel.querySelectorAll("h4")].map((h) => h.textContent),
    panel.querySelectorAll(".guide-shape-name").length]; }"""


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #


def _with_year(X: pd.DataFrame, seed: int) -> pd.DataFrame:
    """``X`` with a ``year`` column the model does not read."""
    rng = np.random.default_rng(seed)
    return X.assign(year=rng.choice([2021, 2022, 2023], len(X)))


def _halve_mean_x(session: EditorSession) -> None:
    """The edit the Compare tests read: the Mean's curve in ``x`` halved about its mean."""
    curve = session.terms["mean:x"].edited_log_effect
    session.set_values("mean:x", np.arange(curve.size), curve.mean() + 0.5 * (curve - curve.mean()))


def _shifted_session(*, edit: bool = False, unseen: bool = False) -> EditorSession:
    """A Gamma fit read on 200 validation rows whose amounts run 1.5 times its Mean, so Mean
    reliability's whole staircase leaves the band above. The rows carry a ``year`` the model
    does not read; ``edit`` halves the Mean's curve in ``x``; ``unseen`` gives five validation
    rows a level of ``g`` the fit never saw."""
    case = _calm_case()
    validation = _with_year(case.validation.X, 2)
    if unseen:
        validation.loc[:4, "g"] = "unseen"
    session = EditorSession.from_model(
        case.lss,
        train_data=(_with_year(case.train.X, 1), case.train.y),
        validation_data=(validation, 1.5 * np.asarray(case.validation.y)),
    )
    if edit:
        _halve_mean_x(session)
    return session


def _edited_session() -> EditorSession:
    return _shifted_session(edit=True)


def _nb_session() -> EditorSession:
    """A negative binomial SuperLSS of counts by ``g``, its Mean for one level raised by 0.2."""
    full, _flat, held, (X, y) = _two_nb_models()
    session = EditorSession.from_model(full, train_data=(X, y), validation_data=(held.X, held.y))
    session.select_indices("mean:g", [0])
    session.shift("mean:g", 0.2)
    return session


def _poisson_glm_session() -> EditorSession:
    """A Poisson GLM on 800 rows, its last 300 as validation, with ``x`` raised at two knots."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 800), "g": rng.choice(GROUPS, 800)})
    y = rng.poisson(np.exp(0.3 + np.sin(2.0 * np.pi * X["x"]) + 0.4 * (X["g"] == "b"))) * 1.0
    features = {"x": Spline(n_knots=6), "g": Categorical(base="first")}
    glm = SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)
    session = EditorSession.from_model(
        glm,
        terms=["x", "g"],
        train_data=(X.iloc[:500], y[:500]),
        validation_data=(X.iloc[500:].reset_index(drop=True), y[500:]),
    )
    session.select_indices("x", [3, 4])
    session.shift("x", 0.3)
    return session


@pytest.fixture
def mean_page(chromium_browser):
    """``with mean_page(build) as page``: the editor of ``build()``'s session, 1,278 px wide,
    every page error recorded and none allowed."""
    return lambda build=_shifted_session: open_graph_page(chromium_browser, build)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _report_requests(page) -> list[tuple[str, list[str]]]:
    """Each /report the page sends from now on, as (report, inputs)."""
    asked: list[tuple[str, list[str]]] = []

    def record(request) -> None:
        if request.method == "POST" and urlsplit(request.url).path == "/report":
            body = request.post_data_json
            asked.append((body["report"], list(body.get("inputs") or [])))

    page.on("request", record)
    return asked


def _wait_current(page, key: str) -> None:
    page.locator(f'#assessCards [data-card="{key}"][data-freshness="current"]').wait_for()


# Every card the overview asks has settled. A card asked only when its view is opened
# (``data-asked="on-open"``) stays idle on the overview by design, so it is not waited for.
OVERVIEW_SETTLED = """() => [...document.querySelectorAll(
    '#assessCards [data-card]:not([data-asked="on-open"])')].every(
      (card) => !['idle', 'updating'].includes(card.dataset.freshness))"""


def _overview(page) -> None:
    """The overview with Mean reliability answered and every other card it asks settled, so
    no request the overview queued can land after a test starts recording."""
    _open_overview(page)
    _wait_current(page, "check_mean")
    page.wait_for_function(OVERVIEW_SETTLED)


def _open_picker(page) -> None:
    _overview(page)
    page.locator("#assessCards [data-plus]").click()
    page.locator(PICKER).wait_for(state="visible")


def _add_compare(page) -> None:
    """Add Edit against fit from the open "+", which a click on its row does, and close it."""
    page.locator(f'{PICKER} [data-pick-kind="check_compare"]').click()
    _wait_current(page, COMPARE)
    page.keyboard.press("Escape")


def _press_add(page) -> None:
    """Press Add with the pointer while the threshold box still holds the text typed, as a
    user does; Add is drawn disabled until then, so the locator's own click would refuse."""
    add = page.locator(f'{PICKER} [data-picker="add"]')
    add.scroll_into_view_if_needed()
    box = add.bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


def _add_threshold(page, text: str) -> str:
    """Type ``text`` as Exceedance reliability's threshold in the open "+", Add, and return the
    card's key once it has answered."""
    page.locator(f'{PICKER} [data-pick-kind="check_exceedance"]').click()
    page.locator(f"{PICKER} input[data-threshold]").fill(text)
    _press_add(page)
    key = f"check_exceedance:{text}"
    _wait_current(page, key)
    return key


def _open_graph(page, key: str) -> None:
    """Open ``key`` from the Assess list and wait until it is drawn current."""
    page.locator(f'#assessRows [data-assess-entry="{key}"]').click()
    page.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")
    page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for(state="attached")


def _face(page, report: str, inputs: list[str] | None = None) -> dict:
    return page.evaluate(_FACE, [report, inputs or []])


def _card(page, key: str):
    return page.locator(f'#assessCards [data-card="{key}"]')


def _popover_text(page, locator) -> str:
    locator.hover()
    page.locator("#uiPopover").wait_for(state="visible")
    return page.locator("#uiPopover [data-popover-description]").inner_text()


def _list_titles(page) -> list[str]:
    return page.locator("#assessCards .assess-section-title").all_inner_texts()


def _split_row(page, name: str):
    return page.locator("#reportFrame table.report-table tbody tr").filter(
        has=page.locator("strong", has_text=re.compile(f"^{name}$"))
    )


# --------------------------------------------------------------------------- #
# Mean reliability (rows 1, 4, 6, 7)
# --------------------------------------------------------------------------- #


def test_mean_card_is_on_by_default(mean_page):
    """Row 1. Opening Assess shows Mean reliability under Calibration, after Actual over
    expected, with no "+": its count of steps outside, its note and, the whole staircase being
    above the band, the orange dot on the card and in the list. Mutation: Mean reliability not
    a default graph -> no card."""
    with mean_page() as page:
        _overview(page)
        cards = page.locator("#assessCards [data-card]").evaluate_all(
            "nodes => nodes.map((node) => node.dataset.card)"
        )
        assert cards.index("check_mean") == cards.index("check_ae") + 1
        card = _card(page, "check_mean")
        assert card.locator(".assess-card-title").inner_text() == "Mean reliability"
        face = _face(page, "check_mean")
        value = card.locator(".assess-card-value").inner_text()
        assert value == face["value"]
        assert re.fullmatch(r"[1-9]\d* of \d+ steps outside the band", value), value
        note = card.locator(".assess-card-note").inner_text()
        assert note == face["note"]
        assert re.fullmatch(r"R\* -?\d+\.\d\d% · MCB (above|below) its luck line", note), note
        assert card.get_attribute("data-flagged") == "true"
        dot = card.locator(".assess-flag")
        assert dot.is_visible()
        orange = page.evaluate(_TOKEN_COLOUR, "--orange")
        assert dot.evaluate("node => getComputedStyle(node).backgroundColor") == orange
        row = page.locator(
            '#assessList [data-assess-group="calibration"] [data-assess-entry="check_mean"]'
        )
        assert row.locator(".assess-flag").is_visible()
        assert row.get_attribute("aria-label") == "Mean reliability, flagged"


def test_mean_view_draws_its_staircase_band_diagonal_and_weight_strip(mean_page):
    """Row 4. The large view: the staircase in the edit's blue, the pastel band labelled
    "95% band", the dashed diagonal, the weight strip, the split line, and under the chart the
    score's parts; an amount has no Pearson dispersion. With Highlight on, the steps outside
    turn orange; the count stays."""
    with mean_page() as page:
        _overview(page)
        _open_check(page, "check_mean")
        assert page.locator("#checkTitle").inner_text() == "Mean reliability"
        assert page.locator("#checkSplit").inner_text() == "Validation, 200 rows"
        frame = page.locator("#checkFrame svg.check-plot")
        for role in ("line", "band", "reference", "weight"):
            assert frame.locator(f"path.check-{role}").count() == 1, role
        blue = page.evaluate(_TOKEN_COLOUR, "--blue")
        line = frame.locator("path.check-line")
        assert line.evaluate("node => getComputedStyle(node).stroke") == blue
        assert line.evaluate("node => getComputedStyle(node).fill") == "none"
        assert frame.locator("path.check-reference").evaluate(
            "node => getComputedStyle(node).strokeDasharray"
        ) not in ("none", "")
        assert frame.locator("g.check-band-label").get_attribute("aria-label") == "95% band"
        notes = page.locator("#checkNotes").inner_text()
        for name in ("Gamma deviance", "MCB", "Luck line", "DSC", "UNC", "R*"):
            assert name in notes, name
        assert "Pearson dispersion" not in notes
        assert frame.locator("path.check-outside").count() == 0
        page.locator("#checkHighlight").click()
        assert page.locator("#checkFrame svg.check-plot path.check-outside").count() == 1
        assert _card(page, "check_mean").get_attribute("data-flagged") == "true"


def test_mean_view_takes_the_wheel_only_after_a_click(mean_page):
    """Row 6. Over Mean reliability, which zooms and so offers Home, the wheel scrolls the page
    until a click on the plot makes it the active chart, with its slight border; the wheel then
    narrows its axes, and Escape lets go."""
    with mean_page() as page:
        _overview(page)
        _open_check(page, "check_mean")
        assert page.evaluate(_ACTIVE) == []
        assert page.evaluate(_CHECK_WHEEL, [False, -100]) is False
        assert page.evaluate("() => window.__superglmTest.checkZoom()") == {}
        assert page.locator("#checkHome").is_visible()
        whole = page.evaluate(_TICKS)
        frame = page.locator("#checkFrame")
        frame.click()
        assert page.evaluate(_ACTIVE) == ["checkFrame"]
        assert frame.evaluate("f => getComputedStyle(f).outlineWidth") == "1px"
        for _ in range(3):
            assert page.evaluate(_CHECK_WHEEL, [False, -100]) is True
        page.wait_for_function("() => Boolean(window.__superglmTest.checkZoom().check_mean)")
        zoomed = page.evaluate(_TICKS)
        assert _span(zoomed[0]) < _span(whole[0]), (zoomed, whole)
        page.keyboard.press("Escape")
        assert page.evaluate(_ACTIVE) == []
        assert page.evaluate(_CHECK_WHEEL, [False, -100]) is False


def test_compare_draws_the_fits_staircase_without_a_request(mean_page):
    """After an edit, Compare with the original draws the original staircase in grey beside the
    current model's in blue, and asks Python for nothing."""
    with mean_page(_edited_session) as page:
        _overview(page)
        _open_check(page, "check_mean")
        page.locator('#checkCompare[aria-disabled="false"]').wait_for()
        asked = _report_requests(page)
        assert page.locator("#checkFrame path.check-original").count() == 0
        page.locator("#checkCompare").click()
        page.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        assert page.locator("#checkFrame svg.check-plot path.check-line").count() == 1
        assert page.locator("#checkLegend").is_visible()
        assert asked == []


@pytest.mark.parametrize("kind", ["check_mean", "check_compare"])
def test_the_lines_under_the_chart_leave_the_plot_its_width(mean_page, kind):
    """The score's parts and Edit against fit's score line sit under the plot, which keeps the
    panel's width. Fails on the unfixed page, where the lines took the guide's column and drew
    Edit against fit 0 px wide."""
    with mean_page(_edited_session) as page:
        if kind == "check_mean":
            _overview(page)
            key = kind
        else:
            _open_picker(page)
            _add_compare(page)
            key = COMPARE
        _open_graph(page, key)
        page.locator("#checkNotes").wait_for(state="visible")
        boxes = page.evaluate(
            """() => Object.fromEntries(["checkPanel", "checkFrame", "checkNotes"].map((id) => {
                 const box = document.getElementById(id).getBoundingClientRect();
                 return [id, [box.left, box.top, box.width, box.bottom]]; }))"""
        )
        panel, frame, notes = boxes["checkPanel"], boxes["checkFrame"], boxes["checkNotes"]
        assert frame[2] > 0.9 * panel[2], boxes
        drawn = page.locator("#checkFrame").evaluate(
            "frame => [Number(frame.querySelector('svg.check-plot').getAttribute('width')), frame.clientWidth]"
        )
        assert drawn[0] == drawn[1] > 0.9 * panel[2] - 32, drawn
        assert notes[1] >= frame[3] - 0.5, boxes


# --------------------------------------------------------------------------- #
# Edit against fit (rows 8 to 12, E6)
# --------------------------------------------------------------------------- #


def test_edit_against_fit_is_added_under_compare_and_never_flagged(mean_page):
    """Row 8. "+" offers Edit against fit under Compare; Add gives it a card in a Compare group
    of its own, which says which model these rows prefer and by how much, its score and t, and
    has no dot; the choice then reads "Added"."""
    with mean_page(_edited_session) as page:
        _open_picker(page)
        row = page.locator(f'{PICKER} [data-pick-kind="check_compare"]')
        assert row.locator(".graph-status").inner_text() == "Add"
        _add_compare(page)
        assert _list_titles(page)[-1] == "Compare"
        card = _card(page, COMPARE)
        assert card.locator(".assess-card-title").inner_text() == "Edit against fit"
        face = _face(page, "check_compare")
        value = card.locator(".assess-card-value").inner_text()
        assert value == face["value"]
        assert re.fullmatch(
            r"These data prefer the (original|current model) by [\d.]+ ± [\d.]+", value
        ), value
        note = card.locator(".assess-card-note").inner_text()
        assert note == face["note"]
        assert re.fullmatch(r"Gamma deviance per row · t -?\d+\.\d", note), note
        assert card.get_attribute("data-flagged") == "false"
        assert card.locator(".assess-flag").is_hidden()
        entry = page.locator('#assessRows [data-assess-group="compare"] [data-assess-entry]')
        assert entry.get_attribute("data-assess-entry") == COMPARE
        page.locator("#assessCards [data-plus]").click()
        assert row.locator(".graph-status").inner_text() == "Added"


def test_edit_against_fit_opens_on_mean_with_no_orange(mean_page):
    """The view opens on Mean: both models' scores above (current blue, original grey), the
    difference below with its pale band for every cut-off and darker band for each, its two
    side labels, and the score line under the chart. Neither Compare with the original nor
    Highlight is offered, and nothing is orange, with the overview's Highlight on too."""
    with mean_page(_edited_session) as page:
        _open_picker(page)
        _add_compare(page)
        page.locator("#overviewHighlight").click()
        _open_graph(page, COMPARE)
        mean = page.locator('#checkMeanControls button[data-mode="mean"]')
        assert mean.get_attribute("aria-pressed") == "true"
        frame = page.locator("#checkFrame svg.check-plot")
        for role in ("line", "original", "band", "band-inner", "reference"):
            assert frame.locator(f"path.check-{role}").count() == 1, role
        texts = frame.locator("text").all_text_contents()
        assert (
            "these rows prefer the current model" in texts
            and "these rows prefer the original" in texts
        )
        assert frame.locator("path.check-outside").count() == 0
        assert page.locator("#checkCompare").is_hidden()
        assert page.locator("#checkHighlight").is_hidden()
        assert page.locator("#checkLegend").is_visible()
        score = page.locator("#checkNotes .check-score-line")
        assert score.locator(".check-score-head").inner_text() == (
            "Original minus current, under each score for the Mean"
        )
        scores = score.locator(".check-score").all_inner_texts()
        assert any(text.startswith("Gamma deviance ") for text in scores), scores
        orange = page.evaluate(_TOKEN_COLOUR, "--orange")
        painted = page.locator("#checkPanel").evaluate(
            """(panel, orange) => [...panel.querySelectorAll("*")].filter((node) => {
                 const style = getComputedStyle(node);
                 return [style.color, style.fill, style.stroke, style.backgroundColor].includes(orange);
               }).length""",
            orange,
        )
        assert painted == 0


def test_quantile_mode_and_its_level_ask_nothing(mean_page):
    """Row 10. Quantile, then 90%, draw the quantile diagram at 90% with its band, and the
    score line reads the quantile score there; neither asks Python for anything. Mutation: the
    Mode asks for its graph again -> a request."""
    with mean_page(_edited_session) as page:
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        asked = _report_requests(page)
        page.locator('#checkMeanControls button[data-mode="quantile"]').click()
        page.locator(
            '#checkMeanControls button[data-mode="quantile"][aria-pressed="true"]'
        ).wait_for()
        page.locator("#checkMeanControls select[data-level]").select_option("0.9")
        page.wait_for_function(
            "() => /^Quantile score at 90%/.test(document.querySelector('#checkNotes .check-score')?.textContent ?? '')"
        )
        frame = page.locator("#checkFrame svg.check-plot")
        assert "Cut-off (quantile)" in frame.locator("text").all_text_contents()
        assert frame.locator("path.check-band").count() == 1
        assert asked == []


def test_counts_offer_no_quantile_mode(mean_page):
    """Row 11. For counts the Mode offers Mean and By threshold, no Quantile, and one line under
    the chart says why."""
    with mean_page(_nb_session) as page:
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        modes = page.locator("#checkMeanControls button[data-mode]")
        assert modes.evaluate_all("nodes => nodes.map((n) => n.dataset.mode)") == [
            "mean",
            "threshold",
        ]
        assert page.locator("#checkNotes p.check-note").first.inner_text() == (
            "Quantile mode is left out for counts: their quantiles take one or two values, so the "
            "chart would be one or two steps."
        )


def test_split_the_gap_by_retargets_in_place_and_draws_its_table(mean_page):
    """Row 12. "Split the gap by: year", a column the model does not read, asks for that graph
    alone and draws one row per year under the score line; the list entry is renamed in its
    place. Back to None asks again for the graph without a split."""
    with mean_page(_edited_session) as page:
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        split = page.locator("#checkMeanControls select[data-split]")
        options = split.locator("option").evaluate_all("nodes => nodes.map((n) => n.value)")
        assert options == ["", "x", "g", "year"]
        asked = _report_requests(page)
        split.select_option("year")
        key = "check_compare:year"
        page.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")
        page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for(
            state="attached"
        )
        assert asked == [("check_compare", ["year"])]
        assert page.locator("#checkTitle").inner_text() == "Edit against fit · by year"
        entry = page.locator(f'#assessRows [data-assess-entry="{key}"]')
        assert entry.inner_text().strip().startswith("Edit against fit · by year")
        rows = page.locator("#checkNotes table tbody tr")
        page.locator("#checkNotes table").wait_for()
        labels = rows.locator("th").all_inner_texts()
        assert labels == ["2021", "2022", "2023"]
        assert rows.first.locator("svg.check-glyph").count() == 1


def test_no_edit_says_there_is_nothing_to_compare(mean_page):
    """Without a change, Edit against fit's card reads "Nothing to compare" and the view
    explains that the current model is the original."""
    with mean_page() as page:
        _open_picker(page)
        _add_compare(page)
        card = _card(page, COMPARE)
        assert card.locator(".assess-card-value").inner_text() == "Nothing to compare"
        assert (
            card.locator(".assess-card-note").inner_text() == "The current model is the original."
        )
        page.locator(f'#assessRows [data-assess-entry="{COMPARE}"]').click()
        page.locator(f'#checkPanel[data-report="{COMPARE}"]').wait_for(state="visible")
        page.wait_for_function(
            "() => /There is nothing to compare: the current model is the original\\./.test("
            "document.querySelector('#checkFrame')?.textContent ?? '')"
        )


# --------------------------------------------------------------------------- #
# Exceedance reliability (E1 to E3)
# --------------------------------------------------------------------------- #


def test_exceedance_is_added_by_a_typed_or_a_suggested_threshold(mean_page):
    """E1. "+" → Exceedance reliability offers the three thresholds Mean reliability suggests;
    a typed one and a suggestion each give a card under Calibration, titled "at least t", with
    its count of steps and its MCB against luck; its view's corner gives the Brier parts."""
    with mean_page() as page:
        _open_picker(page)
        page.locator(f'{PICKER} [data-pick-kind="check_exceedance"]').click()
        chips = page.locator(f"{PICKER} .graph-suggestion")
        assert chips.count() == 3
        suggested = chips.nth(1).get_attribute("data-input")
        chips.nth(1).click()
        page.locator(f'{PICKER} [data-picker="add"]').click()
        chosen = f"check_exceedance:{suggested}"
        _wait_current(page, chosen)
        typed = _add_threshold(page, "12")
        for key, text in ((chosen, suggested), (typed, "12")):
            card = _card(page, key)
            title = card.locator(".assess-card-title").inner_text()
            assert title.startswith("Exceedance reliability · at least "), title
            face = _face(page, "check_exceedance", [text])
            assert card.locator(".assess-card-value").inner_text() == face["value"]
            assert re.fullmatch(r"\d+ of \d+ steps outside the band", face["value"])
            assert card.locator(".assess-card-note").inner_text() == face["note"]
            assert face["note"].startswith("MCB ") and " against luck " in face["note"]
            entry = page.locator(
                f'#assessRows [data-assess-group="calibration"] [data-assess-entry="{key}"]'
            )
            assert entry.count() == 1
        page.keyboard.press("Escape")
        _open_graph(page, typed)
        notes = page.locator("#checkNotes").inner_text()
        for name in ("Brier score", "MCB", "Luck line", "DSC", "UNC", "R*"):
            assert name in notes, name


def test_a_threshold_being_typed_survives_the_suggestions_landing(mean_page):
    """E1. Mean reliability's answer lands while a threshold is being typed: the choice redraws
    with the suggestions, the box keeps focus, its text and its caret, typing goes on in it, and
    one click on Add adds the threshold typed. Forced by holding that answer. Fails on the
    unfixed page, where the redraw put the half-typed text in its slot and focus on the graph's
    row, so the rest of the typing went elsewhere and the click on Add was lost."""
    with mean_page() as page:
        wait_for_interception(page)
        held = []

        def hold_mean(route) -> None:
            if (route.request.post_data_json or {}).get("report") == "check_mean":
                held.append(route)
                page.evaluate("() => { window.__heldMean = true; }")
            else:
                route.continue_()

        page.route("**/report", hold_mean)
        _open_overview(page)
        page.locator("#assessCards [data-plus]").click()
        page.locator(f'{PICKER} [data-pick-kind="check_exceedance"]').click()
        box = page.locator(f"{PICKER} input[data-threshold]")
        assert page.locator(f"{PICKER} .graph-suggestion").count() == 0
        box.click()
        page.keyboard.type("12")
        page.wait_for_function("() => window.__heldMean === true")
        page.unroute("**/report")
        for route in held:
            route.continue_()
        page.locator(f"{PICKER} .graph-suggestion").first.wait_for()
        assert page.evaluate("document.activeElement?.dataset.threshold") == "0"
        page.keyboard.type("5")
        assert box.input_value() == "125"
        _press_add(page)
        _wait_current(page, "check_exceedance:125")


def test_retarget_threshold_keeps_the_guide_and_asks_first(mean_page):
    """E2 (R1). A new threshold typed in the view's header retargets the same list entry in
    place, keeps the reading guide open, and the new graph is the first thing asked. Text that
    is no number is set back and asks nothing. Mutation: the retarget not shown -> the new
    graph is never asked."""
    with mean_page() as page:
        _open_picker(page)
        key = _add_threshold(page, "12")
        page.keyboard.press("Escape")
        _open_graph(page, key)
        page.locator("#checkGuide").click()
        page.locator("#checkGuidePanel").wait_for(state="visible")
        box = page.locator("#checkMeanControls input[data-threshold]")
        asked = _report_requests(page)
        box.fill("abc")
        box.press("Enter")
        assert box.input_value() == "12"
        assert asked == []
        box.fill("8")
        box.press("Enter")
        new = "check_exceedance:8"
        page.locator(f'#checkPanel[data-report="{new}"]').wait_for(state="visible")
        page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for(
            state="attached"
        )
        assert asked[0] == ("check_exceedance", ["8"])
        assert page.locator("#checkGuidePanel").is_visible()
        assert page.locator("#checkTitle").inner_text() == "Exceedance reliability · at least 8"
        entries = page.locator('#assessRows [data-assess-group="calibration"] [data-assess-entry]')
        keys = entries.evaluate_all("nodes => nodes.map((node) => node.dataset.assessEntry)")
        assert keys == ["check_ae", "check_mean", "check_calibration", new]


def test_second_window_locks_the_threshold_and_split_but_not_the_mode(mean_page):
    """E3 (R4). In the Assess-only window the threshold box and the split select are disabled,
    their labels saying "Change it in the main window.", and a change forced past them is set
    back; the Mode works there."""
    with mean_page(_edited_session) as page:
        _open_picker(page)
        threshold = _add_threshold(page, "12")
        _add_compare(page)
        with page.expect_popup() as opened:
            page.locator("#assessOverview [data-assess-window]").click()
        popup = opened.value
        popup.errors = []
        popup.on("pageerror", lambda error: popup.errors.append(str(error)))
        popup.locator(
            f'#assessCards [data-card="{threshold}"][data-freshness="current"]'
        ).wait_for()
        _open_graph(popup, threshold)
        box = popup.locator("#checkMeanControls input[data-threshold]")
        assert box.is_disabled()
        label = popup.locator("#checkMeanControls label.check-threshold")
        assert _popover_text(popup, label) == MAIN_WINDOW_ONLY
        popup.mouse.move(2, 2)
        _open_graph(popup, COMPARE)
        split = popup.locator("#checkMeanControls select[data-split]")
        assert split.is_disabled()
        forced = split.evaluate(
            """(select) => {
                select.value = "year";
                select.dispatchEvent(new Event("change", { bubbles: true }));
                return document.querySelector("#checkPanel").dataset.report;
            }"""
        )
        assert forced == COMPARE
        assert split.input_value() == ""
        popup.locator('#checkMeanControls button[data-mode="quantile"]').click()
        popup.locator(
            '#checkMeanControls button[data-mode="quantile"][aria-pressed="true"]'
        ).wait_for()
        assert popup.errors == []


def _hold_mean(page) -> list:
    """Hold Mean reliability's /report until the returned routes are continued; every other
    request goes through. ``window.__heldMean`` turns true once it is held."""
    wait_for_interception(page)
    held = []

    def hold(route) -> None:
        if (route.request.post_data_json or {}).get("report") == "check_mean":
            held.append(route)
            page.evaluate("() => { window.__heldMean = true; }")
        else:
            route.continue_()

    page.route("**/report", hold)
    return held


def _release_mean(page, held: list) -> None:
    page.wait_for_function("() => window.__heldMean === true")
    page.unroute("**/report")
    for route in held:
        route.continue_()


def _focused_threshold(page) -> bool:
    return page.evaluate(
        "() => document.activeElement?.matches('#checkMeanControls input[data-threshold]') ?? false"
    )


def test_the_header_box_keeps_its_typing_when_the_suggestions_land(mean_page):
    """Audit P2-4. Mean reliability's answer lands while a threshold is being typed in the
    Exceedance view's header: its list fills, and the box keeps focus and its text, so typing
    goes on in it. Forced by holding that answer. Mutation: the suggestions written in the box's
    markup -> the box is rewritten with the graph's threshold and loses focus."""
    with mean_page() as page:
        held = _hold_mean(page)
        _open_overview(page)
        page.locator("#assessCards [data-plus]").click()
        page.locator(f'{PICKER} [data-pick-kind="check_exceedance"]').click()
        page.locator(f"{PICKER} input[data-threshold]").fill("12")
        _press_add(page)
        page.keyboard.press("Escape")
        key = "check_exceedance:12"
        page.locator(f'#assessRows [data-assess-entry="{key}"]').click()
        page.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")
        box = page.locator("#checkMeanControls input[data-threshold]")
        assert page.locator("#checkThresholdList option").count() == 0
        box.click()
        page.keyboard.press("End")
        page.keyboard.type("3")
        _release_mean(page, held)
        page.locator("#checkThresholdList option").first.wait_for(state="attached")
        assert _focused_threshold(page)
        page.keyboard.type("4")
        assert box.input_value() == "1234"


def test_a_threshold_another_graph_holds_is_set_back_and_a_new_one_keeps_focus(mean_page):
    """Audit P2-5 and P3-4. On the view of the graph at 12, a threshold another Exceedance graph
    holds (8) is refused: the box reads 12 again and nothing is asked. A new threshold (20)
    retargets the graph, and focus stays in the header's box. Mutations: no set-back after a
    refused retarget -> the box keeps 8; no focus kept -> focus falls to the page."""
    with mean_page() as page:
        _open_picker(page)
        key = _add_threshold(page, "12")
        _add_threshold(page, "8")
        page.keyboard.press("Escape")
        _open_graph(page, key)
        box = page.locator("#checkMeanControls input[data-threshold]")
        asked = _report_requests(page)
        box.fill("8")
        box.press("Enter")
        assert box.input_value() == "12"
        assert page.locator("#checkPanel").get_attribute("data-report") == key
        assert asked == []
        box.fill("20")
        box.press("Enter")
        page.locator('#checkPanel[data-report="check_exceedance:20"]').wait_for(state="visible")
        assert _focused_threshold(page)
        assert box.input_value() == "20"


def test_a_retarget_in_the_main_window_takes_the_second_windows_view_with_it(mean_page):
    """Audit P2-1. The Assess window shows Exceedance reliability at 12, whose box tells the
    analyst to change it in the main window. Changed there to 20, the Assess window's view
    follows the graph to 20 and draws it, rather than going back to the overview. Mutation: a
    load never moves the view -> the Assess window shows the overview."""
    with mean_page() as page:
        _open_picker(page)
        key = _add_threshold(page, "12")
        page.keyboard.press("Escape")
        with page.expect_popup() as opened:
            page.locator("#assessOverview [data-assess-window]").click()
        popup = opened.value
        popup.errors = []
        popup.on("pageerror", lambda error: popup.errors.append(str(error)))
        popup.locator(f'#assessCards [data-card="{key}"][data-freshness="current"]').wait_for()
        _open_graph(popup, key)
        _open_graph(page, key)
        box = page.locator("#checkMeanControls input[data-threshold]")
        box.fill("20")
        box.press("Enter")
        moved = "check_exceedance:20"
        popup.locator(f'#checkPanel[data-report="{moved}"]').wait_for(state="visible")
        popup.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for(
            state="attached"
        )
        assert popup.locator("#checkTitle").inner_text() == "Exceedance reliability · at least 20"
        assert popup.errors == []


def test_mean_reliabilitys_answer_leaves_another_graphs_view_alone(mean_page):
    """Audit P2-6. Mean reliability's answer, which only Exceedance reliability's view reads,
    lands while Actual over expected is drawn large: that plot is not drawn again, so a gesture
    on it goes on. Forced by holding that answer. Mutation: Mean reliability's evidence in the
    large view's selector for every graph -> the plot is drawn afresh."""
    with mean_page() as page:
        held = _hold_mean(page)
        _open_overview(page)
        _wait_current(page, "check_ae")
        _open_graph(page, "check_ae")
        page.evaluate(
            "() => { document.querySelector('#checkFrame svg.check-plot').dataset.kept = 'yes'; }"
        )
        _release_mean(page, held)
        page.locator('#assessRows [data-assess-entry="check_mean"] .assess-flag').wait_for()
        page.evaluate(
            "() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))"
        )
        assert (
            page.evaluate(
                "() => document.querySelector('#checkFrame svg.check-plot')?.dataset.kept"
            )
            == "yes"
        )


# --------------------------------------------------------------------------- #
# Validation ± and the refit's share (rows 14, 15, E4, E7)
# --------------------------------------------------------------------------- #


def _se_cells(row) -> list[str]:
    return row.locator("span.report-se").all_inner_texts()


def test_validation_shows_each_scores_se_on_held_out_rows_only(mean_page):
    """Row 14. After an edit, Validation's Log score and CRPS carry a ± on the held-out row and
    none on Train; hovering one gives where it comes from, its t and the rows."""
    with mean_page(_edited_session) as page:
        page.locator("#assessTab").click()
        open_report(page, "validation")
        wait_for_report(page, "validation")
        held = _split_row(page, "Validation")
        assert len(_se_cells(held)) == 2
        assert all(re.fullmatch(r"± [\d.,]+", text) for text in _se_cells(held))
        assert _se_cells(_split_row(page, "Train")) == []
        text = _popover_text(page, held.locator("span.report-se").first)
        assert re.fullmatch(
            r"From each row's own change in log score: t -?\d+\.\d on 200 rows\.", text
        ), text


def test_glm_validation_se_sits_on_the_deviance_and_the_overview(mean_page):
    """Rows 15 and E7. A Poisson GLM offers no mean cards and keeps its reports; after an edit,
    Validation's Deviance carries the ± on the held-out row, its popover adds the change per unit
    of weight, and the overview's Validation card gives the same Δ and ±."""
    with mean_page(_poisson_glm_session) as page:
        _open_overview(page)
        page.locator('#assessCards [data-card="validation"][data-freshness="current"]').wait_for()
        assert page.locator('#assessCards [data-card^="check_"]').count() == 0
        assert page.locator("#assessCards [data-plus]").count() == 0
        note = _card(page, "validation").locator(".assess-card-note").inner_text()
        open_report(page, "validation")
        wait_for_report(page, "validation")
        held = _split_row(page, "Validation")
        se = _se_cells(held)
        assert len(se) == 1, se
        assert se[0] in note, (se, note)
        assert _se_cells(_split_row(page, "Train")) == []
        text = _popover_text(page, held.locator("span.report-se"))
        assert re.fullmatch(
            r"From each row's own change in deviance: t -?\d+\.\d on 300 rows\. "
            r"Per unit of weight: [+-][\d.]+ ± [\d.]+\.",
            text,
        ), text


def test_refit_offsets_shows_the_share_of_the_edit_the_refit_undid(mean_page):
    """E4. After an edit on a Poisson GLM, Refit offsets adds the tile "Undone by the refit"
    to the refit's summary, reading the share Python sent, with its popover."""
    with mean_page(_poisson_glm_session) as page:
        page.locator("#summaryTab").click()
        page.locator('#summaryFrame[aria-busy="false"]').wait_for(state="attached")
        assert page.locator(".summary-tile-refit").count() == 0
        with page.expect_response(
            lambda response: urlsplit(response.url).path == "/refit_offset"
        ) as answered:
            page.locator("#refitOffset").click()
        undo = answered.value.json()["refit_undo"]
        tile = page.locator(".summary-tile-refit")
        tile.wait_for()
        assert tile.locator("span").inner_text() == "Undone by the refit"
        value = tile.locator("strong").inner_text()
        match = re.fullmatch(r"(-?[\d.]+)% ± ([\d.]+)%", value)
        assert match, value
        shown = float(match.group(1))
        decimals = len(match.group(1).partition(".")[2])
        assert abs(shown - 100 * undo["share"]) <= 0.5 * 10**-decimals
        assert _popover_text(page, tile).startswith("How much of your edit the refit's other")


def test_refit_undo_tile_shows_its_whole_value(mean_page):
    """E4. At the editor's default width the tile "Undone by the refit" shows its whole value,
    the ± included: 13.34% ± 0.10%, as the acceptance run read it, is not cut short."""
    with mean_page(_poisson_glm_session) as page:

        def answer(route) -> None:
            response = route.fetch()
            payload = response.json()
            payload["refit_undo"] = {**payload["refit_undo"], "share": 0.1334, "se": 0.001}
            route.fulfill(response=response, json=payload)

        page.route("**/refit_offset", answer)
        page.locator("#summaryTab").click()
        page.locator('#summaryFrame[aria-busy="false"]').wait_for(state="attached")
        page.locator("#refitOffset").click()
        value = page.locator(".summary-tile-refit strong")
        value.wait_for()
        assert value.inner_text() == "13.34% ± 0.10%"
        widths = value.evaluate("el => [el.scrollWidth, el.clientWidth]")
        assert widths[0] <= widths[1], widths


# --------------------------------------------------------------------------- #
# Reading guides, an unscorable split (row 16, E5, L1)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("kind", "shapes", "sections"),
    [
        ("check_mean", 6, ["The band", "Shapes", "The numbers", "Notes", "Sources"]),
        ("check_exceedance", 5, ["The band", "Shapes", "The numbers", "Notes", "Sources"]),
        ("check_compare", 7, ["The band", "Shapes", "The numbers", "Readings", "Notes", "Sources"]),
    ],
)
def test_each_new_views_reading_guide_opens_on_a_click_only(mean_page, kind, shapes, sections):
    """Row 16. Opening the view, hovering its button and the plot open nothing; a click opens
    the guide: the band first, then the shapes, the numbers, and the sources last."""
    with mean_page(_edited_session) as page:
        if kind == "check_mean":
            _overview(page)
            key = kind
        else:
            _open_picker(page)
            if kind == "check_compare":
                _add_compare(page)
                key = COMPARE
            else:
                key = _add_threshold(page, "12")
                page.keyboard.press("Escape")
        _open_graph(page, key)
        button = page.locator("#checkGuide")
        button.hover()
        page.locator("#checkFrame svg.check-plot").hover()
        assert page.locator("#checkGuidePanel").is_hidden()
        assert button.get_attribute("aria-pressed") == "false"
        button.click()
        page.locator("#checkGuidePanel").wait_for(state="visible")
        assert page.evaluate(_GUIDE) == [sections, shapes]


def test_help_link_for_a_graph_not_added_opens_the_choice_at_it(mean_page):
    """L1. Help's Reading guide link for Exceedance reliability, not added, opens "+" at that
    graph rather than an empty view."""
    with mean_page() as page:
        _overview(page)
        page.locator("#editorTab").click()
        page.locator("#helpTab").click()
        page.locator("#helpPane").wait_for(state="visible")
        page.locator('#helpPane [data-guide-open="check_exceedance"]').click()
        page.locator(PICKER).wait_for(state="visible")
        page.locator(f"{PICKER} input[data-threshold]").wait_for()
        assert page.locator(f"{PICKER} .graph-input-head").inner_text() == "Threshold"


def test_an_unscorable_split_gives_every_new_card_the_split_sentence(mean_page):
    """E5. Validation rows holding a level the fit never saw: Mean reliability, Exceedance
    reliability and Edit against fit each give Validation's own sentence, never an internal
    error."""
    with mean_page(lambda: _shifted_session(edit=True, unseen=True)) as page:
        _open_overview(page)
        page.locator(
            '#assessCards [data-card="check_mean"]:not([data-freshness="loading"])'
        ).wait_for()
        open_report(page, "validation")
        wait_for_report(page, "validation")
        sentence = _split_row(page, "Validation").locator("td.report-note").inner_text()
        assert sentence
        page.locator('[data-assess-entry="assess"]').click()
        page.locator("#assessCards [data-plus]").click()
        page.locator(PICKER).wait_for(state="visible")
        threshold = _add_threshold(page, "12")
        _add_compare(page)
        for key in ("check_mean", threshold, COMPARE):
            note = _card(page, key).locator(".assess-card-note").inner_text()
            assert note == sentence, (key, note)
            assert "internal" not in note.lower()
