"""Assess's threshold views in the browser: Calibration by threshold from "+", and Edit against
fit's By threshold mode, both asked only when their view is opened, read as a user sees them at
1,278 px. Rows of stage 6's acceptance table (model-checking row 29)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from tests._lss_editor_fixtures import no_distribution_case, open_case
from tests.editor._editor_waits import wait_for_interception
from tests.editor.test_editor_assess_add_graph_browser import PICKER
from tests.editor.test_editor_assess_checks_browser import _average_mean_x, _open_overview
from tests.editor.test_editor_assess_mean_browser import (
    _FACE,
    _GUIDE,
    COMPARE,
    OVERVIEW_SETTLED,
    _add_compare,
    _card,
    _edited_session,
    _nb_session,
    _open_graph,
    _open_picker,
    _overview,
    _report_requests,
    _shifted_session,
    _wait_current,
)
from tests.test_editor_checks import GROUPS, _calm_case, _session
from tests.test_editor_mean_checks import _two_nb_models

import superglm as sg
from superglm.editor import EditorSession

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

CARD = "check_threshold_calibration:"
FACET = "check_compare_threshold:"
THRESHOLD_REPORTS = ("check_threshold_calibration", "check_compare_threshold")
NOT_READ = "Not read yet · open it to compute"
READING = (
    "Reading every row at 200 thresholds, with 39 redraws behind the luck line. On a large "
    "split this takes several seconds."
)
NO_WEIGHTED_CARD = (
    "This model's family has no distribution function under weights other than 1, so it has "
    "no calibration by threshold."
)
NO_MODE = "This model's family has no distribution function, so it has no By threshold mode."
# The subpaths of each role's path in the drawn plot: one per bar, tick or dot.
_SUBPATHS = """() => Object.fromEntries([...document.querySelectorAll("#checkFrame svg.check-plot path")]
  .map((path) => [path.getAttribute("class").replace(/^check-/, ""),
    (path.getAttribute("d").match(/M/g) || []).length]))"""


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #


def _calm_session() -> EditorSession:
    """A Gamma fit of Gamma amounts read on 200 validation rows: a calibrated model."""
    return _session(_calm_case())


def _train_only_session() -> EditorSession:
    """The calm fit opened with its 600 fitted rows alone, so every check reads Train."""
    case = _calm_case()
    return EditorSession.from_model(case.lss, train_data=(case.train.X, case.train.y))


def _weighted_nb_session() -> EditorSession:
    """The edited negative binomial of ``_nb_session``, read on validation rows with prior weights
    of 1, 2 or 3; the family gives a distribution function under them. Each row's response is a
    rate (count divided by weight), so its thresholds are amounts, not whole counts."""
    full, _flat, held, (X, y) = _two_nb_models()
    weights = np.random.default_rng(3).integers(1, 4, len(held.y)).astype(np.float64)
    session = EditorSession.from_model(
        full, train_data=(X, y), validation_data=(held.X, held.y, weights)
    )
    session.select_indices("mean:g", [0])
    session.shift("mean:g", 0.2)
    return session


def _weighted_lognormal_session() -> EditorSession:
    """A LogNormalLS read on 200 validation rows under prior weights between 0.5 and 2."""
    rng = np.random.default_rng(24)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 500), "x": rng.uniform(0.0, 1.0, 500)})
    y = 2.0 * np.where(X["g"] == "b", 1.5, 1.0) * np.exp(0.4 * rng.normal(size=500))
    family = sg.LogNormalLS()
    lss = sg.SuperLSS(family, family.mean(sg.cat("g"), sg.s("x", k=5)), family.scale()).fit(
        X.iloc[:300], y[:300], lambdas={"mean:x#wiggle": 1.0}
    )
    return EditorSession.from_model(
        lss,
        train_data=(X.iloc[:300], y[:300]),
        validation_data=(X.iloc[300:].reset_index(drop=True), y[300:], rng.uniform(0.5, 2.0, 200)),
    )


def _no_distribution_session() -> EditorSession:
    """The GaussianLS example of ``no_distribution_case()``, whose family declares no distribution
    function, with the first four points of the ``location:age`` curve shifted by 0.2."""
    session = open_case(no_distribution_case())
    session.select_indices("location:age", [0, 1, 2, 3])
    session.shift("location:age", 0.2)
    return session


@pytest.fixture
def threshold_page(chromium_browser):
    """``with threshold_page(build) as page``: the editor of ``build()``'s session, 1,278 px
    wide, every page error recorded and none allowed."""
    from tests.editor.test_editor_assess_add_graph_browser import open_graph_page

    return lambda build=_shifted_session: open_graph_page(chromium_browser, build)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _threshold_asks(asked: list[tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
    return [ask for ask in asked if ask[0] in THRESHOLD_REPORTS]


def _add_card(page) -> None:
    """Add Calibration by threshold from the open "+", which a click on its row does, and close
    the choice once its card is in the list."""
    page.locator(f'{PICKER} [data-pick-kind="check_threshold_calibration"]').click()
    _card(page, CARD).wait_for()
    page.keyboard.press("Escape")


def _add_compare_from_plus(page) -> None:
    """Open "+" again and add Edit against fit, waiting for its answer."""
    page.locator("#assessCards [data-plus]").click()
    page.locator(PICKER).wait_for(state="visible")
    _add_compare(page)


def _hold(page, report: str) -> list:
    """Hold each /report for ``report`` until released; every other request goes through.
    ``window.__heldThreshold`` counts the requests held since the page last loaded."""
    wait_for_interception(page)
    page.evaluate("() => { window.__heldThreshold = 0; }")
    held = []

    def hold(route) -> None:
        if (route.request.post_data_json or {}).get("report") == report:
            held.append(route)
            page.evaluate("() => { window.__heldThreshold = (window.__heldThreshold ?? 0) + 1; }")
        else:
            route.continue_()

    page.route("**/report", hold)
    return held


def _wait_held(page, count: int = 1) -> None:
    page.wait_for_function("count => window.__heldThreshold >= count", arg=count)


def _release(page, held: list) -> None:
    page.unroute("**/report")
    for route in held:
        route.continue_()


def _open_view(page, key: str) -> None:
    """Open ``key`` from the Assess list, without waiting for what it draws."""
    page.locator(f'#assessRows [data-assess-entry="{key}"]').click()
    page.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")


def _drawn(page) -> None:
    page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for(state="attached")


def _mode(page, mode: str) -> None:
    page.locator(f'#checkMeanControls button[data-mode="{mode}"]').click()
    page.locator(f'#checkMeanControls button[data-mode="{mode}"][aria-pressed="true"]').wait_for()


def _reading(page, reading: str) -> None:
    """Choose Calibration by threshold's reading, which redraws the plot in the same task."""
    page.locator(f'#checkMeanControls button[data-reading="{reading}"]').click()
    pressed = f'#checkMeanControls button[data-reading="{reading}"][aria-pressed="true"]'
    page.locator(pressed).wait_for()


def _titles(page) -> list[str]:
    """The texts of the open view's plot."""
    return page.locator("#checkFrame svg.check-plot text").all_text_contents()


def _two_frames(page) -> None:
    page.evaluate(
        "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )


def _corner(page) -> dict[str, str]:
    names = page.locator("#checkNotes .check-corner dt").all_inner_texts()
    values = page.locator("#checkNotes .check-corner dd").all_inner_texts()
    return dict(zip(names, values, strict=True))


# --------------------------------------------------------------------------- #
# The overview helper (#844's rule, with the on-open exception)
# --------------------------------------------------------------------------- #


def test_the_overview_helper_waits_for_every_card_but_one_asked_on_open(threshold_page):
    """The tests' overview wait passes over Calibration by threshold, which stays unread by
    design, and still waits for every card the overview asks: with Actual over expected's
    answer held it is false, and true once that answer lands. Mutations: the on-open card not
    passed over -> false with every asked card settled; every card passed over -> true while
    Actual over expected is held."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        assert _card(page, CARD).get_attribute("data-asked") == "on-open"
        assert _card(page, CARD).get_attribute("data-freshness") == "idle"
        assert page.evaluate(OVERVIEW_SETTLED) is True
        held = _hold(page, "check_ae")
        page.reload(wait_until="domcontentloaded")
        page.locator("#chart path.edited").first.wait_for(state="attached")
        _open_overview(page)
        _wait_held(page)
        assert _card(page, "check_ae").get_attribute("data-freshness") in ("idle", "updating")
        assert page.evaluate(OVERVIEW_SETTLED) is False
        _release(page, held)
        page.wait_for_function(OVERVIEW_SETTLED)
        assert _card(page, "check_ae").get_attribute("data-freshness") == "current"


# --------------------------------------------------------------------------- #
# Calibration by threshold (rows 1-3, 5, 6, 8, 13, 15, 16)
# --------------------------------------------------------------------------- #


def test_adding_calibration_by_threshold_asks_nothing(threshold_page):
    """Row 1. "+" → Calibration by threshold gives a card under Calibration that reads "Not read
    yet · open it to compute", with no flag, and sends no request. A graph added after it,
    Edit against fit, is asked and answers, so any ask the page queued for the card has been
    sent by then. Mutation: the stale-report queue not passing over on-open keys
    (`reportsLeftStale`) -> the card is asked on adding."""
    with threshold_page() as page:
        _open_picker(page)
        asked = _report_requests(page)
        _add_card(page)
        card = _card(page, CARD)
        assert card.locator(".assess-card-title").inner_text() == "Calibration by threshold"
        assert card.locator(".assess-card-value").inner_text() == NOT_READ
        assert card.get_attribute("data-flagged") != "true"
        entry = page.locator(
            f'#assessList [data-assess-group="calibration"] [data-assess-entry="{CARD}"]'
        )
        assert entry.count() == 1
        _add_compare_from_plus(page)
        page.wait_for_function(OVERVIEW_SETTLED)
        assert asked == [("check_compare", [])]
        assert card.get_attribute("data-freshness") == "idle"


def test_opening_the_card_asks_once_and_draws_its_luck_line(threshold_page):
    """Row 2. Opening the card shows the moving bar and the sentence while it reads, then the
    line and its dashed luck line, against the luck line until Where the score is lost is
    chosen, the corner's MCB, luck line, p, DSC, UNC and CRPS, and on the card where MCB is
    above the luck line and the share of rows there, with the orange dot. One request, held to
    see the bar; the reading asks nothing. Mutation: `showView` not asking the view it opens ->
    no request, the view stays unread."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        asked = _report_requests(page)
        held = _hold(page, "check_threshold_calibration")
        _open_view(page, CARD)
        _wait_held(page)
        page.locator("#checkProgress").wait_for(state="visible")
        assert page.locator("#checkFreshness").inner_text() == READING
        _release(page, held)
        _drawn(page)
        assert page.locator("#checkProgress").is_hidden()
        assert _threshold_asks(asked) == [("check_threshold_calibration", [])]
        assert asked == [("check_threshold_calibration", [])]
        drawn = page.evaluate(_SUBPATHS)
        # A multiple far below the luck line leaves the plot at its foot, which breaks the line.
        assert drawn["line"] >= 1 and drawn["reference"] == 1
        assert page.locator("#checkFrame path.check-reference").evaluate(
            "path => getComputedStyle(path).strokeDasharray"
        ) not in ("", "none")
        assert "Times the luck line (log scale)" in _titles(page)
        luck = '#checkMeanControls button[data-reading="luck"][aria-pressed="true"]'
        assert page.locator(luck).count() == 1
        _reading(page, "score")
        assert any(title.startswith("Miscalibration × ") for title in _titles(page))
        _reading(page, "luck")
        assert "Times the luck line (log scale)" in _titles(page)
        assert asked == [("check_threshold_calibration", [])]
        assert list(_corner(page)) == ["MCB", "DSC", "UNC", "CRPS on the thresholds"]
        # The view draws a luck line, and its Highlight switch says so.
        assert (
            page.locator("#checkHighlight").inner_text().strip() == "Highlight above the luck line"
        )
        assert (
            page.locator("#checkNotes")
            .inner_text()
            .count("CRPS on the thresholds = MCB − DSC + UNC")
            == 1
        )
        page.locator('#assessList [data-assess-entry="assess"]').click()
        page.locator(f'#assessCards [data-card="{CARD}"][data-freshness="current"]').wait_for()
        card = _card(page, CARD)
        value = card.locator(".assess-card-value").inner_text()
        face = page.evaluate(_FACE, ["check_threshold_calibration", []])
        assert value == face["value"]
        assert card.locator(".assess-card-note").inner_text() == face["note"]
        assert re.fullmatch(
            r"Above the luck line(( in \d+ stretches)? from \S+ to \S+, a range holding .+"
            r"| at \S+, which .+ ha(s|ve))",
            value,
        ), value
        assert re.fullmatch(
            r"MCB on the thresholds \S+ against luck \S+.* · p \S+", face["note"]
        ), face["note"]
        assert card.get_attribute("data-flagged") == "true"
        assert card.locator(".assess-flag").is_visible()


def test_calibration_on_fitted_rows_reads_the_models_own_law(threshold_page):
    """Row 3. With the fitted rows alone, the view reads Train and draws the same chart, its
    luck line from the model's own law. Mutation: the held-out route on fitted rows -> the
    body's luck line is simulated."""
    with threshold_page(_train_only_session) as page:
        _open_overview(page)
        page.wait_for_function(OVERVIEW_SETTLED)
        page.locator("#assessCards [data-plus]").click()
        page.locator(PICKER).wait_for(state="visible")
        _add_card(page)
        _open_view(page, CARD)
        _drawn(page)
        assert page.locator("#checkSplit").inner_text().startswith("Train")
        drawn = page.evaluate(_SUBPATHS)
        # A multiple far below the luck line leaves the plot at its foot, which breaks the line.
        assert drawn["line"] >= 1 and drawn["reference"] == 1
        body = page.evaluate(
            """async () => {
              const token = new URLSearchParams(location.search).get("token") || "";
              const reply = await fetch("/report", { method: "POST",
                headers: { "Content-Type": "application/json", "X-SuperGLM-Editor-Token": token },
                body: JSON.stringify({ report: "check_threshold_calibration", inputs: [] }) });
              return (await reply.json()).models.edited; }"""
        )
        assert body["level_source"] == "known"
        assert body["scores"]["totals"]["a"]["luck_source"] == "model_law"


def test_a_calibrated_model_reads_none_above_the_luck_line(threshold_page):
    """Row 5. A calibrated Gamma reads "Not above the luck line at any threshold", no dot.
    Mutation: the card's flag read from the total's p rather than `outside` -> it is flagged."""
    with threshold_page(_calm_session) as page:
        _open_picker(page)
        _add_card(page)
        _open_view(page, CARD)
        _drawn(page)
        page.locator('#assessList [data-assess-entry="assess"]').click()
        page.locator(f'#assessCards [data-card="{CARD}"][data-freshness="current"]').wait_for()
        card = _card(page, CARD)
        assert card.locator(".assess-card-value").inner_text() == (
            "Not above the luck line at any threshold"
        )
        assert card.get_attribute("data-flagged") == "false"
        assert card.locator(".assess-flag").count() == 0 or card.locator(".assess-flag").is_hidden()


def test_counts_draw_bars_with_a_tick_each_in_both_views(threshold_page):
    """Rows 6 and 11. For counts, Calibration by threshold's first read names no grid (a count
    model under weights other than 1 reads 200 thresholds), then draws a bar per count from 0
    rising or falling from the luck line at 1, and read where the score is lost, with a dashed
    luck tick on each, over "Threshold (count)"; its card names the counts above the luck line
    in events. By threshold draws the edit's and the fit's bars in pairs above, and below a
    difference bar per count inside its two bands. Mutation: the count axis drawn as amounts ->
    a line, no bars."""
    with threshold_page(_nb_session) as page:
        _open_picker(page)
        _add_card(page)
        _add_compare_from_plus(page)
        held = _hold(page, "check_threshold_calibration")
        _open_view(page, CARD)
        _wait_held(page)
        page.locator("#checkProgress").wait_for(state="visible")
        reading = page.locator("#checkFreshness").inner_text()
        assert reading.startswith("Reading every row, with 39 redraws"), reading
        _release(page, held)
        _drawn(page)
        drawn = page.evaluate(_SUBPATHS)
        bars = drawn["edited"] + drawn.get("outside", 0)
        assert bars >= 2 and drawn["reference"] == 1 and "line" not in drawn
        _reading(page, "score")
        drawn = page.evaluate(_SUBPATHS)
        assert drawn["edited"] + drawn.get("outside", 0) == bars and drawn["reference"] == bars
        titles = _titles(page)
        assert "Threshold (count)" in titles and "Events" not in titles
        _open_graph(page, COMPARE)
        _mode(page, "threshold")
        page.locator(
            '#checkFrame[data-freshness="current"] svg.check-plot path.check-original-interval'
        ).wait_for(state="attached")
        drawn = page.evaluate(_SUBPATHS)
        pairs = drawn["original-interval"]
        assert pairs >= 2
        assert drawn["edited"] == 2 * pairs  # the edit's bar above, its difference below
        assert drawn["band"] == pairs and drawn["band-inner"] == pairs
        assert "outside" not in drawn and "line" not in drawn
        page.locator('#assessList [data-assess-entry="assess"]').click()
        value = _card(page, CARD).locator(".assess-card-value").inner_text()
        assert value == "Not above the luck line at any count" or re.fullmatch(
            r"Above the luck line(( in \d+ stretches)? from \d+ to \d+ events?, a range holding .+"
            r"| at \d+ events?, which .+ ha(s|ve))",
            value,
        ), value


def test_an_edit_leaves_an_open_threshold_view_to_update(threshold_page, choose_feature):
    """Row 8. Calibration by threshold open in the Assess window; an edit in the main window
    leaves it "From before your last edit." with Update, and asks nothing until Update, then
    once. Mutation: a lapse asking an on-open key again (`reportsLeftStale`) -> it is asked
    on the edit."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        with page.expect_popup() as opened:
            page.locator("#assessOverview [data-assess-window]").click()
        popup = opened.value
        popup.errors = []
        popup.on("pageerror", lambda error: popup.errors.append(str(error)))
        _card(popup, CARD).wait_for()
        popup.wait_for_function(OVERVIEW_SETTLED)
        _open_view(popup, CARD)
        _drawn(popup)
        asked = _report_requests(popup)
        _average_mean_x(page, choose_feature)
        popup.locator("#checkFreshness", has_text="From before your last edit.").wait_for()
        update = popup.locator("#checkUpdate")
        assert update.is_visible()
        popup.wait_for_function(OVERVIEW_SETTLED)
        _two_frames(popup)
        assert _threshold_asks(asked) == []
        update.click()
        _drawn(popup)
        assert update.is_hidden()
        assert _threshold_asks(asked) == [("check_threshold_calibration", [])]
        assert popup.errors == []


def test_a_threshold_view_opened_in_a_new_window_reads_without_update(threshold_page):
    """Open in new window from Calibration by threshold opens the Assess window on that view,
    before the window has its first snapshot; the view is read once the snapshot is in, as
    opening it is, without Update. Mutation: the Assess window not asking its shown view after
    the first load -> the view stays "Not read yet" with no request."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        _open_view(page, CARD)
        _drawn(page)
        with page.expect_popup() as opened:
            page.locator("#checkPanel [data-assess-window]").click()
        popup = opened.value
        popup.errors = []
        popup.on("pageerror", lambda error: popup.errors.append(str(error)))
        popup.locator(f'#checkPanel[data-report="{CARD}"]').wait_for(state="visible")
        _drawn(popup)
        assert popup.locator("#checkUpdate").is_hidden()
        assert "Times the luck line (log scale)" in _titles(popup)
        assert popup.errors == []


def test_a_model_without_a_distribution_function_says_why(threshold_page):
    """Row 13. Under prior weights other than 1 a lognormal has no distribution function, so
    opening Calibration by threshold gives the card its sentence, unflagged. On a family with no
    distribution function at all, Edit against fit offers no By threshold button, shows one line
    saying why and sends no threshold request. Mutation: the reason line dropped -> no line."""
    with threshold_page(_weighted_lognormal_session) as page:
        _open_picker(page)
        _add_card(page)
        _open_view(page, CARD)
        page.locator('#checkFrame[data-freshness="current"]').wait_for()
        page.locator('#assessList [data-assess-entry="assess"]').click()
        card = _card(page, CARD)
        page.locator(f'#assessCards [data-card="{CARD}"][data-freshness="current"]').wait_for()
        assert NO_WEIGHTED_CARD in card.inner_text()
        assert card.get_attribute("data-flagged") != "true"
    with threshold_page(_no_distribution_session) as page:
        _open_picker(page)
        asked = _report_requests(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        modes = page.locator("#checkMeanControls button[data-mode]")
        assert modes.evaluate_all("nodes => nodes.map((n) => n.dataset.mode)") == ["mean"]
        assert page.locator("#checkMeanControls .check-mode-note").inner_text() == NO_MODE
        assert _threshold_asks(asked) == []


def test_a_count_model_under_prior_weights_reads_by_threshold(threshold_page):
    """Under prior weights a negative binomial has a distribution function, so Edit against fit
    offers both Mean and By threshold. By threshold draws the edit's and the fit's curves as
    lines (as for amounts), not one bar per count, and its axis is not "Threshold (count)".
    Mutation: the family's distribution function under prior weights removed -> Mean is the only
    mode offered."""
    with threshold_page(_weighted_nb_session) as page:
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        modes = page.locator("#checkMeanControls button[data-mode]")
        assert modes.evaluate_all("nodes => nodes.map((n) => n.dataset.mode)") == [
            "mean",
            "threshold",
        ]
        _mode(page, "threshold")
        page.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        drawn = page.evaluate(_SUBPATHS)
        assert drawn["line"] == 2 and drawn["original"] == 1
        assert "Threshold (count)" not in _titles(page)


def test_a_check_answers_while_a_threshold_body_computes(threshold_page, choose_feature):
    """Row 15. With Calibration by threshold still computing (its answer held), going back and
    opening the Q-Q plot after an edit draws the Q-Q plot: neither the page nor Python makes it
    wait behind the threshold body. Mutation: the drain awaiting an on-open ask -> the Q-Q plot
    is never asked while the threshold body is held."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        held = _hold(page, "check_threshold_calibration")
        _open_view(page, CARD)
        _wait_held(page)
        _average_mean_x(page, choose_feature)
        page.locator("#assessTab").click()
        page.locator('#assessList [data-assess-entry="check_qq"]').click()
        page.locator('#checkPanel[data-report="check_qq"]').wait_for(state="visible")
        _drawn(page)
        assert page.evaluate("() => window.__heldThreshold") == 1
        assert len(held) == 1
        _release(page, held)


def test_reload_asks_no_threshold_body(threshold_page):
    """Row 16. A reload with the card added and once read opens Assess with nothing computed:
    the card reads "Not read yet" and no threshold request is sent. Mutation: a load asking every
    shown graph (the overview's ask not passing over on-open keys) -> it is asked."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        _open_view(page, CARD)
        _drawn(page)
        asked = _report_requests(page)
        page.reload(wait_until="domcontentloaded")
        page.locator("#chart path.edited").first.wait_for(state="attached")
        _overview(page)
        _two_frames(page)
        assert _card(page, CARD).locator(".assess-card-value").inner_text() == NOT_READ
        assert _threshold_asks(asked) == []


# --------------------------------------------------------------------------- #
# Edit against fit, By threshold (rows 9, 10, 12)
# --------------------------------------------------------------------------- #


def test_by_threshold_asks_once_draws_two_panels_and_is_kept(threshold_page):
    """Rows 9 and 10. After the edit, Mode → By threshold shows the bar while it reads, then
    the edit's and the fit's Brier curves above, the difference in its two bands below, no
    orange, and the CRPS line: one request. Back to Mean and By threshold again send nothing.
    Mutations: the Mode handler not asking -> no request; the facet's evidence not kept beside
    its parent -> asked again."""
    with threshold_page(_edited_session) as page:
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        asked = _report_requests(page)
        held = _hold(page, "check_compare_threshold")
        _mode(page, "threshold")
        _wait_held(page)
        page.locator("#checkProgress").wait_for(state="visible")
        assert (
            page.locator("#checkFreshness")
            .inner_text()
            .startswith(
                "Reading every row at 200 thresholds for the current model and the original."
            )
        )
        _release(page, held)
        _drawn(page)
        page.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        assert asked == [("check_compare_threshold", [])]
        drawn = page.evaluate(_SUBPATHS)
        assert drawn["line"] == 2 and drawn["original"] == 1
        assert drawn["band"] == 1 and drawn["band-inner"] == 1
        assert "outside" not in drawn
        score = page.locator("#checkNotes .check-score").inner_text()
        assert re.fullmatch(
            r"these data prefer the (original|current model) by \S+( ± \S+)? · t \d+\.\d",
            score,
        ), score
        assert page.locator("#checkNotes").inner_text().count("CRPS from the row scores:") == 1
        _mode(page, "mean")
        _drawn(page)
        _mode(page, "threshold")
        page.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        _two_frames(page)
        assert asked == [("check_compare_threshold", [])]


def test_split_the_gap_by_gives_one_crps_row_per_group(threshold_page):
    """Row 12. In By threshold, Split the gap by: year asks the split once and draws one CRPS
    row per year under the CRPS line. Mutation: the retarget not asking the shown facet -> the
    view keeps the unsplit body."""
    with threshold_page(_edited_session) as page:
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        _mode(page, "threshold")
        page.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        asked = _report_requests(page)
        page.locator("#checkMeanControls select[data-split]").select_option("year")
        page.locator('#checkPanel[data-report="check_compare:year"]').wait_for(state="visible")
        page.locator("#checkNotes table").wait_for()
        assert ("check_compare_threshold", ["year"]) in asked
        assert len(_threshold_asks(asked)) == 1
        rows = page.locator("#checkNotes table tbody tr")
        names = [rows.nth(i).locator("th, td").first.inner_text() for i in range(rows.count())]
        assert sorted(names) == ["2021", "2022", "2023"]
        assert (
            page.locator(
                '#checkMeanControls button[data-mode="threshold"][aria-pressed="true"]'
            ).count()
            == 1
        )


# --------------------------------------------------------------------------- #
# Reading guides (row 17)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("view", "sections"),
    [
        ("calibration", ["The luck line", "Shapes", "The numbers", "Notes", "Sources"]),
        ("by_threshold", ["The band", "Shapes", "The numbers", "Readings", "Notes", "Sources"]),
    ],
)
def test_each_threshold_views_reading_guide_opens_on_a_click_only(threshold_page, view, sections):
    """Row 17. Hovering the Reading guide button and the plot opens nothing; a click opens the
    view's own guide: the luck line or band first, six shapes, the numbers and the sources
    last. Mutation: the By threshold guide removed -> Edit against fit's opens in its mode."""
    with threshold_page(_edited_session) as page:
        _open_picker(page)
        if view == "calibration":
            _add_card(page)
            _open_view(page, CARD)
            _drawn(page)
            title = "Calibration by threshold"
        else:
            _add_compare(page)
            _open_graph(page, COMPARE)
            _mode(page, "threshold")
            page.locator("#checkFrame svg.check-plot path.check-original").wait_for(
                state="attached"
            )
            title = "Edit against fit, By threshold"
        button = page.locator("#checkGuide")
        button.hover()
        page.locator("#checkFrame svg.check-plot").hover()
        assert page.locator("#checkGuidePanel").is_hidden()
        button.click()
        page.locator("#checkGuidePanel").wait_for(state="visible")
        assert page.evaluate(_GUIDE) == [sections, 6]
        assert title in page.locator("#checkGuidePanel").inner_text()


# --------------------------------------------------------------------------- #
# The on-open lifecycle as the page shows it: queued, interrupted, undo, another
# window's split, Help's guide link
# --------------------------------------------------------------------------- #


def test_an_open_waiting_behind_a_check_says_it_is_reading(threshold_page):
    """An open made while another check's request is in flight waits its turn, and says so: the
    reading line and the moving bar, the frame busy and queued, not "Not read yet". Forced by
    holding Actual over expected's answer. Mutation: a queued body read as unread
    (`onOpenStatus`) -> "Not read yet." with Update."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        held = _hold(page, "check_ae")
        page.reload(wait_until="domcontentloaded")
        page.locator("#chart path.edited").first.wait_for(state="attached")
        _open_overview(page)
        _wait_held(page)
        _open_view(page, CARD)
        page.locator('#checkFrame[data-freshness="queued"][aria-busy="true"]').wait_for(
            state="attached"
        )
        assert page.locator("#checkProgress").is_visible()
        assert page.locator("#checkFreshness").inner_text() == READING
        assert page.locator("#checkUpdate").is_hidden()
        _release(page, held)
        _drawn(page)


def test_an_edit_during_a_first_read_leaves_it_interrupted(threshold_page, choose_feature):
    """Calibration by threshold's first read, open in the Assess window, is overtaken by an edit
    in the main window: the view says "Interrupted before it finished." with Update, draws no
    earlier body and gives no time; the late answer changes none of that, and Update asks once.
    Forced by holding the read. Mutation: an interrupted first read said as an earlier result
    -> "From before your last edit."."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        with page.expect_popup() as opened:
            page.locator("#assessOverview [data-assess-window]").click()
        popup = opened.value
        _card(popup, CARD).wait_for()
        popup.wait_for_function(OVERVIEW_SETTLED)
        held = _hold(popup, "check_threshold_calibration")
        _open_view(popup, CARD)
        _wait_held(popup)
        _average_mean_x(page, choose_feature)
        status = popup.locator("#checkFreshness")
        popup.locator("#checkFreshness", has_text="Interrupted before it finished.").wait_for()
        update = popup.locator("#checkUpdate")
        assert update.is_visible() and popup.locator("#checkProgress").is_hidden()
        assert popup.locator("#checkFrame svg.check-plot").count() == 0
        asked = _report_requests(popup)
        _release(popup, held)
        popup.wait_for_function(OVERVIEW_SETTLED)
        _two_frames(popup)
        assert status.inner_text() == "Interrupted before it finished."
        update.click()
        _drawn(popup)
        assert _threshold_asks(asked) == [("check_threshold_calibration", [])]
        assert "Last time" not in status.inner_text()


def test_undo_to_the_fit_takes_by_threshold_back_to_mean(threshold_page, choose_feature):
    """With By threshold on screen, an Undo back to the fitted model leaves nothing to compare:
    the Mode goes back to Mean once Edit against fit answers, and the view gives the reason.
    Mutation: a refusal read as an answer not yet in (`syncCompareView`) -> By threshold
    stays pressed."""
    with threshold_page() as page:
        _average_mean_x(page, choose_feature)
        _open_picker(page)
        _add_compare(page)
        _open_graph(page, COMPARE)
        _mode(page, "threshold")
        page.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        page.keyboard.press("Control+z")
        page.locator("#checkFrame", has_text="There is nothing to compare").wait_for()
        pressed = page.locator(
            '#checkMeanControls button[data-mode="threshold"][aria-pressed="true"]'
        )
        page.wait_for_function(
            """() => !document.querySelector(
                 '#checkMeanControls button[data-mode="threshold"][aria-pressed="true"]')"""
        )
        assert pressed.count() == 0


def test_a_split_changed_in_the_main_window_is_read_in_the_second(threshold_page):
    """The Assess window shows By threshold; Split the gap by: year, chosen in the main window,
    moves it to the split and asks Edit against fit and then its By threshold body for year,
    with no Update. Mutation: another window's retarget asking nothing on open
    (`takeGraphChoice`) -> the facet for year is never asked."""
    with threshold_page(_edited_session) as page:
        _open_picker(page)
        _add_compare(page)
        with page.expect_popup() as opened:
            page.locator("#assessOverview [data-assess-window]").click()
        popup = opened.value
        _wait_current(popup, COMPARE)
        _open_graph(popup, COMPARE)
        _mode(popup, "threshold")
        popup.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        asked = _report_requests(popup)
        _open_graph(page, COMPARE)
        page.locator("#checkMeanControls select[data-split]").select_option("year")
        popup.locator('#checkPanel[data-report="check_compare:year"]').wait_for(state="visible")
        popup.locator("#checkFrame svg.check-plot path.check-original").wait_for(state="attached")
        popup.locator("#checkNotes table").wait_for()
        year = [ask for ask in asked if ask[1] == ["year"]]
        assert year == [("check_compare", ["year"]), ("check_compare_threshold", ["year"])]


def test_helps_guide_link_opens_the_calibration_guide_without_asking(threshold_page):
    """Help's Reading guide link for Calibration by threshold, added and not yet read, opens its
    view and guide and asks nothing: the view says "Not read yet." with Update. Mutation: the
    guide link opening the view as a click on it does (`showView`) -> the body is asked."""
    with threshold_page() as page:
        _open_picker(page)
        _add_card(page)
        asked = _report_requests(page)
        page.locator("#editorTab").click()
        page.locator("#helpTab").click()
        page.locator("#helpPane").wait_for(state="visible")
        page.locator('#helpPane [data-guide-open="check_threshold_calibration"]').click()
        page.locator(f'#checkPanel[data-report="{CARD}"]').wait_for(state="visible")
        page.locator("#checkGuidePanel").wait_for(state="visible")
        assert page.locator("#checkFreshness").inner_text() == "Not read yet."
        assert page.locator("#checkUpdate").is_visible()
        page.locator('#assessList [data-assess-entry="assess"]').click()
        _add_compare_from_plus(page)
        assert _threshold_asks(asked) == []
