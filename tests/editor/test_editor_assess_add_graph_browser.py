"""Assess's "+" card: the choice of graphs, an added graph's card, list entry and view, and the
choice kept by this browser across a reload and a second window."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from tests.editor._editor_waits import hold_requests
from tests.editor.assess_table import bare_glm_session
from tests.editor.test_editor_assess_checks_browser import (
    _average_mean_x,
    _open_overview,
    _report_requests,
    _wrong_session,
)
from tests.test_editor_checks import LAMBDA, SEED

from superglm import GammaLS, SuperLSS, cat, s
from superglm.editor import EditorSession

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

DEFAULTS = (
    "check_qq",
    "check_pit",
    "check_ae",
    "check_mean",
    "check_calibration",
    "check_residuals",
)
MAP = "check_residual_map:x|g"
WORM = "check_worm:g"
PICKER = "#graphPicker"


@contextmanager
def open_graph_page(browser, build=_wrong_session):
    """The editor of ``build()``'s session, 1278 px wide, every page error recorded in
    ``page.errors`` and none allowed."""
    widget = build().widget()
    try:
        page = browser.new_page(viewport={"width": 1278, "height": 860})
        page.errors = []
        page.on("pageerror", lambda error: page.errors.append(str(error)))
        try:
            page.goto(widget.app_url + "&test=1", wait_until="domcontentloaded")
            page.locator("#chart path.edited").first.wait_for(state="attached")
            yield page
            assert page.errors == []
        finally:
            page.close()
    finally:
        widget.close()


@pytest.fixture
def graph_page(chromium_browser):
    """``with graph_page(build) as page``: ``open_graph_page`` on the session's browser."""
    return lambda build=_wrong_session: open_graph_page(chromium_browser, build)


def _wait_for_defaults(page) -> None:
    for name in DEFAULTS:
        page.locator(f'#assessCards [data-card="{name}"][data-freshness="current"]').wait_for()


def _open_choice(page) -> None:
    _open_overview(page)
    _wait_for_defaults(page)
    page.locator("#assessCards [data-plus]").click()
    page.locator(PICKER).wait_for(state="visible")


def _add(page, kind: str, *inputs: str) -> None:
    """Add ``kind`` on ``inputs`` from the open choice, and wait for its card to answer."""
    page.locator(f'{PICKER} [data-pick-kind="{kind}"]').click()
    for slot, name in enumerate(inputs):
        page.locator(f'{PICKER} .graph-input[data-slot="{slot}"][data-input="{name}"]').click()
    page.locator(f'{PICKER} [data-picker="add"]').click()
    key = f"{kind}:{'|'.join(inputs)}"
    page.locator(f'#assessCards [data-card="{key}"][data-freshness="current"]').wait_for()


def _focused(page, expression: str):
    return page.evaluate(
        f"(() => {{ const node = document.activeElement; return {expression}; }})()"
    )


def _card_keys(page) -> list[str]:
    return page.locator("#assessCards [data-card]").evaluate_all(
        "nodes => nodes.map((node) => node.dataset.card)"
    )


def test_plus_card_adds_a_residual_map(graph_page):
    """ "+" is the last card and "Add a graph" the last row; Add gives the map a card and an
    entry under Residuals, with its count, and leaves the choice open."""
    with graph_page() as page:
        _open_overview(page)
        _wait_for_defaults(page)
        plus = page.locator("#assessCards [data-plus]")
        last = page.locator("#assessCards button.assess-card").last
        assert last.get_attribute("data-plus") is not None
        rows = page.locator("#assessRows [data-assess-entry]").evaluate_all(
            "nodes => nodes.filter((node) => !node.closest('[hidden]')).map((node) => node.dataset.assessEntry)"
        )
        assert rows[-1] == "add-graph"
        plus.click()
        assert page.locator(f"{PICKER} .graph-status", has_text="Shown").count() == 6
        assert page.locator(f"{PICKER} .graph-status-add").count() == 5
        _add(page, "check_residual_map", "x", "g")
        card = page.locator(f'#assessCards [data-card="{MAP}"]')
        assert card.locator(".assess-card-title").inner_text() == "Residual map · x × g"
        assert card.locator(".assess-card-value").inner_text().endswith("cells outside the band")
        entry = page.locator(
            f'#assessRows [data-assess-group="residuals"] [data-assess-entry="{MAP}"]'
        )
        assert entry.count() == 1
        assert page.locator(PICKER).is_visible()
        assert _card_keys(page)[-1] == MAP


def test_choice_opens_only_on_click_and_closes_on_escape_and_outside(graph_page):
    """No hover, focus or landing opens the choice, and opening and closing it asks nothing.
    Escape and Close give focus back to "+"; a press outside closes it and leaves focus where
    the press put it. The arrows move between its rows."""
    with graph_page() as page:
        _open_overview(page)
        _wait_for_defaults(page)
        plus = page.locator("#assessCards [data-plus]")
        asked = _report_requests(page)
        plus.hover()
        plus.focus()
        assert page.locator(PICKER).is_hidden()
        assert plus.get_attribute("aria-expanded") == "false"
        plus.click()
        page.locator(PICKER).wait_for(state="visible")
        assert plus.get_attribute("aria-expanded") == "true"
        assert _focused(page, f"Boolean(node?.closest('{PICKER}'))")
        first = _focused(page, "node?.dataset.pickKind ?? null")
        page.keyboard.press("ArrowDown")
        assert _focused(page, "node?.dataset.pickKind ?? null") not in (None, first)
        page.keyboard.press("Escape")
        page.locator(PICKER).wait_for(state="hidden")
        assert _focused(page, "node?.dataset.plus !== undefined")
        plus.click()
        page.locator(f'{PICKER} [data-picker="close"]').click()
        page.locator(PICKER).wait_for(state="hidden")
        assert _focused(page, "node?.dataset.plus !== undefined")
        plus.click()
        page.locator('#assessCards [data-card="check_qq"] .assess-card-title').dispatch_event(
            "pointerdown"
        )
        page.locator(PICKER).wait_for(state="hidden")
        assert not _focused(page, "node?.dataset.plus !== undefined")
        assert asked == []


def test_add_is_disabled_until_two_different_inputs(graph_page):
    with graph_page() as page:
        _open_choice(page)
        page.locator(f'{PICKER} [data-pick-kind="check_residual_map"]').click()
        add = page.locator(f'{PICKER} [data-picker="add"]')
        heads = page.locator(f"{PICKER} .graph-input-head").all_inner_texts()
        assert heads == ["Across", "Up"]
        kinds = page.locator(f'{PICKER} .graph-input[data-slot="0"] .graph-input-kind')
        assert kinds.all_inner_texts() == ["number", "levels"]
        assert add.get_attribute("aria-disabled") == "true"
        page.locator(f'{PICKER} .graph-input[data-slot="0"][data-input="x"]').click()
        assert add.get_attribute("aria-disabled") == "true"
        page.locator(f'{PICKER} .graph-input[data-slot="1"][data-input="x"]').click()
        assert add.get_attribute("aria-disabled") == "true"
        assert page.locator(f"{PICKER} .graph-preview").inner_text() == "Pick two different inputs"
        add.dispatch_event("click")
        assert page.locator('#assessCards [data-card^="check_residual_map"]').count() == 0
        page.locator(f'{PICKER} .graph-input[data-slot="1"][data-input="g"]').click()
        assert add.get_attribute("aria-disabled") is None
        assert page.locator(f"{PICKER} .graph-preview").inner_text() == "Residual map · x × g"


def test_remove_from_card_and_from_view(graph_page):
    """The × on a card removes the graph and its entry, and Remove in its view does too and
    goes back to the overview; neither opens the card."""
    with graph_page() as page:
        _open_choice(page)
        _add(page, "check_residual_map", "x", "g")
        _add(page, "check_worm", "g")
        page.keyboard.press("Escape")
        card = page.locator(f'#assessCards [data-card="{MAP}"]')
        remove = page.locator(f'#assessCards [data-remove="{MAP}"]')
        assert remove.get_attribute("aria-label") == "Remove Residual map · x × g"
        card.hover()
        remove.click()
        assert card.count() == 0
        assert page.locator(f'#assessRows [data-assess-entry="{MAP}"]').count() == 0
        assert page.locator("#assessOverview").is_visible()
        page.locator(f'#assessCards [data-card="{WORM}"]').click()
        page.locator(f'#checkPanel[data-report="{WORM}"]').wait_for(state="visible")
        assert page.locator("#checkTitle").inner_text() == "Worm plot · g"
        page.locator("#checkRemove").click()
        page.locator("#assessOverview").wait_for(state="visible")
        assert page.locator(f'#assessCards [data-card="{WORM}"]').count() == 0
        assert page.locator(f'#assessRows [data-assess-entry="{WORM}"]').count() == 0


def test_a_graph_removed_and_added_again_is_asked_again(graph_page):
    """A graph removed and then added again is asked for afresh and drawn current: removing it
    dropped its evidence. Fails on the unfixed page, where it waited at "Loading check..."."""
    with graph_page() as page:
        _open_choice(page)
        _add(page, "check_worm", "g")
        page.keyboard.press("Escape")
        page.locator(f'#assessCards [data-card="{WORM}"]').hover()
        page.locator(f'#assessCards [data-remove="{WORM}"]').click()
        asked = _report_requests(page)
        page.locator("#assessCards [data-plus]").click()
        _add(page, "check_worm", "g")
        assert asked == [WORM.split(":")[0]]
        page.keyboard.press("Escape")
        page.locator(f'#assessRows [data-assess-entry="{WORM}"]').click()
        page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for()


def test_hidden_default_is_restored(graph_page):
    """× on a default hides it, and the choice, opened from the list's "Add a graph" row,
    offers Restore the default graphs, which brings it back in its place."""
    with graph_page() as page:
        _open_overview(page)
        _wait_for_defaults(page)
        before = _card_keys(page)
        page.locator('#assessCards [data-card="check_qq"]').hover()
        page.locator('#assessCards [data-remove="check_qq"]').click()
        assert page.locator('#assessCards [data-card="check_qq"]').count() == 0
        assert page.locator('#assessRows [data-assess-entry="check_qq"]').is_hidden()
        page.locator('#assessRows [data-assess-entry="add-graph"]').click()
        page.locator(PICKER).wait_for(state="visible")
        assert _focused(page, f"Boolean(node?.closest('{PICKER}'))")
        qq = page.locator(f'{PICKER} [data-pick-kind="check_qq"] .graph-status')
        assert qq.inner_text() == "Add"
        page.locator(f'{PICKER} [data-picker="restore"]').click()
        page.locator('#assessCards [data-card="check_qq"]').wait_for()
        assert _card_keys(page) == before
        assert page.locator(f'{PICKER} [data-picker="restore"]').count() == 0


def test_choice_survives_reload(graph_page):
    with graph_page() as page:
        _open_choice(page)
        _add(page, "check_worm", "g")
        _add(page, "check_residual_map", "x", "g")
        page.locator('#assessCards [data-card="check_pit"]').hover()
        page.locator('#assessCards [data-remove="check_pit"]').click()
        before = _card_keys(page)
        page.reload(wait_until="domcontentloaded")
        page.locator("#chart path.edited").first.wait_for(state="attached")
        _open_overview(page)
        page.locator(f'#assessCards [data-card="{MAP}"][data-freshness="current"]').wait_for()
        assert _card_keys(page) == before
        assert page.locator(PICKER).is_hidden()


def test_second_window_follows_an_added_graph(graph_page):
    """A second (Assess) window shows a graph added and removed in the first, with no reload,
    and offers no "+", no "Add a graph" row, no Remove and no remove button on a card; an added
    graph's input selects are disabled there, and a change forced past them is set back."""
    with graph_page() as page:
        _open_overview(page)
        _wait_for_defaults(page)
        with page.expect_popup() as opened:
            page.locator("#assessOverview [data-assess-window]").click()
        popup = opened.value
        popup.errors = []
        popup.on("pageerror", lambda error: popup.errors.append(str(error)))
        popup.locator('#assessCards [data-card="check_residuals"]').wait_for()
        assert popup.locator("#assessCards [data-plus]").count() == 0
        assert popup.locator('#assessRows [data-assess-entry="add-graph"]').is_hidden()
        assert popup.locator("#assessCards [data-remove]").count() == 0
        navigations = []
        popup.on("framenavigated", lambda frame: navigations.append(frame.url))
        page.locator("#assessCards [data-plus]").click()
        _add(page, "check_residual_map", "x", "g")
        popup.locator(f'#assessCards [data-card="{MAP}"][data-freshness="current"]').wait_for()
        popup.locator(f'#assessRows [data-assess-entry="{MAP}"]').wait_for()
        assert popup.locator("#assessCards [data-remove]").count() == 0
        popup.locator(f'#assessCards [data-card="{MAP}"]').click()
        popup.locator(f'#checkPanel[data-report="{MAP}"]').wait_for(state="visible")
        assert popup.locator("#checkRemove").is_hidden()
        selects = popup.locator("#checkInputs select")
        assert selects.count() == 2
        assert selects.nth(0).is_disabled() and selects.nth(1).is_disabled()
        forced = selects.nth(0).evaluate(
            """(select) => {
                select.value = "g";
                select.dispatchEvent(new Event("change", { bubbles: true }));
                return select.value;
            }"""
        )
        assert forced == "x"
        page.keyboard.press("Escape")
        page.locator(f'#assessCards [data-card="{MAP}"]').hover()
        page.locator(f'#assessCards [data-remove="{MAP}"]').click()
        # Its view of a graph removed elsewhere goes back to the overview.
        popup.locator("#assessOverview").wait_for(state="visible")
        assert popup.locator(f'#assessCards [data-card="{MAP}"]').count() == 0
        assert navigations == []
        assert popup.errors == []


def test_retarget_changes_the_pair_in_place(graph_page):
    """Across and Up in an added map's header point it at other inputs, in its place in the
    list; choosing the other's input swaps them, with its reading guide still open. A hover
    over a cell reads its readout."""
    with graph_page() as page:
        _open_choice(page)
        _add(page, "check_residual_map", "x", "g")
        _add(page, "check_worm", "g")
        page.keyboard.press("Escape")
        page.locator(f'#assessRows [data-assess-entry="{MAP}"]').click()
        page.locator(f'#checkPanel[data-report="{MAP}"]').wait_for(state="visible")
        page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for()
        selects = page.locator("#checkInputs select")
        assert selects.count() == 2
        assert selects.nth(0).input_value() == "x" and selects.nth(1).input_value() == "g"
        box = page.locator("#checkFrame svg.check-plot").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.4)
        readout = page.locator("#checkFrame .check-readout")
        readout.wait_for(state="visible")
        text = readout.text_content()
        assert " · mean " in text and " rows · z " in text, text
        page.locator("#checkGuide").click()
        page.locator("#checkGuidePanel").wait_for(state="visible")
        selects.nth(0).select_option("g")
        swapped = "check_residual_map:g|x"
        page.locator(f'#checkPanel[data-report="{swapped}"]').wait_for(state="visible")
        assert page.locator("#checkGuidePanel").is_visible()
        assert page.locator("#checkTitle").inner_text() == "Residual map · g × x"
        assert selects.nth(0).input_value() == "g" and selects.nth(1).input_value() == "x"
        entries = page.locator('#assessRows [data-assess-group="residuals"] [data-assess-entry]')
        keys = entries.evaluate_all("nodes => nodes.map((node) => node.dataset.assessEntry)")
        assert keys == ["check_residuals", swapped, WORM]


def test_glm_has_no_plus_card(graph_page):
    """A SuperGLM has nothing to add: no "+" card and no "Add a graph" row."""
    with graph_page(bare_glm_session) as page:
        _open_overview(page)
        page.locator('#assessCards [data-card="diagnose"]').wait_for()
        assert page.locator("#assessCards [data-plus]").count() == 0
        assert page.locator('#assessRows [data-assess-entry="add-graph"]').is_hidden()


def test_compare_after_edit_and_undo(graph_page, choose_feature):
    """After an edit, Compare draws the fit beside the edit on residuals by input and the worm
    plot, and the map's readout adds the fit's z; Undo turns Compare off."""
    with graph_page() as page:
        _average_mean_x(page, choose_feature)
        _open_choice(page)
        _add(page, "check_residual_map", "x", "g")
        _add(page, "check_worm", "g")
        page.keyboard.press("Escape")
        switch = page.locator("#checkCompare")
        for key in ("check_residuals", WORM):
            page.locator(f'#assessRows [data-assess-entry="{key}"]').click()
            page.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")
            page.locator('#checkCompare[aria-disabled="false"]').wait_for()
            if switch.get_attribute("aria-checked") == "false":
                switch.click()
            page.locator("#checkFrame path.check-original").wait_for(state="attached")
            assert page.locator("#checkFrame path.check-edited").count() >= 1
            assert page.locator("#checkLegend").is_visible()
        page.locator(f'#assessRows [data-assess-entry="{MAP}"]').click()
        page.locator(f'#checkPanel[data-report="{MAP}"]').wait_for(state="visible")
        page.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for()
        box = page.locator("#checkFrame svg.check-plot").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.4)
        page.wait_for_function(
            "() => /as fitted z/.test(document.querySelector('#checkFrame .check-readout')?.textContent ?? '')"
        )
        page.mouse.move(2, 2)
        held = hold_requests(page, "**/report")
        page.keyboard.press("Control+z")
        held.wait(1)
        assert switch.get_attribute("aria-checked") == "false"
        assert switch.get_attribute("aria-disabled") == "true"
        assert page.locator("#checkFrame path.check-original").count() == 0
        page.unroute("**/report")
        for route in held:
            route.continue_()


def _named_inputs_session():
    """A Gamma fit on ``driver_age`` and ``vehicle_group``: inputs named as a book names them,
    whose selects widen a graph's header."""
    rng = np.random.default_rng(SEED)
    n = 600
    X = pd.DataFrame(
        {
            "driver_age": rng.uniform(18.0, 85.0, n),
            "vehicle_group": rng.choice(np.array(["A", "B", "C", "D"]), n),
        }
    )
    mean = np.exp(1.0 + 0.01 * X["driver_age"].to_numpy())
    y = rng.gamma(4.0, mean / 4.0)
    family = GammaLS()
    spec = SuperLSS(
        family,
        family.mean(s("driver_age", k=6), cat("vehicle_group")),
        family.scale(cat("vehicle_group")),
    )
    lss = spec.fit(X.iloc[:400], y[:400], lambdas={"mean:driver_age#wiggle": LAMBDA})
    return EditorSession.from_model(
        lss,
        train_data=(X.iloc[:400], y[:400]),
        validation_data=(X.iloc[400:].reset_index(drop=True), y[400:]),
    )


# Each control shown in a graph's header whose content overflows its own box.
_CLIPPED_TOOLS = """() => [...document.querySelectorAll('#checkPanel .check-header .assess-tools > *')]
  .filter((node) => !node.hidden && node.getClientRects().length > 0)
  .filter((node) => node.scrollWidth > node.clientWidth || node.scrollHeight > node.clientHeight)
  .map((node) => node.id || node.className)"""


def test_an_input_graphs_header_shows_every_label_whole(graph_page):
    """A residual map of two long-named inputs, at 1,278 px and at 900 px, the narrow layout
    the editor's workspace tests use: every control in its header shows its label whole, and
    the header itself does not overflow."""
    with graph_page(_named_inputs_session) as page:
        _open_choice(page)
        _add(page, "check_residual_map", "driver_age", "vehicle_group")
        page.keyboard.press("Escape")
        key = "check_residual_map:driver_age|vehicle_group"
        page.locator(f'#assessRows [data-assess-entry="{key}"]').click()
        page.locator(f'#checkPanel[data-report="{key}"]').wait_for(state="visible")
        assert page.locator("#checkCompare").is_visible()
        assert page.locator("#checkHighlight").is_visible()
        for width in (1278, 900):
            page.set_viewport_size({"width": width, "height": 860})
            page.wait_for_function(f"() => window.innerWidth === {width}")
            assert page.evaluate(_CLIPPED_TOOLS) == [], width
            assert page.locator("#checkPanel .check-header").evaluate(
                "node => node.scrollWidth <= node.clientWidth"
            ), width


_ROWS_SPILLING = """() => [...document.querySelectorAll('#graphPicker .graph-row')]
  .filter((row) => row.getClientRects().length > 0)
  .filter((row) => {
    const box = row.getBoundingClientRect();
    return [...row.children].some((child) => {
      const inner = child.getBoundingClientRect();
      return inner.top < box.top - 0.5 || inner.bottom > box.bottom + 0.5;
    });
  })
  .map((row) => row.dataset.pickKind)"""


def test_each_graph_row_holds_its_sketch_and_text_so_a_press_picks_that_row(graph_page):
    """Each row of the choice is as tall as its sketch and its two lines, at 1,278 px and at
    900 px, so no row's text lies over the next row's: a press on a row's description picks
    that row, not the one below."""
    with graph_page() as page:
        _open_choice(page)
        for width in (1278, 900):
            page.set_viewport_size({"width": width, "height": 860})
            page.wait_for_function(f"() => window.innerWidth === {width}")
            assert page.evaluate(_ROWS_SPILLING) == [], width
        row = page.locator(f'{PICKER} [data-pick-kind="check_residual_map"]')
        box = row.locator(".graph-line").bounding_box()
        page.mouse.click(box["x"] + box["width"] / 3, box["y"] + box["height"] / 2)
        assert row.get_attribute("aria-pressed") == "true"


def _three_inputs_session():
    """A Gamma fit on ``x``, ``z`` and ``g``: three inputs for a worm plot each."""
    rng = np.random.default_rng(SEED)
    n = 600
    X = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, n),
            "z": rng.uniform(0.0, 1.0, n),
            "g": rng.choice(np.array(["A", "B", "C"]), n),
        }
    )
    mean = np.exp(1.0 + 0.5 * X["x"].to_numpy() - 0.3 * X["z"].to_numpy())
    y = rng.gamma(4.0, mean / 4.0)
    family = GammaLS()
    spec = SuperLSS(
        family,
        family.mean(s("x", k=6), s("z", k=6), cat("g")),
        family.scale(cat("g")),
    )
    lss = spec.fit(
        X.iloc[:400], y[:400], lambdas={"mean:x#wiggle": LAMBDA, "mean:z#wiggle": LAMBDA}
    )
    return EditorSession.from_model(
        lss,
        train_data=(X.iloc[:400], y[:400]),
        validation_data=(X.iloc[400:].reset_index(drop=True), y[400:]),
    )


def test_shift_click_picks_three_inputs_and_adds_a_worm_plot_for_each(graph_page):
    """A click on the first input and a Shift-click on the third pick all three; Ctrl with Space
    on the second lets it go and picks it again. Add then adds a worm plot for each, in list
    order: three cards and three entries under Residuals."""
    with graph_page(_three_inputs_session) as page:
        _open_choice(page)
        page.locator(f'{PICKER} [data-pick-kind="check_worm"]').click()
        inputs = page.locator(f"{PICKER} .graph-input")
        names = inputs.evaluate_all("nodes => nodes.map((node) => node.dataset.input)")
        assert len(names) == 3
        hint = page.locator(f"{PICKER} .graph-input-hint")
        assert hint.inner_text() == "Shift or Ctrl/Cmd picks several"
        add = page.locator(f'{PICKER} [data-picker="add"]')
        preview = page.locator(f"{PICKER} .graph-preview")
        inputs.nth(0).click()
        inputs.nth(2).click(modifiers=["Shift"])
        assert add.inner_text() == "Add 3 graphs"
        assert preview.inner_text() == "Worm plot · " + ", ".join(names)
        inputs.nth(1).focus()
        page.keyboard.press("Control+Space")
        assert add.inner_text() == "Add 2 graphs"
        assert inputs.nth(1).get_attribute("aria-pressed") == "false"
        page.keyboard.press("Control+Space")
        assert add.inner_text() == "Add 3 graphs"
        add.click()
        keys = [f"check_worm:{name}" for name in names]
        for key in keys:
            page.locator(f'#assessCards [data-card="{key}"][data-freshness="current"]').wait_for()
        assert [key for key in _card_keys(page) if key.startswith("check_worm")] == keys
        entries = page.locator(
            '#assessRows [data-assess-group="residuals"] [data-assess-entry^="check_worm"]'
        ).evaluate_all("nodes => nodes.map((node) => node.dataset.assessEntry)")
        assert entries == keys


def test_a_held_key_picks_once_and_a_plain_space_keeps_its_pick(graph_page):
    """Ctrl+Space held long enough to repeat picks its input once, not on and off again; and a
    plain Space press let go with Ctrl held still picks its input, as it did before Ctrl or Shift
    could pick several."""
    with graph_page() as page:
        _open_choice(page)
        page.locator(f'{PICKER} [data-pick-kind="check_worm"]').click()
        inputs = page.locator(f'{PICKER} .graph-input[data-slot="0"]')
        inputs.nth(0).focus()
        page.keyboard.down("Control")
        page.keyboard.down(" ")
        page.keyboard.down(" ")
        page.keyboard.up(" ")
        page.keyboard.up("Control")
        assert inputs.nth(0).get_attribute("aria-pressed") == "true"
        inputs.nth(1).focus()
        page.keyboard.down(" ")
        page.keyboard.down("Control")
        page.keyboard.up(" ")
        page.keyboard.up("Control")
        assert inputs.nth(1).get_attribute("aria-pressed") == "true"
