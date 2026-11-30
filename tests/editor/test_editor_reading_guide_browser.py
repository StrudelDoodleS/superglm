"""A check's reading guide, opened only when asked, and the band's label on every large view."""

from __future__ import annotations

import pytest
from tests.editor.test_editor_assess_add_graph_browser import open_graph_page
from tests.editor.test_editor_assess_checks_browser import (
    _open_check,
    _open_overview,
    _report_requests,
)

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

GUIDE = "#checkGuidePanel"


@pytest.fixture
def graph_page(chromium_browser):
    """``with graph_page(build) as page``: the add-graph suite's page on this browser."""
    return lambda *build: open_graph_page(chromium_browser, *build)


BAND = (
    "A model that fits keeps the whole plot inside, about 19 times in 20. Outside is evidence "
    "of a miss; it does not say whether the miss matters."
)


def _guide_open(page) -> bool:
    return page.locator(GUIDE).is_visible()


def _focused_id(page):
    return page.evaluate("document.activeElement?.id ?? null")


def _open_help_link(page, kind: str) -> None:
    """Click ``kind``'s Reading guide link in the Help pane, which the Editor tab shows."""
    page.locator("#editorTab").click()
    page.locator("#helpTab").click()
    page.locator("#helpPane").wait_for(state="visible")
    page.locator(f'#helpPane [data-guide-open="{kind}"]').click()


def test_guide_opens_only_on_its_button_or_help_link(graph_page):
    """Landing on a check, by the list or by ``?assess=``, hovering its button or the plot and
    moving through the list open nothing. The button opens it with focus on its heading, and
    the Help pane's link opens it on its check."""
    with graph_page() as page:
        _open_check(page, "check_qq")
        button = page.locator("#checkGuide")
        assert button.get_attribute("aria-pressed") == "false"
        assert not _guide_open(page)
        button.hover()
        page.locator("#checkFrame svg.check-plot").hover()
        page.locator('#assessList [data-assess-entry="check_qq"]').focus()
        page.keyboard.press("ArrowUp")
        page.keyboard.press("ArrowDown")
        _open_check(page, "check_pit")
        assert not _guide_open(page)
        button.click()
        page.locator(GUIDE).wait_for(state="visible")
        assert button.get_attribute("aria-pressed") == "true"
        assert _focused_id(page) == "readingGuideTitle"
        assert page.locator(f"{GUIDE} .reading-guide-for").inner_text() == "PIT histogram"
        headings = page.locator(f"{GUIDE} h4").all_inner_texts()
        assert headings == ["The band", "Shapes", "Notes", "Sources"]
        button.click()
        assert not _guide_open(page)
        _open_help_link(page, "check_qq")
        page.locator('#checkPanel[data-report="check_qq"]').wait_for(state="visible")
        page.locator(GUIDE).wait_for(state="visible")
        assert page.locator(f"{GUIDE} .reading-guide-for").inner_text() == "Q-Q plot"
        assert _focused_id(page) == "readingGuideTitle"
        url = page.url + "&assess=check_qq"
        with page.expect_popup() as opened:
            page.evaluate("url => window.open(url, 'second', 'popup')", url)
        second = opened.value
        try:
            second.locator('#checkFrame[data-freshness="current"] svg.check-plot').wait_for()
            assert second.locator("#checkGuide").is_visible()
            assert second.locator(GUIDE).is_hidden()
            second.locator("#checkGuide").click()
            second.locator(GUIDE).wait_for(state="visible")
        finally:
            second.close()


def test_escape_closes_the_guide_and_focus_returns(graph_page):
    """Escape inside the guide and its × close it, giving focus back to Reading guide."""
    with graph_page() as page:
        _open_check(page, "check_qq")
        button = page.locator("#checkGuide")
        button.click()
        page.locator(GUIDE).wait_for(state="visible")
        page.keyboard.press("Escape")
        page.locator(GUIDE).wait_for(state="hidden")
        assert button.get_attribute("aria-pressed") == "false"
        assert _focused_id(page) == "checkGuide"
        button.click()
        page.locator(f"{GUIDE} [data-guide-close]").click()
        page.locator(GUIDE).wait_for(state="hidden")
        assert _focused_id(page) == "checkGuide"


def test_band_label_popover_opens_on_hover_and_on_focus(graph_page):
    """The band's label in the plot and the chip under it give the band's popover, by the
    pointer and by the keyboard."""
    with graph_page() as page:
        _open_check(page, "check_pit")
        popover = page.locator("#uiPopover")
        description = popover.locator("[data-popover-description]")
        label = page.locator("#checkFrame .check-band-label")
        chip = page.locator("#checkBandKey .check-chip")
        assert label.get_attribute("aria-label") == "95% band"
        assert chip.inner_text() == "95% band"
        for anchor in (label, chip):
            anchor.hover()
            popover.wait_for(state="visible")
            assert popover.locator("[data-popover-heading]").inner_text() == "Band"
            assert description.inner_text() == BAND
            page.mouse.move(2, 2)
            popover.wait_for(state="hidden")
            # Focus shows a tooltip only where the browser marks it focus-visible.
            anchor.evaluate("node => node.focus({focusVisible: true})")
            popover.wait_for(state="visible")
            assert description.inner_text() == BAND
            page.locator("#checkTitle").click()


def test_each_large_view_names_its_band(graph_page):
    """Every default check labels its band "95% band" in the plot and the chip, except Actual
    over expected, whose chip reads "95% intervals" and whose plot has no label."""
    with graph_page() as page:
        for name in ("check_qq", "check_pit", "check_calibration", "check_residuals"):
            _open_check(page, name)
            assert page.locator("#checkFrame .check-band-label").count() == 1, name
            assert page.locator("#checkFrame .check-band-label-text").text_content() == "95% band"
            assert page.locator("#checkBandKey .check-chip").inner_text() == "95% band"
        _open_check(page, "check_ae")
        assert page.locator("#checkFrame .check-band-label").count() == 0
        assert page.locator("#checkBandKey .check-chip").inner_text() == "95% intervals"


def test_band_label_moves_with_a_zoom_and_keeps_its_popover(graph_page):
    with graph_page() as page:
        _open_check(page, "check_qq")
        label = page.locator("#checkFrame .check-band-label")
        place = (
            "(() => { const box = document.querySelector('#checkFrame .check-band-label-box');"
            " return box && box.getAttribute('x') + ' ' + box.getAttribute('y'); })()"
        )
        before = page.evaluate(f"() => {place}")
        # The wheel's steps take the label off the plot, and its rest puts it back.
        page.evaluate(
            """() => {
              window.__bandLabelLeft = false;
              new MutationObserver((records) => {
                for (const record of records) for (const node of record.removedNodes)
                  if (node.classList?.contains("check-band-label")) window.__bandLabelLeft = true;
              }).observe(document.querySelector("#checkFrame"), { childList: true, subtree: true });
            }"""
        )
        frame = page.locator("#checkFrame")
        frame.click()
        box = frame.bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.4)
        page.keyboard.down("Control")
        page.mouse.wheel(0, -400)
        page.keyboard.up("Control")
        page.wait_for_function(
            f"before => {{ const at = {place}; return at !== null && at !== before; }}", arg=before
        )
        assert page.evaluate("() => window.__bandLabelLeft")
        assert label.get_attribute("transform") is None
        label.hover()
        page.locator("#uiPopover").wait_for(state="visible")
        assert page.locator("#uiPopover [data-popover-description]").inner_text() == BAND


def test_the_lineup_draws_nine_plots_and_reveal_marks_this_one(graph_page):
    """Show draws nine panels without asking Python; Reveal marks one as this plot, keeping
    the guide's scroll and the keyboard's place."""
    with graph_page() as page:
        _open_check(page, "check_qq")
        page.locator("#checkGuide").click()
        page.locator(GUIDE).wait_for(state="visible")
        asked = _report_requests(page)
        show = page.locator(f"{GUIDE} .guide-lineup-toggle")
        assert show.inner_text() == "Show plots from a model that fits"
        show.click()
        panels = page.locator(f"{GUIDE} .guide-lineup-panel")
        assert panels.count() == 9
        assert page.locator(f"{GUIDE} .guide-lineup-panel.is-revealed").count() == 0
        reveal = page.locator(f"{GUIDE} .guide-lineup-reveal")
        reveal.scroll_into_view_if_needed()
        reveal.focus()
        scroll = page.locator(GUIDE).evaluate("node => node.scrollTop")
        page.keyboard.press("Enter")
        marked = page.locator(f"{GUIDE} .guide-lineup-panel.is-revealed")
        assert marked.count() == 1
        place = panels.evaluate_all(
            "nodes => nodes.findIndex((node) => node.classList.contains('is-revealed'))"
        )
        assert marked.locator("figcaption").inner_text() == f"{place + 1} · this plot"
        answer = page.locator(f"{GUIDE} .guide-lineup-answer").inner_text()
        assert answer == f"Plot {place + 1} is this one."
        assert page.locator(GUIDE).evaluate("node => node.scrollTop") == scroll
        assert page.evaluate(f"Boolean(document.activeElement?.closest('{GUIDE}'))")
        assert asked == []


def test_the_guide_follows_a_resize_and_closes_on_another_check(graph_page):
    """Open, the guide narrows the plot, which redraws narrower and again on a resize, with no
    request; going to another check or the overview closes it."""
    with graph_page() as page:
        _open_check(page, "check_pit")
        width = "() => Number(document.querySelector('#checkFrame svg.check-plot').getAttribute('width'))"
        before = page.evaluate(width)
        asked = _report_requests(page)
        page.locator("#checkGuide").click()
        page.locator(GUIDE).wait_for(state="visible")
        page.wait_for_function(f"({width})() < {before}")
        beside = page.evaluate(width)
        page.set_viewport_size({"width": 1180, "height": 860})
        page.wait_for_function(f"({width})() < {beside}")
        assert _guide_open(page)
        assert asked == []
        page.locator('#assessList [data-assess-entry="check_qq"]').click()
        page.locator('#checkPanel[data-report="check_qq"]').wait_for(state="visible")
        assert not _guide_open(page)
        page.locator("#checkGuide").click()
        page.locator(GUIDE).wait_for(state="visible")
        _open_overview(page)
        assert not _guide_open(page)


def test_the_guide_names_the_models_second_parameter(graph_page):
    """A GammaLS's guide names CV, and nowhere Overdispersion or an unfilled name. (No family
    whose second parameter is Overdispersion offers a check yet; the node suite reads it.)"""
    with graph_page() as page:
        _open_check(page, "check_pit")
        page.locator("#checkGuide").click()
        page.locator(GUIDE).wait_for(state="visible")
        text = page.locator(GUIDE).inner_text()
        assert "CV" in text
        assert "Overdispersion" not in text and "{param}" not in text


def test_a_help_link_for_a_graph_not_added_opens_its_inputs(graph_page):
    """The worm plot's Help link, with no worm plot added, opens the choice at its inputs."""
    with graph_page() as page:
        _open_overview(page)
        page.locator(
            '#assessCards [data-card="check_residuals"][data-freshness="current"]'
        ).wait_for()
        _open_help_link(page, "check_worm")
        page.locator("#graphPicker").wait_for(state="visible")
        assert (
            page.locator('#graphPicker [data-pick-kind="check_worm"]').get_attribute("aria-pressed")
            == "true"
        )
        assert page.locator("#graphPicker .graph-input-head").all_inner_texts() == ["Input"]
        assert not _guide_open(page)


def test_a_help_link_for_a_default_removed_opens_the_choice_where_it_offers_add(graph_page):
    """The Q-Q plot's Help link, with its card removed, opens the choice at its list, where the
    Q-Q plot reads Add, and no large view of a graph that is not shown."""
    with graph_page() as page:
        _open_overview(page)
        page.locator('#assessCards [data-card="check_qq"][data-freshness="current"]').wait_for()
        page.locator('#assessCards [data-card="check_qq"]').hover()
        page.locator('#assessCards [data-remove="check_qq"]').click()
        page.locator('#assessCards [data-card="check_qq"]').wait_for(state="detached")
        _open_help_link(page, "check_qq")
        page.locator("#graphPicker").wait_for(state="visible")
        assert page.locator("#graphPicker .graph-input-head").count() == 0
        row = page.locator('#graphPicker [data-pick-kind="check_qq"]')
        assert row.locator(".graph-status-add").inner_text() == "Add"
        assert page.locator("#checkPanel").is_hidden()
        assert not _guide_open(page)
