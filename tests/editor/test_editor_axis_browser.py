from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser


@pytest.mark.parametrize("width", [1180, 1086, 900])
def test_categorical_ticks_stay_inside_svg_and_above_title(open_editor_page, width):
    with open_editor_page(selected_term="territory", viewport={"width": width, "height": 720}) as (
        page,
        _session,
    ):
        result = page.locator("#chart").evaluate(
            """svg => {
                const bounds = node => {
                    const box = node.getBoundingClientRect();
                    return {
                        left: box.left,
                        right: box.right,
                        top: box.top,
                        bottom: box.bottom,
                    };
                };
                const title = svg.querySelector('.x-axis-title');
                const ticks = [...svg.querySelectorAll('.x-tick-label')];
                return {
                    root: bounds(svg),
                    title: title ? bounds(title) : null,
                    ticks: ticks.map(bounds),
                    measurementCount: Number(svg.dataset.axisMeasurementCount),
                };
            }"""
        )

        assert result["title"] is not None
        assert result["ticks"]
        assert 0 < result["measurementCount"] <= 30
        for tick in result["ticks"]:
            assert tick["left"] >= result["root"]["left"] - 0.5
            assert tick["right"] <= result["root"]["right"] + 0.5
            assert tick["bottom"] < result["title"]["top"]
        assert result["title"]["left"] >= result["root"]["left"] - 0.5
        assert result["title"]["right"] <= result["root"]["right"] + 0.5
        assert result["title"]["bottom"] <= result["root"]["bottom"] + 0.5


def test_long_labels_truncate_only_on_screen_and_keep_exact_model_strings(open_editor_page):
    full = "MyReallyLongCategoryNameThatWouldNeverFit"
    unicode_full = "Family👨‍👩‍👧‍👦DriverCaféCategory"

    # At the default 1180px the 694px chart draws all ten labels, angled and
    # truncated; at a 640px viewport the chart labels every other level.
    with open_editor_page(selected_term="long_category") as (page, session):
        original_levels = list(session.terms["long_category"].levels)
        assert full in original_levels
        assert unicode_full in original_levels

        tick = page.locator(f'.x-tick-label[aria-label="{full}"]')
        assert tick.count() == 1
        assert tick.text_content().endswith("…")
        assert tick.get_attribute("data-full-label") == full
        # Keyboard focus: a tooltip shows for focus the browser marks focus-visible, and a
        # programmatic focus() after a click is not.
        tick.evaluate("node => node.focus({focusVisible: true})")
        popover = page.get_by_role("tooltip")
        assert popover.is_visible()
        assert full in popover.inner_text()

        unicode_tick = page.locator(f'.x-tick-label[aria-label="{unicode_full}"]')
        assert unicode_tick.count() == 1
        assert unicode_tick.get_attribute("data-full-label") == unicode_full
        assert "�" not in unicode_tick.text_content()

        level_index = original_levels.index(full)
        point = page.locator(f'#chart .point[data-index="{level_index}"]')
        assert point.count() == 1
        point.hover()
        point_label = page.locator("#chart .point-tooltip-label")
        assert point_label.text_content() == full

        assert list(session.terms["long_category"].levels) == original_levels
        assert all(not level.endswith("…") for level in session.terms["long_category"].levels)
        assert page.locator("#chart").get_attribute("data-axis-measurement-count") == "10"


def test_identical_categorical_redraw_reuses_text_measurements(open_editor_page, choose_feature):
    with open_editor_page(viewport={"width": 1086, "height": 720}) as (page, _session):
        page.evaluate(
            """() => {
                const original = SVGTextElement.prototype.getComputedTextLength;
                window.__axisMeasurementCalls = 0;
                SVGTextElement.prototype.getComputedTextLength = function () {
                    window.__axisMeasurementCalls += 1;
                    return original.call(this);
                };
            }"""
        )

        choose_feature(page, "long_category")
        page.wait_for_function(
            "term => document.querySelector('#status')?.dataset.term === term",
            arg="long_category",
        )
        page.locator("#chart .x-tick-label").first.wait_for()

        assert page.evaluate("window.__axisMeasurementCalls") > 0

        # A web font that finishes loading clears the page's stored text widths.
        # Showing the confidence band moves the y-axis labels, so other levels may have room
        # for a label and be measured for the first time. Once the fonts have loaded and both
        # layouts have been drawn, neither layout measures any text again.
        ci = page.get_by_role("button", name="Reference CI")
        whisker = page.locator("#chart .ci-whisker").first
        calls = []
        for _ in range(3):
            page.evaluate("() => document.fonts.ready.then(() => true)")
            ci.click()
            whisker.wait_for(state="attached")
            ci.click()
            whisker.wait_for(state="detached")
            calls.append(page.evaluate("window.__axisMeasurementCalls"))
        assert calls[2] == calls[1]


def test_a_narrow_chart_labels_and_measures_levels_one_whole_step_apart(open_editor_page):
    # At 640px the chart has room for nine of long_category's ten labels: it
    # labels every other level and measures only those, where rounding nine
    # picks measured all ten and labelled neighbours.
    with open_editor_page(
        selected_term="long_category", viewport={"width": 640, "height": 720}
    ) as (page, session):
        page.locator("#chart .x-tick-label").first.wait_for()
        levels = list(session.terms["long_category"].levels)
        labels = page.locator("#chart .x-tick-label").evaluate_all(
            "ticks => ticks.map(tick => tick.getAttribute('data-full-label'))"
        )
        assert labels == [levels[i] for i in (0, 2, 4, 6, 9)]
        assert page.locator("#chart").get_attribute("data-axis-measurement-count") == "5"


def test_zoom_between_categories_does_not_draw_an_out_of_domain_tick(open_editor_page):
    with open_editor_page(selected_term="territory") as (page, _session):
        # A click in the chart's corner makes it the chart a plain wheel zooms.
        page.locator("#chart").click(position={"x": 4, "y": 4})
        zoom = page.locator("#chart").evaluate(
            """async svg => {
                for (let index = 0; index < 24; index += 1) {
                    const scale = svg._scale;
                    const x = scale.margin.left
                        + ((0.5 - scale.xMin) / (scale.xMax - scale.xMin)) * scale.innerW;
                    const y = scale.margin.top + scale.innerH / 2;
                    const point = svg.createSVGPoint();
                    point.x = x;
                    point.y = y;
                    const client = point.matrixTransform(svg.getScreenCTM());
                    svg.dispatchEvent(new WheelEvent('wheel', {
                        bubbles: true,
                        cancelable: true,
                        clientX: client.x,
                        clientY: client.y,
                        deltaY: -1,
                    }));
                    await new Promise(resolve => requestAnimationFrame(
                        () => requestAnimationFrame(resolve)
                    ));
                }
                return { xMin: svg._scale.xMin, xMax: svg._scale.xMax };
            }"""
        )

        assert 0 < zoom["xMin"] < zoom["xMax"] < 1
        assert page.locator("#chart .x-tick-label").count() == 0


def test_the_ticks_of_one_frame_zoom_to_the_smallest_range_rather_than_being_refused(
    open_editor_page,
):
    with open_editor_page(selected_term="territory") as (page, _session):
        page.locator("#chart").click(position={"x": 4, "y": 4})
        ratio = page.locator("#chart").evaluate(
            """async svg => {
                const box = svg.getBoundingClientRect();
                for (let index = 0; index < 300; index += 1) {
                    svg.dispatchEvent(new WheelEvent('wheel', {
                        bubbles: true,
                        cancelable: true,
                        clientX: box.left + box.width / 2,
                        clientY: box.top + box.height / 2,
                        deltaY: -1,
                    }));
                }
                await new Promise(resolve => requestAnimationFrame(
                    () => requestAnimationFrame(resolve)
                ));
                const scale = svg._scale;
                return (scale.xMax - scale.xMin) / (scale.baseXMax - scale.baseXMin);
            }"""
        )

        assert abs(ratio - 1 / 200) < 1e-9


def test_a_separated_level_draws_no_whisker_and_the_others_keep_theirs(open_editor_page):
    """Territory T10 with no claims: its interval is blank, and only its whisker is left out.

    At 20f77dd6f the payload dropped the whole term's band, so no level drew one.
    """
    import warnings

    import numpy as np
    from tests.editor.conftest import _browser_model, _browser_rows

    from superglm.diagnostics.separation import SeparationWarning

    rng, frame, eta, age_band_levels = _browser_rows()
    y = rng.poisson(np.exp(eta)).astype(np.float64)
    y[frame["territory"].to_numpy() == "T10"] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        model = _browser_model("poisson", frame, y, age_band_levels)
    with open_editor_page(model=model, selected_term="territory") as (page, _session):
        page.get_by_role("button", name="Reference CI").click()
        page.locator("#chart .ci-whisker").first.wait_for(state="attached")
        ends = page.locator("#chart .ci-whisker").evaluate_all(
            "els => els.map(e => ['x1', 'y1', 'x2', 'y2'].map(a => Number(e.getAttribute(a))))"
        )
    # three lines a whisker, for each of the nine levels other than T10
    assert len(ends) == 3 * 9
    assert np.all(np.isfinite(np.asarray(ends)))
