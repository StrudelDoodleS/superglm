"""Free levels, Make special and Back on the curve, driven from the browser."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tests._lss_editor_fixtures import FitCase
from tests.editor._editor_waits import hold_requests, wait_for_interception

from superglm import GaussianLS, OrderedCategorical, Spline, SuperLSS, term

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

_NO_RING = "() => !document.querySelector('#chart .pending-special-ring')"
_REFIT_READY = "() => !document.querySelector('#refitPendingAction').disabled"


def _refit(page) -> None:
    page.wait_for_function(_REFIT_READY)
    page.locator("#refitPendingAction").click()
    page.wait_for_function(_NO_RING)


def test_smoothing_value_waits_for_refit_in_the_summary(open_editor_page):
    with open_editor_page(selected_term="age_band") as (page, session):
        panel = page.locator("#termSmoothing")
        input_value = panel.get_by_role("spinbutton", name="λ")
        input_value.wait_for()
        initial = panel.locator("[data-fitted-strength]").inner_text()
        input_value.fill("2.75")
        with page.expect_response(
            lambda response: response.url.split("?", 1)[0].endswith("/stage")
        ) as staged:
            input_value.press("Enter")
        assert staged.value.ok, staged.value.text()
        page.wait_for_function(_REFIT_READY)
        assert panel.locator("[data-fitted-strength]").inner_text() == initial
        assert len(session.pending) == 1
        page.locator("#refitPendingAction").click()
        page.wait_for_function(
            "document.querySelector('#termSmoothing [data-fitted-strength]')?.textContent === '2.75'"
        )
        assert not session.pending


def _ordered_lss_case() -> FitCase:
    rng = np.random.default_rng(77)
    code = np.arange(600) % 6
    X = pd.DataFrame({"band": np.array(list("ABCDEF"))[code]})
    y = np.sin(code) + np.exp(0.2 * np.cos(code)) * rng.normal(size=len(code))
    family = GaussianLS()
    band = term("band", OrderedCategorical(order=list("ABCDEF"), basis=Spline(kind="cr", k=5)))
    model = SuperLSS(family, family.location(band), family.scale(band)).fit_reml(X, y)
    return FitCase(model, X, y, None, None)


def test_a_superlss_term_compares_free_levels_and_holds_its_smoothing(open_lss_editor_page):
    fitted = "#termSmoothing [data-fitted-strength]"
    with open_lss_editor_page(case=_ordered_lss_case(), selected_term="scale:band") as opened:
        page, session = opened
        page.locator("#freeLevelsToggle").click()
        page.locator("#chart .free-levels .free-level").first.wait_for(state="attached")
        assert page.locator("#chart .free-levels .free-level").count() == 6
        panel = page.locator("#termSmoothing")
        estimated = panel.locator("[data-fitted-strength]").inner_text()
        location = dict(session.model.lss.smoothing_parameters_)["location:band#wiggle"]
        assert not panel.get_by_role("spinbutton", name="λ").is_visible()
        panel.get_by_label("Mode").select_option("fixed")
        panel.get_by_role("spinbutton", name="λ").fill("9")
        panel.get_by_role("spinbutton", name="λ").press("Enter")
        page.wait_for_function(_REFIT_READY)
        assert panel.get_by_text("Waiting for Refit").is_visible()
        page.locator("#refitPendingAction").click()
        page.wait_for_function(f"document.querySelector('{fitted}')?.textContent === '9'")
        # The comparison was with the fit before: it is put aside, and the mean is still estimated.
        assert page.locator("#chart .free-levels .free-level").count() == 0
        strengths = dict(session.model.lss.smoothing_parameters_)
        assert strengths["scale:band#wiggle"] == 9.0
        assert strengths["location:band#wiggle"] != location
        page.locator("#undoAction").click()
        page.wait_for_function(
            f"value => document.querySelector('{fitted}')?.textContent === value", arg=estimated
        )
        assert panel.get_by_text("Waiting for Refit").is_visible()


def test_a_refused_strength_leaves_the_fitted_one_in_the_box(open_editor_page):
    with open_editor_page(selected_term="age_band") as (page, session):
        page.route("**/stage*", lambda route: route.fulfill(status=400, json={"error": "No."}))
        box = page.locator("#termSmoothing").get_by_role("spinbutton", name="λ")
        before = box.input_value()
        box.fill("2.75")
        box.press("Enter")
        page.wait_for_function(
            "value => document.querySelector('#termSmoothing [name=strength]').value === value",
            arg=before,
        )
        assert not session.pending


def test_free_levels_then_make_special_and_back_on_the_curve(open_editor_page):
    with open_editor_page(selected_term="age_band") as (page, session):
        toggle = page.locator("#freeLevelsToggle")
        toggle.click()
        page.locator("#chart .free-levels .free-level").first.wait_for(state="attached")
        # Every level is on the curve, so every level is compared.
        assert page.locator("#chart .free-levels .free-level").count() == 6
        # The intervals show with Reference CI, and go with it.
        assert page.locator("#chart .free-levels .free-whisker").count() == 0
        page.locator("#ciToggle").click()
        page.locator("#chart .free-levels .free-whisker").first.wait_for(state="attached")
        assert page.locator("#chart .free-levels .free-whisker").count() == 6
        # Each interval runs through its own marker: the free series steps right
        # of the level, the curve's bars stay on its points.
        point_x = float(page.locator('#chart .point[data-index="2"]').get_attribute("cx"))
        diamond_x = _diamond_centres(page)[2][0]
        free_x = sorted(
            float(x)
            for x in page.locator("#chart .free-levels .free-whisker").evaluate_all(
                "els => els.map(e => e.getAttribute('x1'))"
            )
        )[2]
        curve_x = sorted(
            {
                float(x)
                for x in page.locator("#chart .ci-whisker").evaluate_all(
                    "els => els.filter(e => e.getAttribute('x1') === e.getAttribute('x2'))"
                    ".map(e => e.getAttribute('x1'))"
                )
            }
        )[2]
        assert free_x == pytest.approx(diamond_x, abs=0.01)
        assert diamond_x - point_x == pytest.approx(6.0, abs=0.01)
        assert curve_x == pytest.approx(point_x, abs=0.01)
        # The marks keep to the plot, as its points do, when it is zoomed.
        for mark in ("free-level", "free-whisker"):
            node = page.locator(f"#chart .free-levels .{mark}").first
            assert node.get_attribute("clip-path") == "url(#plotClip)"
        assert toggle.get_attribute("aria-pressed") == "true"

        page.locator('#chart .point[data-index="3"]').click()
        make = page.locator("#makeSpecial")
        make.wait_for(state="visible")
        assert page.locator("#returnToCurve").is_hidden()
        make.click()
        page.locator('#chart .pending-special-ring[data-level="45-54"]').wait_for(state="attached")
        assert list(session.model._specs["age_band"]._special_display) == []

        _refit(page)
        assert list(session.model._specs["age_band"]._special_display) == ["45-54"]
        # The comparison belongs to the model it was fitted beside.
        page.wait_for_function("() => !document.querySelector('#chart .free-levels .free-level')")
        assert toggle.get_attribute("aria-pressed") == "false"

        # The special level stays selected, so it can go straight back.
        back = page.locator("#returnToCurve")
        back.wait_for(state="visible")
        assert back.get_attribute("aria-disabled") == "false"
        back.click()
        page.locator('#chart .pending-special-ring[data-level="45-54"]').wait_for(state="attached")
        _refit(page)
        assert list(session.model._specs["age_band"]._special_display) == []
        assert list(session.terms["age_band"].levels) == [
            "18-24",
            "25-34",
            "35-44",
            "45-54",
            "55-64",
            "65+",
        ]


def _diamond_centres(page) -> list[tuple[float, float]]:
    paths = page.locator("#chart .free-levels .free-level").evaluate_all(
        "els => els.map(e => e.getAttribute('d'))"
    )
    # "M cx top L right cy L ...": the centre is the first x and the second point's y.
    return sorted((float(d.split()[1]), float(d.split()[5])) for d in paths)


def test_free_levels_is_one_button_for_the_diamonds_and_their_line_and_comes_back_with_no_fit(
    open_editor_page,
):
    with open_editor_page(selected_term="age_band") as (page, _session):
        fits = []
        page.on(
            "request",
            lambda request: fits.append(request.url) if "/free_levels" in request.url else None,
        )
        # On an ordered term the line is Free levels' own: no Unsmoothed button.
        assert page.locator("#unsmoothedToggle").is_hidden()
        toggle = page.locator("#freeLevelsToggle")
        toggle.click()
        page.locator("#chart .free-levels .free-level").first.wait_for(state="attached")
        diamonds = _diamond_centres(page)
        assert len(diamonds) == 6 and len(fits) == 1
        # One line joins the six diamonds, through each centre.
        line = page.locator("#chart .free-levels path.free-line")
        assert line.count() == 1
        assert line.get_attribute("clip-path") == "url(#plotClip)"
        corners = [
            tuple(map(float, step.split()[1:3]))
            for step in line.get_attribute("d").replace("L", "|L").replace("M", "|M").split("|")
            if step.strip()
        ]
        assert sorted(corners) == [(round(x, 2), round(y, 2)) for x, y in diamonds]
        assert page.locator("#chart .legend-layer line.free-line").count() == 1

        toggle.click()
        page.wait_for_function("() => !document.querySelector('#chart .free-levels')")
        assert toggle.get_attribute("aria-pressed") == "false"
        # On again for the same term and fit: the kept comparison, drawn with no fit.
        toggle.click()
        page.locator("#chart .free-levels path.free-line").wait_for(state="attached")
        assert toggle.get_attribute("aria-pressed") == "true"
        assert _diamond_centres(page) == diamonds
        assert len(fits) == 1


def test_an_error_banner_does_not_hold_the_editor(open_editor_page):
    """A refused change leaves its banner, and the next action goes ahead without Dismiss."""
    with open_editor_page(selected_term="age_band") as (page, _session):
        wait_for_interception(page)
        page.route(
            "**/stage*",
            lambda route: route.fulfill(
                status=400,
                content_type="application/json",
                body='{"error":"Refused for the browser test."}',
            ),
        )
        page.get_by_role("radiogroup", name="Chart tools").get_by_role(
            "radio", name="Knots", exact=True
        ).click()
        page.get_by_role("button", name="One knot more").click()
        alert = page.locator("#appAlert")
        alert.wait_for(state="visible")
        assert "Refused for the browser test." in alert.inner_text()

        page.locator("#freeLevelsToggle").click()
        page.locator("#chart .free-levels .free-level").first.wait_for(state="attached")
        assert alert.is_hidden()


def test_undo_during_a_free_levels_fit_leaves_the_editor_held(open_editor_page):
    """Undo's shortcut reaches the page past the busy overlay; the fit holds the editor until it answers."""
    with open_editor_page(selected_term="age_band") as (page, session):
        session.select_levels("age_band", ["25-34"])
        session.shift("age_band", 0.05)
        page.locator("#refreshAction").click()
        page.wait_for_function("() => !document.querySelector('#undoAction').disabled")
        operations: list[str] = []
        page.on(
            "request",
            lambda request: (
                request.url.split("?", maxsplit=1)[0].endswith("/op")
                and operations.append(request.url)
            ),
        )
        held = hold_requests(page, "**/free_levels*")
        overlay = page.locator("#appBusyOverlay")

        page.locator("#freeLevelsToggle").click()
        held.wait()
        assert overlay.is_visible()
        page.keyboard.press("Control+z")
        page.evaluate(
            "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
        )
        assert overlay.is_visible()
        assert operations == []

        held[0].continue_()
        page.locator("#chart .free-levels .free-level").first.wait_for(state="attached")
        overlay.wait_for(state="hidden")
        # The edit Undo would have taken is still in force.
        assert page.locator("#undoAction").is_enabled()
