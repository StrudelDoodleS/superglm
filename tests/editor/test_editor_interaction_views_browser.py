"""An interaction opened from the feature list, looked at and never edited, keeping nothing of
the view before it."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pandas as pd
import pytest
from tests.editor.conftest import _browser_rows, _open_session_page

import superglm as sg
from superglm.editor import EditorSession, payloads

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

NOT_EDITED = "An interaction is not edited by hand. Its rules are set from the palette."
# What a page asks while it is only looked at: evidence and the selection, never an edit.
LOOKS = ("/metrics", "/summary", "/report", "/select")
SCALE = "document.querySelector('#chart')._scale"
VIEWPORT = {"width": 1400, "height": 860}


def _session(case):
    """A term whose cap reaches an interaction, a SuperLSS with an interaction in each parameter,
    or 40 bands drawn at 3,600 points."""
    rng, frame, eta, levels = _browser_rows()
    if case == "lss":
        family, y = sg.GammaLS(), rng.gamma(3, np.exp(eta) / 3)
        parts = [[sg.s("curve", k=5), sg.cat("territory", base="first")] for _ in "ms"]
        parts = [[*terms, sg.interaction(*terms)] for terms in parts]
        model = sg.SuperLSS(family, family.mean(*parts[0]), family.scale(*parts[1]))
        return EditorSession.from_model(model.fit_reml(frame, y), train_data=(frame, y))
    if case == "bands":
        r = rng.choice(
            [f"Territory {i:02} for private passenger vehicles" for i in range(40)], 1800
        )
        X, x, band = (
            pd.DataFrame({"x": rng.uniform(0, 10, 1800), "r": r}),
            sg.s("x", k=5),
            sg.cat("r"),
        )
        model = sg.SuperGLM(family="gamma", terms=[x, band, sg.interaction(x, band)])
        return EditorSession.from_model(model.fit(X, rng.gamma(5, 0.2, 1800)), n_points=3600)
    curve = sg.s("curve", k=7, constraint=sg.Constraint.fit.cap(0.7, 1.4).with_interactions)
    territory, long = sg.cat("territory", base="first"), sg.cat("long_category", base="first")
    order = sg.OrderedCategorical(order=levels, basis=sg.Spline(kind="ps", k=5), base="first")
    terms = [curve, territory, sg.term("age_band", order), long, sg.interaction(curve, territory)]
    model = sg.SuperGLM(family="poisson", terms=terms)
    return EditorSession.from_model(model.fit(frame, rng.poisson(np.exp(eta)).astype(float)))


def test_partner_keys_leave_the_ruled_term_room_to_draw(chromium_browser, monkeypatch):
    """All slices stay visible when the keys together would cover a short chart."""
    session = _session("looked at")
    # Exercise the renderer without fitting the Cartesian product of six large factors.
    curves = payloads.reached_payload(session, "curve")[0]["series"] * 4
    labels = [f"territory_with_long_name_{i}" for i in range(len(curves))]
    many = [{"partner": f"area{i}", "bands": labels, "series": curves} for i in range(6)]
    monkeypatch.setattr(
        payloads, "reached_payload", lambda _, name: many if name == "curve" else None
    )
    with ExitStack() as stack:
        opened = {"viewport": VIEWPORT, "first_term": "curve", "selected_term": "curve"}
        page = _open_session_page(stack, chromium_browser, session, prepare=None, **opened)
        chart = page.locator("#chart")
        chart.evaluate("s => {s.style.width = '540px'; s.style.height = '360px'}")
        page.wait_for_function(
            "() => document.querySelector('#chart').viewBox.baseVal.height === 360"
        )
        assert chart.locator(".reached-line").count() == 240
        assert float(chart.locator("#plotClip rect").get_attribute("height")) > 100
        assert chart.locator(".legend", has_text="2 more partners").count() == 1


@pytest.mark.parametrize("case", ["looked at", "lss", "bands"])
def test_an_interaction_opens_from_the_feature_list_and_is_only_looked_at(chromium_browser, case):
    """An interaction opens from the feature list, is looked at and never edited, and keeps
    nothing of the view before it: no gesture, readout, panel or mark. One of many bands at many
    points draws whole: its curves, its key inside the chart, its readout inside the plot, and no
    guide where no point is drawn."""
    session, errors, posted = _session(case), [], []

    def prepare(page):
        page.on("pageerror", lambda error: errors.append(error))
        page.on("request", lambda r: posted.append(r.url) if r.method == "POST" else None)

    first = next(iter(session.terms))
    with ExitStack() as stack:
        opened = {"viewport": VIEWPORT, "first_term": first, "selected_term": first}
        page = _open_session_page(stack, chromium_browser, session, prepare=prepare, **opened)
        chart = page.locator("#chart")
        if case == "bands":
            chart.evaluate("s => {s.style.width = '540px'; s.style.height = '360px'}")
        box = chart.bounding_box()
        middle = (box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.35)
        key = next(iter(session.model._interaction_specs))
        row = page.locator(f'#featureList [data-interaction="{key}"]')
        if case == "lss":
            page.evaluate("document.querySelector('#status').classList.add('is-error')")
            assert page.locator("#termSmoothing").is_visible()
            page.locator('#featureList [data-interaction="scale:curve:territory"]').click()
            assert page.locator("#distributionPanel").is_hidden()
            assert page.locator("#termSmoothing").is_hidden()
            assert "is-error" not in page.locator("#status").get_attribute("class").split()
            assert page.locator("#featureListStrip").text_content() == "curve × territory · CV"
            titles = page.locator("#featureList .feature-group-title").all_text_contents()
            assert titles == ["Mean", "Mean interactions", "CV", "CV interactions"]
        elif case == "bands":
            row.click()
            assert chart.locator(".interaction-curves .band-line").count() == 40
            assert chart.locator(".interaction-gaps .band-line").count() == 39
            for clip in ("plotClip", "stripClip"):
                assert float(chart.locator(f"#{clip} rect").get_attribute("height")) > 50
            assert chart.locator(".legend", has_text="more bands").count() == 1
            edges = chart.locator(".legend").evaluate_all("ns => ns.map((n) => n.getBBox().x)")
            ends = chart.locator(".legend").evaluate_all("ns => ns.map((n) => n.getBBox().width)")
            assert min(edges) >= 0 and max(map(sum, zip(edges, ends))) <= box["width"]
            page.mouse.move(*middle)
            rect = chart.locator(".interaction-readout rect")
            assert rect.evaluate("r => r.getBBox().y + r.getBBox().height") <= page.evaluate(
                f"{SCALE}.bottom"
            )
            page.keyboard.down("Control")
            page.mouse.wheel(0, -600)
            page.keyboard.up("Control")
            page.wait_for_function(f"() => {SCALE}.xMin > {SCALE}.baseXMin")
            page.mouse.move(box["x"] + 20, middle[1])
            assert chart.locator(".interaction-guide").count() == 0
        else:
            assert chart.locator(".reached-line").count() == 10
            assert chart.locator(".legend", has_text="With territory:").count() == 1
            # A Move drag and a brush, each switched to the interaction before release, end there.
            page.locator('#featureList [data-term="territory"]').click()
            point = page.locator('#chart .point[data-index="3"]').bounding_box()
            for term, tool, at in [
                ("territory", "move", (point["x"] + 3, point["y"] + 3)),
                (first, "select", middle),
            ]:
                page.locator(f'#featureList [data-term="{term}"]').click()
                page.locator(f'[data-tool="{tool}"]').click()
                page.mouse.move(*at)
                page.mouse.down()
                row.focus()
                page.keyboard.press("Enter")
                page.mouse.move(at[0] + 30, at[1] - 40, steps=2)
                page.mouse.up()
            assert chart.locator(".interaction-curves .band-line").count() == 10
            assert chart.locator(".interaction-gaps .band-line").count() == 9
            assert chart.evaluate("s => s._ruleFrame == null && s._knotFrame == null")
            assert page.locator("#termName").text_content() == "curve × territory"
            assert page.locator("#termReference").text_content() == "gap against territory T01"
            for tool in ("move", "handles", "knots"):
                button = page.locator(f'[data-tool="{tool}"]')
                assert button.get_attribute("aria-disabled") == "true"
                assert button.get_attribute("data-popover-body") == NOT_EDITED
            assert page.locator('[data-tool="select"]').get_attribute("aria-checked") == "true"
            assert page.locator("#ciToggle").is_hidden()
            assert page.locator("#termViewToggle").is_hidden()
            page.mouse.move(*middle)
            readout = chart.locator(".interaction-readout")
            assert (
                "· gap " in readout.text_content()
                and "· the gap is against this" in readout.text_content()
            )
            # A move that stays at one point keeps the readout, and reads the screen matrix once.
            kept = readout.element_handle()
            chart.evaluate(
                "s => { const own = s.getScreenCTM.bind(s); s.reads = 0; s.getScreenCTM = () => (s.reads++, own()); }"
            )
            page.mouse.move(middle[0] + 0.4, middle[1] + 6)
            assert page.evaluate("node => node.isConnected", kept)
            assert chart.evaluate("s => s.reads") == 1
            # A press-drag selects nothing and edits nothing; a wheel zooms and Home shows it whole.
            page.mouse.down()
            page.mouse.move(middle[0] + 80, middle[1] + 40)
            page.mouse.up()
            assert page.locator("#selectionMenu").is_hidden()
            whole = page.evaluate(f"{SCALE}.xMax")
            page.keyboard.down("Control")
            page.mouse.wheel(0, -300)
            page.keyboard.up("Control")
            page.wait_for_function(f"() => {SCALE}.xMax < {whole}")
            page.locator("#resetZoom").click()
            page.wait_for_function(f"() => {SCALE}.xMax === {whole}")
            assert not [url for url in posted if not url.endswith(LOOKS)]
            assert session.edited_terms() == []
            page.locator(f'#featureList [data-term="{first}"]').click()
            chart.locator(".reached-line").first.wait_for()
            page.mouse.move(*middle)
            assert chart.locator(".interaction-readout, .interaction-guide").count() == 0
        assert errors == []


def test_an_interaction_with_a_two_level_factor_names_no_second_reference(chromium_browser):
    """An interaction with a two-level factor would contradict the factor's own reference if the
    chart called its gap baseline a reference instead of naming what the gap is measured against."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x": rng.uniform(0, 10, 600), "g": rng.choice(["a", "b"], 600, p=[0.3, 0.7])})
    x, g = sg.s("x", k=5), sg.cat("g")
    model = sg.SuperGLM(family="gamma", terms=[x, g, sg.interaction(x, g)])
    session = EditorSession.from_model(model.fit(X, rng.gamma(5, 0.2, 600)))
    assert model._specs["g"]._base_level == "b"
    with ExitStack() as stack:
        opened = {"viewport": VIEWPORT, "first_term": "x", "selected_term": "x"}
        page = _open_session_page(stack, chromium_browser, session, prepare=None, **opened)
        page.locator("#featureList [data-interaction]").first.click()
        chart = page.locator("#chart")
        chart.locator(".band-line").first.wait_for()
        assert page.locator("#termReference").text_content() == "gap against g a"
        assert chart.locator(".legend", has_text="a (gap against this)").count() == 1
        box = chart.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        said = chart.locator(".interaction-readout").text_content()
        assert "the gap is against this" in said
        assert "reference" not in chart.text_content().lower()
