"""An interaction opened from the feature list, looked at and never edited."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pandas as pd
import pytest
from tests.editor.conftest import _browser_rows, _open_session_page

import superglm as sg
from superglm.editor import EditorSession

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser

NOT_EDITED = "An interaction is not edited by hand. Its rules are set from the palette."
# What a page asks while it is only looked at: evidence, never a term, an edit or a change.
LOOKS = ("/metrics", "/summary", "/report")


def _reaching_model():
    rng, frame, eta, levels = _browser_rows()
    curve = sg.s("curve", k=7, constraint=sg.Constraint.fit.cap(0.7, 1.4).with_interactions)
    territory, long = sg.cat("territory", base="first"), sg.cat("long_category", base="first")
    order = sg.OrderedCategorical(order=levels, basis=sg.Spline(kind="ps", k=5), base="first")
    terms = [curve, territory, sg.term("age_band", order), long, sg.interaction(curve, territory)]
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms)
    return model.fit(frame, rng.poisson(np.exp(eta)).astype(float))


def test_an_interaction_opens_from_the_feature_list_and_is_only_looked_at(open_editor_page):
    with open_editor_page(model=_reaching_model(), viewport={"width": 1400, "height": 860}) as (
        page,
        session,
    ):
        errors, posted = [], []
        page.on("pageerror", lambda error: errors.append(error))
        page.on("request", lambda r: posted.append(r.url) if r.method == "POST" else None)
        assert page.locator("#chart .reached-line").count() == 10
        assert page.locator("#chart .legend", has_text="With territory:").count() == 1

        page.locator('#featureList [data-interaction="curve:territory"]').click()
        page.locator("#chart .interaction-gaps .band-line").first.wait_for()
        assert page.locator("#chart .interaction-curves .band-line").count() == 10
        assert page.locator("#chart .interaction-gaps .band-line").count() == 9
        assert page.locator("#termName").text_content() == "curve × territory"
        assert page.locator("#termReference").text_content() == "reference territory T01"
        for tool in ("move", "handles", "knots"):
            button = page.locator(f'[data-tool="{tool}"]')
            assert button.get_attribute("aria-disabled") == "true"
            assert button.get_attribute("data-popover-body") == NOT_EDITED
        assert page.locator("#ciToggle").is_hidden() and page.locator("#termViewToggle").is_hidden()

        box = page.locator("#chart").bounding_box()
        middle = (box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.35)
        page.mouse.move(*middle)
        readout = page.locator("#chart .interaction-readout")
        assert "· gap " in readout.text_content() and "· reference" in readout.text_content()
        # A press-drag selects nothing and edits nothing; a wheel zooms and Home shows it whole.
        page.mouse.down()
        page.mouse.move(middle[0] + 80, middle[1] + 40)
        page.mouse.up()
        assert page.locator("#selectionMenu").is_hidden()
        whole = page.evaluate("() => document.querySelector('#chart')._scale.xMax")
        page.keyboard.down("Control")
        page.mouse.wheel(0, -300)
        page.keyboard.up("Control")
        page.wait_for_function(f"() => document.querySelector('#chart')._scale.xMax < {whole}")
        page.locator("#resetZoom").click()
        page.wait_for_function(f"() => document.querySelector('#chart')._scale.xMax === {whole}")
        assert [
            url for url in posted if not url.endswith(LOOKS)
        ] == [] and session.edited_terms() == []

        page.locator('#featureList [data-term="curve"]').click()
        page.locator("#chart .reached-line").first.wait_for()
        assert page.locator("#chart .interaction-readout").count() == 0
        assert errors == []


def _rows_model(case):
    """The session a case opens: the reaching model, a SuperLSS with an interaction in each
    parameter, or 40 bands drawn at 3,600 points."""
    if case == "switch":
        return EditorSession.from_model(_reaching_model())
    rng, frame, eta, _ = _browser_rows()
    if case == "lss":
        family = sg.GammaLS()
        parts = [[sg.s("curve", k=5), sg.cat("territory", base="first")] for _ in range(2)]
        parts = [[*terms, sg.interaction(*terms)] for terms in parts]
        model = sg.SuperLSS(family, family.mean(*parts[0]), family.scale(*parts[1]))
        y = rng.gamma(3, np.exp(eta) / 3)
        return EditorSession.from_model(model.fit_reml(frame, y), train_data=(frame, y))
    X = pd.DataFrame(
        {"x": rng.uniform(0, 10, 1800), "r": rng.choice([f"b{i:02}" for i in range(40)], 1800)}
    )
    x, r = sg.s("x", k=5), sg.cat("r", base="first")
    model = sg.SuperGLM(family="gamma", terms=[x, r, sg.interaction(x, r)]).fit(
        X, rng.gamma(5, 1 / 5, 1800)
    )
    return EditorSession.from_model(model, n_points=3600, with_se=False)


@pytest.mark.parametrize("case", ["switch", "lss", "bands"])
def test_an_interaction_view_keeps_nothing_of_the_last_view(chromium_browser, case):
    """A gesture, a readout, a panel or a mark of one view never reaches the next, and an
    interaction of many bands at many points draws whole: its curves, its key inside the chart,
    its readout inside the plot, and no guide where no point is drawn."""
    session = _rows_model(case)
    errors, posted = [], []

    def prepare(page):
        page.on("pageerror", lambda error: errors.append(error))
        page.on("request", lambda r: posted.append(r.url) if r.method == "POST" else None)

    first = next(iter(session.terms))
    with ExitStack() as stack:
        page = _open_session_page(
            stack,
            chromium_browser,
            session,
            viewport={"width": 1400, "height": 860},
            prepare=prepare,
            first_term=first,
            selected_term=first,
        )
        chart = page.locator("#chart")
        box = chart.bounding_box()
        middle = (box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.35)
        key = next(iter(session.model._interaction_specs))
        row = page.locator(f'#featureList [data-interaction="{key}"]')
        if case == "switch":
            # A Move drag and a brush, each switched to the interaction before release, end there.
            page.locator('#featureList [data-term="territory"]').click()
            page.locator('[data-tool="move"]').click()
            before = session.terms["territory"].edited_log_effect.copy()
            point = page.locator('#chart .point[data-index="3"]').bounding_box()
            for tool, at in [("move", (point["x"] + 3, point["y"] + 3)), ("select", middle)]:
                page.locator(
                    f'#featureList [data-term="{"territory" if tool == "move" else first}"]'
                ).click()
                page.locator(f'[data-tool="{tool}"]').click()
                page.mouse.move(*at)
                page.mouse.down()
                row.focus()
                page.keyboard.press("Enter")
                page.mouse.move(at[0] + 30, at[1] - 40, steps=2)
                page.mouse.up()
            assert page.locator('[data-tool="select"]').get_attribute("aria-checked") == "true"
            page.mouse.move(*middle)
            readout = chart.locator(".interaction-readout").element_handle()
            page.mouse.move(middle[0] + 0.4, middle[1] + 6)
            assert page.evaluate("node => node.isConnected", readout)
            page.locator(f'#featureList [data-term="{first}"]').click()
            page.mouse.move(*middle)
            assert chart.locator(".interaction-readout, .interaction-guide").count() == 0
            assert not any(url.endswith("/drag") for url in posted)
            np.testing.assert_array_equal(session.terms["territory"].edited_log_effect, before)
        elif case == "lss":
            page.evaluate("document.querySelector('#status').classList.add('is-error')")
            page.locator('#featureList [data-interaction="scale:curve:territory"]').click()
            assert page.locator("#distributionPanel").is_hidden()
            assert page.locator("#status").get_attribute("class").split().count("is-error") == 0
            assert page.locator("#featureListStrip").text_content() == "curve × territory · CV"
            titles = page.locator("#featureList .feature-group-title").all_text_contents()
            assert titles == ["Mean", "Mean interactions", "CV", "CV interactions"]
        else:
            row.click()
            assert chart.locator(".interaction-curves .band-line").count() == 40
            boxes = chart.locator(".legend").evaluate_all(
                "ns => ns.map((n) => [n.getBBox().x, n.getBBox().width])"
            )
            assert all(x >= 0 and x + w <= box["width"] for x, w in boxes)
            page.mouse.move(*middle)
            bottom = chart.evaluate(
                "svg => { const r = svg.querySelector('.interaction-readout rect').getBBox(); return r.y + r.height; }"
            )
            assert bottom <= chart.evaluate("svg => svg._scale.bottom")
            page.keyboard.down("Control")
            page.mouse.wheel(0, -600)
            page.keyboard.up("Control")
            page.wait_for_function(
                "() => document.querySelector('#chart')._scale.xMin > document.querySelector('#chart')._scale.baseXMin"
            )
            page.mouse.move(box["x"] + 20, middle[1])
            assert chart.locator(".interaction-guide").count() == 0
        assert errors == []
