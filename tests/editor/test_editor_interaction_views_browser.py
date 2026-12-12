"""An interaction opened from the feature list, looked at and never edited."""

from __future__ import annotations

import numpy as np
import pytest
from tests.editor.conftest import _browser_rows

import superglm as sg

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
