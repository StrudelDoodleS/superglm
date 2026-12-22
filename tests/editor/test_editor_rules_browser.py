"""Rules set from the selection palette, and a rule picked by its bracket."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pytest
from tests.editor.conftest import _open_session_page
from tests.editor.test_editor_structure_browser import _box_select_x, _posted, _settled_after_refit
from tests.test_editor_rules import CAP, C, _change, _defaults_case, _fit, _model, _open, _rows

import superglm as sg
from superglm.editor.payloads import session_payload
from superglm.features.constraint import rules_of

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.browser


def _stage(page, locator) -> None:
    with page.expect_response(_posted("/stage")) as staged:
        locator.click()
    assert staged.value.status == 200


def _press(page, locator) -> None:
    """Press on the middle of ``locator``, move a pixel and release, inside the click slop."""
    box = locator.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] / 2 + 1, box["y"] + box["height"] / 2)
    page.mouse.up()


def test_a_rule_set_from_the_palette_waits_and_a_refit_holds_it(open_editor_page):
    with open_editor_page() as (page, session):
        _box_select_x(page, 3.0, 5.0)
        _stage(page, page.locator('button[data-rule="increasing"]'))
        page.locator("#chart .rule.is-waiting").wait_for()
        assert session.pending[-1].metadata["label"].startswith("set increasing.within(3")

        with page.expect_response(_posted("/refit_pending")):
            page.locator("#refitPendingAction").click()
        _settled_after_refit(page)
        page.wait_for_function("() => !document.querySelector('#chart .rule.is-waiting')")
        assert [rule.kind for rule in rules_of(session.model._specs["curve"])] == ["increasing"]
        page.locator("#undoAction").click()
        page.locator("#chart .rule.is-waiting").wait_for()
        page.locator("#undoAction").click()
        page.wait_for_function("() => !document.querySelector('#chart .rule')")


def test_a_picked_rule_shows_its_python_and_take_off_removes_it(open_editor_page):
    with open_editor_page() as (page, session):
        errors = []
        page.on("pageerror", lambda error: errors.append(error))
        _box_select_x(page, 3.0, 5.0)
        _stage(page, page.locator('button[data-rule="decreasing"]'))
        bracket = page.locator("#chart .rule-bracket")
        _press(page, bracket)
        page.locator("#chart .rule.is-picked").wait_for()
        assert "curve = sg.s('curve'" in page.locator("#rulePython").text_content()
        assert page.locator("#chart circle.point.selected").count() == 0

        # In the Move tool a press on a rule's end picks it and moves no point.
        page.locator('[data-tool="move"]').click()
        drags = []
        page.on(
            "request", lambda request: drags.append(request.url) if "/drag" in request.url else None
        )
        _press(page, page.locator('#chart .rule-end[data-rule-end="lo"]'))
        page.locator("#chart .rule-end.is-picked").wait_for()
        # The end's diamond is drawn over every point, so a press on it never reaches one.
        over = "(end) => end.compareDocumentPosition(document.querySelector('#chart .point-layer'))"
        assert page.locator("#chart .rule-end").first.evaluate(over) & 2  # the points precede it
        assert page.locator('button[data-pick="found"]').get_attribute("aria-disabled") == "false"
        assert drags == [] and session.edited_terms() == []

        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('#chart .rule.is-picked')")
        assert page.locator("#selectionMenu").is_hidden()
        _press(page, bracket)
        # In the Knots tool the palette hides, and Delete leaves the picked rule as it is.
        page.locator('[data-tool="knots"]').click()
        page.keyboard.press("Delete")
        page.locator('[data-tool="select"]').click()
        _stage(page, page.locator('button[data-pick="off"]'))
        page.wait_for_function("() => !document.querySelector('#chart .rule')")
        labels = [step.metadata["label"] for step in session.pending]
        assert len(labels) == 2 and labels[-1].startswith("take off decreasing")
        assert errors == []


def test_a_rule_end_dragged_waits_where_it_was_dropped(open_editor_page):
    with open_editor_page() as (page, session):
        _box_select_x(page, 3.0, 5.0)
        _stage(page, page.locator('button[data-rule="increasing"]'))
        _press(page, page.locator("#chart .rule-bracket"))
        end = page.locator('#chart .rule-end[data-rule-end="hi"]')
        box = end.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        to = page.evaluate(
            "() => { const svg = document.querySelector('#chart'); const p = svg.createSVGPoint();"
            " p.x = svg._scale.sx(7); return p.matrixTransform(svg.getScreenCTM()).x; }"
        )
        stages = []
        page.on("request", lambda request: stages.append(1) if "/stage" in request.url else None)

        # Escape during a drag stages nothing and puts the end back.
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(to, y, steps=5)
        assert page.locator("#chart .drag-tag").text_content() == "7"
        page.keyboard.press("Escape")
        page.mouse.up()
        assert stages == [] and end.bounding_box() == box

        with page.expect_response(_posted("/stage")):
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(to, y, steps=5)
            page.mouse.up()
        assert [step.params["rules"][0]["hi"] for step in session.pending][1:] == [7.0]
        # The drop keeps the rule picked.
        page.locator("#chart .rule.is-waiting.is-picked").wait_for()
        with page.expect_response(lambda response: response.request.method == "POST"):
            page.locator("#undoAction").click()
        assert len(session.pending) == 1 and session.pending[0].params["rules"][0]["hi"] < 7


@pytest.mark.parametrize("case", ["ends", "bounds", "mean", "against"])
def test_a_picked_rules_marks_take_the_nearer_press_and_a_cap_off_its_scale_has_none(
    chromium_browser, case
):
    """Marks 10 px apart split the room around them at the midpoint and are drawn in the rule's hue;
    a cap on a curve shown mean-centred, or against another curve, has no handles to drag."""
    against = case == "against" and sg.s("x", k=8, constraint=C.cap(0.7, 1.4, against=_fit()))
    term, session = "x", _open(against and _model(x=against).fit(*_rows()))
    if case == "mean":
        session, (term,), *_ = _defaults_case("categorical")
    ends = {"kind": "increasing", "lo": 4.3, "hi": 4.44}
    rule = {"ends": ends, "bounds": {"kind": "cap", "bounds": [0.98, 1.02]}, "mean": CAP}.get(case)
    if rule:
        session.stage_structural("rules", term, _change(rule))
    if case == "ends":  # a rule in force, in its kind's hue; the cap waits, in the waiting hue
        session.refit_pending()
    with ExitStack() as stack:
        page = _open_session_page(
            stack,
            chromium_browser,
            session,
            viewport=None,
            prepare=None,
            first_term=term,
            selected_term=term,
        )
        page.locator("#chart .rule-bracket").click()
        page.locator("#chart .rule.is-picked").wait_for()
        # Each mark, the one a press at its centre takes, and whether it is in the rule's hue.
        taken = page.evaluate(
            """() => {
                const hue = (node) => getComputedStyle(node).getPropertyValue('--rule-edge');
                const edge = hue(document.querySelector('#chart .rule.is-picked'));
                const side = ({ dataset: d }) => d.ruleEnd ?? d.capBound;
                return [...document.querySelectorAll('#chart .rule-end .place-mark')].map((m) => {
                    const box = m.getBoundingClientRect();
                    const hit = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
                    return [side(m.parentNode), side(hit.closest('[data-rule-index]')), hue(m) === edge];
                });
            }"""
        )
        sides = {"ends": ("lo", "hi"), "bounds": ("floor", "ceiling")}.get(case, ())
        assert taken == [[side, side, True] for side in sides]


def test_a_bar_shows_where_a_rule_binds_until_the_curve_is_edited(chromium_browser):
    """The bar is the fit's stretch, speaks on hover, picks its rule, and goes with an edit."""
    X, y = _rows()
    session = _open(_model(x=sg.s("x", k=8, constraint=C.decreasing.within(2, 8))).fit(X, y))
    (span,) = session_payload(session)["x"]["marks"]["rules"][0]["binding"]["spans"]
    with ExitStack() as resources:
        page = _open_session_page(
            resources,
            chromium_browser,
            session,
            viewport=None,
            prepare=None,
            first_term="x",
            selected_term="x",
        )
        bar = page.locator("#chart .rule-contact-span")
        bar.wait_for()
        ends = "(bar) => { const { x, width } = bar.firstChild.getBBox(); const { sx } ="
        ends += " document.querySelector('#chart')._ruleFrame; return [x, x + width].map((at) =>"
        ends += " Math.abs(at - sx(%r)) < 1 || Math.abs(at - sx(%r)) < 1); }"
        assert bar.evaluate(ends % (span["lo"], span["hi"])) == [True, True]
        bar.locator("rect").first.hover()
        page.get_by_text("Binding stretch · slope").wait_for()
        _press(page, bar.locator("rect").first)
        page.locator("#chart .rule.is-picked").wait_for()
        page.keyboard.press("Escape")

        page.locator('[data-tool="move"]').click()
        point = page.locator("#chart circle.point").nth(40).bounding_box()
        x, y = point["x"] + point["width"] / 2, point["y"] + point["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y - 30, steps=4)
        assert bar.count() == 0  # not on the curve being dragged
        with page.expect_response(_posted("/drag")):
            page.mouse.up()
        page.wait_for_function("() => !document.querySelector('#chart .rule-contact-span')")
        page.locator("#undoAction").click()
        bar.wait_for()


def test_a_picked_rule_is_compared_with_the_model_without_it_and_nothing_moves(open_editor_page):
    with open_editor_page() as (page, session):
        _box_select_x(page, 3.0, 5.0)
        _stage(page, page.locator('button[data-rule="increasing"]'))
        bracket = page.locator("#chart .rule-bracket")
        _press(page, bracket)
        compare = page.get_by_role("button", name="Compare without rule")
        assert compare.get_attribute("aria-disabled") == "true"
        page.keyboard.press("Escape")
        with page.expect_response(_posted("/refit_pending")):
            page.locator("#refitPendingAction").click()
        _settled_after_refit(page)
        before = session.model, session.model_revision
        _press(page, bracket)
        with page.expect_response(_posted("/rule_cost")) as posted:
            compare.click()
        result = posted.value.json()
        assert result["available"] and result["term"] == "curve" and result["index"] == 0
        body = page.locator("#costBody")
        body.locator("table").first.wait_for()
        assert "Training deviance" in body.inner_text()
        assert "Effective degrees of freedom" in body.inner_text()
        assert "Weight moving over 1%" in body.inner_text()
        assert ("Validation deviance" in body.inner_text()) == (result["validation"] is not None)
        assert before == (session.model, session.model_revision)
        assert not session.pending
        page.keyboard.press("Escape")
        page.locator("#costDialog").wait_for(state="hidden")
        assert page.locator("#chart .rule-bracket").count() == 1


def test_a_point_is_anchored_from_the_palette_and_its_numbers_change_in_turn(open_editor_page):
    with open_editor_page() as (page, session):
        errors = []
        page.on("pageerror", lambda error: errors.append(error))
        anchor = page.locator('button[data-rule="anchor"]')
        _box_select_x(page, 3.0, 5.0)
        assert anchor.get_attribute("aria-disabled") == "true"  # it takes one point
        page.keyboard.press("Escape")
        _press(page, page.locator("#chart circle.point").nth(80))
        _stage(page, anchor)
        mark = page.locator("#chart .rule-anchor")
        mark.wait_for()
        assert page.locator("#chart .rule-bracket").count() == 0
        _press(page, mark.locator(".place-mark"))
        at, value = (page.locator(f'label[data-number="{i}"] input') for i in (0, 1))
        assert value.input_value() == "1"
        for box, typed in ((at, "8"), (value, "1.1")):  # the mark stays picked between them
            with page.expect_response(_posted("/stage")) as staged:
                box.fill(typed)
                box.press("Tab")
            assert staged.value.status == 200
        page.wait_for_function(
            "() => document.querySelector('#rulePython').textContent.includes('anchor(at=8, value=1.1)')"
        )
        with page.expect_response(_posted("/refit_pending")):
            page.locator("#refitPendingAction").click()
        _settled_after_refit(page)
        (rule,) = rules_of(session.model._specs["curve"])
        assert (rule.at, rule.value) == (8, 1.1)
        # The mark is on the curve the refit drew, at the anchor's relativity.
        off = """() => { const svg = document.querySelector('#chart'); const { sx, sy } = svg._ruleFrame;
            const { x, y, width, height } = svg.querySelector('.rule-anchor .place-mark').getBBox();
            return Math.hypot(x + width / 2 - sx(8), y + height / 2 - sy(1.1)); }"""
        assert page.evaluate(off) < 0.5
        drawn = session_payload(session)["curve"]
        assert np.interp(8, drawn["x"], drawn["y"]) == pytest.approx(1.1, abs=1e-3)
        # Undo brings it back as waiting, and Redo holds it again.
        waiting = """(waits) => document.querySelector('#chart .rule-anchor')
            ?.classList.contains('is-waiting') === waits"""
        for action, waits in (("undo", True), ("redo", False)):
            page.locator(f"#{action}Action").click()
            page.wait_for_function(waiting, arg=waits)
            assert bool(session.pending) == waits
        (rule,) = rules_of(session.model._specs["curve"])
        assert (rule.at, rule.value) == (8, 1.1)
        _press(page, mark.locator(".place-mark"))
        _stage(page, page.locator('button[data-pick="off"]'))
        page.wait_for_function("() => !document.querySelector('#chart .rule-anchor')")
        assert errors == []
