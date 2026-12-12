"""Rules set from the selection palette, and a rule picked by its bracket."""

from __future__ import annotations

import pytest
from tests.editor.test_editor_structure_browser import _box_select_x, _posted, _settled_after_refit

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
        assert page.locator("#rulePython").text_content().startswith("sg.s('curve'")
        assert page.locator("#chart circle.point.selected").count() == 0

        # In the Move tool a press on a rule's end picks it and moves no point.
        page.locator('[data-tool="move"]').click()
        drags = []
        page.on(
            "request", lambda request: drags.append(request.url) if "/drag" in request.url else None
        )
        _press(page, page.locator('#chart .rule-end[data-rule-end="lo"]'))
        page.locator("#chart .rule-end.is-picked").wait_for()
        assert page.locator('button[data-pick="found"]').get_attribute("aria-disabled") == "false"
        assert drags == [] and session.edited_terms() == []

        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('#chart .rule.is-picked')")
        assert page.locator("#selectionMenu").is_hidden()
        _press(page, bracket)
        _stage(page, page.locator('button[data-pick="off"]'))
        page.wait_for_function("() => !document.querySelector('#chart .rule')")
        assert session.pending[-1].metadata["label"].startswith("take off decreasing")
        assert errors == []
