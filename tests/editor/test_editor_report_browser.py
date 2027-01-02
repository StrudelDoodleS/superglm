"""The model report in the page: Assess's icon, Export's card, its one choice and the file."""

import pytest

pytestmark = pytest.mark.browser

ICON = "#reportAction"
CARD = 'input[name="exportFormat"][value="report"]'


def _open_on_the_report(page):
    page.locator("#assessTab").click()
    page.locator(ICON).click()
    page.locator("#exportDialog[open]").wait_for()
    assert page.locator(CARD).is_checked()
    assert page.locator("#exportFilename").input_value() == "superglm_report.html"


def _rows_together(shown) -> str:
    return shown.locator("tr", has_text="Rows that belong together").first.inner_text()


def test_the_icon_opens_export_on_the_report_and_the_file_holds_page_one(
    open_editor_page, chromium_browser, tmp_path
):
    with open_editor_page(viewport={"width": 1440, "height": 900}) as (page, _session):
        _open_on_the_report(page)
        choice = page.locator("#exportClusters")
        assert choice.locator("option").all_inner_texts()[:2] == ["Not stated", "None"]
        assert choice.input_value() == "null"
        choice.select_option(label="territory")
        # A headless browser shows no save dialog, so the page downloads as Firefox and Safari do.
        page.evaluate("window.showSaveFilePicker = undefined")
        with page.expect_download() as download:
            page.locator("#exportDownload").click()
        assert download.value.suggested_filename == "superglm_report.html"
        target = tmp_path / "report.html"
        download.value.save_as(target)

        # Another format hides the choice; the report, opened again, still has it.
        page.locator('input[name="exportFormat"][value="joblib"]').check()
        assert choice.is_hidden()
        page.locator("#exportDialogClose").click()
        _open_on_the_report(page)
        assert choice.input_value() == '"territory"'

        page.locator("#exportDirectory").fill(str(tmp_path / "kernel"))
        choice.select_option(label="None")
        page.locator("#exportSave").click()
        page.locator("#exportStatus", has_text="Saved").wait_for()

        shown = chromium_browser.new_page()
        try:
            shown.goto(target.as_uri())
            assert shown.locator("h1").inner_text() == "Model report"
            assert shown.locator("table").first.is_visible()
            assert "territory" in _rows_together(shown)
            shown.goto((tmp_path / "kernel" / "superglm_report.html").as_uri())
            assert "none" in _rows_together(shown)
        finally:
            shown.close()


def test_at_200_percent_zoom_nothing_in_the_dialog_is_cut(open_editor_page):
    """A browser at 200% lays a 1440 by 900 window out in 720 by 450 pixels."""
    with open_editor_page(viewport={"width": 720, "height": 450}) as (page, _session):
        _open_on_the_report(page)
        cut = page.evaluate(
            """() => {
                const dialog = document.getElementById("exportDialog");
                const box = dialog.getBoundingClientRect();
                const inside = [...dialog.querySelectorAll("label, button, strong, small, select, input, p")]
                    .filter((node) => node.getClientRects().length);
                return {
                    wide: dialog.scrollWidth > dialog.clientWidth,
                    off: box.left < 0 || box.right > innerWidth || box.top < 0 || box.bottom > innerHeight,
                    past: inside.filter((node) => {
                        const at = node.getBoundingClientRect();
                        return at.left < box.left || at.right > box.right
                            || (node.matches("label, strong, small, p") && node.scrollWidth > node.clientWidth + 1
                                && getComputedStyle(node).display !== "inline");
                    }).map((node) => node.textContent.trim()),
                };
            }"""
        )
        assert cut == {"wide": False, "off": False, "past": []}
        # What does not fit in the height is reached by scrolling.
        for part in ("#exportClusters", "#exportDownload", "#exportStatus"):
            page.locator(part).scroll_into_view_if_needed()
            at = page.locator(part).bounding_box()
            assert 0 <= at["y"] and at["y"] + at["height"] <= 450


def test_a_name_typed_for_another_format_is_kept_for_the_report(open_editor_page):
    with open_editor_page() as (page, _session):
        page.locator("#exportAction").click()
        page.locator("#exportFilename").fill("rides.joblib")
        page.locator("#exportDialogClose").click()
        page.locator("#assessTab").click()
        page.locator(ICON).click()
        assert page.locator("#exportFilename").input_value() == "rides.html"


@pytest.mark.parametrize("key", ["exports_off", "unavailable"], ids=["no rows", "a splice"])
def test_the_card_and_the_icon_are_off_and_say_why(key, open_editor_page):
    """A splice has rows, and gives its reason with its other tools."""
    reason = "There is a reason."

    def turn_off(page):
        off = {key: {"export_report": reason}}
        page.route("**/state*", lambda route: route.fulfill(json=route.fetch().json() | off))

    with open_editor_page(prepare=turn_off) as (page, _session):
        page.locator("#assessTab").click()
        assert page.locator(ICON).is_disabled()
        page.locator(ICON).hover(force=True)
        page.locator("#uiPopover", has_text=reason).wait_for()

        page.locator("#exportAction").click()
        assert page.locator(CARD).is_disabled()
        card, offered = (
            page.locator("label.export-format-card", has=page.locator(f"input[value={value}]"))
            for value in ("report", "joblib")
        )
        assert card.locator("small").inner_text() == reason
        looks = [
            one.evaluate("n => [getComputedStyle(n).cursor, getComputedStyle(n).color]")
            for one in (card, offered)
        ]
        assert looks[0][0] == "default" and looks[1][0] == "pointer"
        assert looks[0][1] != looks[1][1]
