"""Draw page one of ``docs/how-to/report-on-a-model.md`` from that page's own code.

Run from the repository root, with Playwright's Chromium installed::

    uv run --extra dev python docs/scripts/report_figure.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "how-to" / "report-on-a-model.md"
IMAGE = ROOT / "docs" / "images" / "report" / "page_one.png"


def main() -> None:
    from playwright.sync_api import sync_playwright

    block = re.search(r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.M | re.S)
    page: dict = {}
    exec(compile(block[1], str(PAGE), "exec"), page)
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as play:
        browser = play.chromium.launch()
        shown = browser.new_page(viewport={"width": 980, "height": 900}, device_scale_factor=1.5)
        shown.set_content(page["report"]._repr_html_())
        table = shown.locator("table").first.bounding_box()
        high = table["y"] + table["height"] + 12
        clip = {"x": 0, "y": 0, "width": 980, "height": high}
        shown.screenshot(path=IMAGE, clip=clip, full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
