"""Contract tests for the model-checking chart guides (acceptance rows 30 and 31).

Row 30: ``docs/explanation/which-chart-answers-which-question.md`` maps each of
the six questions to charts that exist today, leaves unbuilt charts absent,
names the far tail as a blind spot of overall scores, documents drift without
refitting or calling ``SuperGLM``-only ``clone_unfitted()`` on ``SuperLSS``,
and links to the guides.

Row 31: Each of the ``docs/how-to/read-*.md`` guides carries real chart(s)
from ``docs/images/model-checks/`` with numbered notes rendered unconditionally
as ordinary HTML in ``<ol class="sg-marked__notes">``, ring geometry in a
``{raw} html`` JSON block, light- and dark-theme ring styles in
``docs/_static/custom.css``, progressive enhancement in
``docs/_static/marked-chart.js``, six shapes, say-it lines, a Deeper section,
and every ring coordinate and quoted empirical number grounded in
``docs/scripts/model_checks_figures.py``, ``docs/scripts/model_checks_mean_figures.py``,
``docs/scripts/model_checks_body_figures.py``,
or ``docs/scripts/model_checks_threshold_figures.py``'s recorded output.
``docs/how-to/compare-an-old-model-with-new-data.md`` carries the two-step drift
and feature recipe grounded in the Stage 2 script output.
"""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import warnings
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
IMAGES = DOCS / "images" / "model-checks"
STAGE1_OUTPUT = ROOT / "tests" / "fixtures" / "model_checks_stage1_output.txt"
OFFSET_CHECK_OUTPUT = ROOT / "tests" / "fixtures" / "offset_check_output.txt"
STAGE2_OUTPUT = ROOT / "tests" / "fixtures" / "model_checks_stage2_output.txt"
STAGE3_OUTPUT = ROOT / "tests" / "fixtures" / "model_checks_stage3_output.txt"
STAGE5_OUTPUT = ROOT / "tests" / "fixtures" / "model_checks_stage5_output.txt"
TAIL_CHECKS_OUTPUT = ROOT / "tests" / "fixtures" / "tail_checks_output.txt"
EXPLANATION_PAGE = DOCS / "explanation" / "which-chart-answers-which-question.md"
FIGURE_SCRIPT = DOCS / "scripts" / "model_checks_figures.py"
STAGE2_FIGURE_SCRIPT = DOCS / "scripts" / "model_checks_mean_figures.py"
STAGE3_FIGURE_SCRIPT = DOCS / "scripts" / "model_checks_body_figures.py"
STAGE5_FIGURE_SCRIPT = DOCS / "scripts" / "model_checks_threshold_figures.py"

STAGE1_HOW_TO_PAGES = (
    "read-exceedance-reliability.md",
    "read-threshold-stability.md",
    "read-return-levels.md",
    "read-centile-fan.md",
    "read-posterior-curves.md",
    "read-the-offset-check.md",
)
STAGE2_HOW_TO_PAGES = (
    "read-reliability-diagram.md",
    "read-murphy-diagram.md",
)
STAGE3_HOW_TO_PAGES = ("read-claim-body-choice.md",)
STAGE5_HOW_TO_PAGES = ("read-crps-by-threshold.md",)
TAIL_CHECKS_HOW_TO_PAGES = ("read-tail-checks.md",)
HOW_TO_PAGES = (
    STAGE1_HOW_TO_PAGES
    + STAGE2_HOW_TO_PAGES
    + STAGE3_HOW_TO_PAGES
    + STAGE5_HOW_TO_PAGES
    + TAIL_CHECKS_HOW_TO_PAGES
)
TWO_STEP_PAGE = "compare-an-old-model-with-new-data.md"
ALL_GUIDE_PAGES = (*HOW_TO_PAGES, TWO_STEP_PAGE)
PAGE_FIGURE_SOURCES: dict[str, tuple[str, Path, Path]] = {
    "read-exceedance-reliability.md": ("../_static/model-checks/", IMAGES, STAGE1_OUTPUT),
    "read-threshold-stability.md": ("../_static/model-checks/", IMAGES, STAGE1_OUTPUT),
    "read-return-levels.md": ("../_static/model-checks/", IMAGES, STAGE1_OUTPUT),
    "read-centile-fan.md": ("../_static/model-checks/", IMAGES, STAGE1_OUTPUT),
    "read-posterior-curves.md": ("../_static/model-checks/", IMAGES, STAGE1_OUTPUT),
    "read-reliability-diagram.md": ("../_static/model-checks/", IMAGES, STAGE2_OUTPUT),
    "read-murphy-diagram.md": ("../_static/model-checks/", IMAGES, STAGE2_OUTPUT),
    "read-the-offset-check.md": (
        "../_static/offset-check/",
        DOCS / "images" / "offset-check",
        OFFSET_CHECK_OUTPUT,
    ),
    "read-claim-body-choice.md": ("../_static/model-checks/", IMAGES, STAGE3_OUTPUT),
    "read-crps-by-threshold.md": ("../_static/model-checks/", IMAGES, STAGE5_OUTPUT),
    "read-tail-checks.md": ("../_static/model-checks/", IMAGES, TAIL_CHECKS_OUTPUT),
}
VALID_RING_KINDS = frozenset({"problem", "fine", "note", "ignore"})
FORBIDDEN_WORDS = re.compile(r"\b(price|priced|prices|pricing|charged)\b", re.IGNORECASE)
UNBUILT_NAMES = (
    "SplitSplice",
    "unfitted_clone",
)
SIX_QUESTIONS = (
    "Do policies with a predicted loss cost of £300 a year cost £300?",
    "Is the new model better for my decisions?",
    "Calibration or ranking?",
    "Which claim-size law, and at which amounts?",
    "Where does the tail start?",
    "Old model, new data, new features?",
    "Is my offset right?",
)


def _load_figure_script():
    spec = importlib.util.spec_from_file_location("model_checks_figures", FIGURE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png_size(path: Path) -> tuple[int, int]:
    """Read PNG (width, height) directly from its IHDR chunk."""
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _parse_fixture_geometry(*paths: Path) -> dict[str, tuple[int, int, dict[int, dict]]]:
    figs: dict[str, tuple[int, int, dict[int, dict]]] = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        current: str | None = None
        for line in text.splitlines():
            m = re.match(r"^figure (\S+): size=(\d+)x(\d+)$", line)
            if m:
                current = m.group(1)
                figs[current] = (int(m.group(2)), int(m.group(3)), {})
                continue
            r = re.match(
                r"^\s+ring (\d+) \((\w+)\): cx=(-?\d+) cy=(-?\d+) rx=(-?\d+) ry=(-?\d+) "
                r"r=(-?\d+) bx=(-?\d+) by=(-?\d+)$",
                line,
            )
            if r and current is not None:
                rid = int(r.group(1))
                figs[current][2][rid] = {
                    "id": rid,
                    "kind": r.group(2),
                    "cx": int(r.group(3)),
                    "cy": int(r.group(4)),
                    "rx": int(r.group(5)),
                    "ry": int(r.group(6)),
                    "r": int(r.group(7)),
                    "bx": int(r.group(8)),
                    "by": int(r.group(9)),
                }
    return figs


class _MarkedPageParser(HTMLParser):
    """Extract marked-chart JSON, unconditional HTML notes, shape cards, say-it lines and images."""

    def __init__(self) -> None:
        super().__init__()
        self.has_marked_root = False
        self.has_overlay_svg = False
        self.has_live_notes = False
        self.has_noscript = False
        self.in_noscript = False
        self.in_live_notes = False
        self.in_json_script = False
        self.marked_charts: list[dict[str, object]] = []
        self._current_chart: dict[str, object] | None = None
        self._marked_depth = 0
        self.json_chunks: list[str] = []
        self.img_attrs: list[dict[str, str]] = []
        self.note_items: list[dict[str, str]] = []
        self.noscript_items: list[dict[str, str]] = []
        self._current_li: dict[str, str] | None = None
        self._current_li_in_noscript = False
        self._in_li_strong = False
        self._in_li_tag = False
        self._in_li_p = False
        self._strong_chunks: list[str] = []
        self._tag_chunks: list[str] = []
        self._p_chunks: list[str] = []
        self.shapes: list[dict[str, object]] = []
        self._in_shape = False
        self._shape_depth = 0
        self._shape_text_tag: str | None = None
        self._shape_text_chunks: list[str] = []
        self.say_paragraphs: list[str] = []
        self._in_say = False
        self._say_depth = 0
        self._in_say_p = False
        self._say_p_chunks: list[str] = []
        self.has_deeper = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())

        if tag == "div" and "sg-marked" in classes and "data-marked-chart" in attr_map:
            self.has_marked_root = True
            self._marked_depth = 1
            self._current_chart = {
                "has_overlay_svg": False,
                "has_live_notes": False,
                "img_attrs": [],
                "json_chunks": [],
                "note_items": [],
            }
            self.marked_charts.append(self._current_chart)
        elif self._current_chart is not None and tag == "div":
            self._marked_depth += 1

        if tag == "svg" and "sg-marked__overlay" in classes:
            self.has_overlay_svg = True
            if self._current_chart is not None:
                self._current_chart["has_overlay_svg"] = True
        if tag == "noscript":
            self.has_noscript = True
            self.in_noscript = True
        if (
            not self.in_noscript
            and tag == "ol"
            and "sg-marked__notes" in classes
            and "sg-marked__notes--static" not in classes
        ):
            self.has_live_notes = True
            self.in_live_notes = True
            if self._current_chart is not None:
                self._current_chart["has_live_notes"] = True
        if tag == "img" and (
            "../_static/model-checks/" in attr_map.get("src", "")
            or "../_static/offset-check/" in attr_map.get("src", "")
        ):
            self.img_attrs.append(attr_map)
            if self._current_chart is not None:
                self._current_chart["img_attrs"].append(attr_map)
        if (
            tag == "script"
            and "sg-marked__data" in classes
            and attr_map.get("type") == "application/json"
        ):
            self.in_json_script = True
        if (
            (self.in_live_notes or self.in_noscript)
            and tag == "li"
            and "sg-marked__item" in classes
        ):
            self._current_li = {
                "id": attr_map.get("data-ring-id", ""),
                "kind": attr_map.get("data-kind", ""),
                "title": "",
                "tag": "",
                "body": "",
            }
            self._current_li_in_noscript = self.in_noscript
        if self._current_li is not None:
            if tag == "strong":
                self._in_li_strong = True
                self._strong_chunks = []
            elif tag == "span" and "sg-marked__tag" in classes:
                self._in_li_tag = True
                self._tag_chunks = []
            elif tag == "p":
                self._in_li_p = True
                self._p_chunks = []

        if tag == "div" and "sg-shape" in classes:
            self._in_shape = True
            self._shape_depth = 1
            self.shapes.append(
                {
                    "svg": False,
                    "h3": False,
                    "do": False,
                    "title": "",
                    "body": "",
                    "action": "",
                    "svg_dashed_red": False,
                }
            )
        elif self._in_shape:
            if tag == "div":
                self._shape_depth += 1
            if tag == "svg":
                self.shapes[-1]["svg"] = True
            elif (
                tag == "line"
                and attr_map.get("stroke") == "#D6402B"
                and "stroke-dasharray" in attr_map
            ):
                self.shapes[-1]["svg_dashed_red"] = True
            elif tag == "h3":
                self.shapes[-1]["h3"] = True
                self._shape_text_tag = "title"
                self._shape_text_chunks = []
            elif tag == "p" and "sg-shape__do" in classes:
                self.shapes[-1]["do"] = True
                self._shape_text_tag = "action"
                self._shape_text_chunks = []
            elif tag == "p":
                self._shape_text_tag = "body"
                self._shape_text_chunks = []

        if tag == "div" and "sg-say" in classes:
            self._in_say = True
            self._say_depth = 1
        elif self._in_say:
            if tag == "div":
                self._say_depth += 1
            elif tag == "p":
                self._in_say_p = True
                self._say_p_chunks = []

        if tag == "details" and "sg-deeper" in classes:
            self.has_deeper = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self.in_json_script:
            self.in_json_script = False
        if tag == "noscript":
            self.in_noscript = False
        if tag == "ol" and self.in_live_notes:
            self.in_live_notes = False
        if self._current_li is not None:
            if tag == "strong" and self._in_li_strong:
                self._in_li_strong = False
                self._current_li["title"] = "".join(self._strong_chunks).strip()
            elif tag == "span" and self._in_li_tag:
                self._in_li_tag = False
                self._current_li["tag"] = "".join(self._tag_chunks).strip()
            elif tag == "p" and self._in_li_p:
                self._in_li_p = False
                self._current_li["body"] = "".join(self._p_chunks).strip()
            elif tag == "li":
                if self._current_li_in_noscript:
                    self.noscript_items.append(self._current_li)
                else:
                    self.note_items.append(self._current_li)
                    if self._current_chart is not None:
                        self._current_chart["note_items"].append(self._current_li)
                self._current_li = None
        if self._current_chart is not None and tag == "div":
            self._marked_depth -= 1
            if self._marked_depth == 0:
                self._current_chart = None
        if self._in_shape:
            if tag in ("h3", "p") and self._shape_text_tag is not None:
                self.shapes[-1][self._shape_text_tag] = "".join(self._shape_text_chunks).strip()
                self._shape_text_tag = None
            elif tag == "div":
                self._shape_depth -= 1
                if self._shape_depth == 0:
                    self._in_shape = False
        if self._in_say:
            if tag == "p" and self._in_say_p:
                self._in_say_p = False
                self.say_paragraphs.append("".join(self._say_p_chunks).strip())
            elif tag == "div":
                self._say_depth -= 1
                if self._say_depth == 0:
                    self._in_say = False

    def handle_data(self, data: str) -> None:
        if self.in_json_script:
            self.json_chunks.append(data)
            if self._current_chart is not None:
                self._current_chart["json_chunks"].append(data)
        if self._in_li_strong:
            self._strong_chunks.append(data)
        if self._in_li_tag:
            self._tag_chunks.append(data)
        if self._in_li_p:
            self._p_chunks.append(data)
        if self._shape_text_tag is not None:
            self._shape_text_chunks.append(data)
        if self._in_say_p:
            self._say_p_chunks.append(data)


def _parse_page(path: Path) -> _MarkedPageParser:
    parser = _MarkedPageParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


# -----------------------------------------------------------------------------
# Row 30: Explanation page ("Which chart answers which question")
# -----------------------------------------------------------------------------


def test_explanation_page_maps_six_questions_and_excludes_unbuilt_charts() -> None:
    text = EXPLANATION_PAGE.read_text(encoding="utf-8")
    index = (DOCS / "explanation" / "index.md").read_text(encoding="utf-8")
    assert "which-chart-answers-which-question" in index

    for question in SIX_QUESTIONS:
        assert question in text, f"missing SCOPE §3.6 question: {question!r}"

    # Far tail named as blind spot of overall scores with all built guides linked
    assert "far tail" in text.lower()
    for guide in ALL_GUIDE_PAGES:
        assert f"../how-to/{guide}" in text, f"explanation page does not link {guide}"
    for built_name in (
        "superglm.mean_reliability",
        "superglm.compare",
        "SuperGLM.compare",
        "superglm.score_ladder",
        "superglm.gg_map",
        "superglm.crps_by_threshold",
        "Splice.scores",
    ):
        assert built_name in text, f"explanation page missing built API {built_name!r}"

    # Unbuilt charts and private helpers must stay absent
    for name in UNBUILT_NAMES:
        assert name not in text, f"unbuilt or private API {name!r} appeared on explanation page"

    # Every relative Markdown link resolves to an existing document
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", text):
        resolved = (EXPLANATION_PAGE.parent / target).resolve()
        assert resolved.exists(), f"broken relative link {target!r} on {EXPLANATION_PAGE.name}"


def test_drift_recipe_scores_fitted_models_without_refitting() -> None:
    """Section 6 scores already-fitted models directly via superglm.compare without refitting."""
    from sklearn.model_selection import KFold

    import superglm as sg
    from superglm import SuperGLM, cross_validate

    text = EXPLANATION_PAGE.read_text(encoding="utf-8")
    row6 = next(
        line
        for line in text.splitlines()
        if "Old model, new data, new features?" in line and line.startswith("|")
    )
    section6 = text.split("## 6. Old model, new data, new features?", maxsplit=1)[1].split(
        "## What no overall score can see", maxsplit=1
    )[0]

    # Neither the summary table row nor section 6 recommends cross_validate for drift
    assert "cross_validate" not in row6, "row 6 must not recommend cross_validate for drift"
    assert "cross_validate" not in section6, "section 6 must not recommend cross_validate for drift"
    assert "superglm.compare" in row6
    assert f"../how-to/{TWO_STEP_PAGE}" in row6
    for required in (
        "superglm.compare(refit, deployed",
        "superglm.compare(extended, refit",
        "superglm.mean_reliability",
        "clusters=",
        f"../how-to/{TWO_STEP_PAGE}",
    ):
        assert required in section6, f"section 6 missing drift scoring element {required!r}"

    # Reviewer's reproduction: intercept-only Poisson deployed on y=1 vs refit on y=5.
    # cross_validate clones and refits both on the new data, erasing the drift;
    # sg.compare scores the fitted models as they stand and measures the drift directly.
    n = 60
    X_new = pd.DataFrame({"x": np.zeros(n)})
    y_old = np.ones(n)
    y_new = np.full(n, 5.0)
    deployed = SuperGLM(family="poisson", features={}).fit(X_new, y_old)
    refit = deployed.clone_unfitted().fit(X_new, y_new)

    cv = KFold(n_splits=3)
    cv_dep = cross_validate(deployed, X_new, y_new, cv=cv, fit_mode="fit", scoring=("deviance",))
    cv_ref = cross_validate(refit, X_new, y_new, cv=cv, fit_mode="fit", scoring=("deviance",))
    assert cv_dep.mean_scores["deviance"] == pytest.approx(
        cv_ref.mean_scores["deviance"], rel=1e-12, abs=0
    )

    comp = sg.compare(refit, deployed, X_new, y_new)
    expected_diff = -2.0 * (5.0 * np.log(5.0) - 4.0)
    assert comp.overall["mean_diff"] == pytest.approx(expected_diff, rel=1e-12, abs=0)

    # Also verify non-trivial paired SE on a noisy shifted holdout sample
    rng = np.random.default_rng(7)
    y_hold = rng.poisson(5.0, size=200).astype(np.float64)
    X_hold = pd.DataFrame({"x": np.zeros(200)})
    comp_hold = sg.compare(refit, deployed, X_hold, y_hold)
    assert comp_hold.overall["se"] > 0.0 and comp_hold.overall["t"] < -10.0


def test_drift_recipe_rebuilds_superlss_without_clone_unfitted() -> None:
    """Section 6 scopes clone_unfitted() to SuperGLM and rebuilds SuperLSS from declarations."""
    from superglm import LogNormalLS, SuperLSS

    assert not hasattr(SuperLSS, "clone_unfitted")

    text = EXPLANATION_PAGE.read_text(encoding="utf-8")
    section6 = text.split("## 6. Old model, new data, new features?", maxsplit=1)[1].split(
        "## What no overall score can see", maxsplit=1
    )[0]
    assert "unfitted_clone" not in text
    assert "SuperLSS(family, mean=[" in section6
    assert "clone_unfitted()" in section6 and "SuperGLM" in section6

    # Execute the documented SuperLSS drift recipe on a shifted regime
    rng = np.random.default_rng(19)
    n = 150
    X_old = pd.DataFrame({"x": rng.normal(size=n)})
    X_train_new = pd.DataFrame({"x": rng.normal(size=n)})
    X_hold = pd.DataFrame({"x": rng.normal(size=n)})
    y_old = np.exp(rng.normal(6.5, 0.4, size=n))
    y_train_new = np.exp(rng.normal(7.3, 0.4, size=n))
    y_hold = np.exp(rng.normal(7.3, 0.4, size=n))

    fam_old = LogNormalLS()
    deployed = SuperLSS(fam_old, fam_old.mean(), fam_old.scale()).fit(X_old, y_old)

    fam_refit = LogNormalLS()
    refit = SuperLSS(fam_refit, fam_refit.mean(), fam_refit.scale()).fit(X_train_new, y_train_new)

    comp = refit.compare(deployed, X_hold, y_hold, which="log")
    assert comp.overall["mean_diff"] < -0.5
    assert comp.overall["t"] < -5.0


def test_existing_guides_link_to_new_chart_pages() -> None:
    check_fit = (DOCS / "how-to" / "check-a-distributional-fit.md").read_text(encoding="utf-8")
    section5 = check_fit.split("## 5. How do candidates compare?", maxsplit=1)[1].split(
        "## Weights:", maxsplit=1
    )[0]
    compare_holdout = (DOCS / "how-to" / "compare-models-on-holdout.md").read_text(encoding="utf-8")

    expected_targets = [
        "../explanation/which-chart-answers-which-question.md",
        *ALL_GUIDE_PAGES,
    ]
    for target in expected_targets:
        assert target in section5, f"check-a-distributional-fit.md §5 missing link to {target}"
        assert target in compare_holdout, f"compare-models-on-holdout.md missing link to {target}"


# -----------------------------------------------------------------------------
# Row 31: Seven how-to guides, marked-chart component, theme CSS, figure numbers
# -----------------------------------------------------------------------------


def test_marked_chart_component_registered_and_theme_styled() -> None:
    conf = (DOCS / "conf.py").read_text(encoding="utf-8")
    assert '"marked-chart.js"' in conf and "html_js_files" in conf

    js = (DOCS / "_static" / "marked-chart.js").read_text(encoding="utf-8")
    for token in (
        "sg-marked__data",
        "sg-marked__overlay",
        "sg-marked__notes",
        "li.sg-marked__item",
        "mouseenter",
        "is-active",
        "data-marked-ready",
    ):
        assert token in js, f"marked-chart.js missing {token!r}"
    for kind in VALID_RING_KINDS:
        assert f"{kind}:" in js, f"marked-chart.js missing ring kind {kind!r}"
    # Progressive enhancement: never wipe pre-rendered notes before/during init
    assert "notesList.removeChild" not in js
    assert "notesList.innerHTML" not in js

    css = (DOCS / "_static" / "custom.css").read_text(encoding="utf-8")
    light_block = css.split('html[data-theme="light"]', maxsplit=1)[1].split("}", maxsplit=1)[0]
    dark_block = css.split('html[data-theme="dark"]', maxsplit=1)[1].split("}", maxsplit=1)[0]
    for kind in VALID_RING_KINDS:
        assert f"--sg-mc-{kind}" in light_block, f"light theme missing --sg-mc-{kind}"
        assert f"--sg-mc-{kind}" in dark_block, f"dark theme missing --sg-mc-{kind}"
        assert f"--sg-mc-ring-{kind}" in light_block, f"light theme missing --sg-mc-ring-{kind}"
        assert f"--sg-mc-ring-{kind}" in dark_block, f"dark theme missing --sg-mc-ring-{kind}"
    assert ".sg-marked__group.is-active" in css
    assert '.sg-marked[data-marked-ready="true"] .sg-marked__item' in css


@pytest.mark.parametrize("filename", HOW_TO_PAGES)
def test_howto_rings_notes_shapes_and_geometry(filename: str) -> None:
    page = DOCS / "how-to" / filename
    assert page.exists()
    index = (DOCS / "how-to" / "index.md").read_text(encoding="utf-8")
    assert filename.removesuffix(".md") in index

    parsed = _parse_page(page)
    assert parsed.has_marked_root, f"{filename} missing .sg-marked[data-marked-chart]"
    assert parsed.has_overlay_svg, f"{filename} missing .sg-marked__overlay"
    assert parsed.has_live_notes, f"{filename} missing visible .sg-marked__notes"
    assert not parsed.has_noscript, (
        f"{filename} should render notes unconditionally, not inside <noscript>"
    )
    assert parsed.noscript_items == [], f"{filename} hides notes inside <noscript>"
    assert parsed.has_deeper, f"{filename} missing <details class='sg-deeper'>"
    assert len(parsed.say_paragraphs) >= 3, f"{filename} should have at least 3 say-it lines"

    # Exactly six shape cards, each with inline SVG, heading and action line
    assert len(parsed.shapes) == 6, f"{filename} has {len(parsed.shapes)} shapes, expected 6"
    for i, shape in enumerate(parsed.shapes, start=1):
        assert shape["svg"] and shape["h3"] and shape["do"], (
            f"{filename} shape {i} incomplete: {shape}"
        )

    # JSON payload & exact PNG size verification for every marked chart on the page
    src_prefix, img_dir, fixture_path = PAGE_FIGURE_SOURCES[filename]
    assert len(parsed.marked_charts) >= 1, f"{filename} should have at least one marked chart"
    expected_figs = _parse_fixture_geometry(fixture_path)
    for chart_idx, chart in enumerate(parsed.marked_charts, start=1):
        assert chart["has_overlay_svg"], f"{filename} chart {chart_idx} missing .sg-marked__overlay"
        assert chart["has_live_notes"], (
            f"{filename} chart {chart_idx} missing visible .sg-marked__notes"
        )
        chart_imgs = chart["img_attrs"]
        assert len(chart_imgs) == 1, (
            f"{filename} chart {chart_idx} should reference exactly one marked-chart image"
        )
        img_attr = chart_imgs[0]
        assert img_attr["src"].startswith(src_prefix), (
            f"{filename} image src {img_attr['src']!r} does not start with {src_prefix!r}"
        )
        img_name = img_attr["src"].removeprefix(src_prefix)
        img_path = img_dir / img_name
        assert img_path.exists(), f"missing figure PNG {img_path}"
        png_w, png_h = _png_size(img_path)

        payload = json.loads("".join(chart["json_chunks"]))
        assert (payload["width"], payload["height"]) == (png_w, png_h)
        assert (int(img_attr["width"]), int(img_attr["height"])) == (png_w, png_h)

        rings = payload["rings"]
        assert len(rings) >= 4
        assert img_name in expected_figs, f"{img_name} missing from {fixture_path.name}"
        exp_w, exp_h, exp_rings = expected_figs[img_name]
        assert (png_w, png_h) == (exp_w, exp_h)
        assert len(rings) == len(exp_rings)

        # Every ring has an unconditionally rendered HTML note and every note has a ring
        chart_notes = chart["note_items"]
        assert len(chart_notes) == len(rings), (
            f"{filename} chart {chart_idx}: {len(rings)} JSON rings vs "
            f"{len(chart_notes)} visible HTML notes"
        )
        for idx, (ring, note) in enumerate(zip(rings, chart_notes, strict=True), start=1):
            assert ring["id"] == idx
            assert ring["kind"] in VALID_RING_KINDS
            assert 0 <= ring["cx"] <= png_w and 0 <= ring["cy"] <= png_h
            assert 0 <= ring["bx"] <= png_w and 0 <= ring["by"] <= png_h
            assert ring["rx"] > 0 and ring["ry"] > 0
            # Geometry matches figure script output verbatim
            exp = exp_rings[idx]
            for key in ("kind", "cx", "cy", "rx", "ry", "r", "bx", "by"):
                assert ring.get(key, 0) == exp[key], (
                    f"{filename} chart {chart_idx} ring {idx} {key} drifted from script"
                )
            # Visible HTML note matches ring 1-to-1 and carries complete copy
            assert int(note["id"]) == idx
            assert note["kind"] == ring["kind"]
            assert note["tag"] == ring["kind"]
            assert note["title"].strip() and note["body"].strip()


# Empirical numbers quoted in each page's prose / ring notes / say-it lines; every
# token must appear verbatim in model_checks_figures.py's recorded output.
_QUOTED_NUMBERS: dict[str, tuple[str, ...]] = {
    "read-tail-checks.md": (
        "24,000",
        "8,345",
        "0.289",
        "0.41",
        "56,306",
        "238",
        "6,000",
        "0.00119",
        "0.00161",
        "6.28",
        "5.84",
        "3.48",
        "12.90",
        "1.58%",
        "9.13%",
        "3.97%",
        "4.02%",
        "0.04%",
        "1.87%",
        "1.69%",
        "7.55%",
        "8.72%",
        "970",
        "3.84",
        "0.210",
        "0.379",
        "0.212",
        "0.380",
        "0.232",
        "0.160",
        "0.322",
    ),
    "read-exceedance-reliability.md": (
        "8,813",
        "8,846",
        "10,000",
        "2.9%",
        "6.7%",
        "12.8%",
        "157",
        "2,034",
        "23.0%",
        "33.3%",
        "52.2%",
        "90.4%",
        "48.9%",
        "9.1%",
        "346",
        "311.9",
        "17.3",
        "77",
        "49.4",
        "6.8",
    ),
    "read-threshold-stability.md": (
        "26,383",
        "16",
        "2,000",
        "3,825",
        "7,500",
        "735",
        "1.000",
        "20,000",
        "215",
        "0.769",
        "35,000",
        "129",
        "0.775",
        "50,000",
        "88",
        "0.717",
        "7,885",
        "6,764",
        "0.300",
        "0.938",
    ),
    "read-return-levels.md": (
        "26,383",
        "20,000",
        "215",
        "23,266",
        "0.769",
        "4.1",
        "1.87m",
        "0.91m",
        "3.72m",
        "4x",
        "11.05m",
        "3.54m",
        "33.63m",
        "10x",
        "4.08m",
        "1.40m",
        "64.95m",
        "13.36m",
        "298.41m",
        "22x",
    ),
    "read-centile-fan.md": (
        "18,564",
        "169",
        "747",
        "5,032",
        "6.7x",
        "30x",
        "885",
        "5,304",
        "5,155",
        "5,449",
        "294",
        "1,062",
        "5,564",
        "19x",
        "5.2x",
        "5,857",
        "5,236",
        "6,522",
        "1,286",
    ),
    "read-posterior-curves.md": (
        "18,564",
        "4,000",
        "99.5%",
        "5,610",
        "5,423",
        "5,812",
        "5,309",
        "5,113",
        "5,504",
        "+107",
        "+505",
        "5,224",
        "4,946",
        "5,511",
        "67.0%",
        "-247",
        "+409",
        "5,857",
        "4,437",
        "7,469",
        "5,035",
        "6,772",
        "82.3%",
        "17.6%",
        "-228",
        "+921",
        "38.6%",
        "5,546",
        "5,132",
        "5,983",
        "-423",
        "+305",
    ),
    "read-the-offset-check.md": (
        "678,007",
        "26,383",
        "358,359",
        "542,553",
        "135,454",
        "14,037",
        "33,791",
        "0.03-0.84",
        "2.552",
        "1.941-3.286",
        "1.576",
        "1.544",
        "1.241",
        "0.830",
        "0.778-0.885",
        "10.44-11.88",
        "0.865",
        "0.751-0.991",
        "0.957",
        "0.728-1.232",
        "0.967",
        "0.906-1.031",
        "0.67 ± 0.02",
        "1.01 ± 0.02",
        "0.67 ± 0.01",
        "1.856",
        "1.706-2.016",
        "0.828",
        "0.805-0.851",
        "-0.0048 ± 0.0006",
        "0.989 ± 0.014",
        "1.205 ± 0.017",
        "0.830 ± 0.019",
        "0.967 ± 0.022",
        "24.9%",
        "0.00556",
        "0.00833",
        "0.008",
        "0.083",
        "0.250",
        "0.500",
        "0.146",
        "0.168",
        "0.418",
        "0.702",
    ),
    "read-reliability-diagram.md": (
        "542,406",
        "135,601",
        "5,303",
        "71,826.5",
        "49",
        "0.458290",
        "0.000945",
        "0.024109",
        "0.481454",
        "0.001228",
        "0.835",
        "0.0481",
        "1.7588",
        "0.0105",
        "0.0215",
        "189",
        "113.2",
        "2.18",
        "0.0000",
        "0.0399",
        "1.1165",
        "2.0000",
        "0.1932",
        "5.6965",
        "1.0",
        "2.0",
        "37",
        "0.000933",
        "0.000974",
        "0.009516",
        "0.0178",
    ),
    "read-murphy-diagram.md": (
        "135,601",
        "71,826.5",
        "-0.014580",
        "0.001009",
        "-14.46",
        "61",
        "3.131",
        "50",
        "0.0410",
        "0.2829",
        "0.0265",
        "0.0394",
        "0.0801",
        "0.007081",
        "0.000582",
        "0.005258",
        "0.008904",
        "-0.001584",
        "-10.00",
        "-0.018431",
        "-0.128681",
        "-14.70",
        "-15.21",
        "130590",
    ),
    "read-claim-body-choice.md": (
        "8,000",
        "25,000",
        "8.69397",
        "10.78",
        "8.69399",
        "+0.00002",
        "-0.00017",
        "+0.00022",
        "0.24",
        "0.00%",
        "11.78",
        "8.69400",
        "+0.00003",
        "-0.00025",
        "+0.00032",
        "11.76",
        "8.69390",
        "-0.00006",
        "0.00041",
        "-0.00087",
        "+0.00074",
        "8.70143",
        "9.96",
        "+0.00746",
        "0.00114",
        "+0.00522",
        "+0.00970",
        "6.53",
        "0.74%",
        "8.74783",
        "11.06",
        "+0.05386",
        "0.00378",
        "+0.04646",
        "+0.06126",
        "14.26",
        "0.94756",
        "5.24%",
        "8.77852",
        "5.82",
        "+0.08455",
        "0.00322",
        "+0.07823",
        "+0.09087",
        "26.24",
        "0.91893",
        "8.11%",
        "67",
        "0.862",
        "1.188",
        "-0.0250",
        "-0.085",
        "0.035",
        "0.82",
        "33.72",
        "12.65",
        "28.40",
    ),
    "read-crps-by-threshold.md": (
        "8,846",
        "133",
        "178,444",
        "1749.9991",
        "1749.9974",
        "1.71e-03",
        "1753.0072",
        "1753.0172",
        "-1.00e-02",
        "-3.0081",
        "0.7340",
        "-4.098",
        "280.0596",
        "280.9428",
        "-0.8832",
        "-3.019",
        "200",
        "3.278",
        "24,310",
        "3.02",
        "2,844",
        "17,620",
        "27,064",
        "30,129",
        "33,541",
        "900",
        "39",
        "8.584",
        "16.379",
        "1760.803",
        "7.869",
        "0.050",
        "1756.2209",
        "12.057",
        "16.639",
        "4.970",
        "0.025",
        "15,618",
        "111,776",
        "135,135",
        "0.037710",
        "1.7e-16",
        "0.037722",
        "4.3e-11",
        "0.035671",
        "0.0356805",
        "0.0019794",
        "0.0019809",
        "5.94e-05",
        "6.06e-05",
        "-1.249e-05",
        "6.119e-06",
        "-2.04",
        "1.331e-04",
        "8.240e-05",
        "1.62",
        "1.04e-04",
        "6.95e-05",
        "1.03e-03",
        "0.038636",
        "1.11e-04",
        "8.53e-05",
        "1.02e-03",
    ),
}

_TWO_STEP_QUOTED_NUMBERS: tuple[str, ...] = (
    "120,000",
    "-0.004416",
    "0.000571",
    "-7.74",
    "-0.000890",
    "0.000269",
    "-3.31",
    "-0.005305",
    "0.000641",
    "-8.28",
    "41",
    "16",
    "0.003290",
    "0.000891",
    "0.013251",
    "36",
    "0.001471",
    "0.001094",
    "0.015848",
    "38",
    "0.001194",
    "0.001129",
    "0.016462",
)


@pytest.mark.parametrize("filename", HOW_TO_PAGES)
def test_every_quoted_number_appears_in_figure_script_output(filename: str) -> None:
    _, _, fixture_path = PAGE_FIGURE_SOURCES[filename]
    page_text = (DOCS / "how-to" / filename).read_text(encoding="utf-8")
    script_out = fixture_path.read_text(encoding="utf-8")
    parsed = _parse_page(DOCS / "how-to" / filename)

    # Every pinned empirical token is present in both the page and the script output.
    for token in _QUOTED_NUMBERS[filename]:
        assert token in page_text, f"{filename} no longer quotes {token!r}"
        assert token in script_out, f"script output missing {token!r} quoted by {filename}"

    # Also scan every visible note for any non-trivial formatted number (decimals,
    # comma-thousands, percentages, m/x suffixes) so no unverified number slips in.
    structural = {
        "95%",
        "90%",
        "50%",
        "1.96",
        "10,000",
        "20,000",
        "25,000",
        "40,000",
        "45,000",
        "12,500",
        "4.5%",
    }
    note_text = " ".join(f"{n['title']} {n['body']}" for n in parsed.note_items)
    for match in re.finditer(r"\b(?:\d{1,3}(?:,\d{3})+|\d+\.\d+[%mx]?|\d+[%mx])\b", note_text):
        tok = match.group(0)
        if tok in structural:
            continue
        assert tok in script_out, (
            f"{filename} note text quotes {tok!r}, which does not appear in "
            f"{fixture_path.relative_to(ROOT)}"
        )


def test_return_levels_evaluated_at_exact_stated_periods() -> None:
    """Quoted 1-, 10- and 100-year return levels are evaluated at exact T = 1, 10, 100."""
    from superglm import LogNormalLS, Splice

    script_out = STAGE1_OUTPUT.read_text(encoding="utf-8")
    for period in (1, 10, 100):
        m = re.search(rf"^T={period}y \(([\d.]+)y\):", script_out, re.MULTILINE)
        assert m is not None, f"missing T={period}y line in {STAGE1_OUTPUT.name}"
        assert float(m.group(1)) == float(period), (
            f"T={period}y was evaluated at {m.group(1)}y instead of exact {period}.00y"
        )

    # Verify the helper grid and evaluator match Splice.predict_quantile at exact periods
    mod = _load_figure_script()
    rng = np.random.default_rng(11)
    n = 400
    X = pd.DataFrame({"age": rng.uniform(20.0, 75.0, n)})
    y = 500.0 * np.exp(rng.normal(0.0, 1.1, n))
    splice = Splice(LogNormalLS(), threshold=2_000.0).fit(X, y)
    row = X.iloc[:1]
    q = float(splice.predict_survival(row, 2_000.0)[0])

    grid = mod.return_level_grid(n, q)
    for period in (1.0, 10.0, 100.0):
        assert period in grid, f"return_level_grid omitted exact stated period {period}"

    stated = np.array([1.0, 10.0, 100.0])
    levels, lower, upper = mod.evaluate_return_levels(
        splice, row, n, q, stated, n_draws=100, level=0.9, seed=3
    )
    direct = splice.predict_quantile(
        pd.concat([row] * len(stated), ignore_index=True),
        1.0 - 1.0 / (stated * n),
    )
    assert np.allclose(levels, direct, rtol=1e-12, atol=0.0)
    assert np.all(upper >= lower)


def test_threshold_stability_distinguishes_lower_and_upper_walls() -> None:
    """Lower wall (shape 0) is a valid exponential tail; only upper wall (1) or non-convergence fails."""
    from superglm import threshold_stability

    page = DOCS / "how-to" / "read-threshold-stability.md"
    text = page.read_text(encoding="utf-8")
    low = text.lower()
    assert "never pick a threshold at or left of a hollow point" not in low
    assert "never choose a threshold there" not in low

    parsed = _parse_page(page)
    ring5 = parsed.note_items[4]
    card2 = parsed.shapes[1]
    say_text = " ".join(parsed.say_paragraphs).lower()

    for label, chunk in (
        ("ring 5", f"{ring5['title']} {ring5['body']}".lower()),
        ("shape card 2", f"{card2['title']} {card2['body']} {card2['action']}".lower()),
        ("say-it lines", say_text),
    ):
        assert "lower wall" in chunk and "exponential tail" in chunk, (
            f"{label} must state that the lower wall is a valid exponential tail"
        )
        assert "upper wall" in chunk and "converge" in chunk, (
            f"{label} must identify the upper wall or non-convergence as the problem"
        )

    # Confirm freMTPL2 u=7,500 is genuinely at the upper wall, justifying ring 1's red 'problem' kind
    script_out = STAGE1_OUTPUT.read_text(encoding="utf-8")
    assert (
        "u=7,500:" in script_out
        and "wall=upper" in script_out.split("u=7,500:", 1)[1].splitlines()[0]
    )
    assert parsed.note_items[0]["kind"] == "problem"

    # Reviewer's exponential-tail reproduction: valid memoryless excesses hit wall='lower' and converge
    n = 10_000
    y_exp = -10_000.0 * np.log1p(-(np.arange(n) + 0.5) / n)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        stab = threshold_stability(None, y_exp, thresholds=[1_000, 5_000, 10_000, 20_000])
    assert len(stab.table) == 4
    assert bool(stab.table["converged"].all())
    assert list(stab.table["wall"]) == ["lower"] * 4
    assert np.all(stab.table["shape"].to_numpy() < 1e-4)
    assert stab.table["scale"].to_numpy() == pytest.approx(np.full(4, 10_000.0), rel=1e-2, abs=0)


def test_posterior_curves_judges_flatness_by_within_draw_contrasts() -> None:
    """Flatness is judged from within-draw contrasts, not by fitting a horizontal line through the bundle."""
    page = DOCS / "how-to" / "read-posterior-curves.md"
    text = page.read_text(encoding="utf-8")
    low = text.lower()
    assert "flat line threads through" not in low
    assert "flat line can thread through" not in low

    parsed = _parse_page(page)
    card2 = parsed.shapes[1]
    assert not card2["svg_dashed_red"], "card 2 SVG must not draw a horizontal flatness test line"
    card2_text = f"{card2['title']} {card2['body']} {card2['action']}"
    assert "within-draw" in card2_text.lower()
    for token in ("-247", "+409", "67.0%", "-423", "+305", "38.6%", "+107", "+505", "99.5%"):
        assert token in card2_text, f"card 2 should quote real within-draw contrast token {token!r}"

    # Reviewer's counterexample: zero sits inside every pointwise 90% interval while all 4,000 draws rise
    rng = np.random.default_rng(42)
    b = rng.normal(0.0, 1.0, size=(4_000, 1))
    a = rng.normal(1.0, 0.01, size=(4_000, 1))
    x = np.linspace(-0.5, 0.5, 51)
    g = b + a * x
    pw_lo = np.quantile(g, 0.05, axis=0)
    pw_hi = np.quantile(g, 0.95, axis=0)
    assert bool(np.all((pw_lo <= 0.0) & (0.0 <= pw_hi)))

    rise = g[:, -1] - g[:, 0]
    assert float(np.mean(rise > 0.0)) == 1.0
    rise_lo, rise_hi = np.quantile(rise, [0.05, 0.95])
    assert rise_lo == pytest.approx(0.9836, rel=5e-4, abs=0)
    assert rise_hi == pytest.approx(1.0167, rel=5e-4, abs=0)


@pytest.mark.parametrize(
    "path",
    [EXPLANATION_PAGE, *(DOCS / "how-to" / name for name in ALL_GUIDE_PAGES)],
    ids=lambda p: str(p.relative_to(DOCS)),
)
def test_word_rules_never_say_price_or_charged(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    matches = FORBIDDEN_WORDS.findall(text)
    assert matches == [], f"{path.relative_to(DOCS)} uses forbidden words: {matches}"


def test_reliability_diagram_covers_amendments_and_quotes_both_models() -> None:
    """Mean reliability guide covers SCOPE §7 amendments 1 and 3, with no red ring on a calm fit."""
    page = DOCS / "how-to" / "read-reliability-diagram.md"
    text = page.read_text(encoding="utf-8")
    low = text.lower()
    parsed = _parse_page(page)

    # Amendment 1: calibrated is not the same as good, linked to Murphy / sg.compare
    assert "calibrated is not the same as good" in low
    assert "read-murphy-diagram.md" in text
    assert "0.024109" in text and "0.009516" in text
    assert "0.0481" in text and "0.0178" in text

    # Amendment 3: add "whole staircase above or below the diagonal", drop "one long flat step"
    shape_titles = [str(s["title"]).lower() for s in parsed.shapes]
    assert any("whole staircase above or below the diagonal" in t for t in shape_titles)
    assert all("one long flat step" not in t for t in shape_titles)
    assert any("zero strip" in t for t in shape_titles)

    # Red marks only a real model problem; this freMTPL2 fit has 0 of 49 steps outside
    assert all(note["kind"] != "problem" for note in parsed.note_items)


def test_murphy_diagram_covers_sup_t_amendments_and_power_sweep() -> None:
    """Murphy guide covers sup-t band and SCOPE §7 amendments 4, 5, 8, 12 and 13."""
    page = DOCS / "how-to" / "read-murphy-diagram.md"
    text = page.read_text(encoding="utf-8")
    low = text.lower()
    parsed = _parse_page(page)

    # Sup-t simultaneous band & amendment 12 (61 cut-offs for counts)
    assert "sup-t" in low and "3.131" in text and "61" in text
    assert "50" in text

    # Amendment 5: band touching zero is not "no difference" when overall t is large
    assert "not" in low and "no difference" in low
    shape_text = " ".join(f"{s['title']} {s['body']} {s['action']}".lower() for s in parsed.shapes)
    assert "no difference" in shape_text and "below zero in one range" in shape_text

    # Amendment 8: power sweep stops on undefined Gamma and flags heavy-tailed scores
    assert "power_sweep" in text
    assert "130590" in text and "heavy-tailed" in low

    # Amendment 13: cost on these data, not a verdict, with three readings and by=
    assert "cost on these data, not a verdict" in low
    assert "within luck" in low
    assert "where you edited" in low
    assert "where you did not edit" in low
    assert "refit_undo" in text
    assert "by=" in text

    # No red 'problem' ring on a Murphy comparison
    assert all(note["kind"] != "problem" for note in parsed.note_items)


def test_two_step_recipe_page_contract_and_grounded_numbers() -> None:
    """Two-step recipe scores fitted models via sg.compare, scopes clone_unfitted, and grounds numbers."""
    page = DOCS / "how-to" / TWO_STEP_PAGE
    assert page.exists()
    index = (DOCS / "how-to" / "index.md").read_text(encoding="utf-8")
    assert TWO_STEP_PAGE.removesuffix(".md") in index

    text = page.read_text(encoding="utf-8")
    low = text.lower()
    script_out = STAGE2_OUTPUT.read_text(encoding="utf-8")

    assert "simulated" in low
    assert "sg.compare(refitted, deployed" in text
    assert "sg.compare(extended, refitted" in text
    assert "sg.mean_reliability" in text
    assert "clusters=" in text
    assert "clone_unfitted()" in text and "SuperGLM" in text
    assert "SuperLSS(family" in text or "SuperLSS(\n    family" in text
    assert "unfitted_clone" not in text
    for variant in ("FULL_ADAPTIVE", "REESTIMATE_LAMBDA", "FROZEN_REFIT"):
        assert variant in text

    # Must warn against refitting both models with cross_validate to measure drift
    assert "do not refit both models" in low

    parsed = _parse_page(page)
    assert parsed.has_deeper
    assert len(parsed.say_paragraphs) >= 3

    for token in _TWO_STEP_QUOTED_NUMBERS:
        assert token in text, f"{TWO_STEP_PAGE} no longer quotes {token!r}"
        assert token in script_out, (
            f"stage-2 script output missing {token!r} quoted by {TWO_STEP_PAGE}"
        )

    # Every relative Markdown link resolves to an existing document
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", text):
        resolved = (page.parent / target).resolve()
        assert resolved.exists(), f"broken relative link {target!r} on {TWO_STEP_PAGE}"


def test_stage2_documented_mean_tools_execute_on_synthetic_data() -> None:
    """Every Stage 2 public call documented in the three new guides executes on synthetic data."""
    import superglm as sg
    from superglm import Categorical, LogNormalLS, Numeric, SuperGLM, SuperLSS, s

    rng = np.random.default_rng(29)
    n = 400
    age = rng.uniform(20.0, 75.0, n)
    region = rng.choice(["A", "B", "C"], n)
    exposure = rng.uniform(0.2, 1.0, n)
    policy = np.arange(n) // 2  # repeated policy-years for cluster testing

    def draw_period(shift: float, extra_slope: float) -> pd.DataFrame:
        rate = np.exp(-2.2 + 0.02 * (age - 45.0) + shift + extra_slope * (age > 55.0))
        claims = rng.poisson(rate * exposure).astype(float)
        return pd.DataFrame(
            {
                "age": age,
                "region": region,
                "exposure": exposure,
                "claims": claims,
                "policy": policy,
                "extra": (age > 55.0).astype(float),
            }
        )

    old_df = draw_period(0.0, 0.0)
    new_train = draw_period(0.25, 0.45)
    held = draw_period(0.25, 0.45)

    # 1. Rate model vs offset+exposure count model via sg.mean_reliability
    y_old_rate = old_df["claims"].to_numpy() / old_df["exposure"].to_numpy()
    e_old = old_df["exposure"].to_numpy()
    y_held_rate = held["claims"].to_numpy() / held["exposure"].to_numpy()
    e_held = held["exposure"].to_numpy()

    base_features = {"age": Numeric(), "region": Categorical()}
    deployed = SuperGLM(family="poisson", features=base_features).fit(
        old_df, y_old_rate, sample_weight=e_old
    )
    count_deployed = SuperGLM(family="poisson", features=base_features).fit(
        old_df, old_df["claims"].to_numpy(), offset=np.log(e_old)
    )
    rel_rate = sg.mean_reliability(deployed, held, y_held_rate, sample_weight=e_held, n_redraws=19)
    rel_count = sg.mean_reliability(
        count_deployed,
        held,
        held["claims"].to_numpy(),
        offset=np.log(e_held),
        exposure=e_held,
        n_redraws=19,
    )
    assert rel_rate.mcb == pytest.approx(rel_count.mcb, rel=1e-5, abs=0)
    assert rel_rate.dsc == pytest.approx(rel_count.dsc, rel=1e-5, abs=0)

    # 2. Two-step SuperGLM recipe + Murphy diagram + SuperGLM.compare + refit_undo
    refitted = deployed.clone_unfitted().fit(
        new_train,
        new_train["claims"].to_numpy() / new_train["exposure"].to_numpy(),
        sample_weight=new_train["exposure"].to_numpy(),
    )
    extended = SuperGLM(family="poisson", features={**base_features, "extra": Numeric()}).fit(
        new_train,
        new_train["claims"].to_numpy() / new_train["exposure"].to_numpy(),
        sample_weight=new_train["exposure"].to_numpy(),
    )
    drift = sg.compare(
        refitted, deployed, held, y_held_rate, sample_weight=e_held, clusters="policy"
    )
    feat = extended.compare(
        refitted,
        held,
        y_held_rate,
        sample_weight=e_held,
        by="region",
        clusters="policy",
        murphy="mean",
    )
    assert drift.clusters is not None and drift.clusters["groups"] == n // 2
    assert feat.murphy is not None and feat.murphy.sup_t is not None
    assert feat.power_sweep is not None and len(feat.power_sweep) == 12
    assert feat.by_segment is not None and len(feat.by_segment) == 3

    undo = sg.refit_undo(
        deployed.predict(held),
        deployed.predict(held) * np.where(held["extra"].to_numpy() > 0.5, 1.2, 1.0),
        refitted.predict(held),
        sample_weight=e_held,
        power=1.0,
    )
    assert np.isfinite(undo.share)

    # 3. Two-step SuperLSS recipe (rebuilt from declarations, no clone_unfitted)
    fam = LogNormalLS()
    y_lss_old = np.exp(rng.normal(6.5, 0.4, n))
    y_lss_new = np.exp(rng.normal(7.1, 0.4, n))
    y_lss_held = np.exp(rng.normal(7.1, 0.4, n))
    dep_lss = SuperLSS(fam, fam.mean(s("age", kind="cr", k=5)), fam.scale()).fit_reml(
        old_df, y_lss_old
    )
    fam_refit = LogNormalLS()
    ref_lss = SuperLSS(
        fam_refit, fam_refit.mean(s("age", kind="cr", k=5)), fam_refit.scale()
    ).fit_reml(new_train, y_lss_new)
    lss_drift = sg.compare(ref_lss, dep_lss, held, y_lss_held, which="log", clusters="policy")
    assert lss_drift.overall["mean_diff"] < -0.2


def test_real_public_chart_functions_execute_on_synthetic_data() -> None:
    """Every public plotting/data function documented across the five guides works."""
    from superglm import (
        LogNormalLS,
        Splice,
        SuperLSS,
        plot_threshold_stability,
        s,
        threshold_stability,
    )
    from superglm.plotting import plot_calibration, plot_risk_curves

    rng = np.random.default_rng(7)
    n = 300
    X = pd.DataFrame({"age": rng.uniform(18.0, 80.0, n)})
    y = np.exp(rng.normal(7.0 + 0.01 * (X["age"].to_numpy() - 45.0), 0.7))

    fam = LogNormalLS()
    model = SuperLSS(
        fam,
        fam.mean(s("age", kind="cr", k=5)),
        fam.scale(s("age", kind="cr", k=5)),
    ).fit_reml(X, y)

    cal = model.calibration(X, y, thresholds=(2_000.0,), seed=1)
    fig1 = plot_calibration(cal)
    assert len(fig1.axes) >= 4
    plt.close(fig1)

    stab = threshold_stability(None, y, thresholds=(1_000.0, 1_500.0, 2_000.0), min_claims=15)
    fig2 = plot_threshold_stability(stab)
    assert len(fig2.axes) >= 2
    plt.close(fig2)

    splice = Splice(LogNormalLS(), threshold=2_000.0).fit(X, y)
    row = X.iloc[:1]
    q_val = float(splice.predict_quantile(row, 0.99)[0])
    assert np.isfinite(q_val) and q_val > 2_000.0
    pb = splice.tail_.posterior_bounds(row, ("quantile", 0.9), n_draws=50, level=0.9, seed=1)
    assert float(pb["upper"].iloc[0]) >= float(pb["lower"].iloc[0])

    rc = model.risk_curves(
        {"age": 45.0}, "age", quantiles=(0.1, 0.5, 0.9), n_points=10, n_draws=40, seed=1
    )
    fig3 = plot_risk_curves(rc)
    assert len(fig3.axes) == 1
    plt.close(fig3)

    grid = pd.DataFrame({"age": np.linspace(20.0, 75.0, 10)})
    frame, draws = model.posterior_bounds(
        grid, ("quantile", 0.9), n_draws=40, return_draws=True, seed=1
    )
    assert draws.shape == (40, 10)
    assert len(frame) == 10


def test_crps_by_threshold_guide_covers_splice_split_counts_far_tail_and_unresolved_note() -> None:
    """CRPS-by-threshold guide covers splice, calibration split, counts, far tail and notes."""
    page = DOCS / "how-to" / "read-crps-by-threshold.md"
    text = page.read_text(encoding="utf-8")
    low = text.lower()
    parsed = _parse_page(page)

    # Two marked charts (comparison + calibration split) and one counts bar figure
    assert len(parsed.marked_charts) == 2
    comp_chart, cal_chart = parsed.marked_charts
    assert comp_chart["img_attrs"][0]["src"].endswith("crps-by-threshold-splice.png")
    assert cal_chart["img_attrs"][0]["src"].endswith("crps-calibration-by-threshold.png")

    # Red marks only a real model problem: no red ring on the splice comparison,
    # one red ring on the miscalibrated constant-spread model in the calibration chart.
    assert all(n["kind"] != "problem" for n in comp_chart["note_items"])
    cal_problems = [n for n in cal_chart["note_items"] if n["kind"] == "problem"]
    assert len(cal_problems) == 1 and "one spread" in cal_problems[0]["body"].lower()

    # Counts figure is embedded and matches fixture dimensions
    assert "crps-by-count-fremtpl2.png" in text
    expected_figs = _parse_fixture_geometry(STAGE5_OUTPUT)
    assert (
        _png_size(IMAGES / "crps-by-count-fremtpl2.png")
        == expected_figs["crps-by-count-fremtpl2.png"][:2]
    )

    # Calibration split: age-varying spread sits at its luck line (never claimed below it)
    assert "sits at its luck line" in low
    assert "sits right at its luck" in low
    assert "a sits below its luck line" not in low

    # Splice section, counts bars, far-tail blind spot, and unresolved-law note
    for required in (
        "Splice.scores",
        "twcrps_",
        "splice.residuals",
        "splice.actual_expected",
        "sg.compare(splice",
        "bars over the counts",
        "far tail",
        "read-threshold-stability.md",
        "read-exceedance-reliability.md",
        "read-return-levels.md",
        "the thresholds cannot resolve",
        "thresholds=",
    ):
        assert required in text, f"read-crps-by-threshold.md missing {required!r}"

    # Every relative Markdown link resolves to an existing document or image
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", text):
        resolved = (page.parent / target).resolve()
        assert resolved.exists(), f"broken relative link {target!r} on {page.name}"


def test_stage5_documented_distribution_tools_execute_on_synthetic_data() -> None:
    """Every Stage 5 public call documented in read-crps-by-threshold.md runs on synthetic data."""
    import superglm as sg
    from superglm import Categorical, LogNormalLS, NegativeBinomial, Splice, SuperGLM, SuperLSS, s

    rng = np.random.default_rng(31)
    n = 400
    age = rng.uniform(20.0, 75.0, n)
    big = rng.random(n) < 0.08
    body_draw = np.minimum(rng.lognormal(7.2 + 0.008 * (age - 45.0), 0.7), 10_000.0)
    tail_draw = 10_000.0 + rng.pareto(3.0, n) * 5_000.0
    y = np.where(big, tail_draw, body_draw)
    X = pd.DataFrame({"driver_age": age})

    fam_a = LogNormalLS()
    moving = SuperLSS(
        fam_a,
        fam_a.mean(s("driver_age", kind="cr", k=5)),
        fam_a.scale(s("driver_age", kind="cr", k=5)),
    ).fit_reml(X, y)
    fam_b = LogNormalLS()
    flat = SuperLSS(
        fam_b,
        fam_b.mean(s("driver_age", kind="cr", k=5)),
        fam_b.scale(),
    ).fit_reml(X, y)
    splice = Splice(
        LogNormalLS(), threshold=10_000.0, terms=[s("driver_age", kind="cr", k=5)]
    ).fit_reml(X, y)

    chart = sg.crps_by_threshold(splice, X, y, b=moving, n_points=60)
    assert chart.sup_t is not None and chart.difference is not None
    assert abs(chart.totals["a"]["gap"]) < 1e-2 * chart.totals["a"]["crps"]

    split = sg.crps_by_threshold(moving, X, y, b=flat, decompose=True, n_points=60, n_redraws=19)
    assert split.mcb_a is not None and split.luck_a is not None
    assert split.totals["a"]["mcb"] >= 0.0

    scores = splice.scores(X, y, thresholds=(10_000.0,))
    assert list(scores.columns) == ["log", "crps", "twcrps_10000"]
    paired = splice.compare(moving, X, y, which="crps")
    assert np.isfinite(paired.overall["mean_diff"])
    resid = splice.residuals(X, y)
    assert resid.shape == (n,) and np.all(np.isfinite(resid))
    ae = splice.actual_expected(X, y, "driver_age", n_bins=5)
    assert len(ae.ratio) == 5

    # Counts route (lattice=True)
    Xc = pd.DataFrame({"g": rng.choice(["A", "B"], n)})
    yc = rng.poisson(np.where(Xc["g"] == "A", 0.3, 1.2)).astype(float)
    pois = SuperGLM(family="poisson", features={"g": Categorical()}).fit(Xc, yc)
    nb = SuperGLM(family=NegativeBinomial(theta=1.0), features={"g": Categorical()}).fit(Xc, yc)
    count_chart = sg.crps_by_threshold(pois, Xc, yc, b=nb, decompose=True, n_redraws=19)
    assert count_chart.lattice is True
    assert any("bars over the counts" in note for note in count_chart.notes)

    # Unresolved-law note on an exact-fit point-mass Gaussian GLM
    X_exact = pd.DataFrame({"g": ["a"] * 20})
    y_exact = np.full(20, 5.0)
    exact_glm = SuperGLM(family="gaussian", features={}).fit(X_exact, y_exact)
    exact_chart = sg.crps_by_threshold(exact_glm, X_exact, y_exact)
    assert any("cannot resolve" in note for note in exact_chart.notes)


def test_offset_check_guide_closing_line_fix_and_locked_panel() -> None:
    """Offset check guide states the closing line, SuperGLM/SuperLSS fix rules, and locked panel."""
    page = DOCS / "how-to" / "read-the-offset-check.md"
    text = page.read_text(encoding="utf-8")
    parsed = _parse_page(page)

    closing = "This check says the offset's slope does not fit these data. It does not say why."
    assert closing in text
    assert any(closing in line for line in parsed.say_paragraphs)

    # Fix rules (SuperGLM + single-column SuperLSS offset, refusal otherwise) and locked plot panel
    for required in (
        "sg.offset_smooth",
        'offset="log_e"',
        "refuses",
        "6 of 9",
        "0 of 9",
        "0.67 ± 0.02",
        "1.01 ± 0.02",
        "fixed at 1, not estimated",
        "model.plot(",
        "sg.OFFSET",
    ):
        assert required in text, f"read-the-offset-check.md missing {required!r}"

    # A slope other than 1 is information, so no ring is red.
    assert parsed.note_items[0]["kind"] == "note"
    assert all(n["kind"] != "problem" for n in parsed.note_items)


def test_offset_check_guide_public_apis_execute_on_synthetic_data() -> None:
    """Public offset_check, offset_smooth and locked plot APIs documented in the guide work."""
    import superglm as sg

    rng = np.random.default_rng(20261202)
    n = 600
    exposure = rng.uniform(0.05, 1.0, n)
    log_e = np.log(exposure)
    X = pd.DataFrame(
        {
            "age": rng.uniform(20.0, 70.0, n),
            "Region": rng.choice(["A", "B"], n),
            "Exposure": exposure,
            "log_e": log_e,
        }
    )
    y = rng.poisson(0.25 * exposure**0.7).astype(float)

    base = sg.SuperGLM(
        family="poisson",
        features={"Region": sg.Categorical()},
    ).fit(X, y, offset=log_e)
    chk = base.offset_check(X, y, offset=log_e, offset_source="Exposure")
    assert chk.source == "Exposure"
    assert chk.relation == "per_unit"
    assert chk.n_bands >= 2
    assert sg.offset_check(base, X, y, offset=log_e).slope == pytest.approx(chk.slope, abs=0)

    fig_all = base.plot(X=X, engine="matplotlib")
    plt.close(fig_all)
    fig_off = base.plot(sg.OFFSET, engine="matplotlib")
    plt.close(fig_off)

    fixed = sg.SuperGLM(
        family="poisson",
        terms=[sg.cat("Region"), sg.offset_smooth(k=6)],
    ).fit_reml(X, y, offset=log_e)
    pred = fixed.predict(X.head(5), offset=log_e[:5])
    assert pred.shape == (5,) and np.all(np.isfinite(pred))
    after = fixed.offset_check(X, y, offset=log_e)
    assert np.isfinite(after.slope)

    fam = sg.GammaLS()
    y_pos = rng.gamma(shape=3.0, scale=(100.0 * exposure**0.7) / 3.0)
    lss = sg.SuperLSS(
        fam,
        fam.mean(sg.s("age", k=5), sg.offset_smooth(k=6), offset="log_e"),
        fam.scale(),
    ).fit_reml(X, y_pos)
    lss_chk = lss.offset_check(X, y_pos)
    assert lss_chk.parameter == "Mean"
    assert np.isfinite(lss_chk.slope)

    # SuperLSS refuses offset_smooth when the offset is a row array rather than one column of X
    with pytest.raises(ValueError, match="column"):
        fam.mean(sg.s("age", k=5), sg.offset_smooth(k=6), offset=log_e)


@pytest.mark.pins_behaviour
def test_offset_check_guide_reads_a_weighted_rate_as_the_count_with_an_offset() -> None:
    """Pin that counts with a log offset and rates weighted by exposure are one model, whose
    actual and expected totals by exposure agree within the same edges, as the guide says."""
    import superglm as sg

    rng = np.random.default_rng(7)
    exposure = rng.uniform(0.05, 1.0, 2_000)
    X = pd.DataFrame({"Region": rng.choice(["A", "B"], 2_000)})
    y = rng.poisson(2.0 * exposure**0.7).astype(float)
    count, rate = (sg.SuperGLM(family="poisson", terms=[sg.cat("Region")]) for _ in range(2))
    count.fit_reml(X, y, offset=np.log(exposure))
    rate.fit_reml(X, y / exposure, sample_weight=exposure)
    edges = [0.0, 0.3, 0.6, 1.0]
    bands = count.offset_check(
        X, y, offset=np.log(exposure), offset_source=pd.Series(exposure, name="e"), edges=edges
    ).bands
    table = sg.actual_expected_table(
        rate, X, y / exposure, by=np.digitize(exposure, edges).astype(str), sample_weight=exposure
    )
    for name in ("actual", "expected", "lower", "upper"):
        np.testing.assert_allclose(getattr(table, name), bands[name], rtol=1e-7)


def test_claim_body_choice_guide_covers_ladder_bounded_compare_gg_map_and_limits() -> None:
    """Claim-body choice guide covers ladder, less-likely formula, bounded compare, gg_map and limits."""
    page = DOCS / "how-to" / "read-claim-body-choice.md"
    text = page.read_text(encoding="utf-8")
    low = text.lower()
    parsed = _parse_page(page)

    # Two marked charts: score ladder + GG map
    assert len(parsed.marked_charts) == 2
    ladder_chart, gg_chart = parsed.marked_charts
    assert ladder_chart["img_attrs"][0]["src"].endswith("body_ladder.png")
    assert gg_chart["img_attrs"][0]["src"].endswith("gg_map.png")

    # Red marks only real body misfits on the ladder (Gamma and Lomax), and none on the calm GG map
    ladder_problems = [n for n in ladder_chart["note_items"] if n["kind"] == "problem"]
    assert len(ladder_problems) == 2
    assert any("gamma" in n["title"].lower() for n in ladder_problems)
    assert any("lomax" in n["title"].lower() for n in ladder_problems)
    assert all(n["kind"] != "problem" for n in gg_chart["note_items"])

    # Exact less-likely formula (1 - exp(-gap), warning against exp(gap) - 1),
    # bounded compare (both top-level and method), Prentice parametrisation, pointwise gamma note,
    # and what the ladder cannot tell (body far from every rung + far tail with links).
    for required in (
        "superglm.score_ladder",
        "superglm.compare",
        "SuperLSS.compare",
        "superglm.gg_map",
        "1 - \\exp(-d)",
        "\\exp(d) - 1",
        "truncation=",
        "censored=",
        "truncation=(None, None)",
        "Prentice",
        "pointwise",
        "far from every rung",
        "far tail",
        "read-threshold-stability.md",
        "read-exceedance-reliability.md",
        "read-return-levels.md",
        "read-crps-by-threshold.md",
    ):
        assert required in text, f"read-claim-body-choice.md missing {required!r}"

    # Simulated book explicitly labelled; no Stage 7 "coming soon" or unbuilt nested/profile claims
    assert "simulated" in low
    assert "coming soon" not in low
    assert "fixed=" not in text
    assert "profile=True" not in text

    # Every relative Markdown link resolves to an existing document
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", text):
        resolved = (page.parent / target).resolve()
        assert resolved.exists(), f"broken relative link {target!r} on {page.name}"


def test_stage3_documented_body_tools_execute_on_synthetic_data() -> None:
    """Every Stage 3 public call documented in read-claim-body-choice.md executes on synthetic data."""
    import superglm as sg

    rng = np.random.default_rng(37)
    n = 400
    window = (None, 25_000.0)

    def draw_body(size: int) -> tuple[pd.DataFrame, np.ndarray]:
        age = 18.0 + np.floor(67.0 * rng.beta(1.6, 2.4, size))
        raw = rng.lognormal(7.3 + 0.005 * (45.0 - age), 0.8)
        while np.any(raw > window[1]):
            over = raw > window[1]
            raw[over] = rng.lognormal(7.3 + 0.005 * (45.0 - age[over]), 0.8)
        return pd.DataFrame({"driver_age": age}), raw

    X_train, y_train = draw_body(n)
    X_held, y_held = draw_body(n)

    def fit_one(family, with_shape: bool = False) -> sg.SuperLSS:
        terms = [
            family.mean(sg.s("driver_age", kind="cr", k=5)),
            family.scale(sg.s("driver_age", kind="cr", k=5)),
        ]
        if with_shape:
            terms.append(family.shape())
        return sg.SuperLSS(family, *terms).fit_reml(X_train, y_train, truncation=window)

    ln_fit = fit_one(sg.LogNormalLS())
    gam_fit = fit_one(sg.GammaLS())
    gg_fit = fit_one(sg.GeneralizedGammaLSS(), with_shape=True)

    ladder = sg.score_ladder(
        {"gg": gg_fit, "lognormal": ln_fit, "gamma": gam_fit},
        X_held,
        y_held,
        truncation=window,
    )
    frame = ladder.to_frame()
    assert list(frame.index)[0] == ladder.best
    for rung in ladder.rungs:
        assert rung.less_likely == pytest.approx(1.0 - np.exp(-rung.gap), rel=1e-12, abs=0)

    comp_top = sg.compare(gam_fit, ln_fit, X_held, y_held, truncation=window)
    comp_method = gam_fit.compare(ln_fit, X_held, y_held, truncation=window)
    assert comp_top.to_json() == comp_method.to_json()
    assert comp_top.score == "log"

    # Right-censored comparison via both entry points
    limit = 10_000.0
    y_cens = np.minimum(y_held, limit)
    is_cens = y_held > limit
    comp_cens_top = sg.compare(gam_fit, ln_fit, X_held, y_cens, truncation=window, censored=is_cens)
    comp_cens_method = gam_fit.compare(ln_fit, X_held, y_cens, truncation=window, censored=is_cens)
    assert comp_cens_top.to_json() == comp_cens_method.to_json()

    body_map = sg.gg_map(gg_fit)
    assert body_map.n_rows == n
    assert [line.name for line in body_map.lines] == ["log-normal", "Weibull", "gamma"]
    assert len(body_map.to_frame()) == len(body_map.rows)
    assert body_map.to_json()["kind"] == "gg_map"
