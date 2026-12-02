"""Contract tests for the model-checking chart guides (acceptance rows 30 and 31).

Row 30: ``docs/explanation/which-chart-answers-which-question.md`` maps each of
the six questions to charts that exist today, leaves unbuilt charts absent,
names the far tail as a blind spot of overall scores, and links to the guides.

Row 31: Each of the five ``docs/how-to/read-*.md`` guides carries a real chart
from ``docs/images/model-checks/`` with numbered rings in a ``{raw} html`` data
block, a matching ``<noscript>`` fallback, light- and dark-theme ring styles in
``docs/_static/custom.css``, interactive highlighting in
``docs/_static/marked-chart.js``, six shapes, say-it lines, a Deeper section,
and every ring coordinate and quoted empirical number grounded in
``docs/scripts/model_checks_figures.py``'s recorded output.
"""

from __future__ import annotations

import json
import re
import struct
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
EXPLANATION_PAGE = DOCS / "explanation" / "which-chart-answers-which-question.md"

HOW_TO_PAGES = (
    "read-exceedance-reliability.md",
    "read-threshold-stability.md",
    "read-return-levels.md",
    "read-centile-fan.md",
    "read-posterior-curves.md",
)
VALID_RING_KINDS = frozenset({"problem", "fine", "note", "ignore"})
FORBIDDEN_WORDS = re.compile(r"\b(price|priced|prices|pricing|charged)\b", re.IGNORECASE)
UNBUILT_NAMES = (
    "mean_reliability",
    "crps_by_threshold",
    "score_ladder",
    "gg_map",
    "SplitSplice",
    "compare-an-old-model-with-new-data",
)
SIX_QUESTIONS = (
    "Do policies with a predicted loss cost of £300 a year cost £300?",
    "Is the new model better for my decisions?",
    "Calibration or ranking?",
    "Which claim-size law, and at which amounts?",
    "Where does the tail start?",
    "Old model, new data, new features?",
)


def _png_size(path: Path) -> tuple[int, int]:
    """Read PNG (width, height) directly from its IHDR chunk."""
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _parse_stage1_geometry() -> dict[str, tuple[int, int, dict[int, dict]]]:
    text = STAGE1_OUTPUT.read_text(encoding="utf-8")
    current: str | None = None
    figs: dict[str, tuple[int, int, dict[int, dict]]] = {}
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
    """Extract marked-chart JSON, <noscript> items, shape cards, say-it lines and images."""

    def __init__(self) -> None:
        super().__init__()
        self.has_marked_root = False
        self.has_overlay_svg = False
        self.has_live_notes = False
        self.in_noscript = False
        self.in_json_script = False
        self.json_chunks: list[str] = []
        self.img_attrs: list[dict[str, str]] = []
        self.noscript_items: list[dict[str, str]] = []
        self._current_noscript_li: dict[str, str] | None = None
        self._in_noscript_strong = False
        self._strong_chunks: list[str] = []
        self.shapes: list[dict[str, bool]] = []
        self._in_shape = False
        self._shape_depth = 0
        self.say_paragraphs = 0
        self._in_say = False
        self._say_depth = 0
        self.has_deeper = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())

        if tag == "div" and "sg-marked" in classes and "data-marked-chart" in attr_map:
            self.has_marked_root = True
        if tag == "svg" and "sg-marked__overlay" in classes:
            self.has_overlay_svg = True
        if (
            tag == "ol"
            and "sg-marked__notes" in classes
            and "sg-marked__notes--static" not in classes
        ):
            self.has_live_notes = True
        if tag == "img" and "../_static/model-checks/" in attr_map.get("src", ""):
            self.img_attrs.append(attr_map)
        if (
            tag == "script"
            and "sg-marked__data" in classes
            and attr_map.get("type") == "application/json"
        ):
            self.in_json_script = True
        if tag == "noscript":
            self.in_noscript = True
        if self.in_noscript and tag == "li" and "sg-marked__item" in classes:
            self._current_noscript_li = {
                "id": attr_map.get("data-ring-id", ""),
                "kind": attr_map.get("data-kind", ""),
                "title": "",
            }
        if self._current_noscript_li is not None and tag == "strong":
            self._in_noscript_strong = True
            self._strong_chunks = []

        if tag == "div" and "sg-shape" in classes:
            self._in_shape = True
            self._shape_depth = 1
            self.shapes.append({"svg": False, "h3": False, "do": False})
        elif self._in_shape:
            if tag == "div":
                self._shape_depth += 1
            if tag == "svg":
                self.shapes[-1]["svg"] = True
            elif tag == "h3":
                self.shapes[-1]["h3"] = True
            elif tag == "p" and "sg-shape__do" in classes:
                self.shapes[-1]["do"] = True

        if tag == "div" and "sg-say" in classes:
            self._in_say = True
            self._say_depth = 1
        elif self._in_say:
            if tag == "div":
                self._say_depth += 1
            elif tag == "p":
                self.say_paragraphs += 1

        if tag == "details" and "sg-deeper" in classes:
            self.has_deeper = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self.in_json_script:
            self.in_json_script = False
        if tag == "noscript":
            self.in_noscript = False
        if tag == "strong" and self._in_noscript_strong:
            self._in_noscript_strong = False
            if self._current_noscript_li is not None:
                self._current_noscript_li["title"] = "".join(self._strong_chunks).strip()
        if tag == "li" and self._current_noscript_li is not None:
            self.noscript_items.append(self._current_noscript_li)
            self._current_noscript_li = None
        if self._in_shape and tag == "div":
            self._shape_depth -= 1
            if self._shape_depth == 0:
                self._in_shape = False
        if self._in_say and tag == "div":
            self._say_depth -= 1
            if self._say_depth == 0:
                self._in_say = False

    def handle_data(self, data: str) -> None:
        if self.in_json_script:
            self.json_chunks.append(data)
        if self._in_noscript_strong:
            self._strong_chunks.append(data)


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

    # Far tail named as blind spot of overall scores with tail charts linked
    assert "far tail" in text.lower()
    for guide in HOW_TO_PAGES:
        assert f"../how-to/{guide}" in text, f"explanation page does not link {guide}"

    # Unbuilt charts from later stages must stay absent
    for name in UNBUILT_NAMES:
        assert name not in text, f"unbuilt chart or API {name!r} appeared on explanation page"

    # Every relative Markdown link resolves to an existing document
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", text):
        resolved = (EXPLANATION_PAGE.parent / target).resolve()
        assert resolved.exists(), f"broken relative link {target!r} on {EXPLANATION_PAGE.name}"


def test_existing_guides_link_to_new_chart_pages() -> None:
    check_fit = (DOCS / "how-to" / "check-a-distributional-fit.md").read_text(encoding="utf-8")
    section5 = check_fit.split("## 5. How do candidates compare?", maxsplit=1)[1].split(
        "## Weights:", maxsplit=1
    )[0]
    compare_holdout = (DOCS / "how-to" / "compare-models-on-holdout.md").read_text(encoding="utf-8")

    expected_targets = [
        "../explanation/which-chart-answers-which-question.md",
        *HOW_TO_PAGES,
    ]
    for target in expected_targets:
        assert target in section5, f"check-a-distributional-fit.md §5 missing link to {target}"
        assert target in compare_holdout, f"compare-models-on-holdout.md missing link to {target}"


# -----------------------------------------------------------------------------
# Row 31: Five how-to guides, marked-chart component, theme CSS, figure numbers
# -----------------------------------------------------------------------------


def test_marked_chart_component_registered_and_theme_styled() -> None:
    conf = (DOCS / "conf.py").read_text(encoding="utf-8")
    assert '"marked-chart.js"' in conf and "html_js_files" in conf

    js = (DOCS / "_static" / "marked-chart.js").read_text(encoding="utf-8")
    for token in (
        "sg-marked__data",
        "sg-marked__overlay",
        "sg-marked__notes",
        "mouseenter",
        "is-active",
    ):
        assert token in js, f"marked-chart.js missing {token!r}"
    for kind in VALID_RING_KINDS:
        assert f"{kind}:" in js, f"marked-chart.js missing ring kind {kind!r}"

    css = (DOCS / "_static" / "custom.css").read_text(encoding="utf-8")
    light_block = css.split('html[data-theme="light"]', maxsplit=1)[1].split("}", maxsplit=1)[0]
    dark_block = css.split('html[data-theme="dark"]', maxsplit=1)[1].split("}", maxsplit=1)[0]
    for kind in VALID_RING_KINDS:
        assert f"--sg-mc-{kind}" in light_block, f"light theme missing --sg-mc-{kind}"
        assert f"--sg-mc-{kind}" in dark_block, f"dark theme missing --sg-mc-{kind}"
        assert f"--sg-mc-ring-{kind}" in light_block, f"light theme missing --sg-mc-ring-{kind}"
        assert f"--sg-mc-ring-{kind}" in dark_block, f"dark theme missing --sg-mc-ring-{kind}"
    assert ".sg-marked__group.is-active" in css


@pytest.mark.parametrize("filename", HOW_TO_PAGES)
def test_howto_rings_notes_shapes_noscript_and_geometry(filename: str) -> None:
    page = DOCS / "how-to" / filename
    assert page.exists()
    index = (DOCS / "how-to" / "index.md").read_text(encoding="utf-8")
    assert filename.removesuffix(".md") in index

    parsed = _parse_page(page)
    assert parsed.has_marked_root, f"{filename} missing .sg-marked[data-marked-chart]"
    assert parsed.has_overlay_svg, f"{filename} missing .sg-marked__overlay"
    assert parsed.has_live_notes, f"{filename} missing live .sg-marked__notes"
    assert parsed.has_deeper, f"{filename} missing <details class='sg-deeper'>"
    assert parsed.say_paragraphs >= 3, f"{filename} should have at least 3 say-it lines"

    # Exactly six shape cards, each with inline SVG, heading and action line
    assert len(parsed.shapes) == 6, f"{filename} has {len(parsed.shapes)} shapes, expected 6"
    for i, shape in enumerate(parsed.shapes, start=1):
        assert shape["svg"] and shape["h3"] and shape["do"], (
            f"{filename} shape {i} incomplete: {shape}"
        )

    # JSON payload & exact PNG size verification
    assert len(parsed.img_attrs) == 1, f"{filename} should reference exactly one model-checks image"
    img_attr = parsed.img_attrs[0]
    img_name = img_attr["src"].removeprefix("../_static/model-checks/")
    img_path = IMAGES / img_name
    assert img_path.exists(), f"missing figure PNG {img_path}"
    png_w, png_h = _png_size(img_path)

    payload = json.loads("".join(parsed.json_chunks))
    assert (payload["width"], payload["height"]) == (png_w, png_h)
    assert (int(img_attr["width"]), int(img_attr["height"])) == (png_w, png_h)

    rings = payload["rings"]
    assert len(rings) >= 4
    expected_figs = _parse_stage1_geometry()
    assert img_name in expected_figs, f"{img_name} missing from stage-1 figure script output"
    exp_w, exp_h, exp_rings = expected_figs[img_name]
    assert (png_w, png_h) == (exp_w, exp_h)
    assert len(rings) == len(exp_rings)

    # Every ring has a note, every note has a ring, and <noscript> matches 1-to-1
    assert len(parsed.noscript_items) == len(rings), (
        f"{filename}: {len(rings)} JSON rings vs {len(parsed.noscript_items)} <noscript> notes"
    )
    for idx, (ring, ns_item) in enumerate(zip(rings, parsed.noscript_items, strict=True), start=1):
        assert ring["id"] == idx
        assert ring["kind"] in VALID_RING_KINDS
        assert ring["title"].strip() and ring["body"].strip()
        assert 0 <= ring["cx"] <= png_w and 0 <= ring["cy"] <= png_h
        assert 0 <= ring["bx"] <= png_w and 0 <= ring["by"] <= png_h
        assert ring["rx"] > 0 and ring["ry"] > 0
        # Geometry matches figure script output verbatim
        exp = exp_rings[idx]
        for key in ("kind", "cx", "cy", "rx", "ry", "r", "bx", "by"):
            assert ring.get(key, 0) == exp[key], f"{filename} ring {idx} {key} drifted from script"
        # <noscript> item matches ring 1-to-1
        assert int(ns_item["id"]) == idx
        assert ns_item["kind"] == ring["kind"]
        assert ns_item["title"] == ring["title"]


# Empirical numbers quoted in each page's prose / ring notes / say-it lines; every
# token must appear verbatim in model_checks_figures.py's recorded output.
_QUOTED_NUMBERS: dict[str, tuple[str, ...]] = {
    "read-exceedance-reliability.md": (
        "8,813",
        "8,846",
        "10,000",
        "2.9%",
        "6.7%",
        "12.8%",
        "156",
        "2,034",
        "23.0%",
        "33.3%",
        "52.2%",
        "90.4%",
        "48.9%",
        "9.1%",
        "346",
        "311.5",
        "17.3",
        "77",
        "49.3",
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
        "1.86m",
        "0.77m",
        "3.10m",
        "4x",
        "11.39m",
        "2.72m",
        "25.88m",
        "10x",
        "4.08m",
        "1.40m",
        "64.95m",
        "8.92m",
        "201.63m",
        "23x",
    ),
    "read-centile-fan.md": (
        "18,564",
        "165",
        "751",
        "5,268",
        "7.0x",
        "32x",
        "893",
        "5,576",
        "5,410",
        "5,740",
        "330",
        "286",
        "1,065",
        "5,743",
        "20x",
        "5.4x",
        "3,989",
        "5,813",
        "1,824",
    ),
    "read-posterior-curves.md": (
        "18,564",
        "4,000",
        "100.0%",
        "5,593",
        "5,404",
        "5,786",
        "4,914",
        "4,652",
        "5,188",
        "5,245",
        "5,019",
        "5,484",
        "4,834",
        "3,732",
        "7,404",
        "3,850",
        "6,122",
        "88.0%",
        "97.1%",
        "5,772",
        "5,353",
        "6,224",
    ),
}


@pytest.mark.parametrize("filename", HOW_TO_PAGES)
def test_every_quoted_number_appears_in_figure_script_output(filename: str) -> None:
    page_text = (DOCS / "how-to" / filename).read_text(encoding="utf-8")
    script_out = STAGE1_OUTPUT.read_text(encoding="utf-8")
    parsed = _parse_page(DOCS / "how-to" / filename)
    payload = json.loads("".join(parsed.json_chunks))

    # Every pinned empirical token is present in both the page and the script output.
    for token in _QUOTED_NUMBERS[filename]:
        assert token in page_text, f"{filename} no longer quotes {token!r}"
        assert token in script_out, f"script output missing {token!r} quoted by {filename}"

    # Also scan every ring body for any non-trivial formatted number (decimals,
    # comma-thousands, percentages, m/x suffixes) so no unverified number slips in.
    # Nominal band / axis references that are structural labels rather than fitted outputs:
    structural = {
        "95%",
        "90%",
        "50%",
        "10,000",
        "20,000",
        "40,000",
        "45,000",
        "12,500",
        "4.5%",
    }
    ring_text = " ".join(f"{r['title']} {r['body']}" for r in payload["rings"])
    for match in re.finditer(r"\b(?:\d{1,3}(?:,\d{3})+|\d+\.\d+[%mx]?|\d+[%mx])\b", ring_text):
        tok = match.group(0)
        if tok in structural:
            continue
        assert tok in script_out, (
            f"{filename} ring text quotes {tok!r}, which does not appear in "
            f"{STAGE1_OUTPUT.relative_to(ROOT)}"
        )


@pytest.mark.parametrize(
    "path",
    [EXPLANATION_PAGE, *(DOCS / "how-to" / name for name in HOW_TO_PAGES)],
    ids=lambda p: str(p.relative_to(DOCS)),
)
def test_word_rules_never_say_price_or_charged(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    matches = FORBIDDEN_WORDS.findall(text)
    assert matches == [], f"{path.relative_to(DOCS)} uses forbidden words: {matches}"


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
