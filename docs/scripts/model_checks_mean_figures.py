"""Build the mean-reliability, Murphy and two-step figures, and print every quoted number.

Two books:

* the public French motor book ``freMTPL2freq`` (OpenML 41214, CC0) with claims recounted from
  ``freMTPL2sev`` (OpenML 41215, CC0; ``examples/fremtpl2_data.py``), split 80/20 by a fixed
  seed. A Poisson model of the claim frequency (claims per policy-year, exposure as the
  weight) is checked on the held-out 20%, and compared with the same model without
  ``BonusMalus``;
* a simulated two-period book for the two-step recipe (freMTPL2 has no dates): the deployed
  model on old data, the same specification refitted on new data, and a new specification.

Fetch the data first from the repository root::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python docs/scripts/model_checks_mean_figures.py

Pass ``--data-dir`` if the parquet files live elsewhere. Figures are written to
``docs/images/model-checks/`` without tight cropping so ring pixel coordinates match exact
PNG dimensions.
"""

from __future__ import annotations

import argparse
import importlib.util
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import superglm as sg
from superglm import Categorical, Numeric, Spline, SuperGLM

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data"
IMAGES = ROOT / "docs" / "images" / "model-checks"
#: Seed of the 80% training split.
SPLIT_SEED = 20261202
#: Seed of the simulated two-period book.
BOOK_SEED = 20261203
#: Normal 97.5% quantile for the pointwise 95% Murphy ribbon shown inside the sup-t band.
_Z_975 = 1.959963984540054


def load_book(data_dir: Path) -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location(
        "fremtpl2_data", ROOT / "examples" / "fremtpl2_data.py"
    )
    assert spec is not None and spec.loader is not None
    data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    freq = data.load_corrected_freq(data_dir)
    freq["LogDensity"] = np.log1p(freq["Density"].to_numpy(dtype=np.float64))
    return freq


def frequency_model(with_bonus_malus: bool = True) -> SuperGLM:
    features = {
        "DrivAge": Spline(n_knots=8),
        "VehAge": Spline(n_knots=8),
        "LogDensity": Numeric(),
        "VehBrand": Categorical(),
        "Region": Categorical(),
    }
    if with_bonus_malus:
        features["BonusMalus"] = Spline(n_knots=8)
    return SuperGLM(family="poisson", features=features)


def data_to_pixel(ax: plt.Axes, x: float, y: float, height_px: int) -> tuple[float, float]:
    """Convert a data point on ``ax`` to top-left PNG pixel coordinates."""
    disp_x, disp_y = ax.transData.transform((x, y))
    return float(disp_x), float(height_px - disp_y)


def box_to_ring(
    ax: plt.Axes,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    height_px: int,
    *,
    pad_x: float = 16.0,
    pad_y: float = 16.0,
    min_rx: float = 28.0,
    min_ry: float = 28.0,
) -> tuple[int, int, int, int]:
    """Convert a data bounding box on ``ax`` into integer ellipse ``(cx, cy, rx, ry)``."""
    p00 = data_to_pixel(ax, x_lo, y_lo, height_px)
    p11 = data_to_pixel(ax, x_hi, y_hi, height_px)
    cx = 0.5 * (p00[0] + p11[0])
    cy = 0.5 * (p00[1] + p11[1])
    rx = max(0.5 * abs(p11[0] - p00[0]) + pad_x, min_rx)
    ry = max(0.5 * abs(p11[1] - p00[1]) + pad_y, min_ry)
    return int(round(cx)), int(round(cy)), int(round(rx)), int(round(ry))


def save_exact(fig: plt.Figure, path: Path) -> tuple[int, int]:
    """Draw and save ``fig`` without tight-cropping so pixel coordinates match exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    width_px, height_px = fig.canvas.get_width_height()
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, dpi=fig.dpi)
    print(f"wrote {path.relative_to(ROOT)}")
    return int(width_px), int(height_px)


def print_rings(name: str, width: int, height: int, rings: list[dict[str, Any]]) -> None:
    print(f"figure {name}: size={width}x{height}")
    for ring in rings:
        print(
            f"  ring {ring['id']} ({ring['kind']}): "
            f"cx={ring['cx']} cy={ring['cy']} rx={ring['rx']} ry={ring['ry']} "
            f"r={ring.get('r', 0)} bx={ring['bx']} by={ring['by']}"
        )


def _format_rate(value: float, _pos: Any = None) -> str:
    return f"{value:g}"


def artist_to_ring(
    artist: Any,
    fig: plt.Figure,
    height_px: int,
    *,
    pad_x: float = 18.0,
    pad_y: float = 14.0,
) -> tuple[int, int, int, int]:
    """Convert a rendered matplotlib artist's bounding box to an enclosing ellipse."""
    bbox = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    x0, y0, x1, y1 = float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1)
    # Ellipse enclosing a rounded text box clears every corner cleanly at ~1.22x / 1.38x.
    cx = 0.5 * (x0 + x1)
    cy = height_px - 0.5 * (y0 + y1)
    rx = 0.5 * (x1 - x0) * 1.18 + pad_x
    ry = 0.5 * (y1 - y0) * 1.36 + pad_y
    return int(round(cx)), int(round(cy)), int(round(rx)), int(round(ry))


def draw_reliability(chart: sg.MeanReliability, path: Path, title: str) -> None:
    """The staircase over its whole-graph band, log axes, and a zero strip below a break."""
    fig, (ax_main, ax_zero) = plt.subplots(
        2,
        1,
        figsize=(9.6, 6.2),
        dpi=150,
        sharex=True,
        gridspec_kw={"height_ratios": [10.0, 1.35], "hspace": 0.08},
    )
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.105, right=0.965, top=0.915, bottom=0.105)

    live = ~chart.zero
    edges = np.column_stack((chart.x_lo[live], chart.x_hi[live])).ravel()
    heights = np.repeat(chart.recalibrated[live], 2)
    lower = np.repeat(chart.lower[live], 2)
    upper = np.repeat(chart.upper[live], 2)

    ax_main.fill_between(
        edges,
        np.maximum(lower, 2.5e-3),
        upper,
        color="#dbe2ec",
        edgecolor="#b7c3d4",
        lw=0.6,
        label="95% band (whole graph)",
    )
    ax_main.plot(edges, heights, color="#1f5fa8", lw=2.3, label="observed (staircase)")
    span = (float(chart.x_lo.min()), float(chart.x_hi.max()))
    ax_main.plot(span, span, color="#4b5563", lw=1.2, ls=(0, (4, 3)), label="calibrated (y = x)")

    out = chart.flagged & live
    if np.any(out):
        ax_main.scatter(chart.x_lo[out], chart.recalibrated[out], color="#d9822b", zorder=5, s=22)

    ax_main.set_xscale("log")
    ax_main.set_yscale("log")
    ax_main.set_xlim(0.0082, 1.48)
    ax_main.set_ylim(0.0028, 8.2)
    ax_main.yaxis.set_major_locator(
        mticker.FixedLocator([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    )
    ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(_format_rate))
    ax_main.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_main.grid(True, which="major", color="#e5e7eb", lw=0.7)
    ax_main.set_axisbelow(True)
    ax_main.spines["bottom"].set_visible(False)
    ax_main.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_main.set_ylabel("Observed claims per policy-year", fontsize=10.5)
    ax_main.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=10)
    ax_main.legend(
        loc="upper left", fontsize=9.0, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db"
    )

    summary_text = (
        f"Poisson deviance ({chart.unit})\n"
        f"Score {chart.mean_score:.6f} = MCB {chart.mcb:.6f} − DSC {chart.dsc:.6f} + UNC {chart.unc:.6f}\n"
        f"MCB luck {chart.mcb_luck:.6f} (p = {chart.mcb_p:.3f})  ·  R* = {chart.r_star:.4f}\n"
        f"{chart.outside} of {chart.n_steps} steps outside  ·  Pearson dispersion {chart.pearson_dispersion:.4f}"
    )
    summary_artist = ax_main.text(
        0.955,
        0.075,
        summary_text,
        transform=ax_main.transAxes,
        ha="right",
        va="bottom",
        multialignment="center",
        fontsize=7.9,
        color="#1f2937",
        linespacing=1.4,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#ffffff",
            "edgecolor": "#cbd5e1",
            "alpha": 0.96,
            "lw": 1.0,
        },
    )

    # Zero strip below the broken y-axis.
    ax_zero.set_facecolor("#f8fafc")
    ax_zero.spines["top"].set_visible(False)
    ax_zero.set_ylim(-0.6, 0.6)
    ax_zero.set_yticks([0.0])
    ax_zero.set_yticklabels(["0"])
    ax_zero.grid(True, axis="x", which="major", color="#e5e7eb", lw=0.7)
    ax_zero.set_axisbelow(True)
    for idx in np.flatnonzero(chart.zero):
        x0, x1 = float(chart.x_lo[idx]), float(chart.x_hi[idx])
        ax_zero.fill_between([x0, x1], -0.32, 0.32, color="#dbe2ec", edgecolor="#b7c3d4", lw=0.6)
        ax_zero.plot([x0, x1], [0.0, 0.0], color="#1f5fa8", lw=2.8, solid_capstyle="butt")
        ax_zero.text(
            x1 * 1.12,
            0.0,
            f"0 claims ({chart.weight[idx]:.1f} policy-years, {chart.expected[idx]:.2f} expected)",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#374151",
        )

    ax_zero.xaxis.set_major_locator(mticker.FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]))
    ax_zero.xaxis.set_major_formatter(mticker.FuncFormatter(_format_rate))
    ax_zero.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_zero.set_xlabel("Predicted claims per policy-year", fontsize=10.5)

    # Diagonal break ticks between main log axis and zero strip.
    d = 0.008
    kwargs = {"color": "#374151", "clip_on": False, "lw": 1.1}
    ax_main.plot((-d, +d), (-d * 1.4, +d * 1.4), transform=ax_main.transAxes, **kwargs)
    ax_main.plot((1 - d, 1 + d), (-d * 1.4, +d * 1.4), transform=ax_main.transAxes, **kwargs)
    ax_zero.plot((-d, +d), (1 - d * 9.0, 1 + d * 9.0), transform=ax_zero.transAxes, **kwargs)
    ax_zero.plot((1 - d, 1 + d), (1 - d * 9.0, 1 + d * 9.0), transform=ax_zero.transAxes, **kwargs)

    w, h = save_exact(fig, path)

    # Compute exact pixel rings from data / axes geometry.
    p_mid0 = data_to_pixel(ax_main, 0.044, 0.044, h)
    p_mid1 = data_to_pixel(ax_main, 0.25, 0.25, h)
    cx1 = int(round(0.5 * (p_mid0[0] + p_mid1[0])))
    cy1 = int(round(0.5 * (p_mid0[1] + p_mid1[1])))
    dx1 = p_mid1[0] - p_mid0[0]
    dy1 = p_mid1[1] - p_mid0[1]
    rx1 = int(round(0.5 * float(np.hypot(dx1, dy1)) + 26.0))
    ry1 = 44
    rot1 = int(round(float(np.degrees(np.arctan2(dy1, dx1)))))

    # Ring 2: corner summary box (measured directly from the rendered text artist).
    cx2, cy2, rx2, ry2 = artist_to_ring(summary_artist, fig, h, pad_x=14.0, pad_y=12.0)

    # Ring 3: zero step in the zero strip.
    z_idx = int(np.flatnonzero(chart.zero)[0])
    cx3, cy3, rx3, ry3 = box_to_ring(
        ax_zero,
        float(chart.x_lo[z_idx]),
        float(chart.x_hi[z_idx]),
        -0.35,
        0.35,
        h,
        pad_x=18,
        pad_y=12,
        min_rx=42,
        min_ry=24,
    )

    # Ring 4: sparse top step (single policy-year, wide band).
    top = int(np.argmax(chart.recalibrated))
    cx4, cy4, rx4, ry4 = box_to_ring(
        ax_main,
        0.92,
        float(chart.x_hi[top]) * 1.08,
        float(chart.lower[top]),
        float(chart.upper[top]),
        h,
        pad_x=22,
        pad_y=12,
        min_rx=40,
        min_ry=50,
    )

    # Ring 5: wide lower-left Poisson-law band.
    cx5, cy5, rx5, ry5 = box_to_ring(
        ax_main,
        0.021,
        0.036,
        0.0037,
        0.044,
        h,
        pad_x=14,
        pad_y=12,
        min_rx=38,
        min_ry=38,
    )

    rings = [
        {
            "id": 1,
            "kind": "fine",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": rot1,
            "bx": cx1 - 65,
            "by": cy1 - 76,
        },
        {
            "id": 2,
            "kind": "note",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 - rx2 - 28,
            "by": cy2,
        },
        {
            "id": 3,
            "kind": "note",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "r": 0,
            "bx": cx3,
            "by": cy3 - ry3 - 26,
        },
        {
            "id": 4,
            "kind": "ignore",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "r": 0,
            "bx": cx4 - rx4 - 28,
            "by": cy4 - 30,
        },
        {
            "id": 5,
            "kind": "note",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "r": 0,
            "bx": cx5 + rx5 + 26,
            "by": cy5 + 32,
        },
    ]
    print_rings(path.name, w, h, rings)
    plt.close(fig)


def draw_murphy(result: Any, path: Path) -> None:
    murphy = result.murphy
    gain = -murphy.difference  # B minus A: above zero, the model with BonusMalus wins
    reach_sup = murphy.sup_t * murphy.difference_se
    reach_pw = _Z_975 * murphy.difference_se
    clears = np.abs(murphy.difference) > reach_sup
    overall = result.overall

    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.115, right=0.965, top=0.90, bottom=0.135)

    ax.fill_between(
        murphy.thresholds,
        gain - reach_sup,
        gain + reach_sup,
        color="#d4e3f6",
        lw=0,
        label=f"95% sup-t band (whole curve, {murphy.sup_t:.3f}×SE)",
    )
    ax.plot(
        murphy.thresholds,
        gain - reach_pw,
        color="#6a95cb",
        lw=1.0,
        ls="--",
        label="95% pointwise band (1.96×SE)",
    )
    ax.plot(murphy.thresholds, gain + reach_pw, color="#6a95cb", lw=1.0, ls="--")
    ax.plot(
        murphy.thresholds,
        gain,
        color="#1f5fa8",
        lw=2.3,
        label="Gain from BonusMalus: −(with − without)",
    )
    ax.axhline(0.0, color="#1f2937", lw=1.0)

    ax.set_xscale("log")
    ax.set_xlim(0.0245, 0.31)
    ax.set_ylim(-0.0010, 0.0102)
    ax.xaxis.set_major_locator(
        mticker.FixedLocator([0.03, 0.04, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30])
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_rate))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(True, which="major", color="#e5e7eb", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cut-off: predicted claims per policy-year", fontsize=10.5)
    ax.set_ylabel("Elementary-score gain from BonusMalus (per policy-year)", fontsize=10.5)
    ax.set_title(
        "Mean Murphy diagram on held-out freMTPL2 policies (with vs without BonusMalus)",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(
        loc="upper left", fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db"
    )

    gamma_entry = next(e for e in result.power_sweep if e["score"] == "gamma")
    summary_text = (
        f"Poisson deviance Δ: {overall['mean_diff']:.6f} ± {overall['se']:.6f}\n"
        f"t = {overall['t']:.2f}  ·  n = {overall['n']:,} policies\n"
        f"Sup-t band clears 0 at {int(clears.sum())} of {len(clears)} cut-offs\n"
        f"Power sweep: wins p = 1.0 to 1.9  ·  Gamma: undefined"
    )
    assert not gamma_entry["defined"]
    summary_artist = ax.text(
        0.955,
        0.935,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        multialignment="center",
        fontsize=7.8,
        color="#1f2937",
        linespacing=1.4,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#ffffff",
            "edgecolor": "#cbd5e1",
            "alpha": 0.96,
            "lw": 1.0,
        },
    )

    w, h = save_exact(fig, path)

    # Ring 1: peak gain across the middle cut-offs.
    cx1, cy1, rx1, ry1 = box_to_ring(ax, 0.062, 0.104, 0.0049, 0.0090, h, pad_x=14, pad_y=12)

    # Ring 2: sup-t vs pointwise ribbon width on the right slope.
    cx2, cy2, rx2, ry2 = box_to_ring(ax, 0.135, 0.195, 0.0012, 0.0046, h, pad_x=14, pad_y=12)

    # Ring 3: zero reference line in the middle-right.
    cx3, cy3, rx3, ry3 = box_to_ring(
        ax, 0.115, 0.220, -0.00025, 0.00025, h, pad_x=14, pad_y=12, min_ry=24
    )

    # Ring 4: low-cut-off edge where the band straddles zero.
    cx4, cy4, rx4, ry4 = box_to_ring(ax, 0.0265, 0.0394, -0.0004, 0.0012, h, pad_x=14, pad_y=12)

    # Ring 5: top-right score and power-sweep box.
    cx5, cy5, rx5, ry5 = artist_to_ring(summary_artist, fig, h, pad_x=12.0, pad_y=10.0)

    rings = [
        {
            "id": 1,
            "kind": "fine",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": 0,
            "bx": cx1 - rx1 - 28,
            "by": cy1 - 20,
        },
        {
            "id": 2,
            "kind": "note",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 + rx2 + 28,
            "by": cy2 - 12,
        },
        {
            "id": 3,
            "kind": "note",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "r": 0,
            "bx": cx3 - rx3 - 30,
            "by": cy3,
        },
        {
            "id": 4,
            "kind": "ignore",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "r": 0,
            "bx": cx4 + 12,
            "by": cy4 - ry4 - 28,
        },
        {
            "id": 5,
            "kind": "note",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "r": 0,
            "bx": cx5,
            "by": cy5 + ry5 + 26,
        },
    ]
    print_rings(path.name, w, h, rings)
    plt.close(fig)


def frequency_numbers(data_dir: Path) -> None:
    freq = load_book(data_dir)
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(freq))
    is_train = np.zeros(len(freq), dtype=bool)
    is_train[perm[: int(round(0.8 * len(freq)))]] = True
    train, test = freq[is_train].reset_index(drop=True), freq[~is_train].reset_index(drop=True)
    e_train, e_test = (part["Exposure"].to_numpy(dtype=np.float64) for part in (train, test))
    y_train = train["ClaimNb"].to_numpy(dtype=np.float64) / e_train
    y_test = test["ClaimNb"].to_numpy(dtype=np.float64) / e_test

    print("=== freMTPL2 frequency, held-out 20% ===")
    print(f"policies: train {len(train):,}, held out {len(test):,}")
    print(f"held-out claims {int(test['ClaimNb'].sum()):,}, policy-years {e_test.sum():,.1f}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = frequency_model(True).fit(train, y_train, sample_weight=e_train)
        reduced = frequency_model(False).fit(train, y_train, sample_weight=e_train)

    chart = sg.mean_reliability(full, test, y_test, sample_weight=e_test)
    print("\n--- Mean reliability, model with BonusMalus ---")
    print(f"score {chart.score}, unit {chart.unit}, band {chart.band_source} {chart.band_level}")
    print(f"steps {chart.n_steps}, outside the band {chart.outside}")
    print(f"zero steps {int(chart.zero.sum())}")
    for z_idx in np.flatnonzero(chart.zero):
        print(
            f"zero step: predictions {chart.x_lo[z_idx]:.4f} to {chart.x_hi[z_idx]:.4f}, "
            f"observed {chart.recalibrated[z_idx]:.4f}, band {chart.lower[z_idx]:.4f} to "
            f"{chart.upper[z_idx]:.4f}, policies {int(round(chart.rows[z_idx])):,}, "
            f"policy-years {chart.weight[z_idx]:,.1f}, claims {chart.actual[z_idx]:.1f}, "
            f"expected {chart.expected[z_idx]:.2f}"
        )
    print(
        f"mean score {chart.mean_score:.6f}; MCB {chart.mcb:.6f} (luck line {chart.mcb_luck:.6f},"
        f" p {chart.mcb_p:.3f}); DSC {chart.dsc:.6f}; UNC {chart.unc:.6f}; R* {chart.r_star:.4f}"
    )
    print(f"Pearson dispersion {chart.pearson_dispersion:.4f}")
    top = int(np.argmax(chart.recalibrated))
    print(
        f"top step: predictions {chart.x_lo[top]:.4f} to {chart.x_hi[top]:.4f}, observed "
        f"{chart.recalibrated[top]:.4f}, band {chart.lower[top]:.4f} to {chart.upper[top]:.4f}, "
        f"policy-years {chart.weight[top]:,.1f}, claims {chart.actual[top]:.1f}"
    )
    draw_reliability(
        chart,
        IMAGES / "mean-reliability-fremtpl2.png",
        "Claim frequency on held-out freMTPL2 policies (Poisson SuperGLM with BonusMalus)",
    )

    reduced_chart = sg.mean_reliability(reduced, test, y_test, sample_weight=e_test)
    print("\n--- Mean reliability, model without BonusMalus ---")
    print(
        f"steps {reduced_chart.n_steps}, outside {reduced_chart.outside}; MCB "
        f"{reduced_chart.mcb:.6f} (luck {reduced_chart.mcb_luck:.6f}); DSC "
        f"{reduced_chart.dsc:.6f}; R* {reduced_chart.r_star:.4f}"
    )

    result = sg.compare(full, reduced, test, y_test, sample_weight=e_test, murphy="mean")
    print("\n--- Compare: with minus without BonusMalus ---")
    overall = result.overall
    print(
        f"Poisson deviance difference {overall['mean_diff']:.6f} per policy-year, se "
        f"{overall['se']:.6f}, t {overall['t']:.2f}, n {overall['n']:,}"
    )
    murphy = result.murphy
    gain = -murphy.difference
    reach_sup = murphy.sup_t * murphy.difference_se
    clears = np.abs(murphy.difference) > reach_sup
    peak_i = int(np.argmax(gain))
    clear_idx = np.flatnonzero(clears)
    touch_idx = np.flatnonzero(~clears)
    print(
        f"Murphy cut-offs {len(murphy.thresholds)}, range {murphy.thresholds[0]:.4f} to "
        f"{murphy.thresholds[-1]:.4f}, sup-t critical value {murphy.sup_t:.3f}"
    )
    print(
        f"cut-offs where the sup-t band clears zero: {int(clears.sum())} "
        f"({murphy.thresholds[clear_idx[0]]:.4f} to {murphy.thresholds[clear_idx[-1]]:.4f}); "
        f"touches zero: {len(touch_idx)} "
        f"({murphy.thresholds[touch_idx[0]]:.4f} to {murphy.thresholds[touch_idx[-1]]:.4f})"
    )
    print(
        f"peak gain: cut-off {murphy.thresholds[peak_i]:.4f}, gain {gain[peak_i]:.6f}, "
        f"se {murphy.difference_se[peak_i]:.6f}, sup-t band "
        f"{gain[peak_i] - reach_sup[peak_i]:.6f} to {gain[peak_i] + reach_sup[peak_i]:.6f}"
    )
    print("power sweep (power, score, mean difference, se, t, note):")
    for entry in result.power_sweep:
        if entry["defined"]:
            print(
                f"  {entry['power']:.1f} {entry['score']}: {entry['mean_diff']:.6f} "
                f"{entry['se']:.6f} {entry['t']:.2f}"
                + (" [heavy tail]" if entry["heavy_tail"] else "")
            )
        else:
            print(f"  {entry['power']:.1f} {entry['score']}: undefined ({entry['note']})")
    for note in result.notes:
        print(f"note: {note}")
    draw_murphy(result, IMAGES / "murphy-fremtpl2.png")


def two_period_book(n: int, period: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulated policies; in period 1 the level has drifted up 10% and young drivers in
    powerful cars claim more (an interaction the old specification lacks)."""
    # Each policy appears once per period here; a real book's repeated policy-years are
    # what clusters= is for.
    age = rng.uniform(18.0, 80.0, n)
    power = rng.integers(4, 13, n).astype(float)
    region = rng.choice(list("ABCDE"), n)
    exposure = rng.uniform(0.1, 1.0, n)
    young = np.exp(-(age - 18.0) / 9.0)
    log_rate = np.log(0.07) + 0.9 * young + 0.04 * (power - 7.0)
    log_rate += np.where(region == "D", 0.25, 0.0)
    if period == 1:
        log_rate += np.log(1.10) + 0.6 * young * (power - 7.0) / 4.0
    claims = rng.poisson(np.exp(log_rate) * exposure)
    return pd.DataFrame(
        {
            "age": age,
            "power": power,
            "region": region,
            "exposure": exposure,
            "claims": claims,
            "policy": np.arange(n) + period * n,
            "young_power": young * (power - 7.0),
        }
    )


def two_step_numbers() -> None:
    rng = np.random.default_rng(BOOK_SEED)
    old = two_period_book(120_000, 0, rng)
    new = two_period_book(240_000, 1, rng)
    new_train, held = new.iloc[:120_000], new.iloc[120_000:]

    def spec(extra: bool) -> SuperGLM:
        features = {"age": Spline(n_knots=8), "power": Numeric(), "region": Categorical()}
        if extra:
            features["young_power"] = Numeric()
        return SuperGLM(family="poisson", features=features)

    def fit(model: SuperGLM, rows: pd.DataFrame) -> SuperGLM:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.fit(
                rows, rows["claims"] / rows["exposure"], sample_weight=rows["exposure"]
            )

    deployed = fit(spec(False), old)
    refitted = fit(deployed.clone_unfitted(), new_train)
    extended = fit(spec(True), new_train)
    y = held["claims"].to_numpy(dtype=float) / held["exposure"].to_numpy()
    e = held["exposure"].to_numpy()

    print("\n=== Two-step recipe, simulated two-period book ===")
    print(f"old rows {len(old):,}; new training rows {len(new_train):,}; held out {len(held):,}")
    drift = sg.compare(refitted, deployed, held, y, sample_weight=e, clusters="policy")
    feature = sg.compare(extended, refitted, held, y, sample_weight=e, clusters="policy")
    direct = sg.compare(extended, deployed, held, y, sample_weight=e, clusters="policy")
    for label, result in (
        ("drift: refitted minus deployed", drift),
        ("features: new specification minus refitted", feature),
        ("mixed: new specification minus deployed", direct),
    ):
        o = result.overall
        print(
            f"{label}: {o['mean_diff']:.6f} per policy-year, se {o['se']:.6f}, t {o['t']:.2f}, "
            f"clusters {result.clusters['groups']:,}"
        )
    for label, model in (("deployed", deployed), ("refitted", refitted), ("new", extended)):
        chart = sg.mean_reliability(model, held, y, sample_weight=e)
        print(
            f"mean reliability {label}: steps {chart.n_steps}, outside {chart.outside}, MCB "
            f"{chart.mcb:.6f} (luck {chart.mcb_luck:.6f}), DSC {chart.dsc:.6f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args(argv)
    frequency_numbers(args.data_dir)
    two_step_numbers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
