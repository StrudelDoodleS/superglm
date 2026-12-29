"""Build the figures, quoted numbers and ring positions for the model-checking guides.

Follows ``docs/scripts/row_law_figures.py``: every figure is saved to
``docs/images/model-checks/`` and every number and ring position quoted in the
how-to pages is printed to stdout.

Real-data figures use the public French motor third-party liability book
(``freMTPL2freq`` OpenML 41214 and ``freMTPL2sev`` OpenML 41215, CC0) with
claim counts recounted from the severity file via ``examples/fremtpl2_data.py``.
Fetch both parquet files first from the repository root::

    uv run python scripts/fetch_fremtpl.py --dest data/
    uv run python docs/scripts/model_checks_figures.py

Pass ``--data-dir`` if the parquet files live elsewhere. The simulated book used
where a known truth is the point (exceedance reliability) is self-contained and
explicitly labelled simulated.

Model-checking stages 2 and 3 add their own clearly marked sections below.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import special, stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.fremtpl2_data import load_corrected_freq  # noqa: E402

from superglm import (  # noqa: E402
    ExperimentalWarning,
    LogNormalLS,
    Splice,
    SuperLSS,
    plot_threshold_stability,
    s,
    threshold_stability,
)
from superglm.plotting import plot_calibration, plot_risk_curves  # noqa: E402

DEFAULT_DATA = ROOT / "data"
IMAGES = ROOT / "docs" / "images" / "model-checks"

# -----------------------------------------------------------------------------
# Shared data helpers
# -----------------------------------------------------------------------------

STABILITY_THRESHOLDS = (
    2_000.0,
    3_000.0,
    4_000.0,
    5_000.0,
    6_000.0,
    7_500.0,
    10_000.0,
    12_500.0,
    15_000.0,
    17_500.0,
    20_000.0,
    25_000.0,
    30_000.0,
    35_000.0,
    40_000.0,
    50_000.0,
)
CHOSEN_THRESHOLD = 20_000.0

# Gallery simulated book constants (self-contained copy of the fixed-seed DGP).
_SIM_SEED = 20261130
_SIM_N_POLICIES = 120_000
_SIM_U = 25_000.0
_SIM_TAIL_SHAPE = 0.3
_SIM_REGIONS = ("A", "B", "C", "D", "E")
_SIM_REGION_P = (0.30, 0.25, 0.20, 0.15, 0.10)
_SIM_REGION_REL = {"A": 1.00, "B": 1.15, "C": 0.90, "D": 1.30, "E": 0.80}


def load_fremtpl2_claims(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load freMTPL2 with recounted claims and inner-join severity rows to cleaned policies."""
    freq = load_corrected_freq(data_dir)
    sev = pd.read_parquet(data_dir / "freMTPL2sev.parquet")
    claims = sev.merge(
        freq[["IDpol", "DrivAge", "VehPower", "VehAge", "BonusMalus", "Area", "Exposure"]],
        on="IDpol",
        how="inner",
        validate="many_to_one",
    )
    claims["DrivAge"] = claims["DrivAge"].clip(18, 90)
    claims["BonusMalus"] = claims["BonusMalus"].clip(50, 150)
    bucket = claims["IDpol"].map(
        lambda v: int(hashlib.md5(str(int(v)).encode()).hexdigest()[:8], 16) % 100
    )
    claims["is_train"] = bucket < 70
    return freq, claims


def _sim_young(age: np.ndarray, tau: float) -> np.ndarray:
    return np.exp(-(np.asarray(age, dtype=float) - 18.0) / tau)


def _sim_log_rate(age: np.ndarray, power: np.ndarray, region: np.ndarray) -> np.ndarray:
    reg = np.vectorize(_SIM_REGION_REL.get)(region)
    f_age = 0.9 * _sim_young(age, 7.0) + 0.15 * ((age - 45.0) / 30.0) ** 2
    f_pow = 0.05 * (power - 7.0)
    f_int = 0.45 * _sim_young(age, 9.0) * (power - 7.0) / 4.0
    return math.log(0.075) + f_age + f_pow + f_int + np.log(reg)


def _sim_body_median(age: np.ndarray) -> np.ndarray:
    return 1500.0 * (1.0 + 0.5 * _sim_young(age, 10.0))


def _sim_body_sigma(age: np.ndarray) -> np.ndarray:
    return 0.85 + 0.45 * _sim_young(age, 9.0)


def _sim_exceed_prob(age: np.ndarray, power: np.ndarray) -> np.ndarray:
    return special.expit(-4.6 + 1.3 * _sim_young(age, 9.0) + 0.12 * (power - 7.0))


def _sim_tail_scale(age: np.ndarray) -> np.ndarray:
    return 12_000.0 * (1.0 + 0.6 * _sim_young(age, 12.0))


def _sim_body_cdf(y: float | np.ndarray, age: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        z = (np.log(np.maximum(y, 1e-300)) - np.log(_sim_body_median(age))) / _sim_body_sigma(age)
    return stats.norm.cdf(z)


def simulated_gallery_claims(seed: int = _SIM_SEED) -> pd.DataFrame:
    """Return claims from the gallery's fixed-seed simulated motor book."""
    rng = np.random.default_rng(seed)
    age = 18.0 + 67.0 * rng.beta(1.6, 2.4, _SIM_N_POLICIES)
    power = np.clip(4.0 + rng.gamma(1.6 + (age - 18.0) / 15.0, 1.2), 4.0, 15.0)
    region = rng.choice(np.array(_SIM_REGIONS), size=_SIM_N_POLICIES, p=_SIM_REGION_P)
    exposure = np.clip(rng.beta(4.0, 1.2, _SIM_N_POLICIES), 0.1, 1.0)
    mu = np.exp(_sim_log_rate(age, power, region)) * exposure
    count = rng.poisson(mu)
    idx = np.repeat(np.arange(_SIM_N_POLICIES), count)
    c_age = age[idx]
    c_power = power[idx]
    q = _sim_exceed_prob(c_age, c_power)
    big = rng.random(len(idx)) < q
    amount = np.empty(len(idx), dtype=np.float64)
    fu = _sim_body_cdf(_SIM_U, c_age[~big])
    v = rng.random((~big).sum()) * fu
    amount[~big] = _sim_body_median(c_age[~big]) * np.exp(
        _sim_body_sigma(c_age[~big]) * stats.norm.ppf(v)
    )
    amount[big] = _SIM_U + stats.genpareto.rvs(
        _SIM_TAIL_SHAPE, scale=_sim_tail_scale(c_age[big]), size=int(big.sum()), random_state=rng
    )
    return pd.DataFrame(
        {
            "driver_age": c_age,
            "vehicle_power": c_power,
            "region": region[idx],
            "amount": amount,
        }
    )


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
    return int(width_px), int(height_px)


def print_rings(name: str, width: int, height: int, rings: list[dict[str, Any]]) -> None:
    print(f"figure {name}: size={width}x{height}")
    for ring in rings:
        print(
            f"  ring {ring['id']} ({ring['kind']}): "
            f"cx={ring['cx']} cy={ring['cy']} rx={ring['rx']} ry={ring['ry']} "
            f"r={ring.get('r', 0)} bx={ring['bx']} by={ring['by']}"
        )


# =============================================================================
# Stage 1: guides for charts superglm already draws
# =============================================================================


def build_stage1_exceedance_reliability(out_dir: Path) -> None:
    """Exceedance reliability on the simulated gallery book via plot_calibration."""
    train_claims = simulated_gallery_claims(_SIM_SEED)
    held_claims = simulated_gallery_claims(_SIM_SEED + 1)
    threshold = 10_000.0

    fam = LogNormalLS()
    model = SuperLSS(
        fam,
        fam.mean(s("driver_age", kind="cr", k=10)),
        fam.scale(),
    ).fit_reml(train_claims[["driver_age"]], train_claims["amount"].to_numpy(float))

    Xh = held_claims[["driver_age"]]
    yh = held_claims["amount"].to_numpy(float)
    cal = model.calibration(Xh, yh, thresholds=(threshold,), seed=13)
    curve = cal.reliability[threshold]

    outside = (curve.calibrated < curve.lower) | (curve.calibrated > curve.upper)
    share_out = float(curve.count[outside].sum() / curve.count.sum())
    n_outside = int(curve.count[outside].sum())

    cov_all = cal.coverage.loc[cal.coverage["group"] == "all"].set_index("level")
    q_tab = cal.quantiles.set_index("p")
    t_all = cal.tails.loc[
        (cal.tails["threshold"] == threshold) & (cal.tails["group"] == "all")
    ].iloc[0]
    t_d10 = cal.tails.loc[
        (cal.tails["threshold"] == threshold) & (cal.tails["group"] == "exceedance:decile 10")
    ].iloc[0]

    # Top-end plateau (just before the final sparse point)
    mid_top = curve.x >= 0.060
    high_x = curve.x[mid_top]
    high_cal = curve.calibrated[mid_top]
    # Find the main high-forecast plateau step (around 0.061 to 0.066)
    plateau_mask = (curve.x >= 0.061) & (curve.x < curve.x.max())
    plateau_cal = float(np.median(curve.calibrated[plateau_mask]))
    plateau_n = int(curve.count[plateau_mask].sum())

    fig = plt.figure(figsize=(10.8, 7.8), dpi=150)
    plot_calibration(cal, fig=fig)
    ax_cov, ax_tails, ax_q, ax_rel = fig.axes[:4]
    ax_rel.set_ylim(-0.008, 0.21)
    fig.subplots_adjust(left=0.075, right=0.955, top=0.94, bottom=0.08, wspace=0.22, hspace=0.52)

    w, h = save_exact(fig, out_dir / "exceedance_reliability.png")

    cx1, cy1, rx1, ry1 = box_to_ring(ax_rel, 0.056, 0.066, 0.075, 0.140, h, pad_x=14, pad_y=12)
    cx2, cy2, rx2, ry2 = box_to_ring(ax_rel, 0.030, 0.044, 0.025, 0.055, h, pad_x=14, pad_y=12)
    cx3, cy3, rx3, ry3 = box_to_ring(
        ax_rel, 0.0652, 0.0668, 0.145, 0.205, h, pad_x=14, pad_y=12, min_rx=26
    )
    cx4, cy4, _, _ = box_to_ring(ax_cov, 0.55, 0.95, 0.55, 0.95, h)
    cx5, cy5, rx5, ry5 = box_to_ring(
        ax_tails, 9.4, 10.6, 0.0, 90.0, h, pad_x=12, pad_y=14, min_rx=28
    )

    rings = [
        {
            "id": 1,
            "kind": "problem",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "bx": cx1 - rx1 - 26,
            "by": cy1 - 12,
        },
        {
            "id": 2,
            "kind": "fine",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "bx": cx2,
            "by": cy2 - ry2 - 26,
        },
        {
            "id": 3,
            "kind": "ignore",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "bx": cx3 - rx3 - 26,
            "by": cy3 + 4,
        },
        {
            "id": 4,
            "kind": "note",
            "cx": cx4,
            "cy": cy4,
            "rx": 255,
            "ry": 64,
            "r": -29,
            "bx": cx4 - 165,
            "by": cy4 - 82,
        },
        {
            "id": 5,
            "kind": "note",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "bx": cx5 - rx5 - 26,
            "by": cy5 - 28,
        },
    ]
    plt.close(fig)

    print("\n=== Stage 1.1: Exceedance reliability (simulated gallery book) ===")
    print(
        f"train_claims={len(train_claims):,} held_claims={len(held_claims):,} threshold={threshold:,.0f}"
    )
    print(
        f"forecast_min={curve.x.min():.1%} forecast_max={curve.x.max():.1%} blocks={len(curve.x)}"
    )
    print(
        f"high_plateau_cal={plateau_cal:.1%} high_plateau_claims={plateau_n:,} high_x_max={high_x.max():.1%} high_cal_max={high_cal.max():.1%}"
    )
    print(f"outside_band_claims={n_outside:,} outside_band_share={share_out:.1%}")
    print(
        f"tails_all: expected={t_all['expected']:.1f} realised={int(t_all['realised'])} se={t_all['se']:.1f}"
    )
    print(
        f"tails_d10: expected={t_d10['expected']:.1f} realised={int(t_d10['realised'])} se={t_d10['se']:.1f}"
    )
    print(
        f"coverage_50={cov_all.loc[0.5, 'realised']:.1%} coverage_90={cov_all.loc[0.9, 'realised']:.1%}"
    )
    print(
        f"quantile_50_realised={q_tab.loc[0.5, 'realised_exceedance']:.1%} "
        f"quantile_90_realised={q_tab.loc[0.9, 'realised_exceedance']:.1%}"
    )
    print_rings("exceedance_reliability.png", w, h, rings)


def build_stage1_threshold_stability(claims: pd.DataFrame, out_dir: Path) -> None:
    """Threshold stability on recounted freMTPL2 claims via plot_threshold_stability."""
    y = claims["ClaimAmount"].to_numpy(dtype=np.float64)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        stability = threshold_stability(None, y, thresholds=STABILITY_THRESHOLDS)

    fig = plot_threshold_stability(stability)
    fig.set_size_inches(11.0, 4.8)
    fig.set_dpi(150)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.14, wspace=0.22)
    ax_shape, ax_scale = fig.axes[:2]

    w, h = save_exact(fig, out_dir / "threshold_stability.png")

    t = stability.table.set_index("threshold")
    cx1, cy1, rx1, ry1 = box_to_ring(
        ax_shape, 6_500.0, 8_500.0, 0.94, 1.02, h, pad_x=18, pad_y=14, min_rx=32, min_ry=30
    )
    cx2, cy2, rx2, ry2 = box_to_ring(
        ax_shape, 19_000.0, 36_000.0, 0.72, 0.81, h, pad_x=16, pad_y=16
    )
    cx3, cy3, rx3, ry3 = box_to_ring(
        ax_scale, 19_000.0, 36_000.0, 5_500.0, 9_500.0, h, pad_x=16, pad_y=18
    )
    cx4, cy4, rx4, ry4 = box_to_ring(
        ax_scale, 40_000.0, 50_000.0, -15_000.0, 40_000.0, h, pad_x=14, pad_y=8
    )
    cx5, cy5, rx5, ry5 = box_to_ring(
        ax_shape, 6_000.0, 18_000.0, -0.02, 0.03, h, pad_x=14, pad_y=14, min_ry=26
    )

    rings = [
        {
            "id": 1,
            "kind": "problem",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "bx": cx1 + rx1 + 26,
            "by": cy1 + 8,
        },
        {
            "id": 2,
            "kind": "fine",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "bx": cx2,
            "by": cy2 - ry2 - 26,
        },
        {
            "id": 3,
            "kind": "fine",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "bx": cx3 - 10,
            "by": cy3 - ry3 - 26,
        },
        {
            "id": 4,
            "kind": "ignore",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "bx": cx4 - rx4 - 28,
            "by": cy4 - 110,
        },
        {
            "id": 5,
            "kind": "note",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "bx": cx5,
            "by": cy5 - ry5 - 26,
        },
    ]
    plt.close(fig)

    print("\n=== Stage 1.2: Threshold stability (freMTPL2 recounted claims) ===")
    print(f"n_claims={len(y):,} candidates={len(t)} walls={stability.shape_walls}")
    cols = [
        "n_above",
        "shape",
        "shape_lower",
        "shape_upper",
        "modified_scale",
        "modified_scale_lower",
        "modified_scale_upper",
        "converged",
        "wall",
    ]
    print(t[cols].to_string())
    for u in (2_000.0, 7_500.0, 20_000.0, 35_000.0, 50_000.0):
        row = t.loc[u]
        print(
            f"u={u:,.0f}: n_above={int(row['n_above']):,} shape={row['shape']:.3f} "
            f"[{row['shape_lower']:.3f}, {row['shape_upper']:.3f}] "
            f"mod_scale={row['modified_scale']:,.0f} wall={row['wall']}"
        )
    print_rings("threshold_stability.png", w, h, rings)


STATED_RETURN_PERIODS = (1.0, 10.0, 100.0)


def return_level_grid(
    n_year: int,
    q: float,
    *,
    n_points: int = 120,
    stated: tuple[float, ...] = STATED_RETURN_PERIODS,
) -> np.ndarray:
    """Return a sorted return-period grid containing every stated period exactly."""
    t_min = 1.0 / (n_year * q) * 1.001
    t_max = max(100.0, *stated)
    base = np.geomspace(t_min, t_max, n_points)
    return np.unique(np.concatenate([base, np.asarray(stated, dtype=np.float64)]))


def evaluate_return_levels(
    splice: Splice,
    row: pd.DataFrame,
    n_year: int,
    q: float,
    periods: np.ndarray,
    *,
    n_draws: int = 2000,
    level: float = 0.9,
    seed: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate fitted return levels and tail posterior bands at exact return periods."""
    periods_arr = np.asarray(periods, dtype=np.float64)
    threshold = float(splice.threshold)
    fitted = splice.predict_quantile(
        pd.concat([row] * len(periods_arr), ignore_index=True),
        1.0 - 1.0 / (periods_arr * n_year),
    )
    p_tail = 1.0 - 1.0 / (periods_arr * n_year * q)
    bands = [
        splice.tail_.posterior_bounds(
            row, ("quantile", float(p)), n_draws=n_draws, level=level, seed=seed
        ).iloc[0]
        for p in p_tail
    ]
    lower = threshold + np.array([b["lower"] for b in bands], dtype=np.float64)
    upper = threshold + np.array([b["upper"] for b in bands], dtype=np.float64)
    return np.asarray(fitted, dtype=np.float64), lower, upper


def build_stage1_return_levels(claims: pd.DataFrame, out_dir: Path) -> None:
    """Return-level plot on recounted freMTPL2 claims via Splice.predict_quantile + posterior_bounds."""
    y = claims["ClaimAmount"].to_numpy(dtype=np.float64)
    X = claims[["DrivAge"]]
    n_year = len(y)

    splice = Splice(LogNormalLS(), threshold=CHOSEN_THRESHOLD).fit(X, y)
    row = X.iloc[:1]
    q = float(splice.predict_survival(row, CHOSEN_THRESHOLD)[0])
    tail_params = splice.tail_.predict_parameters(row).iloc[0]

    T = return_level_grid(n_year, q)
    level, lower, upper = evaluate_return_levels(splice, row, n_year, q, T)
    stated_T = np.asarray(STATED_RETURN_PERIODS, dtype=np.float64)
    stated_level, stated_lower, stated_upper = evaluate_return_levels(
        splice, row, n_year, q, stated_T
    )

    big = np.sort(y[y > CHOSEN_THRESHOLD])[::-1]
    k = np.arange(1, len(big) + 1)
    t_emp = (n_year + 1.0) / k / n_year

    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=150)
        ax.fill_between(
            T, lower, upper, color="#2E5AAC", alpha=0.18, lw=0, label="90% tail posterior band"
        )
        ax.plot(T, level, color="#2E5AAC", lw=2.3, label="fitted return level")
        ax.plot(
            t_emp,
            big,
            "o",
            ms=4.0,
            mfc="white",
            mec="#15171C",
            mew=0.9,
            label="observed claims > 20,000",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.0 / 365.25, 100.0)
        ax.set_ylim(18_000.0, upper.max() * 1.4)
        ticks = {
            1.0 / 365.25: "1 day",
            1.0 / 52.0: "1 week",
            1.0 / 12.0: "1 month",
            1.0: "1 year",
            10.0: "10 years",
            100.0: "100 years",
        }
        ax.set_xticks(list(ticks))
        ax.set_xticklabels(list(ticks.values()))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        yt = [
            20_000,
            50_000,
            100_000,
            500_000,
            1_000_000,
            5_000_000,
            10_000_000,
            50_000_000,
            100_000_000,
        ]
        yt = [v for v in yt if v <= ax.get_ylim()[1]]
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{v / 1e6:g}m" if v >= 1e6 else f"{v / 1000:g}k" for v in yt])
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("Return period (book-years, log scale)")
        ax.set_ylabel("Claim amount (log scale)")
        ax.set_title(
            f"freMTPL2: return levels above 20,000 ({n_year:,} claims per book-year, {len(big)} above 20,000)"
        )
        ax.legend(loc="upper left", frameon=False)
        fig.subplots_adjust(left=0.10, right=0.945, top=0.90, bottom=0.13)

        w, h = save_exact(fig, out_dir / "return_levels.png")

        cx1, cy1, rx1, ry1 = box_to_ring(
            ax, 1.0 / 60.0, 1.0 / 10.0, 75_000.0, 320_000.0, h, pad_x=14, pad_y=12
        )
        cx2, cy2, rx2, ry2 = box_to_ring(
            ax, 6.0, 15.0, float(stated_lower[1]), float(stated_upper[1]), h, pad_x=12, pad_y=12
        )
        cx3, cy3, rx3, ry3 = box_to_ring(
            ax,
            float(t_emp[0]) * 0.72,
            float(t_emp[0]) * 1.4,
            float(big[0]) * 0.75,
            float(big[0]) * 1.35,
            h,
            pad_x=10,
            pad_y=10,
            min_rx=28,
            min_ry=28,
        )
        cx4, cy4, rx4, ry4 = box_to_ring(
            ax, 45.0, 92.0, float(stated_lower[2]), float(stated_upper[2]), h, pad_x=12, pad_y=10
        )
        cx5, cy5, rx5, ry5 = box_to_ring(
            ax, float(T[0]) * 0.8, 1.0 / 100.0, 19_000.0, 42_000.0, h, pad_x=14, pad_y=12, min_rx=30
        )

        rings = [
            {
                "id": 1,
                "kind": "fine",
                "cx": cx1,
                "cy": cy1,
                "rx": rx1,
                "ry": ry1,
                "r": -28,
                "bx": cx1 - rx1 - 22,
                "by": cy1 - 36,
            },
            {
                "id": 2,
                "kind": "note",
                "cx": cx2,
                "cy": cy2,
                "rx": rx2,
                "ry": ry2,
                "bx": cx2 - rx2 - 24,
                "by": cy2 - 34,
            },
            {
                "id": 3,
                "kind": "ignore",
                "cx": cx3,
                "cy": cy3,
                "rx": rx3,
                "ry": ry3,
                "bx": cx3 - rx3 - 26,
                "by": cy3 - 10,
            },
            {
                "id": 4,
                "kind": "note",
                "cx": cx4,
                "cy": cy4,
                "rx": rx4,
                "ry": ry4,
                "bx": cx4 - rx4 - 28,
                "by": cy4 + 42,
            },
            {
                "id": 5,
                "kind": "note",
                "cx": cx5,
                "cy": cy5,
                "rx": rx5,
                "ry": ry5,
                "bx": cx5 + rx5 + 28,
                "by": cy5 + 12,
            },
        ]
        plt.close(fig)

    print("\n=== Stage 1.3: Return levels (freMTPL2 recounted claims, Splice u=20,000) ===")
    print(
        f"n_year={n_year:,} n_above={len(big)} q={q:.5f} per_week={n_year * q / 52.0:.1f} "
        f"tail_scale={tail_params['scale']:,.0f} tail_shape={tail_params['shape']:.3f}"
    )
    print(
        f"largest_claims: 1st={big[0]:,.0f} ({big[0] / 1e6:.2f}m), 2nd={big[1]:,.0f} ({big[1] / 1e6:.2f}m)"
    )
    for idx, t_val in enumerate(STATED_RETURN_PERIODS):
        ratio = float(stated_upper[idx] / stated_lower[idx])
        print(
            f"T={int(t_val)}y ({t_val:.2f}y): level={stated_level[idx]:,.2f} ({stated_level[idx] / 1e6:.2f}m) "
            f"band=[{stated_lower[idx]:,.0f}, {stated_upper[idx]:,.0f}] "
            f"([{stated_lower[idx] / 1e6:.2f}m, {stated_upper[idx] / 1e6:.2f}m]) span_ratio={ratio:.0f}x"
        )
    print_rings("return_levels.png", w, h, rings)


def fit_fremtpl2_severity(train: pd.DataFrame) -> SuperLSS:
    """Shared freMTPL2 LogNormalLS severity fit for centile fan and posterior curves."""
    fam = LogNormalLS()
    return SuperLSS(
        fam,
        fam.mean(s("DrivAge", kind="cr", k=8), s("BonusMalus", kind="cr", k=8)),
        fam.scale(s("DrivAge", kind="cr", k=8)),
    ).fit_reml(
        train[["DrivAge", "BonusMalus"]],
        train["ClaimAmount"].to_numpy(dtype=np.float64),
        outer="efs+newton",
    )


def build_stage1_centile_fan(model: SuperLSS, n_train: int, out_dir: Path) -> None:
    """Centile fan on recounted freMTPL2 claims via SuperLSS.risk_curves + plot_risk_curves."""
    levels = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    rc = model.risk_curves(
        {"DrivAge": 45.0, "BonusMalus": 50.0},
        "DrivAge",
        quantiles=levels,
        n_points=120,
        level=0.9,
        n_draws=2000,
        seed=7,
    )

    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=150)
    plot_risk_curves(rc, ax=ax)
    ax.set_yscale("log")
    ax.set_ylim(115.0, 12_000.0)
    ax.set_yticks([200, 500, 1_000, 2_000, 5_000, 10_000])
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
    )
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Predicted claim size (log scale)")
    ax.legend(loc="upper left", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.91, bottom=0.12)

    w, h = save_exact(fig, out_dir / "centile_fan.png")

    x = rc.x
    i20 = int(np.argmin(np.abs(x - 20.0)))
    i45 = int(np.argmin(np.abs(x - 45.0)))
    i80 = int(np.argmin(np.abs(x - 80.0)))
    i90 = len(x) - 1

    # Indices: 0=q0.1, 1=q0.25, 2=q0.5, 3=q0.75, 4=q0.9, 5=q0.95
    cx1, cy1, rx1, ry1 = box_to_ring(ax, 18.0, 26.0, 150.0, 5_800.0, h, pad_x=14, pad_y=12)
    cx2, cy2, rx2, ry2 = box_to_ring(ax, 40.0, 62.0, 750.0, 1_050.0, h, pad_x=14, pad_y=14)
    cx3, cy3, rx3, ry3 = box_to_ring(ax, 76.0, 82.0, 260.0, 6_100.0, h, pad_x=14, pad_y=12)
    cx4, cy4, rx4, ry4 = box_to_ring(ax, 84.5, 90.0, 3_600.0, 6_100.0, h, pad_x=12, pad_y=12)
    cx5, cy5, rx5, ry5 = box_to_ring(ax, 44.0, 64.0, 4_800.0, 6_100.0, h, pad_x=14, pad_y=12)

    rings = [
        {
            "id": 1,
            "kind": "note",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "bx": cx1 + rx1 + 26,
            "by": cy1 - 65,
        },
        {
            "id": 2,
            "kind": "fine",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "bx": cx2,
            "by": cy2 + ry2 + 26,
        },
        {
            "id": 3,
            "kind": "note",
            "cx": cx3,
            "cy": cy3,
            "rx": rx3,
            "ry": ry3,
            "bx": cx3 - rx3 - 26,
            "by": cy3 + 48,
        },
        {
            "id": 4,
            "kind": "ignore",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "bx": cx4 + 12,
            "by": cy4 - ry4 - 28,
        },
        {
            "id": 5,
            "kind": "fine",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "bx": cx5,
            "by": cy5 - ry5 - 26,
        },
    ]
    plt.close(fig)

    print("\n=== Stage 1.4: Centile fan (freMTPL2 recounted claims, LogNormalLS) ===")
    print(f"n_train={n_train:,} reference=(DrivAge=45, BonusMalus=50) level=90% n_draws=2,000")
    for name, idx in (("age20", i20), ("age45", i45), ("age80", i80), ("age90", i90)):
        q10 = float(rc.values[0][idx])
        q50 = float(rc.values[2][idx])
        q95 = float(rc.values[5][idx])
        q95_lo = float(rc.lower[5][idx])
        q95_hi = float(rc.upper[5][idx])
        print(
            f"{name} (x={x[idx]:.1f}): q10={q10:,.0f} q50={q50:,.0f} "
            f"q95={q95:,.0f} [{q95_lo:,.0f}, {q95_hi:,.0f}] "
            f"q95/q50={q95 / q50:.1f}x q95/q10={q95 / q10:.0f}x band_width={q95_hi - q95_lo:,.0f}"
        )
    print_rings("centile_fan.png", w, h, rings)


def summarize_contrast(draws: np.ndarray, i_lo: int, i_hi: int) -> dict[str, float]:
    """Summarize within-draw endpoint differences ``draws[:, i_hi] - draws[:, i_lo]``."""
    diff = draws[:, i_hi] - draws[:, i_lo]
    q05, q95 = np.quantile(diff, [0.05, 0.95])
    return {
        "share_rise": float(np.mean(diff > 0.0)),
        "share_drop": float(np.mean(diff < 0.0)),
        "q05": float(q05),
        "q95": float(q95),
    }


def build_stage1_posterior_curves(model: SuperLSS, n_train: int, out_dir: Path) -> None:
    """Posterior curves on recounted freMTPL2 claims via SuperLSS.posterior_bounds(return_draws=True)."""
    ages = np.linspace(18.0, 90.0, 145)
    grid = pd.DataFrame({"DrivAge": ages, "BonusMalus": np.full_like(ages, 50.0)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame, draws = model.posterior_bounds(
            grid,
            ("quantile", 0.95),
            n_draws=4000,
            level=0.9,
            return_draws=True,
            seed=11,
            covariance="corrected",
        )

    est = frame["estimate"].to_numpy(dtype=np.float64)
    i28 = int(np.argmin(np.abs(ages - 28.0)))
    i47 = int(np.argmin(np.abs(ages - 47.0)))
    i61 = int(np.argmin(np.abs(ages - 61.0)))
    i78 = int(np.argmin(np.abs(ages - 78.0)))
    i90 = len(ages) - 1

    c_28_47 = summarize_contrast(draws, i28, i47)
    c_47_61 = summarize_contrast(draws, i47, i61)
    c_61_78 = summarize_contrast(draws, i61, i78)
    c_78_90 = summarize_contrast(draws, i78, i90)

    with plt.style.context(str(ROOT / "docs" / "_static" / "superglm.mplstyle")):
        fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=150)
        for curve in draws[:80]:
            ax.plot(ages, curve, color="#2E5AAC", lw=0.75, alpha=0.22, zorder=2)
        ax.plot(ages, est, color="#15171C", lw=2.5, zorder=4, label="fitted 95th percentile")
        ax.set_xlim(18.0, 90.0)
        ax.set_ylim(3_500.0, 7_600.0)
        ax.set_xlabel("Driver age")
        ax.set_ylabel("Predicted 95th percentile claim size")
        ax.set_title(
            f"freMTPL2: 80 plausible curves for the 95th percentile claim size ({n_train:,} claims)"
        )
        ax.legend(loc="upper left", frameon=False)
        fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.13)

        w, h = save_exact(fig, out_dir / "posterior_curves.png")

        cx1, cy1, rx1, ry1 = box_to_ring(ax, 47.5, 61.0, 5_150.0, 5_800.0, h, pad_x=12, pad_y=12)
        cx2, cy2, rx2, ry2 = box_to_ring(ax, 29.0, 45.0, 5_000.0, 5_550.0, h, pad_x=12, pad_y=12)
        cx3, cy3, rx3, ry3 = box_to_ring(ax, 84.5, 90.0, 4_450.0, 7_350.0, h, pad_x=12, pad_y=8)
        cx4, cy4, rx4, ry4 = box_to_ring(ax, 18.0, 24.0, 4_500.0, 5_850.0, h, pad_x=14, pad_y=10)
        cx5, cy5, rx5, ry5 = box_to_ring(ax, 65.0, 78.5, 5_050.0, 6_000.0, h, pad_x=12, pad_y=12)

        rings = [
            {
                "id": 1,
                "kind": "fine",
                "cx": cx1,
                "cy": cy1,
                "rx": rx1,
                "ry": ry1,
                "bx": cx1,
                "by": cy1 + ry1 + 26,
            },
            {
                "id": 2,
                "kind": "fine",
                "cx": cx2,
                "cy": cy2,
                "rx": rx2,
                "ry": ry2,
                "bx": cx2,
                "by": cy2 - ry2 - 26,
            },
            {
                "id": 3,
                "kind": "ignore",
                "cx": cx3,
                "cy": cy3,
                "rx": rx3,
                "ry": ry3,
                "bx": cx3 - rx3 - 30,
                "by": cy3 + 120,
            },
            {
                "id": 4,
                "kind": "note",
                "cx": cx4,
                "cy": cy4,
                "rx": rx4,
                "ry": ry4,
                "bx": cx4 + rx4 + 26,
                "by": cy4 - 55,
            },
            {
                "id": 5,
                "kind": "note",
                "cx": cx5,
                "cy": cy5,
                "rx": rx5,
                "ry": ry5,
                "bx": cx5,
                "by": cy5 - ry5 - 26,
            },
        ]
        plt.close(fig)

    print("\n=== Stage 1.5: Posterior curves (freMTPL2 recounted claims, 95th percentile) ===")
    print(
        f"n_train={n_train:,} n_draws=4,000 shown=80 smoothing_certified={model.smoothing_certified_} "
        f"warnings={len(caught)}"
    )
    for witem in caught:
        print(f"  warning: {witem.category.__name__}: {witem.message}")
    for tag, idx in (
        ("age28", i28),
        ("age47", i47),
        ("age61", i61),
        ("age78", i78),
        ("age90", i90),
    ):
        row_s = frame.iloc[idx]
        d_min, d_max = float(draws[:80, idx].min()), float(draws[:80, idx].max())
        print(
            f"{tag} (age={ages[idx]:.0f}): est={row_s['estimate']:,.0f} "
            f"band90=[{row_s['lower']:,.0f}, {row_s['upper']:,.0f}] "
            f"shown80=[{d_min:,.0f}, {d_max:,.0f}]"
        )
    print(
        f"contrast(47 - 28): P(rise)={c_28_47['share_rise']:.1%} "
        f"ci90=[{c_28_47['q05']:+,.0f}, {c_28_47['q95']:+,.0f}]"
    )
    print(
        f"contrast(61 - 47): P(rise)={c_47_61['share_rise']:.1%} "
        f"ci90=[{c_47_61['q05']:+,.0f}, {c_47_61['q95']:+,.0f}]"
    )
    print(
        f"contrast(78 - 61): P(rise)={c_61_78['share_rise']:.1%} "
        f"ci90=[{c_61_78['q05']:+,.0f}, {c_61_78['q95']:+,.0f}]"
    )
    print(
        f"contrast(90 - 78): P(rise)={c_78_90['share_rise']:.1%} "
        f"P(drop)={c_78_90['share_drop']:.1%} "
        f"ci90=[{c_78_90['q05']:+,.0f}, {c_78_90['q95']:+,.0f}]"
    )
    print_rings("posterior_curves.png", w, h, rings)


def run_stage1(data_dir: Path, out_dir: Path) -> None:
    freq, claims = load_fremtpl2_claims(data_dir)
    train = claims.loc[claims["is_train"]].reset_index(drop=True)
    y = claims["ClaimAmount"].to_numpy(dtype=np.float64)

    print("=== freMTPL2 recounted data ===")
    print(f"policies={len(freq):,} claims={len(claims):,} train_claims={len(train):,}")
    print(
        f"amounts: min={y.min():.2f} median={np.median(y):,.2f} "
        f"mean={y.mean():,.2f} max={y.max():,.2f}"
    )

    build_stage1_exceedance_reliability(out_dir)
    build_stage1_threshold_stability(claims, out_dir)
    build_stage1_return_levels(claims, out_dir)
    sev_model = fit_fremtpl2_severity(train)
    build_stage1_centile_fan(sev_model, len(train), out_dir)
    build_stage1_posterior_curves(sev_model, len(train), out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="directory containing freMTPL2sev.parquet and freMTPL2freq.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=IMAGES,
        help="directory where PNG figures are written",
    )
    parser.add_argument(
        "--stage",
        choices=("1", "all"),
        default="all",
        help="which stage's figures to build",
    )
    args = parser.parse_args(argv)

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    if args.stage in ("1", "all"):
        run_stage1(args.data_dir, args.out_dir)

    print("\nWrote:", sorted(p.name for p in args.out_dir.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
