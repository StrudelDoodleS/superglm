"""Build the figures, quoted numbers and ring positions for the "Read the tail checks" guide.

Simulated rows only, so the truth is known: 30,000 rows of a positive amount with three inputs
(age, group, region). A row is above 10,000 with a chance that rises for the young and for later
groups; above it the excess is generalized Pareto with shape 0.30 and a scale that moves with
group and age; below it the amount is gamma, cut at 10,000. The same splice is fitted twice,
``method="split"`` and ``method="layer"``, on 24,000 rows. The threshold checks read those rows;
the model checks read the other 6,000, as rows held out from the fit.

Follows ``docs/scripts/model_checks_figures.py``, whose ring helpers it reuses: every figure is
saved to ``docs/images/model-checks/`` and every number and ring position the page may quote is
printed to stdout, recorded in ``tests/fixtures/tail_checks_output.txt``::

    uv run python docs/scripts/tail_checks_figures.py > tests/fixtures/tail_checks_output.txt
"""

from __future__ import annotations

import argparse
import logging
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

ROOT = Path(__file__).resolve().parent.parents[1]
for entry in (ROOT, Path(__file__).resolve().parent):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import model_checks_figures as base  # noqa: E402

import superglm as sg  # noqa: E402

U = 10_000.0
SEED = 20261204
N_ROWS = 30_000
GROUPS = ["A", "B", "C", "D", "E", "F"]
REGIONS = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]
BLUE, BLUE_FILL = "#3b6ea8", "#d6e4f3"
ORANGE, ORANGE_FILL = "#f08c00", "#fde3bd"
INK, MUTED, GREY_FILL = "#1f2328", "#57606a", "#eef0f2"


def simulated_rows() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """The training and held-out rows: 24,000 and 6,000 of the 30,000 simulated."""
    rng = np.random.default_rng(SEED)
    age = rng.integers(18, 86, N_ROWS).astype(np.float64)
    group = rng.choice(6, N_ROWS, p=[0.22, 0.24, 0.2, 0.15, 0.11, 0.08])
    region = rng.choice(8, N_ROWS, p=[0.25, 0.18, 0.14, 0.12, 0.1, 0.09, 0.07, 0.05])
    logit_q = (
        special.logit(0.035)
        + np.array([-0.5, -0.3, 0.0, 0.25, 0.5, 0.85])[group]
        + 0.7 * np.exp(-(age - 18) / 8.0)
        + np.array([-0.2, -0.1, 0.0, 0.0, 0.05, 0.1, 0.2, 0.3])[region]
    )
    above = rng.uniform(size=N_ROWS) < special.expit(logit_q)
    tail_scale = np.exp(
        np.log(7_000.0)
        + np.array([-0.3, -0.15, 0.0, 0.1, 0.25, 0.45])[group]
        + 0.35 * ((age - 50) / 35.0) ** 2
    )
    excess = stats.genpareto.rvs(0.30, scale=tail_scale, random_state=rng)
    body_mean = np.exp(
        np.log(1_800.0)
        + np.array([-0.15, -0.05, 0.0, 0.1, 0.2, 0.3])[group]
        + 0.4 * np.exp(-(age - 18) / 10.0)
        + 0.15 * ((age - 50) / 35.0) ** 2
    )
    body_shape = 1.0 / np.array([0.7, 0.75, 0.8, 0.9, 1.0, 1.1])[group] ** 2
    law = stats.gamma(body_shape, scale=body_mean / body_shape)
    body = law.ppf(rng.uniform(size=N_ROWS) * law.cdf(U))
    y = np.where(above, U + excess, body)
    X = pd.DataFrame(
        {
            "age": age,
            "group": pd.Categorical(np.asarray(GROUPS)[group], categories=GROUPS),
            "region": pd.Categorical(np.asarray(REGIONS)[region], categories=REGIONS),
        }
    )
    order = np.random.default_rng(7).permutation(N_ROWS)
    train, held = np.sort(order[: int(0.8 * N_ROWS)]), np.sort(order[int(0.8 * N_ROWS) :])
    return (
        X.iloc[train].reset_index(drop=True),
        y[train],
        X.iloc[held].reset_index(drop=True),
        y[held],
    )


def fit_splice(method: str, X: pd.DataFrame, y: np.ndarray) -> sg.Splice:
    """A gamma body with Mean by age and group and CV by group, a tail whose scale moves with
    age and group, and in the split method a chance above by age, group and region."""
    family = sg.GammaLS()
    terms = [sg.s("age", kind="cr", k=8), sg.cat("group")]
    extra: dict[str, Any] = {}
    if method == "split":
        extra["exceedance_terms"] = [*terms, sg.cat("region")]
    splice = sg.Splice(
        family, family.scale(sg.cat("group")), threshold=U, terms=terms, method=method, **extra
    )
    return splice.fit_reml(X, y)


def _ring(
    ring_id: int,
    kind: str,
    ax: plt.Axes,
    box: tuple[float, float, float, float],
    height: int,
    side: str,
    **pads: float,
) -> dict[str, Any]:
    """A ring around a data box on ``ax``, its numbered badge on ``side`` of it."""
    cx, cy, rx, ry = base.box_to_ring(ax, *box, height, **pads)
    dx, dy = {
        "above": (0, -ry - 22),
        "below": (0, ry + 22),
        "left": (-rx - 24, 0),
        "right": (rx + 24, 0),
    }[side]
    return {
        "id": ring_id,
        "kind": kind,
        "cx": cx,
        "cy": cy,
        "rx": rx,
        "ry": ry,
        "r": 0,
        "bx": cx + dx,
        "by": cy + dy,
    }


def _thousands(ax: plt.Axes, axis: str = "x") -> None:
    form = mticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if abs(v) >= 1000 else f"{v:g}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(form)


# =============================================================================
# 1. Mean excess: the data against each splice's own
# =============================================================================


def build_mean_excess(models: dict[str, sg.Splice], X, y, out_dir: Path) -> None:
    results = {m: sg.splice_mean_excess(model, X, y) for m, model in models.items()}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=150, sharey=True)
    for ax, (method, result) in zip(axes, results.items(), strict=True):
        band = result.table
        t, me = band["threshold"].to_numpy(), band["mean_excess"].to_numpy()
        if result.figure.shaded_from is not None:
            ax.axvspan(result.figure.shaded_from, t.max() * 1.03, color=GREY_FILL, lw=0)
        ax.fill_between(t, band["band_lower"], band["band_upper"], color=BLUE_FILL, lw=0)
        ax.plot(t, band["splice"], color=BLUE, lw=1.8, label="the splice's mean excess")
        line = result.figure.line
        ax.plot(line.x, line.y, color=MUTED, lw=1.2, ls=(0, (5, 3)), label="straight tail above u")
        out = band["outside"].to_numpy()
        ax.scatter(t[~out], me[~out], s=12, color=INK, zorder=3, label="the data")
        ax.scatter(t[out], me[out], s=16, color=ORANGE, zorder=4)
        ax.axvline(U, color=MUTED, lw=0.9, ls=(0, (2, 3)))
        ax.set_title(
            f"{method.capitalize()}: {result.outside} of {len(t)} thresholds outside",
            loc="left",
            fontsize=10.5,
        )
        ax.set_xlabel("Threshold")
        ax.set_xlim(0, t.max() * 1.03)
        _thousands(ax)
    _thousands(axes[0], "y")
    axes[0].set_ylabel("Mean excess above the threshold")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.12, wspace=0.06)
    path = out_dir / "tail-checks-mean-excess.png"
    width, height = base.save_exact(fig, path)

    # Each fit reads its own thresholds, drawn from its own law.
    split, layer = results["split"], results["layer"]
    t, me = split.table["threshold"].to_numpy(), split.table["mean_excess"].to_numpy()
    t_layer, me_layer = layer.table["threshold"].to_numpy(), layer.table["mean_excess"].to_numpy()
    out = layer.table["outside"].to_numpy()
    line = split.figure.line
    slope = line.shape / (1.0 - line.shape)
    straight = (line.scale + line.shape * (t - U)) / (1.0 - line.shape)
    curve = split.table["splice"].to_numpy()
    near = (t > U) & (t <= 30_000)
    apart = (t >= 35_000) & (t < split.figure.shaded_from)
    sparse = t >= split.figure.shaded_from
    rings = [
        _ring(
            1,
            "fine",
            axes[0],
            (U, t[near].max(), me[near].min(), me[near].max()),
            height,
            "below",
            pad_x=10,
            pad_y=10,
        ),
        _ring(
            2,
            "problem",
            axes[1],
            (t_layer[out].min(), t_layer[out].max(), me_layer[out].min(), me_layer[out].max()),
            height,
            "right",
            pad_x=10,
            pad_y=12,
        ),
        _ring(
            3,
            "note",
            axes[0],
            (t[apart].min(), t[apart].max(), curve[apart].min(), straight[apart].max()),
            height,
            "above",
            pad_x=8,
            pad_y=8,
        ),
        _ring(
            4,
            "ignore",
            axes[0],
            (t[sparse].min(), t.max(), me[sparse].min(), me[sparse].max()),
            height,
            "below",
            pad_x=8,
            pad_y=12,
        ),
    ]
    print("\n=== 1. Mean excess (training rows) ===")
    print(f"training_rows={len(y):,} above_u={int((y > U).sum())}")
    for method, result in results.items():
        band = result.table
        out = band["outside"].to_numpy()
        span = (
            f"{band['threshold'][out].min():,.0f} to {band['threshold'][out].max():,.0f}"
            if out.any()
            else "none"
        )
        print(
            f"{method}: thresholds={len(band)} from {band['threshold'].min():,.0f} to "
            f"{band['threshold'].max():,.0f} shaded_from="
            f"{'none' if result.figure.shaded_from is None else f'{result.figure.shaded_from:,.0f}'}"
        )
        print(
            f"{method}: outside={result.outside} of {len(band)} band_points={result.band_points} "
            f"redraws={result.redraws} band_scale={result.band_scale:.3f} outside_span={span}"
        )
        print(
            f"{method}: splice_mean_excess_at_u={band['splice'][np.argmin(np.abs(band['threshold'] - U))]:,.0f}"
        )
    print(
        f"data_mean_excess_first_above_u={me[t > U][0]:,.0f} at {t[t > U][0]:,.0f}; "
        f"tail_line shape={line.shape:.3f} slope={slope:.2f} "
        f"shaded_from={split.figure.shaded_from:,.0f}"
    )
    base.print_rings(path.name, width, height, rings)


# =============================================================================
# 2. Tail Q-Q: the values above u on their own tail's scale
# =============================================================================


def build_tail_qq(split: sg.Splice, X, y, out_dir: Path) -> None:
    result = sg.tail_qq(split, X, y, parameter_uncertainty=True, max_points=10_000)
    x, e = result.theoretical, result.observed
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    ax.fill_between(x, result.band_lower, result.band_upper, color=BLUE_FILL, lw=0)
    top = max(float(e.max()), float(x.max())) * 1.05
    ax.plot([0, top], [0, top], color=MUTED, lw=1.0, ls=(0, (4, 3)))
    inside = ~result.shown_outside
    ax.scatter(x[inside], e[inside], s=10, color=INK, zorder=3)
    ax.scatter(x[~inside], e[~inside], s=14, color=ORANGE, zorder=4)
    ax.set_xlim(0, x.max() * 1.05)
    ax.set_ylim(0, top)
    ax.set_xlabel("Standard exponential quantile")
    ax.set_ylabel("Value above u on its own tail's scale, -log(S(y) / S(u))")
    ax.set_title(
        f"Tail Q-Q: {result.outside} of {result.n} values above 10,000 outside; held-out rows",
        loc="left",
        fontsize=10.5,
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.93, bottom=0.11)
    path = out_dir / "tail-checks-tail-qq.png"
    width, height = base.save_exact(fig, path)

    n = result.n
    mid = np.flatnonzero((x >= 1.0) & (x <= 2.4))
    low = slice(0, n // 10)
    high = slice(n - 6, n)
    rings = [
        _ring(
            1,
            "fine",
            ax,
            (x[mid[0]], x[mid[-1]], e[mid].min(), e[mid].max()),
            height,
            "below",
            pad_x=10,
            pad_y=10,
        ),
        _ring(
            2,
            "note",
            ax,
            (x[low][0], x[low][-1], result.band_lower[low].min(), result.band_upper[low].max()),
            height,
            "above",
            pad_x=8,
            pad_y=8,
        ),
        _ring(
            3,
            "note",
            ax,
            (x[n - 20], x[n - 7], result.band_lower[n - 20], result.band_upper[n - 7]),
            height,
            "left",
            pad_x=8,
            pad_y=8,
        ),
        _ring(
            4,
            "ignore",
            ax,
            (x[high][0], x[high][-1], e[high].min(), e[high].max()),
            height,
            "below",
            pad_x=10,
            pad_y=12,
        ),
    ]
    print("\n=== 2. Tail Q-Q (held-out rows, split fit) ===")
    print(
        f"held_out_rows={len(y):,} above_u={n} outside={result.outside} "
        f"level_source={result.level_source} n_draws={result.n_draws} "
        f"local_level={result.local_level:.5f}"
    )
    known = sg.equal_local_levels_band(n, alpha=0.05).local_level
    print(f"known_parameter_local_level={known:.5f}")
    print(
        f"largest_value={e[-1]:.2f} at exponential quantile {x[-1]:.2f}; "
        f"band_at_largest={result.band_lower[-1]:.2f} to {result.band_upper[-1]:.2f}"
    )
    base.print_rings(path.name, width, height, rings)


# =============================================================================
# 3. Chance above: observed share against predicted chance, by steps
# =============================================================================


def build_chance_above(models: dict[str, sg.Splice], X, y, out_dir: Path) -> None:
    results = {
        m: sg.chance_above(model, X, y, parameter_uncertainty=True) for m, model in models.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), dpi=150, sharey=True)
    floor = 1e-4  # a band edge at or below 0 is drawn at the axis floor of the log scale
    for ax, (method, result) in zip(axes, results.items(), strict=True):
        steps = result.steps
        p, o = steps["predicted"].to_numpy(), steps["observed"].to_numpy()
        lo = np.maximum(steps["band_lower"].to_numpy(), floor)
        hi = steps["band_upper"].to_numpy()
        ax.plot([floor, 0.3], [floor, 0.3], color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.vlines(p, lo, hi, color=BLUE, lw=5, alpha=0.35)
        out = steps["outside"].to_numpy()
        ax.scatter(p[~out], o[~out], s=22, color=INK, zorder=3)
        ax.scatter(p[out], o[out], s=26, color=ORANGE, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(2e-4, 0.3)
        ax.set_ylim(floor, 0.3)
        ax.set_xlabel("Predicted chance above 10,000 (step mean)")
        source = "exceedance model" if method == "split" else "from the body"
        ax.set_title(
            f"{method.capitalize()} ({source}): {result.outside} of {len(steps)} steps outside",
            loc="left",
            fontsize=10.5,
        )
        percent = mticker.FuncFormatter(lambda v, _: f"{100 * v:g}%")
        ax.xaxis.set_major_formatter(percent)
        ax.yaxis.set_major_formatter(percent)
    axes[0].set_ylabel("Observed share above 10,000")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.12, wspace=0.06)
    path = out_dir / "tail-checks-chance-above.png"
    width, height = base.save_exact(fig, path)

    split, layer = results["split"].steps, results["layer"].steps
    lay_out = layer["outside"].to_numpy()
    floored = layer["band_lower"].to_numpy() <= floor
    rings = [
        _ring(
            1,
            "fine",
            axes[0],
            (
                split["predicted"].min(),
                split["predicted"].max(),
                split["observed"].min(),
                split["observed"].max(),
            ),
            height,
            "above",
            pad_x=12,
            pad_y=12,
        ),
        _ring(
            2,
            "problem",
            axes[1],
            (
                layer["predicted"][lay_out].min(),
                layer["predicted"][lay_out].max(),
                layer["observed"][lay_out].min(),
                layer["observed"][lay_out].max(),
            ),
            height,
            "above",
            pad_x=12,
            pad_y=12,
        ),
        _ring(
            3,
            "note",
            axes[1],
            (
                layer["predicted"][~lay_out].min(),
                layer["predicted"][~lay_out].max(),
                layer["band_lower"][~lay_out].min(),
                layer["band_upper"][~lay_out].max(),
            ),
            height,
            "below",
            pad_x=10,
            pad_y=10,
        ),
        _ring(
            4,
            "note",
            axes[1],
            (
                layer["predicted"][floored].min(),
                layer["predicted"][floored].max(),
                floor,
                2.5 * floor,
            ),
            height,
            "right",
            pad_x=10,
            pad_y=6,
        ),
    ]
    print("\n=== 3. Chance above 10,000 (held-out rows) ===")
    for method, result in results.items():
        steps = result.steps
        print(
            f"{method}: source={result.source} outside={result.outside} of {len(steps)} "
            f"band_source={result.band_source} observed_share={100 * result.observed_share:.2f}% "
            f"predicted_share={100 * result.predicted_share:.2f}% n_above={result.n_above}"
        )
        print(
            f"{method}: lowest_step predicted={100 * steps['predicted'].iloc[0]:.2f}% "
            f"observed={100 * steps['observed'].iloc[0]:.2f}%; highest_step "
            f"predicted={100 * steps['predicted'].iloc[-1]:.2f}% "
            f"observed={100 * steps['observed'].iloc[-1]:.2f}%"
        )
    base.print_rings(path.name, width, height, rings)


# =============================================================================
# 4. Shape likelihood: how far the data let the tail shape move
# =============================================================================


def build_shape_likelihood(split: sg.Splice, X, y, out_dir: Path) -> None:
    result = sg.shape_likelihood(y, U)
    fitted = sg.threshold_stability(X, y, [U], tail=split).table.iloc[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=150)
    xi, sigma = result.surface_shape, result.surface_scale
    cuts = [cut for _, cut in result.contours]
    left.contourf(xi, sigma, result.surface, levels=[0, *cuts], colors=[BLUE, "#7da3cf", BLUE_FILL])
    left.contour(xi, sigma, result.surface, levels=cuts, colors=[INK], linewidths=0.6)
    left.plot(xi, result.profile["scale"], color=ORANGE, lw=1.4, label="best scale at each shape")
    left.scatter([result.shape], [result.scale], color=INK, s=18, zorder=4)
    left.set_xlabel("Tail shape")
    left.set_ylabel("Tail scale")
    _thousands(left, "y")
    left.legend(frameon=False, loc="upper right", fontsize=8.5)
    left.set_title("Deviance: 68%, 95% and 99% regions", loc="left", fontsize=10.5)

    profile = result.profile
    right.plot(profile["shape"], profile["deviance"], color=BLUE, lw=1.8)
    right.axhline(result.cut, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    lo, hi = result.interval
    right.hlines(-0.6, lo, hi, color=BLUE, lw=4)
    right.hlines(-1.4, result.wald["lower"], result.wald["upper"], color=MUTED, lw=4)
    right.hlines(-2.2, fitted["shape_lower"], fitted["shape_upper"], color=ORANGE, lw=4)
    right.scatter([fitted["shape"]], [-2.2], color=ORANGE, s=18, zorder=4)
    for level, text in ((-0.6, "profile"), (-1.4, "Wald"), (-2.2, "splice's own tail")):
        right.text(
            hi + 0.012 if level > -2 else fitted["shape_upper"] + 0.012,
            level,
            text,
            va="center",
            fontsize=8.5,
            color=INK,
        )
    right.set_ylim(-2.8, max(9.5, float(profile["deviance"].max())))
    right.set_xlim(profile["shape"].min(), profile["shape"].max())
    right.set_xlabel("Tail shape")
    right.set_ylabel("Profile deviance")
    right.set_title(
        f"Shape {result.shape:.2f}, 95% {lo:.2f} to {hi:.2f}", loc="left", fontsize=10.5
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.12, wspace=0.25)
    path = out_dir / "tail-checks-shape-likelihood.png"
    width, height = base.save_exact(fig, path)

    inner = result.surface <= cuts[1]
    rows, cols = np.nonzero(inner)
    rings = [
        _ring(
            1,
            "note",
            left,
            (xi[cols].min(), xi[cols].max(), sigma[rows].min(), sigma[rows].max()),
            height,
            "below",
            pad_x=6,
            pad_y=6,
        ),
        _ring(2, "fine", right, (lo, hi, -0.6, result.cut), height, "above", pad_x=10, pad_y=10),
        _ring(
            3,
            "note",
            right,
            (result.wald["lower"], result.wald["upper"], -1.4, -1.4),
            height,
            "left",
            pad_x=8,
            pad_y=10,
            min_ry=16,
        ),
        _ring(
            4,
            "note",
            right,
            (fitted["shape_lower"], fitted["shape_upper"], -2.2, -2.2),
            height,
            "left",
            pad_x=8,
            pad_y=10,
            min_ry=16,
        ),
    ]
    print("\n=== 4. Shape likelihood (training rows, one scale and one shape) ===")
    print(
        f"above_u={result.n_above} shape={result.shape:.3f} scale={result.scale:,.0f} "
        f"profile_95={lo:.3f} to {hi:.3f} at_wall={result.at_wall} "
        f"interval_at_wall={result.interval_at_wall}"
    )
    print(
        f"wald_95={result.wald['lower']:.3f} to {result.wald['upper']:.3f} "
        f"library_shape={result.wald['shape']:.3f}"
    )
    print(
        f"splice_tail_as_fitted shape={fitted['shape']:.3f} "
        f"95={fitted['shape_lower']:.3f} to {fitted['shape_upper']:.3f}"
    )
    print(
        f"contour_levels={', '.join(f'{100 * level:.0f}%' for level, _ in result.contours)} "
        f"contour_cuts={', '.join(f'{c:.2f}' for c in cuts)} interval_cut={result.cut:.2f}"
    )
    base.print_rings(path.name, width, height, rings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=base.IMAGES)
    args = parser.parse_args(argv)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    warnings.simplefilter("ignore")
    plt.style.use("default")
    X_tr, y_tr, X_va, y_va = simulated_rows()
    models = {method: fit_splice(method, X_tr, y_tr) for method in ("split", "layer")}
    print("=== Simulated rows ===")
    print(
        f"rows={N_ROWS:,} training={len(y_tr):,} held_out={len(y_va):,} threshold=10,000 "
        f"true_shape=0.30 training_share_above={100 * np.mean(y_tr > U):.2f}%"
    )
    build_mean_excess(models, X_tr, y_tr, args.out_dir)
    build_tail_qq(models["split"], X_va, y_va, args.out_dir)
    build_chance_above(models, X_va, y_va, args.out_dir)
    build_shape_likelihood(models["split"], X_tr, y_tr, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
