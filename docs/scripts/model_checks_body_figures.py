"""Build the figures, quoted numbers and ring positions for "Read claim-body choice".

The body-choice section of the model-checking figures. It sits beside
``model_checks_figures.py`` (stage 1), ``model_checks_mean_figures.py`` (stage 2)
and ``model_checks_threshold_figures.py`` (stage 5) in its own module, reusing
only the exact-size save and ring-geometry helpers from ``model_checks_figures.py``.

The book is simulated (labelled so on the page): the gallery book's claim-size
body, a log-normal whose median and spread fall with driver age, cut at
25,000. Six candidate bodies are fitted by REML to the training half with
``truncation=(None, 25_000)``, each with its centre and spread smooth in age,
and scored on the held-out half under the same truncation::

    uv run python docs/scripts/model_checks_body_figures.py

Figures are written to ``docs/images/model-checks/`` and every number and ring
position the page quotes is printed to stdout. ``--claims`` sets the size of
each half.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, Path(__file__).resolve().parent):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import model_checks_figures as base  # noqa: E402

import superglm as sg  # noqa: E402

IMAGES = ROOT / "docs" / "images" / "model-checks"
U = 25_000.0
WINDOW = (None, U)
SEED = 20_261_202
LABELS = {
    "gg": "Generalized gamma",
    "twopiece": "Two-piece log-normal",
    "lognormal": "Log-normal",
    "loglogistic": "Log-logistic",
    "gamma": "Gamma",
    "lomax": "Lomax (Pareto II)",
}
PARAMETERS = {
    "gg": "mean, spread, shape",
    "twopiece": "mean, spread, skew",
    "lognormal": "mean, spread",
    "loglogistic": "median, concentration",
    "gamma": "mean, spread",
    "lomax": "scale, tail",
}
INK, MUTED, FAINT = "#191919", "#666666", "#c8c8c8"
FIT, TIED = "#257de0", "#f47230"


# --------------------------------------------------------------------------
# The simulated book
# --------------------------------------------------------------------------


def _young(age: np.ndarray, tau: float) -> np.ndarray:
    return np.exp(-(np.asarray(age, dtype=np.float64) - 18.0) / tau)


def body_median(age: np.ndarray) -> np.ndarray:
    """The true body's median by driver age: 1,500, half as much again at 18."""
    return 1_500.0 * (1.0 + 0.5 * _young(age, 10.0))


def body_sigma(age: np.ndarray) -> np.ndarray:
    """The true body's log-scale spread by driver age: 0.85, rising to 1.30 at 18."""
    return 0.85 + 0.45 * _young(age, 9.0)


def simulated_body_claims(n: int, seed: int) -> pd.DataFrame:
    """``n`` claims at or below 25,000 from the true truncated log-normal body.

    Driver age is a whole year, ``18 + floor(67 Beta(1.6, 2.4))``, as on the
    gallery book. Amounts are drawn by inverting the body's CDF inside the window.
    """
    rng = np.random.default_rng(seed)
    age = 18.0 + np.floor(67.0 * rng.beta(1.6, 2.4, n))
    median, sigma = body_median(age), body_sigma(age)
    top = stats.norm.cdf((math.log(U) - np.log(median)) / sigma)
    amount = median * np.exp(sigma * stats.norm.ppf(rng.random(n) * top))
    return pd.DataFrame({"driver_age": age, "amount": amount})


def true_log_scores(claims: pd.DataFrame) -> np.ndarray:
    """The true body's truncated log score per claim (closed form)."""
    age, y = claims["driver_age"].to_numpy(), claims["amount"].to_numpy()
    median, sigma = body_median(age), body_sigma(age)
    log_density = stats.lognorm.logpdf(y, sigma, scale=median)
    log_window = stats.norm.logcdf((math.log(U) - np.log(median)) / sigma)
    return -(log_density - log_window)


# --------------------------------------------------------------------------
# The candidate bodies
# --------------------------------------------------------------------------


def candidate(name: str) -> sg.SuperLSS:
    """One body with its centre and its spread (or tail) smooth in driver age."""

    def age(k: int):
        return sg.s("driver_age", kind="cr", k=k)

    if name == "gg":
        f = sg.GeneralizedGammaLSS()
        return sg.SuperLSS(f, f.mean(age(10)), f.scale(age(8)), f.shape())
    if name == "twopiece":
        f = sg.TwoPieceLogNormalLSS()
        return sg.SuperLSS(f, f.mean(age(10)), f.scale(age(8)), f.skew())
    if name == "lognormal":
        f = sg.LogNormalLS()
        return sg.SuperLSS(f, f.mean(age(10)), f.scale(age(8)))
    if name == "gamma":
        f = sg.GammaLS()
        return sg.SuperLSS(f, f.mean(age(10)), f.scale(age(8)))
    if name == "loglogistic":
        f = sg.LogLogisticLSS()
        return sg.SuperLSS(f, f.scale(age(10)), f.shape(age(8)))
    if name == "lomax":
        f = sg.LomaxLSS()
        return sg.SuperLSS(f, f.scale(age(10)), f.shape(age(8)))
    raise ValueError(f"unknown body {name!r}")


def fit_bodies(train: pd.DataFrame) -> dict[str, sg.SuperLSS]:
    """Fit every candidate by REML on the training claims, read under the truncation."""
    fits = {}
    for name in LABELS:
        # The Lomax tail smooth flattens (its smoothing parameter climbs past 1e6),
        # which takes the smoothing search more than its default 100 iterations.
        iterations = 400 if name == "lomax" else 100
        fits[name] = candidate(name).fit_reml(
            train[["driver_age"]],
            train["amount"].to_numpy(),
            truncation=WINDOW,
            max_reml_iter=iterations,
        )
    return fits


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def build_ladder_figure(
    ladder: sg.ScoreLadder, truth_gap: float | None, out_dir: Path
) -> tuple[int, int, list[dict[str, Any]]]:
    """Draw ``body_ladder.png``, save at exact size, and return its dimensions and rings."""
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=150)
    ys = np.arange(len(ladder.rungs))[::-1].astype(float)
    by_name = {rung.name: (y, rung) for y, rung in zip(ys, ladder.rungs, strict=True)}
    for y, rung in zip(ys, ladder.rungs, strict=True):
        colour = TIED if rung.lower <= 0.0 else INK
        ax.plot([rung.lower, rung.upper], [y, y], color=colour, lw=2.2, solid_capstyle="butt")
        ax.plot([rung.gap], [y], "o", ms=8.5, color=colour, mec="white", mew=1.2, zorder=3)
    ax.axvline(0.0, color=FAINT, lw=1.0, zorder=0)
    if truth_gap is not None:
        ax.axvline(truth_gap, color=MUTED, lw=1.1, ls=(0, (4, 3)))
        ax.text(
            truth_gap + 0.0022,
            ys[0] + 0.62,
            "true law",
            ha="left",
            va="bottom",
            color=MUTED,
            fontsize=10,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS.get(rung.name, rung.name) for rung in ladder.rungs], color=INK)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlim(-0.006, max(r.upper for r in ladder.rungs) + 0.009)
    ax.set_ylim(-0.65, len(ladder.rungs) + 0.12)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Held-out log score per claim, minus the best body's (lower is better)")
    ax.set_title(
        f"Which body predicts new claims best? {ladder.n_observations:,} held-out claims; simulated",
        loc="left",
        color=INK,
        fontsize=11.5,
    )
    fig.subplots_adjust(left=0.22, right=0.96, top=0.89, bottom=0.14)
    path = out_dir / "body_ladder.png"
    width, height = base.save_exact(fig, path)

    # Ring 1 (fine): the tied top three rungs whose 95% intervals cover zero.
    tied_ys = [y for y, rung in zip(ys, ladder.rungs, strict=True) if rung.lower <= 0.0]
    cx1, cy1, rx1, ry1 = base.box_to_ring(
        ax, -0.0015, 0.0015, min(tied_ys) - 0.15, max(tied_ys) + 0.15, height, pad_x=18, pad_y=10
    )
    # Ring 2 (note): the simulated book's exact true law line sitting inside the tie.
    cx2, cy2, rx2, ry2 = base.box_to_ring(
        ax,
        (truth_gap or 0.0) - 0.0004,
        (truth_gap or 0.0) + 0.0115,
        ys[0] + 0.56,
        ys[0] + 0.90,
        height,
        pad_x=12,
        pad_y=8,
        min_ry=22,
    )
    # Ring 3 (note): log-logistic separated cleanly from zero, small gap vs gamma/Lomax.
    y_ll, r_ll = by_name["loglogistic"]
    cx3, cy3, rx3, ry3 = base.box_to_ring(
        ax, r_ll.lower, r_ll.upper, y_ll, y_ll, height, pad_x=16, pad_y=16, min_rx=32, min_ry=26
    )
    # Ring 4 (problem): gamma clearly misses the claim-size body.
    y_g, r_g = by_name["gamma"]
    cx4, cy4, rx4, ry4 = base.box_to_ring(
        ax, r_g.lower, r_g.upper, y_g, y_g, height, pad_x=14, pad_y=16, min_ry=28
    )
    # Ring 5 (problem): Lomax sits furthest behind as its tail smooth flattens.
    y_l, r_l = by_name["lomax"]
    cx5, cy5, rx5, ry5 = base.box_to_ring(
        ax, r_l.lower, r_l.upper, y_l, y_l, height, pad_x=14, pad_y=16, min_ry=28
    )

    rings = [
        {
            "id": 1,
            "kind": "fine",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": 0,
            "bx": cx1 + rx1 + 32,
            "by": cy1,
        },
        {
            "id": 2,
            "kind": "note",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 + rx2 + 30,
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
            "bx": cx3 + rx3 + 30,
            "by": cy3,
        },
        {
            "id": 4,
            "kind": "problem",
            "cx": cx4,
            "cy": cy4,
            "rx": rx4,
            "ry": ry4,
            "r": 0,
            "bx": cx4,
            "by": cy4 - ry4 - 28,
        },
        {
            "id": 5,
            "kind": "problem",
            "cx": cx5,
            "cy": cy5,
            "rx": rx5,
            "ry": ry5,
            "r": 0,
            "bx": cx5,
            "by": cy5 - ry5 - 28,
        },
    ]
    plt.close(fig)
    return width, height, rings


def build_gg_map_figure(body: sg.GGMap, out_dir: Path) -> tuple[int, int, list[dict[str, Any]]]:
    """Draw ``gg_map.png``, save at exact size, and return its dimensions and rings."""
    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=150)
    lo = min(0.3, float(body.sigma.min()) - 0.1)
    hi = max(1.5, float(body.sigma.max()) + 0.1)
    s = np.linspace(lo, hi, 300)
    finite = s[s >= 1.0 / 1.3]
    ax.fill_between(finite, -1.3, -1.0 / finite, color="#eeeeee", lw=0)
    ax.text(hi - 0.04, -1.17, "no finite mean", ha="right", va="bottom", color=MUTED, fontsize=10)
    for value, label in ((0.0, "log-normal  (Q = 0)"), (1.0, "Weibull  (Q = 1)")):
        ax.axhline(value, color=INK, lw=1.2)
        ax.text(lo + 0.015, value + 0.035, label, va="bottom", color=INK, fontsize=10)
    ax.axhline(-1.0, color=MUTED, lw=1.0, ls=(0, (5, 3)))
    ax.text(lo + 0.015, -0.965, "inverse Weibull  (Q = -1)", va="bottom", color=MUTED, fontsize=10)
    ax.plot(s, s, color=INK, lw=1.2)
    ax.text(1.33, 1.42, "gamma  (Q = sigma)", ha="right", va="top", color=INK, fontsize=10)
    order = np.argsort(body.sigma)
    sigma, q = body.sigma[order], body.q[order]
    ax.plot(sigma, q, color=FIT, lw=3.2, solid_capstyle="round", zorder=3)
    if np.all(q == q[0]):
        # One shape for every row: one interval, drawn at the middle of the spread's range.
        middle = 0.5 * (sigma[0] + sigma[-1])
        ax.vlines([middle], body.q_lower[0], body.q_upper[0], color=FIT, lw=1.8, zorder=3)
    else:
        ax.vlines(sigma, body.q_lower[order], body.q_upper[order], color=FIT, lw=0.8, alpha=0.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-1.3, 1.5)
    ax.set_xlabel("Spread sigma (log scale)")
    ax.set_ylabel("Shape Q")
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        f"Which named law does the data point to? {body.n_rows:,} training claims; simulated",
        loc="left",
        color=INK,
        fontsize=11.5,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.10)
    path = out_dir / "gg_map.png"
    width, height = base.save_exact(fig, path)

    # Ring 1 (fine): the fitted GG bar + 95% Wald interval landing on log-normal (Q = 0).
    cx1, cy1, rx1, ry1 = base.box_to_ring(
        ax,
        float(sigma[0]),
        float(sigma[-1]),
        float(body.q_lower.min()),
        float(body.q_upper.max()),
        height,
        pad_x=18,
        pad_y=14,
    )
    # Ring 2 (note): Weibull (Q = 1) line far above the fit.
    cx2, cy2, rx2, ry2 = base.box_to_ring(
        ax, 0.34, 0.56, 0.99, 1.14, height, pad_x=14, pad_y=10, min_ry=26
    )
    # Ring 3 (note): gamma (Q = sigma) diagonal line far above the fit's spread range.
    cx3, cy3, rx3, ry3 = base.box_to_ring(ax, 1.04, 1.38, 1.10, 1.44, height, pad_x=16, pad_y=12)
    # Ring 4 (ignore): shaded no-finite-mean region (Q <= -1/sigma), empty far below the fit.
    cx4, cy4, rx4, ry4 = base.box_to_ring(ax, 1.22, 1.46, -1.21, -0.88, height, pad_x=14, pad_y=8)

    rings = [
        {
            "id": 1,
            "kind": "fine",
            "cx": cx1,
            "cy": cy1,
            "rx": rx1,
            "ry": ry1,
            "r": 0,
            "bx": cx1,
            "by": cy1 + ry1 + 30,
        },
        {
            "id": 2,
            "kind": "note",
            "cx": cx2,
            "cy": cy2,
            "rx": rx2,
            "ry": ry2,
            "r": 0,
            "bx": cx2 + rx2 + 30,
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
            "bx": cx4 - rx4 - 30,
            "by": cy4,
        },
    ]
    plt.close(fig)
    return width, height, rings


# --------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--claims", type=int, default=8_000, help="claims in each half")
    parser.add_argument("--out-dir", type=Path, default=IMAGES, help="where PNGs are written")
    args = parser.parse_args(argv)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=sg.ExperimentalWarning)

    train = simulated_body_claims(args.claims, SEED)
    test = simulated_body_claims(args.claims, SEED + 1)
    X, y = test[["driver_age"]], test["amount"].to_numpy()
    print("=== Book (simulated) ===")
    print(f"training claims {len(train):,}, held-out claims {len(test):,}, cut at {U:,.0f}")

    fits = fit_bodies(train)
    ladder = sg.score_ladder(fits, X, y, truncation=WINDOW)
    print("\n=== Ladder (gap = held-out log score per claim minus the best's) ===")
    for rung in ladder.rungs:
        print(
            f"{LABELS[rung.name]:22s} score {rung.mean_score:.5f}  gap {rung.gap:+.5f}  "
            f"se {rung.se:.5f}  95% [{rung.lower:+.5f}, {rung.upper:+.5f}]  t {rung.t:6.2f}  "
            f"rel {rung.relative_likelihood:.5f}  less likely {100.0 * rung.less_likely:5.2f}%  "
            f"edf {rung.edf:6.2f}  converged {rung.converged}  ({PARAMETERS[rung.name]})"
        )
    best = fits[ladder.best].scores(X, y, which=("log",), truncation=WINDOW)["log"].to_numpy()
    truth = true_log_scores(test) - best
    truth_gap = float(np.mean(truth))
    truth_se = float(np.std(truth, ddof=1) / math.sqrt(len(truth)))
    print(
        f"true law               score {float(np.mean(true_log_scores(test))):.5f}  "
        f"gap {truth_gap:+.5f}  se {truth_se:.5f}  95% [{truth_gap - 1.96 * truth_se:+.5f}, "
        f"{truth_gap + 1.96 * truth_se:+.5f}]"
    )
    ladder_w, ladder_h, ladder_rings = build_ladder_figure(ladder, truth_gap, args.out_dir)
    base.print_rings("body_ladder.png", ladder_w, ladder_h, ladder_rings)

    comp_top = sg.compare(fits["gamma"], fits["lognormal"], X, y, truncation=WINDOW)
    comp_method = fits["gamma"].compare(fits["lognormal"], X, y, truncation=WINDOW)
    assert comp_top.to_json() == comp_method.to_json()
    print("\n=== Bounded compare (gamma minus log-normal, truncation=(None, 25,000)) ===")
    print(
        f"score={comp_top.score}  mean_diff={comp_top.overall['mean_diff']:+.5f}  "
        f"se={comp_top.overall['se']:.5f}  t={comp_top.overall['t']:.2f}  "
        f"n={comp_top.overall['n']:,}"
    )

    body = sg.gg_map(fits["gg"])
    print("\n=== GG map ===")
    print(
        f"{len(body.rows)} points; {body.n_rows:,} training claims; "
        f"sigma {body.sigma.min():.3f} to {body.sigma.max():.3f}; "
        f"Q {body.q[0]:.4f}, 95% {body.q_lower[0]:.3f} to {body.q_upper[0]:.3f}"
    )
    for line in body.lines:
        print(
            f"{line.name:10s} ({line.rule}): |z| {np.min(np.abs(line.z)):.2f} to "
            f"{np.max(np.abs(line.z)):.2f}; inside the interval at {line.rows_inside:,} of "
            f"{body.n_rows:,} rows"
        )
    gg_w, gg_h, gg_rings = build_gg_map_figure(body, args.out_dir)
    base.print_rings("gg_map.png", gg_w, gg_h, gg_rings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
