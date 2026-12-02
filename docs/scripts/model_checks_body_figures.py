"""Build the figures and numbers for the how-to "Choose a claim-size body".

The body-choice section of the model-checking figures. It sits beside
``model_checks_figures.py`` (the mean checks) in its own module, so the two
scripts share no code and can be run on their own.

The book is simulated (labelled so on the page): the gallery book's claim-size
body, a log-normal whose median and spread fall with driver age, cut at
25,000. Six candidate bodies are fitted by REML to the training half with
``truncation=(None, 25_000)``, each with its centre and spread smooth in age,
and scored on the held-out half under the same truncation::

    uv run python docs/scripts/model_checks_body_figures.py

Figures are written to ``docs/images/model-checks/body/`` and every number the
page quotes is printed here. ``--claims`` sets the size of each half.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import superglm as sg

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "docs" / "images" / "model-checks" / "body"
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


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ladder(ladder: sg.ScoreLadder, truth_gap: float | None = None) -> plt.Figure:
    """A dot ladder: each body's gap to the best with its interval, the best on top.

    Bodies whose interval reaches zero are tied with the best and drawn in the
    accent colour; ``truth_gap`` adds the true law's gap as a dashed line.
    """
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(ladder.rungs) + 1.4))
    ys = np.arange(len(ladder.rungs))[::-1].astype(float)
    for y, rung in zip(ys, ladder.rungs, strict=True):
        colour = TIED if rung.lower <= 0.0 else INK
        ax.plot([rung.lower, rung.upper], [y, y], color=colour, lw=2.0, solid_capstyle="butt")
        ax.plot([rung.gap], [y], "o", ms=8, color=colour, mec="white", mew=1.2, zorder=3)
        ax.text(-0.012, y, LABELS.get(rung.name, rung.name), ha="right", va="center", color=INK)
    ax.axvline(0.0, color=FAINT, lw=1.0, zorder=0)
    if truth_gap is not None:
        ax.axvline(truth_gap, color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.text(truth_gap, ys[0] + 0.6, "true law", ha="right", va="bottom", color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(ladder.rungs) - 0.2)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Held-out log score per claim, minus the best body's (lower is better)")
    ax.set_title(
        f"Which body predicts new claims best? {ladder.n_observations:,} held-out claims",
        loc="left",
        color=INK,
    )
    return fig


def plot_gg_map(body: sg.GGMap) -> plt.Figure:
    """The (sigma, Q) plane: the named-law lines and the fit's points with Q's intervals."""
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    lo = min(0.3, float(body.sigma.min()) - 0.1)
    hi = max(1.5, float(body.sigma.max()) + 0.1)
    s = np.linspace(lo, hi, 300)
    finite = s[s >= 1.0 / 1.3]
    ax.fill_between(finite, -1.3, -1.0 / finite, color="#eeeeee", lw=0)
    ax.text(hi - 0.02, -1.25, "no finite mean", ha="right", va="bottom", color=MUTED)
    for value, label in ((0.0, "log-normal  (Q = 0)"), (1.0, "Weibull  (Q = 1)")):
        ax.axhline(value, color=INK, lw=1.2)
        ax.text(lo + 0.01, value + 0.03, label, va="bottom", color=INK)
    ax.axhline(-1.0, color=MUTED, lw=1.0, ls=(0, (5, 3)))
    ax.text(lo + 0.01, -0.97, "inverse Weibull  (Q = -1)", va="bottom", color=MUTED)
    ax.plot(s, s, color=INK, lw=1.2)
    ax.text(1.36, 1.43, "gamma  (Q = sigma)", ha="right", va="top", color=INK)
    order = np.argsort(body.sigma)
    sigma, q = body.sigma[order], body.q[order]
    ax.plot(sigma, q, color=FIT, lw=3.0, solid_capstyle="round", zorder=3)
    if np.all(q == q[0]):
        # One shape for every row: one interval, drawn at the middle of the spread's range.
        middle = 0.5 * (sigma[0] + sigma[-1])
        ax.vlines([middle], body.q_lower[0], body.q_upper[0], color=FIT, lw=1.6, zorder=3)
    else:
        ax.vlines(sigma, body.q_lower[order], body.q_upper[order], color=FIT, lw=0.8, alpha=0.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-1.3, 1.5)
    ax.set_xlabel("Spread sigma (log scale)")
    ax.set_ylabel("Shape Q")
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("Which named law does the data point to?", loc="left", color=INK)
    return fig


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

    started = time.perf_counter()
    fits = fit_bodies(train)
    print(f"six REML fits: {time.perf_counter() - started:.1f} s")

    started = time.perf_counter()
    ladder = sg.score_ladder(fits, X, y, truncation=WINDOW)
    print(f"score_ladder on {len(test):,} claims: {time.perf_counter() - started:.2f} s")
    print("\n=== Ladder (gap = held-out log score per claim minus the best's) ===")
    for rung in ladder.rungs:
        print(
            f"{LABELS[rung.name]:22s} score {rung.mean_score:.5f}  gap {rung.gap:+.5f}  "
            f"95% [{rung.lower:+.5f}, {rung.upper:+.5f}]  t {rung.t:6.2f}  "
            f"less likely {100.0 * rung.less_likely:5.2f}%  edf {rung.edf:6.2f}  "
            f"converged {rung.converged}  ({PARAMETERS[rung.name]})"
        )
    best = fits[ladder.best].scores(X, y, which=("log",), truncation=WINDOW)["log"].to_numpy()
    truth = true_log_scores(test) - best
    truth_gap = float(np.mean(truth))
    truth_se = float(np.std(truth, ddof=1) / math.sqrt(len(truth)))
    print(
        f"true law               score {float(np.mean(true_log_scores(test))):.5f}  "
        f"gap {truth_gap:+.5f}  95% [{truth_gap - 1.96 * truth_se:+.5f}, "
        f"{truth_gap + 1.96 * truth_se:+.5f}]"
    )

    started = time.perf_counter()
    body = sg.gg_map(fits["gg"])
    print(f"\ngg_map over {body.n_rows:,} training claims: {time.perf_counter() - started:.2f} s")
    print("=== GG map ===")
    print(
        f"{len(body.rows)} points; sigma {body.sigma.min():.3f} to {body.sigma.max():.3f}; "
        f"Q {body.q[0]:.4f}, 95% {body.q_lower[0]:.3f} to {body.q_upper[0]:.3f}"
    )
    for line in body.lines:
        print(
            f"{line.name:10s} ({line.rule}): |z| {np.min(np.abs(line.z)):.2f} to "
            f"{np.max(np.abs(line.z)):.2f}; inside the interval at {line.rows_inside:,} of "
            f"{body.n_rows:,} rows"
        )

    save_figure(plot_ladder(ladder, truth_gap), args.out_dir / "body_ladder.png")
    save_figure(plot_gg_map(body), args.out_dir / "gg_map.png")
    print("\nWrote:", sorted(p.name for p in args.out_dir.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
