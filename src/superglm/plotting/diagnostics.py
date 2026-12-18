"""GLM/GAM diagnostic plots for SuperGLM models.

Four-panel figure using quantile residuals (Dunn & Smyth 1996) with
simulation-based Q-Q envelopes. Designed for Poisson, Gamma, NB2,
Tweedie, Binomial, and Gaussian families.
"""

from __future__ import annotations

import html
import warnings
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import numpy.random
import scipy.spatial
from numba import njit
from scipy import stats

from superglm._utils import bin_rows, score_bins
from superglm.inference.checks import (
    _VERY_LARGE_N,
    QQEnvelope,
    _diagnostic_rows,  # noqa: F401 - read here by name since the rows moved to inference.checks
    _residual_rows,
    _rows_table,
    _simulate_response,  # noqa: F401 - read here by name since it moved to inference.checks
    qq_envelope,
)
from superglm.plotting.common import (
    _LINE_COLOR,
    _LINE_WIDTH,
    _NEUTRAL_FILL,
    _REF_COLOR,
    _SPECIAL_COLOR,
    _TEXT_COLOR,
    _style_matplotlib_axis,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from superglm.model import SuperGLM


# ── LOWESS smoother (Numba-accelerated) ───────────────────────────


@njit(cache=True, nogil=True)
def _lowess_core(x_s, y_s, k, n_steps):
    """Numba-accelerated LOWESS with tricube kernel and sliding window."""
    n = len(x_s)
    y_hat = y_s.copy()
    robustness_w = np.ones(n)

    for _iteration in range(1 + n_steps):
        left = 0
        for i in range(n):
            while left + k < n:
                if x_s[i] - x_s[left] > x_s[left + k] - x_s[i]:
                    left += 1
                else:
                    break

            right = min(left + k, n)
            h = max(x_s[i] - x_s[left], x_s[right - 1] - x_s[i]) + 1e-10
            # The weights are a function of distance: a row tied with either
            # end of the window is as near as that end and joins it, so which
            # rows of a tier the window holds never depends on their order.
            lo, hi = left, right
            while lo > 0 and x_s[lo - 1] == x_s[left]:
                lo -= 1
            while hi < n and x_s[hi] == x_s[right - 1]:
                hi += 1

            sw = 0.0
            swx = 0.0
            swy = 0.0
            swxx = 0.0
            swxy = 0.0
            for j in range(lo, hi):
                u = abs(x_s[j] - x_s[i]) / h
                if u < 1.0:
                    u3 = u * u * u
                    t = 1.0 - u3
                    w = t * t * t * robustness_w[j]
                else:
                    w = 0.0
                sw += w
                wx = w * x_s[j]
                swx += wx
                swy += w * y_s[j]
                swxx += wx * x_s[j]
                swxy += w * x_s[j] * y_s[j]

            if sw < 1e-12:
                # Every robustness weight in the window vanished, which only a
                # reweighting pass can do: keep the previous pass's fit, which
                # rows sharing an x share.
                continue

            mx = swx / sw
            my = swy / sw
            den = swxx - swx * swx / sw
            if abs(den) < 1e-12:
                y_hat[i] = my
            else:
                num = swxy - swx * swy / sw
                y_hat[i] = my + (num / den) * (x_s[i] - mx)

        if _iteration < n_steps:
            abs_resid = np.empty(n)
            for i in range(n):
                abs_resid[i] = abs(y_s[i] - y_hat[i])
            med_resid = np.median(abs_resid)
            if med_resid < 1e-12:
                break
            inv6m = 1.0 / (6.0 * med_resid)
            for i in range(n):
                u = (y_s[i] - y_hat[i]) * inv6m
                au = abs(u)
                if au < 1.0:
                    t = 1.0 - u * u
                    robustness_w[i] = t * t
                else:
                    robustness_w[i] = 0.0

    return y_hat


def _lowess(x: NDArray, y: NDArray, *, frac: float = 0.6, n_steps: int = 2) -> NDArray:
    """LOWESS smoother (numba-accelerated, tricube kernel, robustness iterations)."""
    n = len(x)
    if n < 3:
        return y.copy()

    order = np.argsort(x)
    x_s = np.ascontiguousarray(x[order], dtype=np.float64)
    y_s = np.ascontiguousarray(y[order], dtype=np.float64)
    k = max(int(np.ceil(frac * n)), 3)

    y_hat = _lowess_core(x_s, y_s, k, n_steps)

    result = np.empty(n)
    result[order] = y_hat
    return result


# ── Trend helpers ─────────────────────────────────────────────────

_LOWESS_CAP = 5_000
_LARGE_N = 20_000
_BIN_COUNT = 50


def _trend_line(ax, x, y, n, rng):
    """Add a trend line appropriate for the data size."""
    if n < 20:
        return
    if n <= _LARGE_N:
        # Full LOWESS
        sm = _lowess(x, y)
        order = np.argsort(x)
        _plot_trend(ax, x[order], sm[order])
    elif n <= _VERY_LARGE_N:
        # Sampled LOWESS
        idx = rng.choice(n, _LOWESS_CAP, replace=False)
        sm = _lowess(x[idx], y[idx])
        order = np.argsort(x[idx])
        _plot_trend(ax, x[idx][order], sm[order])
    else:
        # Bin medians, in score bins with ties kept together
        _binned_median_line(ax, x, y)


def _plot_trend(ax, x_sorted, trend):
    """Draw a trend through points sorted by x; one distinct x is drawn as a point.

    Rows sharing an x share their trend value, and a line through one
    coordinate draws nothing, so a single tier is marked instead.
    """
    if x_sorted[0] == x_sorted[-1]:
        ax.plot(x_sorted[:1], trend[:1], color=_SPECIAL_COLOR, marker="o")
    else:
        ax.plot(x_sorted, trend, color=_SPECIAL_COLOR, linewidth=_LINE_WIDTH)


def _binned_median_line(ax, x, y, n_bins=_BIN_COUNT):
    """Plot the median trend in score bins of ``x``, ties kept together."""
    _, groups = bin_rows(score_bins(x, np.ones(len(x)), n_bins))
    mids = np.array([np.median(x[group]) for group in groups])
    medians = np.array([np.median(y[group]) for group in groups])
    _plot_trend(ax, mids, medians)


def _scatter_or_hexbin(ax, x, y, n, max_points):
    """Scatter for small n, log-density hexbin for large n."""
    from matplotlib.colors import LogNorm

    if n <= max_points:
        ax.scatter(x, y, s=6, alpha=0.3, edgecolors="none", color=_LINE_COLOR)
    else:
        gridsize = min(80, max(30, n // 5000))
        ax.hexbin(
            x,
            y,
            gridsize=gridsize,
            cmap="Blues",
            mincnt=1,
            norm=LogNorm(),
        )


def _panel_calibration(ax, table):
    """Panel 2: each score bin's actual against its predicted mean, ``sum w y / sum w`` on
    ``sum w mu / sum w``, from the actual over expected table of the rows the figure reads."""
    pred_means = table.center
    obs_means = table.actual / table.weight

    # Calibration scatter + y=x
    ax.scatter(
        pred_means, obs_means, s=30, color=_LINE_COLOR, zorder=3, edgecolors="white", linewidth=0.5
    )
    lims = [
        min(pred_means.min(), obs_means.min()) * 0.9,
        max(pred_means.max(), obs_means.max()) * 1.1,
    ]
    ax.plot(lims, lims, color=_REF_COLOR, linewidth=0.8, linestyle="--", label="y = x")
    ax.set_xlabel("Predicted (bin mean)")
    ax.set_ylabel("Observed (bin mean)")
    bins = f"{len(pred_means)} score bin" + ("" if len(pred_means) == 1 else "s")
    ax.set_title(f"Calibration ({bins}, ties kept together)")
    ax.legend(fontsize=7, loc="upper left")


# ── Main diagnostic function ─────────────────────────────────────


def plot_diagnostics(
    model: SuperGLM,
    X,
    y: NDArray,
    sample_weight: NDArray | None = None,
    offset: NDArray | None = None,
    *,
    n_sim: int = 100,
    figsize: tuple[float, float] | None = None,
    max_points: int = 50_000,
    seed: int = 42,
    residual_type: str = "auto",
) -> Figure:
    """GLM/GAM diagnostic figure with simulation-based Q-Q envelope.

    Four panels using quantile residuals (Dunn & Smyth 1996):

    1. **Q-Q with simulation envelope** — observed quantile residuals vs
       simulated reference, with 95% pointwise envelope.
    2. **Calibration** — observed vs predicted values in score bins of equal
       weight, ties kept together: rows with one predicted value share a bin, so
       tied predictions give fewer, uneven bins. Integer replication weights
       are represented as replicated rows; prior weights are used as mass.
    3. **Residuals vs Linear Predictor** — quantile residuals vs eta.
    4. **Residual distribution** — histogram with N(0,1) overlay.

    Parameters
    ----------
    model : SuperGLM
        A fitted SuperGLM model.
    X : pandas or eager Polars DataFrame
        Design matrix.
    y : NDArray
        Response vector.
    sample_weight : NDArray or None
        Optional observation weights, read under the model's declared
        ``weight_semantics``.  Under ``"frequency"`` integer values are
        represented as literal row replication in the randomized diagnostics
        up to 100,000 occurrences; larger populations read a reproducible
        subset of 100,000 occurrences drawn without replacement, and all-unit
        weights read every row.  Under ``"prior"`` the weight is part of
        the row's distribution through ``phi / w``, and a Tweedie fit
        additionally requires it finite and strictly positive.
    offset : NDArray or None
        Optional offset.
    n_sim : int
        Number of simulation replicates for the Q-Q envelope. Default 100.
    figsize : tuple or None
        Figure size ``(width, height)`` in inches. Defaults to ``(10, 8)``.
    max_points : int
        Threshold for scatter vs hexbin rendering. Default 50,000.
    seed : int
        Random seed for quantile residuals, simulation, and subsampling.
    residual_type : str
        .. deprecated::
            All panels now use quantile residuals. This parameter is
            ignored. Pass ``"auto"`` (default) to suppress the warning.

    Returns
    -------
    matplotlib.figure.Figure
        A figure with 4 diagnostic subplots.
    """
    if residual_type != "auto":
        warnings.warn(
            "residual_type is deprecated and ignored — all panels now use "
            "quantile residuals (Dunn & Smyth 1996). Pass 'auto' or omit "
            "to suppress this warning.",
            FutureWarning,
            stacklevel=2,
        )

    if figsize is None:
        figsize = (10, 8)

    # The trend line's own stream; the residuals, the occurrence selection and the envelope's
    # sets each draw from their own (``superglm.inference.checks``).
    rng = np.random.default_rng(seed)
    found = _residual_rows(model, X, y, sample_weight, offset, seed)
    rows, m, original_weights = found.rows, found.metrics, found.weights
    eta, qresid, n = rows.eta, rows.quantile, rows.n_rows

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.set_facecolor("white")
    fig.suptitle(
        f"Diagnostics: {rows.family}({rows.link})",
        fontsize=14,
        fontweight="bold",
        color=_TEXT_COLOR,
        y=0.98,
    )

    # ── Panel 1: Q-Q with simulation envelope ────────────────────
    _panel_qq_envelope(axes[0, 0], qq_envelope(model, rows, n_sim=n_sim, seed=seed), rows.family)

    # ── Panel 2: Calibration, actual over expected by band of the prediction ──
    ax2 = axes[0, 1]
    _panel_calibration(ax2, _rows_table(model, rows, n_bins=20, alpha=0.05))

    # ── Panel 3: Residuals vs Linear Predictor ───────────────────
    ax3 = axes[1, 0]
    _scatter_or_hexbin(ax3, eta, qresid, n, max_points)
    ax3.axhline(0, color=_REF_COLOR, linewidth=0.7, linestyle="--")
    _trend_line(ax3, eta, qresid, n, rng)
    ax3.set_xlabel("Linear predictor")
    ax3.set_ylabel("Quantile residuals")
    ax3.set_title("Residuals vs Linear Predictor")

    # ── Panel 4: Residual distribution ───────────────────────────
    ax4 = axes[1, 1]
    finite = qresid[np.isfinite(qresid)]
    lo, hi = np.percentile(finite, [0.5, 99.5])
    clipped = finite[(finite >= lo) & (finite <= hi)]
    ax4.hist(clipped, bins=80, density=True, color=_NEUTRAL_FILL, edgecolor="none")
    # N(0,1) overlay
    x_norm = np.linspace(lo, hi, 200)
    ax4.plot(
        x_norm, stats.norm.pdf(x_norm), color=_LINE_COLOR, linewidth=_LINE_WIDTH, label="N(0,1)"
    )
    ax4.legend(fontsize=8)
    ax4.set_xlabel("Quantile residuals")
    ax4.set_ylabel("Density")
    # Annotate with phi and Pearson chi2/df
    from superglm.solvers.dispersion import pearson_dispersion_denominator

    phi = m.phi_likelihood  # the scale the quantile residuals above were drawn at
    resid_df = pearson_dispersion_denominator(
        original_weights,
        m.effective_df,
        weight_semantics=m._weight_semantics,
    )
    chi2_ratio = m.pearson_chi2 / resid_df
    ax4.set_title(f"Residual Distribution (φ={phi:.3g}, χ²/df={chi2_ratio:.2f})")

    for ax in axes.flat:
        _style_matplotlib_axis(ax)
        legend = ax.get_legend()
        if legend is not None:
            legend.set_frame_on(False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def _panel_qq_envelope(ax, envelope: QQEnvelope, family_name: str):
    """Panel 1: Q-Q plot with its simulated pointwise envelope, from ``qq_envelope``."""
    theoretical, obs_grid = envelope.theoretical, envelope.observed
    title_suffix = f" ({envelope.n_points // 1000}k sample)" if envelope.subsampled else ""
    if envelope.available:
        ax.fill_between(
            theoretical,
            envelope.lower,
            envelope.upper,
            alpha=0.5,
            color=_NEUTRAL_FILL,
            label="95% pointwise envelope",
        )
        ax.plot(
            theoretical,
            obs_grid,
            color=_LINE_COLOR,
            linewidth=_LINE_WIDTH,
            zorder=3,
            label="Observed",
        )
        ax.plot(
            theoretical,
            envelope.median,
            color=_REF_COLOR,
            linewidth=0.8,
            linestyle="--",
            label="Simulated median",
        )
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title(f"Q-Q Envelope{title_suffix}")
    else:
        # Fallback: plain Q-Q without envelope
        warnings.warn(
            f"Simulation envelope not available for {family_name}. Showing plain Q-Q plot.",
            stacklevel=3,
        )
        ax.plot(
            theoretical,
            obs_grid,
            color=_LINE_COLOR,
            linewidth=_LINE_WIDTH,
        )
        lims = [
            min(theoretical.min(), obs_grid.min()),
            max(theoretical.max(), obs_grid.max()),
        ]
        ax.plot(lims, lims, color=_REF_COLOR, linewidth=0.8, linestyle="--")
        ax.set_title(f"Q-Q Plot (no envelope){title_suffix}")

    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Quantile residuals")
