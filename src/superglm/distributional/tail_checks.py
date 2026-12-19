"""The tail checks of a body-plus-tail law, as data an editor or a figure draws.

Each function reads rows and returns a frozen payload with ``to_json()``; nothing is held
between calls. Amounts are unit-free.

:func:`~superglm.shape_likelihood`
    The profile likelihood of the generalized Pareto shape for the values above a threshold,
    one scale and one shape, with the deviance surface over shape and scale. The profile is the
    log-likelihood maximised over the scale at each shape, and ``{xi : D_p(xi) <= c}``, ``c``
    the chi-square quantile on one degree of freedom, is the profile interval (Coles 2001,
    *An Introduction to Statistical Modeling of Extreme Values*, sections 2.6.5, 2.6.6 and
    3.3.4, Theorems 2.5 and 2.6; section 4.4.1 draws it for the generalized Pareto shape).
:func:`~superglm.splice_mean_excess`
    The data's mean excess against a fitted :class:`~superglm.Splice`'s own, with a band for the
    whole curve. A law's mean excess is ``e(v) = int_v^inf S(t) dt / S(v)`` (Ghosh and Resnick
    2010, *Stoch. Proc. Appl.* 120(8), section 1 and their section 3.3 quoting Embrechts,
    Kluppelberg and Mikosch 1997, Theorem 3.3.26). The rows together are the mixture whose
    survival is the count-weighted sum of theirs, so the splice's curve over the rows is
    ``sum_i w_i int_v^inf S_i / sum_i w_i S_i(v)``, each row's integral in closed form.
:func:`~superglm.tail_qq`
    Each value above the threshold on its own row's tail scale, ``E = -log(S(y) / S(u)) = (1 /
    xi) log(1 + xi (y - u) / sigma)``, which is standard exponential when the tail is right
    whatever the row's inputs (Coles 2001, section 6.2.3, for a generalized Pareto tail whose
    parameters vary from row to row), against exponential quantiles, with the equal local
    levels band of :mod:`superglm.stats.bands` (Aldor-Noiman, Brown, Buja, Rolke and Stine
    2013), which holds for every point at once.
:func:`~superglm.chance_above`
    The observed share above the threshold against the predicted chance ``q``, in steps of
    equal rows of ``q`` (:func:`superglm._utils.score_bins`): the reliability diagram of the
    binary event ``Y > u``. ``q`` is the split method's exceedance model, or in the layer method
    the body's own mass above the threshold.

**Bands for a whole graph.** The mean excess and the chance above are compared with redraws of
the same rows from the model, and each band is the directional quantile envelope of Myllymaki,
Mrkvicka, Grabarnik, Seijo and Hahn (2017, *JRSS B* 79(2)) at Barnard's Monte Carlo rank
(:func:`superglm.evaluation.reliability.directional_envelope`, the band of the editor's Mean and
Exceedance reliability): a curve the model drew leaves it with chance at most ``alpha``, however
many points it has. On rows held out from the fit (``parameter_uncertainty=True``) each redraw
first draws the piece's coefficients from the fit's posterior at fixed smoothing, the holdout
predictive check of Moran, Blei and Ranganath (2024, *JRSS B*); on the fitted rows the plug-in
redraws are conservative, as the fit absorbed part of the noise. The tail Q-Q band reads the
same rule through the local level of the equal local levels band.

Every check reads complete values: no row is censored, and every row's side of the threshold
is known.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.spatial
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats

from superglm._experimental import warn_experimental
from superglm._frame import FrameLike, as_eager_frame
from superglm._utils import score_bins
from superglm.distributional._common import json_number
from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.distributional.splice import Splice, _law_quantile, _log_survival_and_mean_excess
from superglm.distributional.splice_law import exceedance_chances, layer_chance, piece_offsets
from superglm.distributional.splice_scores import _log_window
from superglm.distributional.surfaces import (
    SCHEMA_VERSION,
    _json_frame,
    _json_scalar,
    _json_vector,
)
from superglm.distributional.thresholds import (
    MeanExcessFigure,
    _classical_tail,
    _estimates,
    _explicit_thresholds,
    _fit_quietly,
    _mean_excess_table,
    _normal_quantile,
    _one_threshold,
    _read_claims,
    _reemit,
    mean_excess,
)
from superglm.evaluation.forecast import _UNIFORM_MARGIN
from superglm.evaluation.reliability import directional_envelope
from superglm.inference.checks import (
    _QQ_ENDS,
    QQ_DISPLAY_POINTS,
    _coefficient_deltas,
    _drawn_columns,
    _evenly,
)
from superglm.stats.bands import (
    _LEAST_ALPHA,
    _LOG_BELOW,
    _beta_tail_levels,
    _least_replicates,
    _log_band_lower,
    _log_beta_tail_levels,
    _monte_carlo_order_statistic_level,
    _monte_carlo_rank,
    band_at_level,
    equal_local_levels_band,
)

__all__ = [
    "ChanceAbove",
    "ShapeLikelihood",
    "SpliceMeanExcess",
    "TailQQ",
    "chance_above",
    "shape_likelihood",
    "splice_mean_excess",
    "tail_qq",
]

#: Redraws behind a band by default, the editor's: at 5% Barnard's rule reads the 5th of 99.
_REDRAWS = 99
_SEED = 42
#: The deviance surface's contours: chi-square levels on two degrees of freedom.
_SURFACE_LEVELS = (0.68, 0.95, 0.99)
#: Shapes the profile is first read at, walls included, before the maximum is refined.
_SEARCH_POINTS = 101
#: The surface's frame holds the largest contour and this share of its span on each side.
_FRAME_MARGIN = 0.1
#: Halvings that place a contour's scale at a shape: from a bracket of ``e^30`` in log scale to
#: below float64's spacing of the logs.
_SECTION_STEPS = 64
_SECTION_SPAN = 30.0


def _json_level(value: float) -> float | None:
    return json_number(float(value))


def _fitted_splice(splice: Any, caller: str) -> Splice:
    if not isinstance(splice, Splice):
        raise TypeError(f"{caller} reads a fitted Splice; got {type(splice).__name__}.")
    return splice


def _check_band(redraws: int, alpha: float, caller: str) -> int:
    """The redraws behind a band, once ``alpha`` lies in ``[1e-12, 0.5]`` and Barnard's rank at
    ``alpha`` names one of them, whether or not any band is drawn."""
    count = int(redraws)
    if count < 1 or count != redraws:
        raise ValueError(f"redraws must be a whole number of 1 or more; got {redraws!r}")
    level = float(alpha)
    if not _LEAST_ALPHA <= level <= 0.5:
        raise ValueError(f"{caller}: alpha must lie in [1e-12, 0.5]; got {alpha!r}")
    if _monte_carlo_rank(count, level) < 1:
        raise ValueError(
            f"{caller} at alpha={level!r} needs {_least_replicates(level)} or more redraws for "
            f"Barnard's rank to name one; got redraws={count}. Pass more redraws or a larger "
            "alpha."
        )
    return count


def _occurrences(counts: NDArray[np.float64]) -> NDArray[np.intp]:
    """Each literal row once: a row of count ``k`` stands for ``k`` identical rows."""
    return np.repeat(np.arange(len(counts), dtype=np.intp), counts.astype(np.int64))


def _taken(law: tuple, rows: NDArray[np.intp]) -> tuple:
    """The predicted components ``law`` on ``rows``."""
    family, tail_family, *arrays = law
    return (family, tail_family, *(values[rows] for values in arrays))


# --------------------------------------------------------------------------- #
# Shape likelihood
# --------------------------------------------------------------------------- #


class _ParetoLikelihood:
    """The generalized Pareto log-likelihood of excesses ``x`` with counts ``w``, shape ``>= 0``.

    ``l(xi, sigma) = -W log sigma - (1 + xi) sum w z h(xi z)``, ``z = x / sigma`` and ``h(t) =
    log(1 + t) / t`` (``h(0) = 1``), so the exponential limit at ``xi = 0`` needs no branch.
    """

    def __init__(self, x: NDArray[np.float64], w: NDArray[np.float64]) -> None:
        self.x, self.w = x, w
        self.total = math.fsum(w)
        self.mean = math.fsum(w * x) / self.total
        self.smallest = float(x[0])

    def __call__(self, shape: ArrayLike, scale: ArrayLike) -> NDArray[np.float64]:
        """The log-likelihood at each pair of ``shape`` and ``scale``, broadcast together."""
        xi, sigma = np.broadcast_arrays(
            np.asarray(shape, dtype=np.float64), np.asarray(scale, dtype=np.float64)
        )
        z = self.x / sigma[..., None]
        zero = xi[..., None] == 0.0
        scaled = np.where(zero, z, np.log1p(xi[..., None] * z) / np.where(zero, 1.0, xi[..., None]))
        return -self.total * np.log(sigma) - (1.0 + xi) * (scaled @ self.w)

    def scale_at(self, shape: float) -> float:
        """The scale that maximises the likelihood at ``shape``: the root of the scale's score
        ``sum w x / (sigma + xi x) = W / (1 + xi)``. Its left side falls from above ``W / (1 +
        xi)`` at half the least excess to below it at ``2 (1 + xi)`` times the mean excess, so
        the root is unique and lies between."""
        target = self.total / (1.0 + shape)

        def score(log_scale: float) -> float:
            return float(self.w @ (self.x / (math.exp(log_scale) + shape * self.x))) - target

        bracket = (math.log(0.5 * self.smallest), math.log(2.0 * (1.0 + shape) * self.mean))
        return math.exp(
            optimize.brentq(score, *bracket, xtol=1e-15, rtol=4.0 * np.finfo(float).eps)
        )

    def profile(self, shapes: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The profile log-likelihood at each shape, and the scale it is attained at."""
        xi = np.atleast_1d(np.asarray(shapes, dtype=np.float64))
        sigma = np.array([self.scale_at(float(value)) for value in xi])
        return self(xi, sigma), sigma


def _crossing(
    profile: Callable[[float], float],
    start: float,
    outward: NDArray[np.float64],
    deviance: NDArray[np.float64],
    cut: float,
) -> tuple[float, bool]:
    """Where the profile deviance first rises through ``cut`` going from ``start`` (the
    maximum) along ``outward``, the search points in order with their ``deviance``, the last a
    wall; the wall and ``True`` when it never does."""
    beyond = np.flatnonzero(deviance > cut)
    if beyond.size == 0:
        return float(outward[-1]), True
    k = int(beyond[0])
    inner = start if k == 0 else float(outward[k - 1])
    root = optimize.brentq(lambda xi: profile(xi) - cut, inner, float(outward[k]), xtol=1e-13)
    return float(root), False


def _sections(
    likelihood: _ParetoLikelihood, shapes: NDArray, centre: NDArray, floor: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """At each shape, the least and largest scale whose log-likelihood is at least ``floor``.

    The scale's score has one root, so the likelihood rises to ``centre`` and falls after it,
    and each end is found by halving its log, every shape at once. ``e^30`` from the centre the
    log-likelihood is below any floor a contour reaches.
    """
    ends = []
    for side in (-1.0, 1.0):
        near, far = np.log(centre), np.log(centre) + side * _SECTION_SPAN
        for _ in range(_SECTION_STEPS):
            middle = 0.5 * (near + far)
            inside = likelihood(shapes, np.exp(middle)) >= floor
            near, far = np.where(inside, middle, near), np.where(inside, far, middle)
        ends.append(np.exp(near))
    return ends[0], ends[1]


@dataclass(frozen=True, eq=False)
class ShapeLikelihood:
    """The profile likelihood of the tail shape, from :func:`~superglm.shape_likelihood`.

    Attributes
    ----------
    threshold, n_above : float, int
        The threshold and the values strictly above it (counts summed).
    shape, scale, log_likelihood : float
        The maximum likelihood estimate of one shape and one scale for the excesses, with the
        shape held within ``shape_walls``, and the log-likelihood there.
    shape_walls : tuple of (float, float)
        The walls superglm holds the tail shape between.
    at_wall : {"lower", "upper"} or None
        The wall the estimate sits at, where the chi-square reading of the deviance no longer
        holds.
    level, cut : float
        The interval's coverage and its cut, the ``level`` quantile of chi-square on one degree
        of freedom.
    interval, interval_at_wall : tuple
        The profile interval ``{xi : D_p(xi) <= cut}``, and whether each end is a wall the
        profile did not rise through.
    profile : DataFrame
        ``shape``, ``deviance`` (the profile deviance ``2 (l_max - l_p(xi))``) and ``scale``
        (the scale it is attained at), on the frame's shapes.
    surface_shape, surface_scale, surface : arrays
        The deviance ``2 (l_max - l(xi, sigma))``, one row per scale and one column per shape,
        framed to hold the largest contour.
    contours : tuple of (float, float)
        Each contour's level and its cut on chi-square with two degrees of freedom.
    wald : dict
        The library's own fit at the threshold: ``shape`` with its Wald band on the bounded
        link (``lower``, ``upper``) and its ``converged`` and ``wall`` flags, as
        :func:`~superglm.threshold_stability` reports it.
    """

    threshold: float
    n_above: int
    shape: float
    scale: float
    log_likelihood: float
    shape_walls: tuple[float, float]
    at_wall: str | None
    level: float
    cut: float
    interval: tuple[float, float]
    interval_at_wall: tuple[bool, bool]
    profile: pd.DataFrame
    surface_shape: NDArray[np.float64]
    surface_scale: NDArray[np.float64]
    surface: NDArray[np.float64]
    contours: tuple[tuple[float, float], ...]
    wald: dict[str, Any]
    kind: str = "shape_likelihood"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        """Return the profile, the surface and their settings as JSON values."""
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "threshold": self.threshold,
            "n_above": self.n_above,
            "shape": _json_scalar(self.shape),
            "scale": _json_scalar(self.scale),
            "log_likelihood": _json_scalar(self.log_likelihood),
            "shape_walls": list(self.shape_walls),
            "at_wall": self.at_wall,
            "level": self.level,
            "cut": self.cut,
            "interval": _json_vector(self.interval),
            "interval_at_wall": list(self.interval_at_wall),
            "profile": _json_frame(self.profile),
            "surface_shape": _json_vector(self.surface_shape),
            "surface_scale": _json_vector(self.surface_scale),
            "surface": [_json_vector(row) for row in self.surface],
            "contours": [{"level": level, "cut": cut} for level, cut in self.contours],
            "wald": {key: _json_scalar(value) for key, value in self.wald.items()},
        }


def shape_likelihood(
    y: ArrayLike,
    threshold: float,
    *,
    sample_weight: ArrayLike | None = None,
    level: float = 0.95,
    min_claims: int = 20,
    points: int = 71,
    scale_points: int = 61,
) -> ShapeLikelihood:
    """Return the profile likelihood of a generalized Pareto shape fitted above ``threshold``.

    One scale and one shape are fitted by maximum likelihood to the excesses ``y - threshold``
    of the values strictly above it, with the shape held between the walls superglm keeps it
    in (0 and 1). The profile log-likelihood ``l_p(xi)`` is the log-likelihood maximised over
    the scale at each shape, and the profile interval is ``{xi : 2 (l_max - l_p(xi)) <= c}``,
    ``c`` the ``level`` quantile of chi-square on one degree of freedom (Coles 2001, sections
    2.6.6 and 3.3.4, Theorem 2.6). The deviance surface ``2 (l_max - l(xi, sigma))`` is framed
    to hold its 99% contour on two degrees of freedom (Theorem 2.5). Beside it the payload
    carries the library's own fit at the threshold, the one-scale tail of
    :func:`~superglm.threshold_stability`, with its Wald band on the bounded link.

    The chi-square readings assume independent excesses from a generalized Pareto law and a
    shape inside the walls: maximum likelihood is regular for shapes above -1/2 (Smith 1985,
    as Coles 2001, section 3.3.1, states it), and an estimate at a wall is not. A profile that
    reaches a wall without rising through the cut has that end at the wall, and
    ``interval_at_wall`` says so. It is a reading of how far the data let the shape move, not
    a test. Experimental: its name, arguments and return layout may change in a minor release
    without a deprecation period; its numbers are tested like the rest of superglm.

    Parameters
    ----------
    y : array-like of shape (n_rows,)
        Positive unit-free amounts.
    threshold : float
        The threshold ``u``; a value equal to it is not above it.
    sample_weight : array-like of shape (n_rows,), optional
        Whole-number counts: a count of ``k`` reads as ``k`` identical values.
    level : float, default=0.95
        Coverage of the profile interval, strictly between 0 and 1. The Wald band takes it too.
    min_claims : int, default=20
        The fewest values above ``threshold`` the fit reads, as in
        :func:`~superglm.threshold_stability`.
    points, scale_points : int, default=71 and 61
        Shapes and scales of the surface's frame; the profile is read at the shapes.

    Returns
    -------
    ShapeLikelihood

    Raises
    ------
    ValueError
        If ``level`` is not in ``(0, 1)``, a value is missing or not positive, ``threshold`` is
        not finite and positive, fewer than ``min_claims`` values lie above it, or ``points``
        or ``scale_points`` is below 2.
    """
    warn_experimental("shape_likelihood")
    z = _normal_quantile(level)
    u = _one_threshold(threshold)
    if min(points, scale_points) < 2:
        raise ValueError("points and scale_points must each be 2 or more.")
    claims = _read_claims(y, sample_weight, None)
    keep = claims.loss > u
    excess, inverse = np.unique(claims.loss[keep] - u, return_inverse=True)
    counts = np.bincount(inverse, weights=claims.counts[keep], minlength=len(excess))
    n_above = int(counts.sum())
    if n_above < max(int(min_claims), 2):
        raise ValueError(
            f"The shape likelihood needs {min_claims} or more values above its threshold "
            f"(min_claims), and {n_above} lie above {u:g}. Pass a lower threshold."
        )
    family = GeneralizedParetoLSS()
    walls = (float(family.shape_lower), float(family.shape_upper))
    likelihood = _ParetoLikelihood(excess, counts)

    def profile_at(xi: float) -> float:
        return float(likelihood.profile(xi)[0][0])

    # The maximum: the best of a search over the walls, refined between its neighbours.
    search = np.linspace(*walls, _SEARCH_POINTS)
    searched = likelihood.profile(search)[0]
    best = int(np.argmax(searched))
    refined = optimize.minimize_scalar(
        lambda xi: -profile_at(xi),
        bounds=(search[max(best - 1, 0)], search[min(best + 1, len(search) - 1)]),
        method="bounded",
        options={"xatol": 1e-12},
    )
    shape, l_max = (
        (float(refined.x), -float(refined.fun))
        if -refined.fun > searched[best]
        else (float(search[best]), float(searched[best]))
    )
    at_wall = {walls[0]: "lower", walls[1]: "upper"}.get(shape)

    def deviance(xi: float) -> float:
        return 2.0 * (l_max - profile_at(xi))

    search_deviance = 2.0 * (l_max - searched)
    sides = (np.flatnonzero(search < shape)[::-1], np.flatnonzero(search > shape))

    def end(side: NDArray[np.intp], level_cut: float) -> tuple[float, bool]:
        if side.size == 0:
            return shape, True
        return _crossing(deviance, shape, search[side], search_deviance[side], level_cut)

    cut = float(stats.chi2.ppf(level, 1))
    ends = [end(side, cut) for side in sides]
    # The frame: the shapes inside the largest contour, then the scales inside it, read at
    # shapes of their own across that span and at the maximum, however few the frame's shapes.
    contours = tuple((p, float(stats.chi2.ppf(p, 2))) for p in _SURFACE_LEVELS)
    outer = contours[-1][1]
    reach = [end(side, outer)[0] for side in sides]
    margin = _FRAME_MARGIN * (reach[1] - reach[0])
    frame_shape = np.linspace(
        max(reach[0] - margin, walls[0]), min(reach[1] + margin, walls[1]), int(points)
    )
    l_profile, s_profile = likelihood.profile(frame_shape)
    inner = np.union1d(np.linspace(reach[0], reach[1], _SEARCH_POINTS), [shape])
    l_inner, s_inner = likelihood.profile(inner)
    held = 2.0 * (l_max - l_inner) <= outer
    low, high = _sections(likelihood, inner[held], s_inner[held], l_max - 0.5 * outer)
    span = math.log(float(high.max())) - math.log(float(low.min()))
    frame_scale = np.exp(
        np.linspace(
            math.log(float(low.min())) - _FRAME_MARGIN * span,
            math.log(float(high.max())) + _FRAME_MARGIN * span,
            int(scale_points),
        )
    )
    surface = np.stack([2.0 * (l_max - likelihood(xi, frame_scale)) for xi in frame_shape], axis=1)

    model = _classical_tail()
    rows = np.arange(len(excess))
    _, foreign = _fit_quietly(
        model, "fit", pd.DataFrame(index=rows), excess, counts, None, rows, {}
    )
    _reemit(foreign)
    fit = _estimates(model, u, z, None)
    wald = {
        "shape": fit["shape"],
        "lower": fit["shape_lower"],
        "upper": fit["shape_upper"],
        "scale": fit["scale"],
        "converged": fit["converged"],
        "wall": fit["wall"],
    }
    return ShapeLikelihood(
        threshold=u,
        n_above=n_above,
        shape=shape,
        scale=likelihood.scale_at(shape),
        log_likelihood=l_max,
        shape_walls=walls,
        at_wall=at_wall,
        level=float(level),
        cut=cut,
        interval=(ends[0][0], ends[1][0]),
        interval_at_wall=(ends[0][1], ends[1][1]),
        profile=pd.DataFrame(
            {"shape": frame_shape, "deviance": 2.0 * (l_max - l_profile), "scale": s_profile}
        ),
        surface_shape=frame_shape,
        surface_scale=frame_scale,
        surface=surface,
        contours=contours,
        wald=wald,
    )


# --------------------------------------------------------------------------- #
# Mean excess of a splice
# --------------------------------------------------------------------------- #


def _book_excess(
    u: float,
    thresholds: NDArray[np.float64],
    law: tuple,
    counts: NDArray[np.float64],
    *,
    method: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The expected count above each threshold ``v``, ``sum_i w_i S_i(v)``, and the rows'
    mean excess there, ``sum_i w_i S_i e_i / sum_i w_i S_i``, from one prediction of their laws.

    The mean is weighted by ``w_i exp(log S_i - max_k log S_k)``, so a survival float64 cannot
    hold leaves the mean finite where the count is 0.
    """
    rows = len(counts)
    family, body, valid = law[0], law[2], law[-1]
    log_norm = np.full(rows, np.nan)
    log_norm[valid] = _log_window(family, 0.0, u, body[valid])
    log_q: NDArray[np.float64] | None = None
    if method == "layer":
        log_q = np.full(rows, np.nan)
        log_q[valid] = _log_window(family, u, np.inf, body[valid])
    above = np.empty(len(thresholds))
    mean = np.empty(len(thresholds))
    for j, v in enumerate(thresholds):
        log_survival, excess = _log_survival_and_mean_excess(
            u, np.full(rows, v), law, log_norm, method=method, log_q=log_q
        )
        with np.errstate(invalid="ignore", over="ignore"):
            weight = counts * np.exp(log_survival - np.max(log_survival))
            mean[j] = np.where(weight > 0.0, weight * excess, 0.0).sum() / weight.sum()
        above[j] = counts @ np.exp(log_survival)
    return above, mean


def _weighted_sample_curve(
    values: NDArray[np.float64], weights: NDArray[np.float64], thresholds: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Case-weighted empirical mean excess ``sum_{y > v} w (y - v) / sum_{y > v} w``."""
    distinct, inverse = np.unique(values, return_inverse=True)
    counts = np.bincount(inverse, weights=weights, minlength=len(distinct))
    curve = np.full(len(thresholds), np.nan)
    reached = thresholds < distinct[-1]
    if np.any(reached):
        with np.errstate(divide="ignore", invalid="ignore"):
            table = _mean_excess_table(distinct, counts, thresholds[reached], 1.0)
        curve[reached] = table["mean_excess"].to_numpy()
    return curve


def _sample_curve(values: NDArray[np.float64], thresholds: NDArray[np.float64]) -> NDArray:
    """A sample's empirical mean excess at ``thresholds``, by :func:`~superglm.mean_excess`'s own
    sweep; NaN where no value lies above. The data's curve and every redraw's are read by it."""
    distinct, counts = np.unique(values, return_counts=True)
    curve = np.full(len(thresholds), np.nan)
    reached = thresholds < distinct[-1]
    if np.any(reached):
        with np.errstate(divide="ignore", invalid="ignore"):
            table = _mean_excess_table(
                distinct, counts.astype(np.float64), thresholds[reached], 1.0
            )
        curve[reached] = table["mean_excess"].to_numpy()
    return curve


@dataclass(frozen=True, eq=False)
class SpliceMeanExcess:
    """The data's mean excess against a fitted splice's, from :func:`~superglm.splice_mean_excess`.

    Attributes
    ----------
    figure : MeanExcessFigure or None
        The data's mean excess with its pointwise band (``figure.table``) at the thresholds
        with 2 or more values above, the straight line of one scale and one shape fitted
        above the splice's threshold (``figure.line``, ``None`` with fewer than ``min_above``
        values above it), and where few values remain (``figure.shaded_from``). ``None`` where
        no threshold of the grid has 2 values above it: the table and the band still read.
    table : DataFrame
        One row per threshold: ``threshold``; ``n_above`` and ``mean_excess``, the data's
        count above it and mean excess (NaN with none above); ``splice``, the splice's own
        mean excess over the rows; ``expected_above``, the count the splice expects above the
        threshold; ``band_lower`` and ``band_upper``, the band for the whole curve; and
        ``outside``, whether the data's mean excess leaves it. The band is NaN, and
        ``outside`` false, at a threshold the data or some redraw has no value above. The
        edges bound where a curve's statistic passes the rank, so a lower edge can lie below
        0 though no mean excess does; clipping it at 0 for display changes no decision.
    threshold, method : float, str
        The splice's threshold and method.
    redraws, alpha, seed : int, float, int
        The band's redraws of the rows from the splice, its level and its seed.
    band_scale : float or None
        Barnard's rank of the redraws' largest scaled deviations: how many of a point's
        quantile half-widths the band reaches. ``None`` without a band.
    outside, band_points : int
        Thresholds outside the band, and thresholds the band covers.
    """

    figure: MeanExcessFigure | None
    table: pd.DataFrame
    threshold: float
    method: str
    redraws: int
    alpha: float
    seed: int
    band_scale: float | None
    outside: int
    band_points: int
    kind: str = "splice_mean_excess"
    schema_version: int = SCHEMA_VERSION

    @property
    def flagged(self) -> bool:
        """Whether the data's mean excess leaves the band somewhere."""
        return self.outside > 0

    def to_json(self) -> dict[str, Any]:
        """Return the curves, the band and their settings as JSON values."""
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "threshold": self.threshold,
            "method": self.method,
            "figure": None if self.figure is None else self.figure.to_json(),
            "table": _json_frame(self.table),
            "redraws": self.redraws,
            "alpha": self.alpha,
            "seed": self.seed,
            "band_scale": None if self.band_scale is None else _json_level(self.band_scale),
            "outside": self.outside,
            "flagged": self.flagged,
            "band_points": self.band_points,
        }


def _counts_above(
    values: NDArray[np.float64], counts: NDArray[np.float64], grid: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The weighted count of values strictly above each threshold of ``grid``."""
    order = np.argsort(values, kind="stable")
    tail = np.concatenate([np.cumsum(counts[order][::-1])[::-1], [0.0]])
    return tail[np.searchsorted(values[order], grid, side="right")]


def splice_mean_excess(
    splice: Splice,
    X: FrameLike,
    y: ArrayLike,
    *,
    sample_weight: ArrayLike | None = None,
    offsets: Mapping[str, ArrayLike] | None = None,
    thresholds: ArrayLike | None = None,
    max_points: int = 60,
    min_above: int = 30,
    few_claims: int = 50,
    redraws: int = _REDRAWS,
    alpha: float = 0.05,
    seed: int = _SEED,
) -> SpliceMeanExcess:
    """Return the data's mean excess against a fitted splice's own, with a band for the curve.

    The data's curve is the empirical mean excess of ``y`` (with the straight line of a
    one-scale tail fitted above the splice's threshold). The splice's curve over the rows is
    ``sum_i w_i int_v^inf S_i(t) dt / sum_i w_i S_i(v)``, the mean excess of the rows' mixture
    (Ghosh and Resnick 2010, section 1), with each row's integral ``E (Y_i - v)+`` read in
    closed form from one prediction of its law: the tail's ``q S_tail (sigma + xi x) / (1 -
    xi)`` above the threshold, and below it :meth:`~superglm.Splice.predict_mean_excess`'s
    body layer and tail. That equals the count-weighted mean of the rows' own mean excesses,
    ``sum w S e / sum w S``, read without predicting the rows again at every threshold, and it
    is formed with weights ``w S`` scaled by the largest, so it stays finite where every ``S``
    is below float64's range.

    The band: ``redraws`` times, every row is drawn again from the splice's law (one draw per
    literal row, through its quantile function at a uniform) and its empirical mean excess read
    at the same thresholds by the same sweep as the data's. The band is their directional
    quantile envelope with the data's curve ranked among them (Myllymaki, Mrkvicka, Grabarnik,
    Seijo and Hahn 2017, *JRSS B* 79(2); the band of :func:`~superglm.mean_reliability`): a
    splice that is right leaves it with chance at most ``alpha`` whatever the number of
    thresholds, and since it compares the data with the splice rather than with a line, it
    holds when the tail's scale has inputs. That rank argument needs the data's curve and the
    redraws' exchangeable, so nothing that sets them apart may come from ``y``: the default
    thresholds are drawn from the splice, and a threshold is in the band only where every
    curve, the data's and each redraw's, has a value above it. It assumes independent rows and
    a tail shape below 1, where the mean excess is finite; it reads the rows the splice was
    fitted on, as threshold choice does, so it is conservative.
    Experimental: its name, arguments and return layout may change in a minor release without a
    deprecation period; its numbers are tested like the rest of superglm.

    Parameters
    ----------
    splice : Splice
        A fitted splice.
    X : DataFrame
        The rows, usually the ones the splice was fitted on.
    y : array-like of shape (n_rows,)
        Positive amounts, one per row.
    sample_weight : array-like, optional
        Whole-number counts of identical rows; rows of count zero are left out.
    offsets : mapping, optional
        New-row values of array offsets, keyed as :class:`~superglm.Splice` answers take them.
    thresholds : array-like, optional
        The thresholds to read, all of them, as given. Choose them without looking at ``y``:
        thresholds read from the data set its curve apart from the redraws, and the band then
        flags a right splice more often than ``alpha``.
    max_points, min_above : int, default=60 and 30
        The default thresholds: :func:`~superglm.mean_excess`'s default candidates, up to
        ``max_points`` with at least ``min_above`` values above each, of one more draw of the
        rows from the splice, on a stream of its own. ``min_above`` is also the fewest values
        of ``y`` above the splice's threshold the straight line is fitted to.
    few_claims : int, default=50
        Where the figure starts shading: the first threshold with fewer values above.
    redraws : int, default=99
        Redraws of the rows behind the band.
    alpha : float, default=0.05
        The chance a right splice leaves the band.
    seed : int, default=42
        The seed of the redraws and of the draw the default thresholds come from.

    Returns
    -------
    SpliceMeanExcess

    Raises
    ------
    TypeError
        If ``splice`` is not a :class:`~superglm.Splice`.
    RuntimeError
        If the splice is not fitted.
    ValueError
        If a piece was refitted outside the splice, the rows or amounts are
        refused as the splice's answers refuse them, the default draw leaves no candidate
        with ``min_above`` values above it, no threshold has 2 values of ``y`` above it,
        ``alpha`` lies outside ``[1e-12, 0.5]``, or there are too few redraws for Barnard's rank
        at ``alpha``.
    """
    warn_experimental("splice_mean_excess")
    _fitted_splice(splice, "splice_mean_excess")
    count = _check_band(redraws, alpha, "splice_mean_excess")
    rows = splice._scored_rows(X, y, sample_weight, None, offsets, "splice_mean_excess")
    u = splice.threshold
    is_frequency = splice.weight_semantics == "frequency"
    is_case = splice.weight_semantics == "case"
    literal = (
        _occurrences(rows.counts) if is_frequency else np.arange(len(rows.response), dtype=np.intp)
    )
    drawn_law = _taken(rows.law, literal)
    family, body, valid = rows.law[0], rows.law[2], rows.law[-1]
    # The body's mass below u, once: every redraw reads the same law.
    log_norm = np.full(len(valid), np.nan)
    log_norm[valid] = _log_window(family, 0.0, u, body[valid])
    drawn_norm = log_norm[literal]

    def redraw(rng: np.random.Generator) -> NDArray[np.float64]:
        uniforms = rng.uniform(_UNIFORM_MARGIN, 1.0 - _UNIFORM_MARGIN, len(literal))
        return _law_quantile(u, uniforms, drawn_law, drawn_norm)

    if thresholds is None:
        stream = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        drawn = mean_excess(redraw(stream), max_points=max_points, min_above=min_above)
        grid = drawn.table["threshold"].to_numpy()
    else:
        grid = _explicit_thresholds(thresholds)
    # The pointwise figure needs integer counts and 2 values above a threshold for its Wald SE;
    # under non-unit case weights it is left out, and the weighted table and whole-curve band read.
    figure = None
    non_unit_case = is_case and not np.all(rows.counts == 1.0)
    if not non_unit_case and np.any(_counts_above(rows.response, rows.counts, grid) >= 2.0):
        data = mean_excess(rows.response, rows.counts, thresholds=grid, min_above=2)
        enough = float(rows.counts[rows.response > u].sum()) >= min_above
        figure = data.figure(u if enough else None, few_claims=few_claims)
    expected, curve = _book_excess(u, grid, rows.law, rows.counts, method=splice.method)

    values = rows.response[literal]
    if non_unit_case:
        observed = _weighted_sample_curve(values, rows.counts, grid)
    else:
        observed = _sample_curve(values, grid)
    n_above = len(values) - np.searchsorted(np.sort(values), grid, side="right")
    rng = np.random.default_rng(seed)
    curves = np.stack(
        [
            _weighted_sample_curve(redraw(rng), rows.counts, grid)
            if non_unit_case
            else _sample_curve(redraw(rng), grid)
            for _ in range(count)
        ]
    )
    covered = np.isfinite(observed) & np.all(np.isfinite(curves), axis=0)
    lower = np.full(len(grid), np.nan)
    upper = np.full(len(grid), np.nan)
    scale = None
    if np.any(covered):
        lower[covered], upper[covered], scale = directional_envelope(
            curves[:, covered], alpha, observed=observed[covered]
        )
    outside = covered & ((observed < lower) | (observed > upper))
    table = pd.DataFrame(
        {
            "threshold": grid,
            "n_above": n_above,
            "mean_excess": observed,
            "splice": curve,
            "expected_above": expected,
            "band_lower": lower,
            "band_upper": upper,
            "outside": outside,
        }
    )
    return SpliceMeanExcess(
        figure=figure,
        table=table,
        threshold=u,
        method=splice.method,
        redraws=count,
        alpha=float(alpha),
        seed=int(seed),
        band_scale=scale,
        outside=int(np.count_nonzero(outside)),
        band_points=int(np.count_nonzero(covered)),
    )


# --------------------------------------------------------------------------- #
# Tail Q-Q plot
# --------------------------------------------------------------------------- #


class _Unsampled(Exception):  # noqa: N818 - the band falls back, not a fault
    """No replicate could be drawn; ``note`` is why, in the payload's words."""

    def __init__(self, note: str) -> None:
        super().__init__(note)
        self.note = note


_UNSAMPLED = (
    "The fit's uncertainty could not be sampled, so the band keeps the level for known "
    "parameters, which flags a right model too often on rows held out from the fit."
)


def _tail_replicates(
    splice: Splice,
    X: FrameLike,
    positions: NDArray[np.intp],
    literal: NDArray[np.intp],
    theta: NDArray[np.float64],
    offsets: Mapping[str, ArrayLike] | None,
    count: int,
    seed: int,
) -> NDArray[np.float64]:
    """Each replicate's sorted exponential scores ``E = -log S(x)`` of the values above the
    threshold: the tail probability ``1 - e^-E`` and its survival ``e^-E`` both read from it.

    ``positions`` are the rows of ``X`` above the threshold, ``literal`` each literal value's
    row among them and ``theta`` its fitted tail. A replicate draws the tail's coefficients
    from its posterior at fixed smoothing, pushes them to the rows, draws each excess at its
    draw's parameters and scores it at the fitted ones, as the observed values are scored.
    """
    fitted = splice.tail_._require_fitted()
    try:
        draws = posterior_draws(fitted, count, covariance="fixed", seed=seed)
    except ValueError as refused:
        raise _Unsampled(_UNSAMPLED) from refused
    frame = as_eager_frame(as_eager_frame(X).take_rows(positions))
    blocks = posterior_parameters(
        fitted,
        frame,
        draws,
        offsets=piece_offsets(offsets, "tail", positions),
        name_levels=False,
    )
    drawn = np.concatenate([block for _, block in blocks], axis=1)[:, literal]
    if not np.all(np.isfinite(drawn)):
        raise _Unsampled(_UNSAMPLED)
    family = cast(GeneralizedParetoLSS, fitted.family)
    uniforms = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    levels = uniforms.uniform(_UNIFORM_MARGIN, 1.0 - _UNIFORM_MARGIN, (count, len(literal)))
    excess = family.quantile(levels.ravel(), drawn.reshape(-1, drawn.shape[-1]))
    scores = -family.log_window_probability(excess, np.inf, np.tile(theta, (count, 1)))
    return np.sort(scores.reshape(count, len(literal)), axis=1)


@dataclass(frozen=True, eq=False)
class TailQQ:
    """Values above the threshold on the exponential scale, from :func:`~superglm.tail_qq`.

    ``observed`` are the sorted ``E = -log(S(y) / S(u))``, ``theoretical`` the Beta medians of
    the order statistics on the exponential scale, and ``band_lower``, ``band_upper`` the band,
    each at the order statistics ``index`` names: up to ``max_points`` evenly spaced, the 10
    lowest and highest, and those outside the band, whose ``shown_outside`` is true. ``outside``
    counts every order statistic outside, and ``flagged`` is ``outside > 0``. An order statistic
    is outside when its two-sided Beta tail is below ``local_level`` (its log
    ``log_local_level``), the rule a replicate's statistic is read by; ``level_source`` says
    whether the level is the known-parameter one (``"known"``) or Barnard's over replicates
    (``"simulated"``), and ``note`` why a held-out check kept the known one.
    """

    n: int
    threshold: float
    alpha: float
    index: NDArray[np.intp]
    theoretical: NDArray[np.float64]
    observed: NDArray[np.float64]
    band_lower: NDArray[np.float64]
    band_upper: NDArray[np.float64]
    shown_outside: NDArray[np.bool_]
    outside: int
    local_level: float | None
    log_local_level: float
    level_source: str
    n_draws: int
    note: str | None
    kind: str = "tail_qq"
    schema_version: int = SCHEMA_VERSION

    @property
    def flagged(self) -> bool:
        """Whether some value lies outside the band."""
        return self.outside > 0

    def to_json(self) -> dict[str, Any]:
        """Return the points, the band and the level as JSON values."""
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "n": self.n,
            "threshold": self.threshold,
            "alpha": self.alpha,
            "index": [int(i) for i in self.index],
            "theoretical": _json_vector(self.theoretical),
            "observed": _json_vector(self.observed),
            "band_lower": _json_vector(self.band_lower),
            "band_upper": _json_vector(self.band_upper),
            "shown_outside": [bool(flag) for flag in self.shown_outside],
            "outside": self.outside,
            "flagged": self.flagged,
            "local_level": None if self.local_level is None else _json_level(self.local_level),
            "log_local_level": _json_level(self.log_local_level),
            "level_source": self.level_source,
            "n_draws": self.n_draws,
            "note": self.note,
        }


def tail_qq(
    splice: Splice,
    X: FrameLike,
    y: ArrayLike,
    *,
    sample_weight: ArrayLike | None = None,
    offsets: Mapping[str, ArrayLike] | None = None,
    alpha: float = 0.05,
    parameter_uncertainty: bool = False,
    redraws: int = _REDRAWS,
    seed: int = _SEED,
    max_points: int = QQ_DISPLAY_POINTS,
) -> TailQQ:
    """Return the tail Q-Q check: each value above the threshold on its own tail's scale.

    A value ``y > u`` goes to ``E = -log(S(y) / S(u)) = (1 / xi) log(1 + xi (y - u) / sigma)``
    under its row's fitted tail, which is standard exponential when the tail is right whatever
    the row's inputs (Coles 2001, section 6.2.3). The sorted ``E`` are drawn against exponential
    quantiles with the equal local levels band (:func:`superglm.equal_local_levels_band`;
    Aldor-Noiman et al. 2013), which holds for every point at once: at the known-parameter
    level by default, the level for the rows the tail was fitted on, where it is conservative.
    On rows held out from the fit pass ``parameter_uncertainty=True``: ``redraws`` replicates
    draw the tail's coefficients from its posterior, redraw each excess and score it at the
    fitted tail, and the level is Barnard's over their statistics (Moran, Blei and Ranganath
    2024), as the editor's Q-Q plot reads it. The check assumes independent rows and complete
    values above the threshold; it reads only the tail, so it says nothing about the chance of
    being above. Experimental: its name, arguments and return layout may change in a minor
    release without a deprecation period; its numbers are tested like the rest of superglm.

    Parameters
    ----------
    splice : Splice
        A fitted splice.
    X : DataFrame
        The rows.
    y : array-like of shape (n_rows,)
        Positive amounts, one per row; those above the threshold are read.
    sample_weight : array-like, optional
        Whole-number counts of identical rows.
    offsets : mapping, optional
        New-row values of array offsets, keyed as :class:`~superglm.Splice` answers take them.
    alpha : float, default=0.05
        The chance a right tail leaves the band: 0.01, 0.05 or 0.1.
    parameter_uncertainty : bool, default=False
        Read the level from posterior replicates, for rows held out from the fit.
    redraws : int, default=99
        Replicates behind a simulated level.
    seed : int, default=42
        The replicates' seed.
    max_points : int, default=800
        Order statistics sent evenly, besides the ends and those outside the band.

    Returns
    -------
    TailQQ

    Raises
    ------
    TypeError
        If ``splice`` is not a :class:`~superglm.Splice`.
    RuntimeError
        If the splice is not fitted.
    ValueError
        If a piece was refitted outside the splice, the rows are refused as
        the splice's answers refuse them, no value lies above the threshold, ``alpha`` is not
        0.01, 0.05 or 0.1, or there are too few redraws for Barnard's rank at ``alpha``.
    """
    warn_experimental("tail_qq")
    _fitted_splice(splice, "tail_qq")
    count = _check_band(redraws, alpha, "tail_qq")
    rows = splice._scored_rows(X, y, sample_weight, None, offsets, "tail_qq")
    u = splice.threshold
    above = np.flatnonzero(rows.response > u)
    if above.size == 0:
        raise ValueError(
            f"No value in these rows lies above the threshold {u:g}, so there is no tail Q-Q "
            "plot. Pass rows with values above it."
        )
    is_frequency = splice.weight_semantics == "frequency"
    is_case = splice.weight_semantics == "case"
    non_unit_case = is_case and not np.all(rows.counts == 1.0)
    tail_take = (
        _occurrences(rows.counts[above]) if is_frequency else np.arange(len(above), dtype=np.intp)
    )
    literal = above[tail_take]
    tail_family, theta = rows.law[1], rows.law[3][literal]
    scale = -tail_family.log_window_probability(rows.response[literal] - u, np.inf, theta)
    order = np.argsort(scale, kind="stable")
    e = np.asarray(scale[order], dtype=np.float64)
    p = -np.expm1(-e)
    n = len(e)
    known = equal_local_levels_band(n, alpha=alpha)
    level, source, n_draws, note = float(known.local_level), "known", 0, None
    log_level = math.log(level)
    if parameter_uncertainty:
        try:
            block = _tail_replicates(
                splice,
                X,
                rows.positions[above],
                tail_take,
                theta,
                offsets,
                count,
                int(seed),
            )
        except _Unsampled as unsampled:
            note = unsampled.note
        else:
            # Each order statistic's two tails are read on their own sides, the survival from
            # the score itself, so a score past float64's resolution of 1 keeps a finite level.
            probability = -np.expm1(-block)
            level = _monte_carlo_order_statistic_level(probability, alpha=alpha, log_q=-block)
            log_level = (
                _monte_carlo_order_statistic_level(probability, alpha=alpha, log=True, log_q=-block)
                if level < _LOG_BELOW
                else math.log(level)
            )
            source, n_draws = "simulated", count
    if non_unit_case:
        case_note = (
            "Case weights entered the fit, not the order statistics: tail_qq evaluates one "
            "unit-law exponential score per physical row above u."
        )
        if source == "simulated":
            case_note += (
                " Parameter uncertainty reflects the weighted log-likelihood Hessian rather "
                "than a sandwich covariance."
            )
        note = case_note if note is None else f"{case_note} {note}"
    deep = log_level < math.log(_LOG_BELOW)
    log_lower = (
        _log_band_lower(n, log_level)
        if deep
        else np.log(
            known.lower if source == "known" else band_at_level(n, level, alpha=alpha).lower
        )
    )
    lower = -np.log1p(-np.exp(log_lower))
    upper = -log_lower[::-1]
    # The edges only screen: an order statistic is outside when its own Beta tail is below the
    # level, the rule a replicate's statistic is read by, so a tie with the level is inside.
    screened = np.flatnonzero((e < lower) | (e > upper))
    rank, survival = screened.astype(np.float64) + 1.0, -e[screened]
    tails = (
        _log_beta_tail_levels(p[screened], rank, n, survival) < log_level
        if deep
        else _beta_tail_levels(p[screened], rank, n, np.exp(survival)) < level
    )
    outside = np.zeros(n, dtype=bool)
    outside[screened[tails]] = True
    ends = np.r_[np.arange(min(_QQ_ENDS, n)), np.arange(max(n - _QQ_ENDS, 0), n)]
    farthest = [int(np.argmax(gap)) for gap in (lower - e, e - upper) if np.any(gap > 0.0)]
    shown = np.r_[_evenly(np.flatnonzero(outside), int(max_points)), np.asarray(farthest, np.intp)]
    index = np.union1d(np.union1d(_evenly(np.arange(n), int(max_points)), ends), shown)
    index = index.astype(np.intp)
    return TailQQ(
        n=n,
        threshold=u,
        alpha=float(alpha),
        index=index,
        theoretical=-np.log1p(-known.median[index]),
        observed=e[index],
        band_lower=lower[index],
        band_upper=upper[index],
        shown_outside=outside[index],
        outside=int(np.count_nonzero(outside)),
        local_level=None if deep else level,
        log_local_level=log_level,
        level_source=source,
        n_draws=n_draws,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Chance above the threshold
# --------------------------------------------------------------------------- #


def _posterior_chances(
    splice: Splice,
    X: FrameLike,
    positions: NDArray[np.intp],
    law: tuple,
    offsets: Mapping[str, ArrayLike] | None,
    count: int,
    seed: int,
) -> NDArray[np.float64]:
    """Each replicate's chance above the threshold on every row, ``(count, rows)``, its piece's
    coefficients drawn from the fit's posterior at fixed smoothing: the exceedance model's, its
    linear predictor shifted and pushed through its own inverse link as its replicates are
    (:func:`superglm.inference.checks.glm_null_replicates`), in the split method; or the
    body's, whose mass above the threshold is the chance in the layer method."""
    family = law[0]
    frame = as_eager_frame(as_eager_frame(X).take_rows(positions))
    # A fitted SuperGLM's distribution and link are set at fit (model/base.py), not declared.
    exceedance: Any = splice.exceedance_
    try:
        if exceedance is not None:
            supplied = {} if offsets is None else dict(offsets)
            if "exceedance" in supplied and not isinstance(supplied["exceedance"], str):
                supplied["exceedance"] = np.asarray(supplied["exceedance"])[positions]
            offset = splice._exceedance_offset(frame, supplied)
            selected = _drawn_columns(exceedance)
            delta = _coefficient_deltas(exceedance, selected, count, np.random.default_rng(seed))
            chances = exceedance_chances(exceedance, frame, offset, selected, delta)[0]
        else:
            fitted = splice.body_._require_fitted()
            draws = posterior_draws(fitted, count, covariance="fixed", seed=seed)
            chances = np.empty((count, len(positions)))
            blocks = posterior_parameters(
                fitted,
                frame,
                draws,
                offsets=piece_offsets(offsets, "body", positions),
                name_levels=False,
            )
            for span, theta in blocks:
                width = theta.shape[1]
                flat = theta.reshape(-1, theta.shape[-1])
                chances[:, span] = layer_chance(family, splice.threshold, flat).reshape(
                    count, width
                )
    except ValueError as refused:
        raise _Unsampled(_UNSAMPLED) from refused
    if not np.all(np.isfinite(chances)):
        raise _Unsampled(_UNSAMPLED)
    return chances


@dataclass(frozen=True, eq=False)
class ChanceAbove:
    """The observed share above the threshold by steps of the predicted chance, from
    :func:`~superglm.chance_above`.

    Attributes
    ----------
    steps : DataFrame
        One row per step of rows with near chances, in increasing order: ``rows`` (counts
        summed), ``chance_low`` and ``chance_high`` (the least and largest chance in it),
        ``predicted`` (its mean chance), ``observed`` (its share above), ``band_lower`` and
        ``band_upper`` (the band for every step at once) and ``outside``. The edges bound where
        a curve's statistic passes the rank, so an edge can lie outside ``[0, 1]`` though no
        share does; clipping it to ``[0, 1]`` for display changes no decision.
    threshold, method, source : float, str, str
        The splice's threshold and method, and where the chance comes from: ``"exceedance
        model"`` (split) or ``"body"`` (layer).
    observed_share, predicted_share : float
        The share above over all rows, and the mean chance.
    n_rows, n_above : int
        Rows read and rows above the threshold, counts summed.
    redraws, alpha, seed : int, float, int
        The band's redraws, its level and its seed.
    band_source : {"model_law", "holdout_predictive"}
        Whether the redraws kept the fitted chances or drew them from the posterior.
    band_scale : float
        Barnard's rank of the redraws' largest scaled deviations.
    outside : int
        Steps outside the band; ``flagged`` is ``outside > 0``.
    note : str or None
        Why a held-out check kept the fitted chances.
    """

    steps: pd.DataFrame
    threshold: float
    method: str
    source: str
    observed_share: float
    predicted_share: float
    n_rows: int
    n_above: int
    redraws: int
    alpha: float
    seed: int
    band_source: str
    band_scale: float
    outside: int
    note: str | None
    kind: str = "chance_above"
    schema_version: int = SCHEMA_VERSION

    @property
    def flagged(self) -> bool:
        """Whether some step's share leaves the band."""
        return self.outside > 0

    def to_json(self) -> dict[str, Any]:
        """Return the steps, the band and their settings as JSON values."""
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "threshold": self.threshold,
            "method": self.method,
            "source": self.source,
            "steps": _json_frame(self.steps),
            "observed_share": _json_scalar(self.observed_share),
            "predicted_share": _json_scalar(self.predicted_share),
            "n_rows": self.n_rows,
            "n_above": self.n_above,
            "redraws": self.redraws,
            "alpha": self.alpha,
            "seed": self.seed,
            "band_source": self.band_source,
            "band_scale": _json_level(self.band_scale),
            "outside": self.outside,
            "flagged": self.flagged,
            "note": self.note,
        }


def chance_above(
    splice: Splice,
    X: FrameLike,
    y: ArrayLike,
    *,
    sample_weight: ArrayLike | None = None,
    offsets: Mapping[str, ArrayLike] | None = None,
    steps: int = 10,
    alpha: float = 0.05,
    parameter_uncertainty: bool = False,
    redraws: int = _REDRAWS,
    seed: int = _SEED,
) -> ChanceAbove:
    """Return the observed share above the threshold against the predicted chance, by steps.

    Each row's chance ``q = P(Y > u)`` comes from the splice: its exceedance model in the split
    method, the body's own mass above ``u`` in the layer method. The rows fall into ``steps``
    steps of equal rows by ``q``, every tied chance in one step (the equal-mass bins of the
    library's other reliability tables), and each step's share of values above ``u`` is set
    against its mean chance: the reliability diagram of the event ``Y > u``. In the layer
    method a gap says the body's mass above the threshold is off, the reading
    :meth:`~superglm.Splice.summary` names.

    The band: ``redraws`` times, each row's event is drawn again, ``Binomial(count, q)``, at its
    fitted chance, or on rows held out from the fit (``parameter_uncertainty=True``) at a chance
    pushed from coefficients drawn from the piece's posterior at fixed smoothing (Moran, Blei
    and Ranganath 2024). The band is the redrawn shares' directional quantile envelope with the
    observed shares ranked among them (Myllymaki et al. 2017), so a right chance leaves it with
    chance at most ``alpha`` over all steps at once. It assumes independent rows and that each
    row's side of the threshold is observed. Experimental: its name, arguments and return
    layout may change in a minor release without a deprecation period; its numbers are tested
    like the rest of superglm.

    Parameters
    ----------
    splice : Splice
        A fitted splice.
    X : DataFrame
        The rows.
    y : array-like of shape (n_rows,)
        Positive amounts, one per row.
    sample_weight : array-like, optional
        Whole-number counts of identical rows.
    offsets : mapping, optional
        New-row values of array offsets, keyed as :class:`~superglm.Splice` answers take them.
    steps : int, default=10
        Steps of equal rows; tied chances can leave fewer.
    alpha : float, default=0.05
        The chance a right model leaves the band.
    parameter_uncertainty : bool, default=False
        Draw each redraw's chances from the posterior, for rows held out from the fit.
    redraws : int, default=99
        Redraws behind the band.
    seed : int, default=42
        The redraws' seed.

    Returns
    -------
    ChanceAbove

    Raises
    ------
    TypeError
        If ``splice`` is not a :class:`~superglm.Splice`.
    RuntimeError
        If the splice is not fitted.
    ValueError
        If a piece was refitted outside the splice, the rows are refused as
        the splice's answers refuse them, ``steps`` is below 1, ``alpha`` lies outside
        ``[1e-12, 0.5]``, or there are too few redraws for Barnard's rank at ``alpha``.
    """
    warn_experimental("chance_above")
    _fitted_splice(splice, "chance_above")
    count = _check_band(redraws, alpha, "chance_above")
    if int(steps) < 1:
        raise ValueError(f"steps must be 1 or more; got {steps!r}")
    rows = splice._scored_rows(X, y, sample_weight, None, offsets, "chance_above")
    u = splice.threshold
    q = rows.law[4]
    weight = rows.counts
    is_frequency = splice.weight_semantics == "frequency"
    non_unit_case = splice.weight_semantics == "case" and not np.all(weight == 1.0)
    trials = weight.astype(np.int64) if is_frequency else None
    events = weight * (rows.response > u)
    _, codes = np.unique(score_bins(q, weight, int(steps)), return_inverse=True)
    width = int(codes.max()) + 1
    size = np.bincount(codes, weight, width)
    predicted = np.bincount(codes, weight * q, width) / size
    observed = np.bincount(codes, events, width) / size

    band_source: Literal["model_law", "holdout_predictive"] = "model_law"
    note = None
    chances = None
    outcome_seed = np.random.SeedSequence(seed, spawn_key=(1,))
    if parameter_uncertainty:
        try:
            chances = _posterior_chances(
                splice, X, rows.positions, rows.law, offsets, count, int(seed)
            )
            band_source = "holdout_predictive"
        except _Unsampled as unsampled:
            note = unsampled.note
    if non_unit_case:
        case_note = "Case-weighted exceedance shares with one Bernoulli draw per physical row."
        if band_source == "holdout_predictive":
            case_note += (
                " Parameter uncertainty reflects the weighted log-likelihood Hessian rather "
                "than a sandwich covariance."
            )
        note = case_note if note is None else f"{case_note} {note}"
    rng = np.random.default_rng(outcome_seed)
    if is_frequency:
        assert trials is not None
        sims = np.stack(
            [
                np.bincount(
                    codes, rng.binomial(trials, q if chances is None else chances[b]), width
                )
                / size
                for b in range(count)
            ]
        )
    else:
        sims = np.stack(
            [
                np.bincount(
                    codes,
                    weight * rng.binomial(1, q if chances is None else chances[b]),
                    width,
                )
                / size
                for b in range(count)
            ]
        )
    lower, upper, scale = directional_envelope(sims, alpha, observed=observed)
    outside = (observed < lower) | (observed > upper)
    table = pd.DataFrame(
        {
            "rows": size,
            "chance_low": pd.Series(q).groupby(codes).min().to_numpy(),
            "chance_high": pd.Series(q).groupby(codes).max().to_numpy(),
            "predicted": predicted,
            "observed": observed,
            "band_lower": lower,
            "band_upper": upper,
            "outside": outside,
        }
    )
    total = float(weight.sum())
    n_rows_count = int(round(total)) if is_frequency else len(weight)
    n_above_count = (
        int(round(float(events.sum())))
        if is_frequency
        else int(np.count_nonzero(rows.response > u))
    )
    return ChanceAbove(
        steps=table,
        threshold=u,
        method=splice.method,
        source="exceedance model" if splice.method == "split" else "body",
        observed_share=float(events.sum()) / total,
        predicted_share=float(weight @ q) / total,
        n_rows=n_rows_count,
        n_above=n_above_count,
        redraws=count,
        alpha=float(alpha),
        seed=int(seed),
        band_source=band_source,
        band_scale=float(scale),
        outside=int(np.count_nonzero(outside)),
        note=note,
    )
