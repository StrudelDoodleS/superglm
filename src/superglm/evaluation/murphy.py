"""Murphy diagrams: where along the outcome scale one model beats another.

Every consistent score for a functional is a mixture of elementary scores, one per cut-off
``theta`` (Ehm, Gneiting, Jordan and Krueger 2016, *JRSS B* 78(3)), so the mean elementary
score against ``theta`` shows which model wins for each decision "act on the rows whose
prediction is above ``theta``".

* **Quantiles** at level ``alpha``:
  ``S_alpha^theta(x, y) = (1 - alpha) 1{y <= theta < x} + alpha 1{x <= theta < y}``, which
  integrates over ``theta`` to the pinball loss.
* **The mean**, in Wuthrich's (2026, arXiv 2609.26445, eqs. 5.9 to 5.12) form, twice Ehm et
  al.'s expectile score at ``alpha = 1/2``:
  ``L_theta(x, y) = |y - theta| (1{y <= theta < x} + 1{x <= theta < y})``. A Bregman score
  with generator ``phi`` is ``int L_theta phi''(theta) d theta``: weight 1 gives half the
  squared error, ``2 / theta`` the Poisson deviance and ``2 theta^(-p)`` the Tweedie
  deviance of power ``p``. The mean curves are averaged per unit of weight (Wuthrich's eq.
  5.12, exposure-weighted).

Each diagram's difference carries a pointwise standard error and the sup-t critical value
of Montiel Olea and Plagborg-Moller (2019, *J. Appl. Econometrics* 34(1), Algorithm 1): the
``1 - alpha`` quantile of ``max_j |Z_j| / sd_j`` for ``Z ~ N(0, V)``, ``V`` the HC1 or
cluster covariance of the differences across cut-offs, so the band holds at every cut-off at
once. It assumes the mean differences are asymptotically normal, which heavy-tailed outcomes
break (Frederiksen, Matsui and Pedersen 2026); :func:`superglm.compare` notes that case.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributional._common import json_floats, json_number, readonly_float
from superglm.distributional.checks._aggregate import _replicated_quantiles
from superglm.evaluation._moments import PairedUnits

#: Threshold grid size when a Murphy diagram is asked for without one.
_DEFAULT_MURPHY_POINTS = 101
#: Cut-offs of a mean diagram of counts, fewer so the curve reads (the integral is unaffected).
_COUNT_MURPHY_POINTS = 61
#: Gaussian draws behind a sup-t critical value.
_SUP_T_DRAWS = 10_000
#: The pooled forecasts' central share a default mean grid spans.
_MEAN_GRID_SPAN = (0.005, 0.995)


@dataclass(frozen=True)
class MurphyPayload:
    """Mean elementary scores of two models over a grid of cut-offs.

    ``functional`` says which: ``"quantile"`` (the elementary quantile scores at ``level``)
    or ``"mean"`` (the elementary scores for the mean, ``level`` 0.5). ``a`` and ``b`` are
    each model's mean elementary score at each cut-off in ``thresholds``, ``difference`` is
    ``a - b`` (below zero, ``a`` wins at that cut-off) and ``difference_se`` its pointwise
    standard error. ``sup_t`` is the critical value of the simultaneous band
    ``difference +/- sup_t * difference_se`` (``None`` when no cut-off's difference varies),
    ``unit`` what the means are per, and ``n_observations`` the rows counted with their
    frequency weights.
    """

    level: float
    thresholds: NDArray[np.float64]
    a: NDArray[np.float64]
    b: NDArray[np.float64]
    difference: NDArray[np.float64]
    difference_se: NDArray[np.float64]
    n_observations: int
    functional: str = "quantile"
    sup_t: float | None = None
    unit: str = "per row"
    kind: str = "murphy"
    schema_version: int = 1

    @property
    def title(self) -> str:
        """NEON: the diagram's title, which names the mean or the quantile it is about."""
        of = "mean" if self.functional == "mean" else f"{self.level:g} quantile"
        return f"Murphy diagram for the {of}"

    @property
    def margin(self) -> NDArray[np.float64]:
        """Half the simultaneous band's width at each cut-off, at the level the comparison asked for."""
        return (self.sup_t or 0.0) * self.difference_se

    def __post_init__(self) -> None:
        grid = readonly_float(self.thresholds)
        for name in ("a", "b", "difference", "difference_se"):
            curve = readonly_float(getattr(self, name))
            if curve.shape != grid.shape:
                raise ValueError(f"{name} must carry one value per threshold")
            object.__setattr__(self, name, curve)
        object.__setattr__(self, "thresholds", grid)
        object.__setattr__(self, "level", float(self.level))
        object.__setattr__(self, "n_observations", int(self.n_observations))

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "level": self.level,
            "n_observations": self.n_observations,
            "thresholds": json_floats(self.thresholds),
            "a": json_floats(self.a),
            "b": json_floats(self.b),
            "difference": json_floats(self.difference),
            "difference_se": json_floats(self.difference_se),
            "functional": str(self.functional),
            "sup_t": None if self.sup_t is None else json_number(self.sup_t),
            "unit": str(self.unit),
        }


def _elementary_quantile_scores(
    forecast: NDArray[np.float64],
    below_response: NDArray[np.bool_],
    grid: NDArray[np.float64],
    level: float,
) -> NDArray[np.float64]:
    """``S_alpha^eta(x, y)`` over a ``(thresholds, rows)`` block."""
    below_forecast = forecast[None, :] <= grid[:, None]
    return np.where(
        below_response != below_forecast, np.where(below_response, 1.0 - level, level), 0.0
    )


def murphy_diagram(
    a_quantiles: NDArray,
    b_quantiles: NDArray,
    y: NDArray,
    *,
    level: float,
    thresholds: NDArray,
) -> MurphyPayload:
    """Mean elementary quantile scores of two quantile forecasts over ``thresholds``.

    ``a_quantiles`` and ``b_quantiles`` are each model's ``level``-quantile
    forecast per row.  The elementary scores are non-negative and integrate over
    ``eta`` to the pinball loss ``(1{y <= x} - level)(x - y)``, which is how the
    tests certify the construction rather than restating it.
    """
    return _murphy_diagram(
        a_quantiles,
        b_quantiles,
        y,
        level=level,
        thresholds=thresholds,
        aggregation_mass=None,
    )


def _murphy_diagram(
    a_quantiles: NDArray,
    b_quantiles: NDArray,
    y: NDArray,
    *,
    level: float,
    thresholds: NDArray,
    aggregation_mass: NDArray[np.float64] | None,
    observation_mass: NDArray[np.float64] | None = None,
    clusters: NDArray | None = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> MurphyPayload:
    """Build Murphy curves, treating aggregation mass as literal replication; with
    ``clusters`` (one label per row) the standard errors are cluster-robust CV1. ``alpha``
    and ``seed`` set the sup-t band, as the mean diagram's."""
    level = float(level)
    if not 0.0 < level < 1.0:
        raise ValueError("level must be a quantile level strictly inside (0, 1)")
    response = np.asarray(y, dtype=np.float64)
    if response.ndim != 1:
        raise ValueError("the Murphy diagram needs a one-dimensional response of at least two rows")
    if not np.all(np.isfinite(response)):
        raise ValueError("the Murphy diagram needs finite response values")
    mass = (
        np.ones(len(response), dtype=np.float64)
        if aggregation_mass is None
        else np.asarray(aggregation_mass, dtype=np.float64)
    )
    if mass.shape != response.shape:
        raise ValueError("aggregation mass must give one value per Murphy-diagram row")
    obs = mass if observation_mass is None else np.asarray(observation_mass, dtype=np.float64)
    if obs.shape != response.shape:
        raise ValueError("observation mass must give one value per Murphy-diagram row")
    count = int(round(float(np.sum(obs, dtype=np.float64))))
    if count < 2:
        raise ValueError("the Murphy diagram needs a one-dimensional response of at least two rows")
    forecasts = []
    for values in (a_quantiles, b_quantiles):
        array = np.asarray(values, dtype=np.float64)
        if array.shape != response.shape:
            raise ValueError("the Murphy diagram needs one forecast per row for both models")
        if not np.all(np.isfinite(array)):
            raise ValueError("the Murphy diagram needs finite forecast values for both models")
        forecasts.append(array)
    grid = np.asarray(thresholds, dtype=np.float64)
    if grid.ndim != 1 or len(grid) < 1:
        raise ValueError("the Murphy diagram needs at least one threshold")
    if np.any(np.isnan(grid)):
        raise ValueError("thresholds must not contain NaN")
    if clusters is not None or observation_mass is not None:
        return _clustered_quantile_murphy(
            forecasts,
            response,
            grid,
            level,
            PairedUnits(mass, obs, clusters),
            band=(float(alpha), int(seed)),
        )

    return _counted_quantile_murphy(
        forecasts, response, grid, level, mass, count, band=(float(alpha), int(seed))
    )


def _interval_mass(
    lo: NDArray[np.intp], hi: NDArray[np.intp], mass: NDArray[np.float64], k: int
) -> NDArray[np.float64]:
    """At each sorted cut-off ``j < k``, the mass of the rows whose interval ``[lo, hi)``
    holds ``j``: a difference array summed (an empty interval adds nothing)."""
    held = np.where(lo < hi, mass, 0.0)
    steps = np.bincount(lo, held, minlength=k + 1) - np.bincount(hi, held, minlength=k + 1)
    return np.cumsum(steps)[:k]


def _rectangle_mass(
    corners: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]],
    mass: NDArray[np.float64],
    k: int,
) -> NDArray[np.float64]:
    """At each pair of sorted cut-offs, the mass of the rows whose rectangle
    ``[r0, r1) x [c0, c1)`` holds it: a two-dimensional difference array summed, as a
    summed-area table is (Crow 1984, *SIGGRAPH* 18(3))."""
    r0, r1, c0, c1 = corners
    held = np.where((r0 < r1) & (c0 < c1), mass, 0.0)
    side = k + 1
    cells = np.concatenate((r0 * side + c0, r1 * side + c0, r0 * side + c1, r1 * side + c1))
    signed = np.concatenate((held, -held, -held, held))
    table = np.bincount(cells, signed, minlength=side * side).reshape(side, side)
    return np.cumsum(np.cumsum(table, axis=0), axis=1)[:k, :k]


def _counted_quantile_murphy(
    forecasts: list[NDArray[np.float64]],
    response: NDArray[np.float64],
    grid: NDArray[np.float64],
    level: float,
    mass: NDArray[np.float64],
    count: int,
    *,
    band: tuple[float, int],
) -> MurphyPayload:
    """The quantile Murphy curves, their HC1 standard errors and sup-t band, counted.

    Over the sorted cut-offs a row's elementary score is ``1 - level`` on ``[p_y, p_x)`` and
    ``level`` on ``[p_x, p_y)``, ``p_v`` the first cut-off at or above ``v``, so each sum over
    rows is a mass on intervals and each product a mass on rectangles: no rows-by-cut-offs
    matrix is formed. The difference ``g = S_a - S_b`` is ``(1 - level) s`` on
    ``U = [max(p_y, min p), max p)`` and ``-level s`` on ``L = [min p, min(max p, p_y))``,
    ``s`` the sign of ``p_a - p_b``; each standard error sums its rows' squared deviations
    ``m (g - D)^2`` by the value ``g`` takes, so nothing cancels.
    """
    k = len(grid)
    order = np.argsort(grid, kind="stable")
    ranked = grid[order]
    # ``v <= theta_j`` exactly when sorted position ``j >= searchsorted(ranked, v, "left")``.
    p_y, p_a, p_b = (np.searchsorted(ranked, v, side="left") for v in (response, *forecasts))
    low_p, high_p = np.minimum(p_a, p_b), np.maximum(p_a, p_b)
    upper = (np.maximum(p_y, low_p), high_p)
    lower = (low_p, np.minimum(high_p, p_y))
    sign_a = p_a > p_b
    curves = [
        ((1.0 - level) * _interval_mass(p_y, p, mass, k) + level * _interval_mass(p, p_y, mass, k))
        / count
        for p in (p_a, p_b)
    ]
    # Mass of the rows where ``g`` is each of its four nonzero values, and zero.
    mass_a, mass_b = np.where(sign_a, mass, 0.0), np.where(sign_a, 0.0, mass)
    up_pos, up_neg = _interval_mass(*upper, mass_a, k), _interval_mass(*upper, mass_b, k)
    low_pos, low_neg = _interval_mass(*lower, mass_b, k), _interval_mass(*lower, mass_a, k)
    total_mass = float(np.sum(mass))
    zero = total_mass - (up_pos + up_neg + low_pos + low_neg)
    gap_sum = (1.0 - level) * (up_pos - up_neg) + level * (low_pos - low_neg)
    difference = gap_sum / count
    centred = (
        up_pos * (1.0 - level - difference) ** 2
        + up_neg * (level - 1.0 - difference) ** 2
        + low_pos * (level - difference) ** 2
        + low_neg * (-level - difference) ** 2
        + zero * difference**2
    )
    # ``sum m g_j g_l`` over the rectangles U x U, L x L and U x L (and its transpose).
    cross = _rectangle_mass((*lower, *upper), mass, k)
    products = (
        (1.0 - level) ** 2 * _rectangle_mass((*upper, *upper), mass, k)
        + level**2 * _rectangle_mass((*lower, *lower), mass, k)
        - level * (1.0 - level) * (cross + cross.T)
    )
    covariance = (
        products
        - np.outer(difference, gap_sum)
        - np.outer(gap_sum, difference)
        + total_mass * np.outer(difference, difference)
    )
    np.fill_diagonal(covariance, centred)
    unsort = np.empty(k, dtype=np.intp)
    unsort[order] = np.arange(k, dtype=np.intp)
    covariance = covariance[np.ix_(unsort, unsort)] / (count * (count - 1))
    return MurphyPayload(
        level=level,
        thresholds=grid,
        a=curves[0][unsort],
        b=curves[1][unsort],
        difference=difference[unsort],
        difference_se=np.sqrt(np.diag(covariance)),
        n_observations=count,
        sup_t=sup_t_critical(covariance, alpha=band[0], seed=band[1]),
    )


def _clustered_quantile_murphy(
    forecasts: list[NDArray[np.float64]],
    response: NDArray[np.float64],
    grid: NDArray[np.float64],
    level: float,
    units: PairedUnits,
    *,
    band: tuple[float, int],
) -> MurphyPayload:
    """The quantile Murphy curves with CV1 standard errors over ``units``' clusters, read in
    row blocks that never split a cluster, as the mean diagram's are; ``band`` is the sup-t
    band's ``(alpha, seed)``."""

    def block(rows: NDArray[np.intp]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        below_response = response[rows][None, :] <= grid[:, None]
        a_scores, b_scores = (
            _elementary_quantile_scores(forecast[rows], below_response, grid, level).T
            for forecast in forecasts
        )
        return a_scores - b_scores, np.concatenate((a_scores, b_scores), axis=1)

    moments = units.moments_once(block, len(grid))
    assert moments.extra is not None
    return MurphyPayload(
        level=level,
        thresholds=grid,
        a=moments.extra[: len(grid)],
        b=moments.extra[len(grid) :],
        difference=moments.mean,
        difference_se=np.sqrt(np.clip(np.diag(moments.covariance), 0.0, None)),
        n_observations=moments.n_rows,
        sup_t=sup_t_critical(moments.covariance, alpha=band[0], seed=band[1]),
    )


def _default_thresholds(
    *columns: NDArray[np.float64],
    aggregation_mass: NDArray[np.float64] | None = None,
    continuous_weights: bool = False,
) -> NDArray[np.float64]:
    """A grid over the central 98 % of the pooled rows."""
    from superglm.distributional.checks._aggregate import _weighted_quantiles

    pooled = np.concatenate(columns)
    with np.errstate(over="ignore", invalid="ignore"):
        if aggregation_mass is None:
            bounds = np.quantile(pooled, [0.01, 0.99])
        else:
            mass = np.asarray(aggregation_mass, dtype=np.float64)
            quantile_fn = _weighted_quantiles if continuous_weights else _replicated_quantiles
            bounds = quantile_fn(
                pooled,
                np.tile(mass, len(columns)),
                np.array([0.01, 0.99]),
            )
    if not np.all(np.isfinite(bounds)):
        raise ValueError(
            "default Murphy grid bounds must be finite and representable; "
            "pass thresholds explicitly"
        )
    lower, upper = (float(bound) for bound in bounds)
    if not upper > lower:  # pragma: no cover - a fitted continuous response is never this flat
        raise ValueError(
            "the pooled outcomes and forecasts span no range, so there is no default Murphy "
            "grid to build; pass thresholds explicitly"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        grid = np.linspace(lower, upper, _DEFAULT_MURPHY_POINTS)
    if not np.all(np.isfinite(grid)):
        raise ValueError(
            "default Murphy grid must be finite and representable; pass thresholds explicitly"
        )
    return grid


# --------------------------------------------------------------------------- #
# The mean Murphy diagram
# --------------------------------------------------------------------------- #


def elementary_mean_scores(
    forecast: NDArray, y: NDArray, thresholds: NDArray
) -> NDArray[np.float64]:
    """Wuthrich's elementary score for the mean, rows by cut-offs.

    ``L_theta(x, y) = |y - theta|`` when ``theta`` lies in ``[y, x)`` or ``[x, y)``, else 0
    (Wuthrich 2026, eq. 5.10).

    Parameters
    ----------
    forecast, y : array-like of shape (n,)
        Predicted means and outcomes.
    thresholds : array-like of shape (k,)
        The cut-offs ``theta``.

    Returns
    -------
    ndarray of shape (n, k)

    Examples
    --------
    >>> from superglm.evaluation.murphy import elementary_mean_scores
    >>> elementary_mean_scores([1.0], [3.0], [0.5, 2.0, 3.5]).tolist()
    [[0.0, 1.0, 0.0]]
    """
    x = np.asarray(forecast, dtype=np.float64)[:, None]
    outcome = np.asarray(y, dtype=np.float64)[:, None]
    theta = np.asarray(thresholds, dtype=np.float64)[None, :]
    between = ((outcome <= theta) & (theta < x)) | ((x <= theta) & (theta < outcome))
    return np.where(between, np.abs(outcome - theta), 0.0)


def default_mean_grid(
    a: NDArray[np.float64], b: NDArray[np.float64], weight: NDArray[np.float64], points: int
) -> NDArray[np.float64]:
    """Cut-offs over the central 99% of the pooled predictions, weighted as the curves are.

    A difference of elementary scores is zero wherever ``theta`` lies outside both
    predictions, so the informative cut-offs are the predictions' own range. The grid is
    geometric when every prediction is positive and they span more than a factor of ten.
    """
    pooled = np.concatenate((a, b))
    mass = np.concatenate((weight, weight))
    order = np.argsort(pooled, kind="stable")
    cumulative = np.cumsum(mass[order])
    share = cumulative / cumulative[-1]
    lower, upper = pooled[order][np.searchsorted(share, _MEAN_GRID_SPAN)]
    if not upper > lower:
        raise ValueError(
            "the two models' predictions span no range, so their mean Murphy diagram is flat; "
            "pass thresholds explicitly"
        )
    if lower > 0.0 and upper > 10.0 * lower:
        return np.geomspace(lower, upper, points)
    return np.linspace(lower, upper, points)


def sup_t_critical(covariance: NDArray[np.float64], *, alpha: float, seed: int) -> float | None:
    """The sup-t critical value of a covariance across cut-offs (Montiel Olea and
    Plagborg-Moller 2019, Algorithm 1); ``None`` when no cut-off varies.

    It is the equicoordinate quantile of ``V ~ N(0, R)``, ``R`` the correlation, which the law
    of ``V`` alone fixes. The draws go through ``R``'s principal square root
    (``_principal_root``), the one root a covariance has, so where eigenvalues repeat they do
    not follow the basis LAPACK returns inside the eigenspace, and every platform reads one
    value from one seed."""
    from superglm.inference._term_covariance import _principal_root

    scale = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    live = scale > 0.0
    if not np.any(live):
        return None
    reduced = covariance[np.ix_(live, live)] / np.outer(scale[live], scale[live])
    root = _principal_root(reduced)
    draws = np.random.default_rng(seed).standard_normal((_SUP_T_DRAWS, len(root))) @ root
    return float(np.quantile(np.max(np.abs(draws), axis=1), 1.0 - alpha))


def mean_murphy_diagram(
    a_mean: NDArray[np.float64],
    b_mean: NDArray[np.float64],
    y: NDArray[np.float64],
    units: PairedUnits,
    *,
    thresholds: NDArray[np.float64],
    unit: str,
    alpha: float = 0.05,
    seed: int = 42,
) -> MurphyPayload:
    """The mean Murphy diagram of two forecasts of the same rows, per unit of weight.

    The curves are weighted means of the elementary scores; the difference's pointwise
    standard error and sup-t critical value come from its HC1 or cluster covariance across the
    cut-offs, read in one pass of row blocks that never split a cluster.
    """
    grid = np.asarray(thresholds, dtype=np.float64)
    if grid.ndim != 1 or len(grid) < 1 or not np.all(np.isfinite(grid)):
        raise ValueError("a Murphy diagram needs at least one finite threshold")

    k = len(grid)

    def block(rows: NDArray[np.intp]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        outcome = y[rows][:, None]
        reach = np.abs(outcome - grid)
        below = outcome <= grid
        scores = np.zeros((len(rows), 2 * k), dtype=np.float64)
        for half, forecast in ((scores[:, :k], a_mean), (scores[:, k:], b_mean)):
            # ``theta`` lies in ``[y, x)`` or ``[x, y)`` exactly when it is below the forecast
            # on the side it is at or above the outcome, and at or above it on the other.
            np.copyto(half, reach, where=(forecast[rows][:, None] > grid) == below)
        return scores[:, :k] - scores[:, k:], scores

    moments = units.moments_once(block, k)
    assert moments.extra is not None
    return MurphyPayload(
        level=0.5,
        thresholds=grid,
        a=moments.extra[: len(grid)],
        b=moments.extra[len(grid) :],
        difference=moments.mean,
        difference_se=np.sqrt(np.clip(np.diag(moments.covariance), 0.0, None)),
        n_observations=moments.n_rows,
        functional="mean",
        sup_t=sup_t_critical(moments.covariance, alpha=alpha, seed=seed),
        unit=unit,
    )


__all__ = [
    "MurphyPayload",
    "default_mean_grid",
    "elementary_mean_scores",
    "mean_murphy_diagram",
    "murphy_diagram",
    "sup_t_critical",
]
