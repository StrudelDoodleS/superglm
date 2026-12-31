"""Smoothing-parameter search for ``cluster=`` fits under cluster-level shared noise.

``settle`` starts from REML's smoothing parameters and adjusts them until each curve matches the
noise its clusters show, refitting as it goes. ``Rows`` fits the coefficient mode at given
smoothing parameters; ``curves_of`` lists the smoothing components, ``inside_columns`` flags
levels lying within one cluster (or one run under ``horizon=``), ``whole_factors`` gives the
noise factor each smoothing parameter was chosen with, and ``bends_told`` flags curves whose
penalised part carries data information beside the other columns.

Not here: the fitted mode (``reml.cluster_mode``), cluster noise measurement
(``reml.cluster_noise``), errors of levels within one cluster (``reml.cluster_inside``), pre-fit
checks and fit publication (``model.cluster_ops``), the persisted object readers ask
(``model.shared_noise``), and the smoothing-estimation allowance (``reml.cluster_allowance``).

Method: starting from REML's solution in log-lambda space (or from ``likeliest`` for any curve
REML drew straight), each smoothing parameter follows a generalised Fellner--Schall step (Wood and
Fasiolo, *Biometrics* 73, 2017) scaled by its curve's noise factor ``c``, with unscaled smoothing
penalty ``S``:
    lambda <- phi c (lambda tr(S_lambda^- S) - lambda tr(A^-1 S)) / (b' S b).
The fixed-working-weight step evaluated at REML's optimum against REML's own dispersion
(``_reml_dispersion``) is subtracted at every iteration, while the search uses the rows' Pearson
dispersion ``phi``; unit noise factors therefore reproduce REML's solution when the rows' noise
matches what REML assumed. In a random effect or factor smooth with multi-cluster levels of
degrees of freedom ``f``, all single-cluster levels together count as ``1 / (1 + f)`` of a level
in these sums (``_Curve.weighed``), since each mixes its own effect with its cluster's noise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._lambda_box import LAMBDA_FLOOR, LambdaBox
from superglm.distributions import scale_is_known
from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
from superglm.reml.cluster_allowance import REPEATED, likeliest
from superglm.reml.cluster_mode import Mode, Part, has_levels
from superglm.reml.cluster_noise import Clusters, Noise, measure, noise_factors, told_by
from superglm.reml.penalty_algebra import (
    build_penalty_matrix,
    penalty_component_dense_matrix,
    penalty_component_quadratic,
    penalty_logdet,
)
from superglm.solvers.centered_system import _FisherDataReuse, _InitialDataReuse
from superglm.solvers.dispersion import dispersion_likelihood_size, model_weight_semantics
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import (
    centred_warm_start,
    linear_predictor,
    mode_certification_bar,
)

# Stop when each log smoothing parameter would move under 0.5%, or its curve has under 0.01 df
# left to change in that direction.
_SETTLED, _SETTLED_FREEDOM = 0.005, 0.01
_MOST_STEPS = 100
# Steps after which an unsettled search re-measures noise at every step and caps step multipliers
# at 1 whenever the largest move grows.
_PATIENCE = 10
# Penalised-part df threshold below which a curve is effectively straight.
_STRAIGHT = 0.01


# ── a fit at given smoothing ──────────────────────────────────────────────────


@dataclass(frozen=True)
class Rows:
    """Fixed inputs and reuse caches shared across fixed-smoothing coefficient fits."""

    design: DesignMatrix
    y: NDArray[np.float64]
    weights: NDArray[np.float64]
    offset: NDArray[np.float64] | None
    distribution: Any
    link: Any
    groups: list
    penalties: list
    weight_semantics: str
    bar: float
    pirls_tol: float
    max_pirls_iter: int
    #: Cached data cross-products, reused while working weights are bit-for-bit identical.
    kept: _FisherDataReuse = field(default_factory=_FisherDataReuse)
    begun: _InitialDataReuse = field(default_factory=_InitialDataReuse)
    levels_kept: dict = field(default_factory=dict)

    def fit(self, lambdas: Mapping[str, float], near) -> tuple[Any, Mode]:
        """Fit the penalised mode at ``lambdas`` from ``near`` and return ``(result, Mode)``."""
        cache: dict[str, Any] = {}
        beside = has_levels(self.design)
        solved = fit_irls_direct(
            X=self.design,
            y=self.y,
            weights=self.weights,
            family=self.distribution,
            link=self.link,
            groups=self.groups,
            lambda2=dict(lambdas),
            offset=self.offset,
            reml_penalties=self.penalties,
            beta_init=near.beta,
            intercept_init=float(near.intercept),
            _centred_init=centred_warm_start(near),
            max_iter=self.max_pirls_iter,
            tol=self.pirls_tol,
            convergence="mode_score",
            _mode_bar=self.bar,
            return_xtwx=True,
            cache_out=cache,
            compute_rank_info=False,
            # Beside a random effect Mode builds its own sums; otherwise it uses the solver inverse.
            direct_solve="auto" if beside else "gram",
            separation="record",
            weight_semantics=self.weight_semantics,
            _fisher_data_reuse=self.kept,
            _initial_data_reuse=self.begun,
            # No downstream reader here needs compensated centred-intercept accuracy.
            _compensate_centred_intercept=False,
        )
        mode = self._mode(lambdas, solved[0], None if beside else solved[1], cache)
        return solved[0], mode.without(self.unseen(mode))

    @cached_property
    def _sizes(self) -> list[tuple[slice, float]]:
        """Return ``(slice, penalty_trace)`` in ``(intercept, slopes)`` for each curve component."""
        found = []
        for each in self.penalties:
            matrix = self.design.group_matrices[each.group_index]
            if not isinstance(matrix, CategoricalGroupMatrix):
                size = float(np.trace(penalty_component_dense_matrix(each, matrix)))
                found.append((slice(1 + each.group_sl.start, 1 + each.group_sl.stop), size))
        return found

    def unseen(self, mode: Mode) -> NDArray[np.bool_]:
        """Flag columns of ``(intercept, slopes)`` belonging to curves with no real data variation.

        A curve on a constant column (or crossed with a constant number) is straight even at
        ``LAMBDA_FLOOR``; excluding its columns stops floating-point rounding from driving the
        shared-noise step.
        """
        spread = mode.spread
        rows = dispersion_likelihood_size(self.weights, weight_semantics=self.weight_semantics)
        found, unit = np.zeros(len(spread), dtype=bool), spread[0] / rows
        for at, size in self._sizes:
            found[at] |= np.sum(spread[at]) <= _STRAIGHT * LAMBDA_FLOOR * unit * size
        return found

    def _mode(self, lambdas, result, slopes, cache) -> Mode:
        """Build a ``Mode`` from the solved fit.

        Uses the solver inverse ``slopes``, or solves out the widest random effect when ``None``.
        """
        width = 1 + int(self.design.p)
        penalty = np.zeros((width, width))
        penalty[1:, 1:] = build_penalty_matrix(
            list(self.design.group_matrices),
            self.groups,
            dict(lambdas),
            width - 1,
            reml_penalties=self.penalties,
        )
        score, curvature = _score_and_curvature(self, result)
        phi = 1.0 if scale_is_known(self.distribution) else float(result.phi)
        beta = np.asarray(result.beta, dtype=np.float64)
        if slopes is None:
            return Mode.beside_levels(
                self.design, score, curvature, beta, penalty, phi, self.levels_kept
            )
        inverse, data = np.zeros((2, width, width))
        inverse[0, 0], data[0, 0] = 1.0 / float(cache["sum_W"]), float(cache["sum_W"])
        inverse[1:, 1:], data[1:, 1:] = slopes, cache["centered_XtWX"]
        centre = cache["centre_pair"]
        return Mode.solved(self.design, centre, score, curvature, beta, inverse, data, penalty, phi)


def _score_and_curvature(rows: Rows, result) -> tuple[NDArray, NDArray]:
    """Compute per-row weighted score and Fisher curvature, zeroing zero-weight rows."""
    from superglm._family_link import working_mean
    from superglm.inference.sandwich import _observed_score_and_curvature
    from superglm.solvers.irls_state import working_eta
    from superglm.solvers.working_rows import fisher_working_weights

    raw = linear_predictor(rows.design, result, rows.offset)
    eta = working_eta(rows.distribution, rows.link, raw, rows.weights)
    mu = np.asarray(working_mean(rows.distribution, rows.link, eta), dtype=np.float64)
    curvature = fisher_working_weights(
        distribution=rows.distribution, link=rows.link, mu=mu, eta=eta, sample_weight=rows.weights
    )
    unit = _observed_score_and_curvature(rows.distribution, rows.link, rows.y, mu, eta)
    if unit is None:
        slope = np.asarray(rows.link.deriv_inverse(eta), dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            each = (rows.y - mu) * slope / np.asarray(rows.distribution.variance(mu))
    else:
        each = unit[0]
    on = (rows.weights > 0.0) & (curvature > 0.0)
    return np.where(on, rows.weights * each, 0.0), np.where(on, curvature, 0.0)


# ── the curves ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Curve:
    """One smoothing component on slice ``at`` of ``(intercept, coefficients)``.

    Holds the unscaled smoothing ``penalty``, all penalty directions (``whole``), and the subset
    of directions spanning multiple clusters (``judged``). ``inner`` is the penalty on the levels
    that lie within one cluster, ``alone`` of them. ``estimated`` is ``False`` when the smoothing
    parameter was fixed by the caller.
    """

    name: str
    at: slice
    penalty: NDArray[np.float64]
    whole: Part
    judged: Part
    estimated: bool
    inner: NDArray[np.float64] | None = None
    alone: int = 0

    def told(self, equal: float) -> float:
        """Return how far ``equal`` clusters judge the term, from 0 to 1.

        Always 1 when no level lies inside one cluster; otherwise squares ``told_by(equal)`` so it
        starts flat at 1 cluster and a stray row in a second cluster barely shifts the term.
        """
        return 1.0 if self.inner is None else float(told_by(equal)) ** 2

    def weighed(
        self, mode: Mode, weight: float, noise: Noise, j: int, freedom: float, size: float = 0.0
    ) -> tuple[float, float, float]:
        """Return weighted noise, degrees of freedom and squared size for the smoothing update.

        ``freedom`` and ``size`` are REML's totals over all levels. Because levels inside one
        cluster mix their effect with their cluster's noise, once ``told`` reaches 1 all ``alone``
        of them count together as ``1 / (1 + f)`` of a level (at noise factor 1) beside ``f``
        degrees of freedom of multi-cluster levels (at ``noise.factor[j]``). With no multi-cluster
        levels (``told == 0``), all levels count as in REML.
        """
        factor = float(noise.factor[j])
        if self.inner is None:
            return factor * freedom, freedom, size
        beta = mode.beta[self.at.start - 1 : self.at.stop - 1]
        its = len(self.whole.root) - len(self.judged.root)
        its -= weight * mode.taken(self.at, self.inner)
        others = freedom - its
        less = self.told(noise.clusters[j]) * (1.0 - 1.0 / (self.alone * (1.0 + others)))
        total = factor * others + (1.0 - less) * its
        return total, freedom - less * its, size - less * float(beta @ self.inner @ beta)


def curves_of(design, penalties: Sequence, inside: NDArray[np.bool_]) -> list[_Curve]:
    """Build ``_Curve`` records; ``inside`` marks columns of single-cluster levels."""
    found = []
    for component in penalties:
        columns, matrix = component.group_sl, design.group_matrices[component.group_index]
        at = slice(1 + columns.start, 1 + columns.stop)
        penalty = np.asarray(penalty_component_dense_matrix(component, matrix), dtype=np.float64)
        whole = judged = Part(at, _root(penalty))
        own, inner, alone = inside[at], None, 0
        if np.any(own):
            inner = np.where(own[:, None] & own, penalty, 0.0)
            judged = Part(at, _root(penalty - inner))
            alone = np.count_nonzero(own) * matrix.n_levels // len(own)
        policy = component.lambda_policy
        given = policy is not None and policy.mode == "fixed"
        found.append(_Curve(component.name, at, penalty, whole, judged, not given, inner, alone))
    return found


def whole_factors(mode: Mode, curves: Sequence[_Curve], weights, noise: Noise) -> NDArray:
    """Return the noise factor ``c`` each smoothing parameter was chosen with, over all levels.

    ``noise`` starts with the curves' measurements, made on levels that span several clusters. The
    variance between levels is then ``phi c / lambda``.
    """
    used = np.array(noise.factor[: len(curves)])
    for j, curve in enumerate(curves):
        if curve.inner is not None:
            left = len(curve.whole.root) - weights[j] * mode.taken(curve.at, curve.penalty)
            total, freedom, _ = curve.weighed(mode, weights[j], noise, j, left)
            used[j] = total / max(freedom, 1e-300)
    return used


def _root(penalty: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return square-root factor ``D`` with ``D' D = penalty``, one row per positive direction."""
    diagonal = np.diag(penalty)
    if np.count_nonzero(penalty) == np.count_nonzero(diagonal):
        return np.diag(np.sqrt(np.maximum(diagonal, 0.0)))[diagonal > 0.0]
    values, axes = np.linalg.eigh(0.5 * (penalty + penalty.T))
    seen = values > 1e-10 * max(float(values[-1]), 0.0)
    return (axes[:, seen] * np.sqrt(values[seen])).T


def inside_columns(design, groups, clusters: Clusters) -> NDArray[np.bool_]:
    """Flag columns of ``(intercept, slopes)`` whose level lies within a single cluster.

    With overlapping responses, that means a single run of consecutive labels left out together.
    Applies to random effects and factor smooths. Raises ``ValueError`` for a ``basis="sz"``
    factor smooth with such a level, because its coefficients do not map one-to-one to levels.
    """
    from superglm._group_matrix._group_matrix_core import FactorSmoothGroupMatrix
    from superglm.inference._sandwich_prior import GROUPED

    inside = np.zeros(1 + int(design.p), dtype=bool)
    rows = clusters.order
    for group, matrix in zip(groups, design.group_matrices, strict=True):
        if not isinstance(matrix, GROUPED):
            continue
        level, cluster = np.asarray(matrix.codes)[rows], clusters.codes[rows]
        met = level < matrix.n_levels
        first, last = np.full((2, matrix.n_levels), -1, dtype=np.intp)
        # Rows come in label order, so a level's last one overwrites the rest.
        last[level[met]], first[level[met][::-1]] = cluster[met], cluster[met][::-1]
        apart = (first < 0) | (last - first >= clusters.run)
        if isinstance(matrix, FactorSmoothGroupMatrix) and matrix.factor_basis == "sz":
            if not np.all(apart):
                span = "one cluster" if clusters.run == 1 else f"one run of {clusters.run} labels"
                raise ValueError(
                    f"cluster= does not yet support {group.feature_name!r}: a factor smooth with "
                    f"basis='sz' requires every level to span more than {span}; use basis='fs'."
                )
            continue
        inside[1 + group.start : 1 + group.end] = np.repeat(~apart, group.size // matrix.n_levels)
    return inside


# ── the search ────────────────────────────────────────────────────────────────


def settle(
    model,
    best,
    clusters: Clusters,
    *,
    y,
    sample_weight,
    offset_arr,
    penalties: Sequence,
    estimated: set[str],
    pirls_tol: float,
    max_pirls_iter: int,
    reml_tol: float | None,
    profile: dict,
):
    """Adjust ``best`` from REML's smoothing to the smoothing implied by cluster noise factors.

    Records step count and settlement status in ``profile``; if the search does not settle, the
    returned result is marked unconverged.
    """
    rows = Rows(
        model._dm,
        np.asarray(y, dtype=np.float64),
        np.asarray(sample_weight, dtype=np.float64),
        offset_arr,
        model._distribution,
        model._link,
        model._groups,
        list(best.reml_penalties or penalties),
        model_weight_semantics(model),
        mode_certification_bar(reml_tol),
        pirls_tol,
        max_pirls_iter,
    )
    inside = inside_columns(rows.design, rows.groups, clusters)
    curves = curves_of(rows.design, rows.penalties, inside)
    free = np.array([curve.name in estimated for curve in curves], dtype=bool)
    if not np.any(free):
        return best
    judged = [curve.judged for curve in curves]
    weights = np.array([float(best.lambdas[curve.name]) for curve in curves])
    result, mode = rows.fit(best.lambdas, best.pirls_result)
    unseen = rows.unseen(mode)
    free &= [not np.all(unseen[curve.at]) for curve in curves]
    box = best.lambda_box if isinstance(best.lambda_box, LambdaBox) else LambdaBox()
    most = np.full(len(curves), box.ceiling)
    for j in np.flatnonzero(free).tolist():
        most[j] = _straight(mode, curves[j], box.ceiling)
    neutral = np.zeros(len(curves))
    if best.converged:
        own = _step(rows, mode, curves, weights, None, free)[0]
        own += np.log(_reml_dispersion(model, rows, best, mode) / mode.phi)
        neutral = np.where(
            (weights < most) & (weights > 2.0 * box.floor), np.clip(own, -1.0, 1.0), 0.0
        )
    noise = measure(mode, clusters, judged)[0]
    straight = free & (weights >= most)
    if np.any(straight):
        # Steps back from a straight line are small whatever the curve, and the noise a cluster
        # shares can hide a curve from REML, so a straight one starts where it is likeliest.
        parts = [curve.whole for curve in curves]
        for j in np.flatnonzero(straight).tolist():
            found = likeliest(mode, parts, weights, j, mode.phi * float(noise.factor[j]))
            weights[j] = min(found, most[j])
        result, mode = rows.fit(_named(curves, weights), result)
        noise = measure(mode, clusters, judged)[0]
    free &= bends_told(rows, mode, curves, weights)
    at = np.log(np.where(free, weights, 1.0))
    seen = at
    search, steps = _Search(np.log(box.floor), np.log(np.where(free, most, 1.0)), free), 0
    while True:
        if at is not seen and steps >= _PATIENCE:
            noise, seen = measure(mode, clusters, judged)[0], at
        elif at is not seen:
            noise = replace(noise, factor=noise_factors(mode, clusters, judged, noise))
        move, room = _step(rows, mode, curves, weights, noise, free)
        move = move - neutral
        left = search.left(at, move)
        settled = _little(left, room)
        # Absorbed shares and equal clusters shift slowly; reuse them until their estimated drift
        # reaches the remaining step size (or the stopping threshold), and never past _PATIENCE.
        drift = np.abs(at - seen) * np.maximum(noise.absorbed, 1.0 / (1.0 + noise.clusters))
        if np.any(drift >= np.maximum(left, _SETTLED)):
            noise, seen = measure(mode, clusters, judged)[0], at
            continue
        if settled or steps == _MOST_STEPS:
            break
        at = search.next(at, move)
        weights = np.where(free, np.exp(at), weights)
        result, mode = rows.fit(_named(curves, weights), result)
        steps += 1
    lambdas = {**best.lambdas, **_named(curves, weights)}
    profile["shared_noise_steps"], profile["shared_noise_settled"] = steps, settled
    return replace(
        best,
        lambdas=lambdas,
        pirls_result=result,
        converged=bool(best.converged) and settled,
        lambda_history=[*(best.lambda_history or ()), dict(lambdas)],
        termination_reason="shared_noise_settled" if settled else "shared_noise_unsettled",
        bound_pressure=(),
        objective=None,
        stop_evidence=None,
    )


def _reml_dispersion(model, rows: Rows, best, mode: Mode) -> float:
    """Return the dispersion REML used for ``best``'s smoothing, or ``mode.phi`` if none applies."""
    from superglm.model.reml_finalize import profiled_likelihood_scale

    if scale_is_known(rows.distribution):
        return mode.phi
    found, _ = profiled_likelihood_scale(
        model,
        y=rows.y,
        sample_weight=rows.weights,
        lambdas=best.lambdas,
        reml_penalties=rows.penalties,
        pirls_result=best.pirls_result,
    )
    return mode.phi if found is None else float(found)


def _little(move: NDArray[np.float64], room: NDArray[np.float64]) -> bool:
    """Return whether the search may stop at log-lambda moves ``move`` and df headroom ``room``.

    Stops when every parameter would move by under 0.5%, or its curve has under 0.01 df left to
    change in that direction (``room`` from ``_step``).
    """
    return bool(np.all((move < _SETTLED) | (room < _SETTLED_FREEDOM)))


class _Search:
    """Secant step controller updating log smoothing parameters from step-rule proposals.

    Tracks each parameter separately: consecutive moves estimate the contraction rate, and where
    a move fails to shrink the step doubles so a nearly flat region does not stall toward a
    straight curve. Two random effects sharing most of their rows can otherwise circle; after
    ``_PATIENCE`` steps, any step that increases the largest move caps all multipliers at 1.
    """

    #: Maximum multiplier on a single rule step; near a straight curve each step shrinks slower.
    _LONGEST = 200.0

    def __init__(self, low: float, high: NDArray[np.float64], free: NDArray[np.bool_]) -> None:
        self.low, self.high, self.free = low, high, free
        self.last: tuple[NDArray, NDArray] | None = None
        self.length = np.ones(len(free))
        self.steps = 0

    def left(self, at: NDArray[np.float64], move: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return remaining move magnitude per parameter.

        Fixed parameters and parameters pushed outward against a search box bound return zero.
        """
        held = ((at >= self.high - 1e-9) & (move > 0.0)) | ((at <= self.low + 1e-9) & (move < 0.0))
        return np.where(self.free & ~held, np.abs(move), 0.0)

    def next(self, at: NDArray[np.float64], move: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute the next log smoothing parameters from ``at`` given rule proposal ``move``."""
        if self.last is not None:
            gone, turn = at - self.last[0], move - self.last[1]
            shrinks = gone * turn < 0.0
            secant = np.divide(-gone, turn, out=np.zeros(len(at)), where=shrinks)
            ahead = np.where(shrinks, secant, 2.0 * self.length)
            most = np.minimum(4.0 * self.length, self._LONGEST)
            self.length = np.where(gone != 0.0, np.clip(ahead, 0.1, most), self.length)
            largest = [np.max(np.abs(each[self.free])) for each in (self.last[1], move)]
            if self.steps >= _PATIENCE and largest[1] > largest[0]:
                self.length = np.minimum(self.length, 1.0)
        self.last, self.steps = (at, move), self.steps + 1
        step = np.where(self.free, np.clip(self.length * move, -4.0, 4.0), 0.0)
        return np.clip(at + step, self.low, self.high)


def _named(curves: Sequence[_Curve], weights) -> dict[str, float]:
    return {curve.name: float(weight) for curve, weight in zip(curves, weights, strict=True)}


def _straight(mode: Mode, curve: _Curve, ceiling: float) -> float:
    """Return the smoothing parameter leaving ``_STRAIGHT`` df in the curve's penalised part.

    Evaluated on the curve's own columns alone, which can only overstate df, so the full fit
    never retains more df. Returns ``ceiling`` when no penalty direction carries data
    information (or the curve is unpenalised).
    """
    values = _against_data(mode, curve)
    if not np.any(np.isfinite(values)):
        return ceiling
    low, high = -60.0, float(np.log(ceiling))
    for _ in range(60):
        middle = 0.5 * (low + high)
        left = float(np.sum(1.0 / (1.0 + np.exp(middle) * values)))
        low, high = (middle, high) if left > _STRAIGHT else (low, middle)
    return float(np.exp(high))


def _against_data(mode: Mode, curve: _Curve) -> NDArray[np.float64]:
    """Return positive penalty-to-data ratios ``v`` on ``curve``'s own columns alone.

    At smoothing parameter ``lambda``, the curve's own columns alone retain
    ``sum(1 / (1 + lambda * v))`` penalised-part df; ``inf`` entries mark uninformed directions.
    """
    values = mode.against_data(curve.at, curve.penalty, len(curve.whole.root))
    return values[values > 0.0]


def bends_told(rows: Rows, mode: Mode, curves: Sequence[_Curve], weights) -> NDArray[np.bool_]:
    """Flag curves whose penalised part carries data information beside the other columns.

    Returns ``False`` when a curve has zero data spread, when its own columns do not inform its
    penalised part (such as a spline on a two-valued column), or when other columns span that
    part so its retained df falls within ``REPEATED`` of its standalone df (such as a level of a
    curve-by-factor interaction seen at one value, or a curve beside a factor of the same
    values). Any residual penalised-part df is then rounding noise, so the curve is kept out of
    the shared-noise search and smoothing allowance. Components with no active penalty keep
    ``True`` whenever their columns have positive spread.
    """
    ranks = penalty_logdet(_named(curves, weights), rows.penalties).gradient
    found = np.array([np.any(mode.spread[curve.at] > 0.0) for curve in curves], dtype=bool)
    for j in np.flatnonzero(found):
        if len(curves[j].whole.root) and weights[j] > 0.0:
            left = ranks[curves[j].name] - weights[j] * mode.taken(curves[j].at, curves[j].penalty)
            alone = np.sum(1.0 / (1.0 + weights[j] * _against_data(mode, curves[j])))
            found[j] = alone > 0.0 and left > REPEATED * alone
    return found


def _step(rows, mode, curves, weights, noise, free) -> tuple[NDArray, NDArray]:
    """Compute clamped log-lambda moves (within +-4) and df headroom ``room`` in that direction.

    Scales each REML Fellner--Schall step using ``noise`` (or unit factors when ``noise`` is
    ``None``). ``room`` is the df left in the penalised part when smoothing increases and the df
    taken by the penalty when smoothing decreases, so a nearly straight curve that should bend
    does not stop early. Downward moves are zeroed once taken df falls below ``_STRAIGHT``.
    """
    ranks = penalty_logdet(_named(curves, weights), rows.penalties).gradient
    move, room = np.zeros(len(curves)), np.zeros(len(curves))
    for j, (curve, component) in enumerate(zip(curves, rows.penalties, strict=True)):
        if not free[j]:
            continue
        taken = weights[j] * mode.taken(curve.at, curve.penalty)
        rest = max(float(ranks[curve.name]) - taken, 1e-12)
        size = penalty_component_quadratic(
            component,
            mode.beta[component.group_sl],
            rows.design.group_matrices[component.group_index],
        )
        total = rest
        if noise is not None:
            total, _, size = curve.weighed(mode, weights[j], noise, j, rest, float(size))
        wanted = mode.phi * total / max(float(size), 1e-300)
        move[j] = np.clip(np.log(wanted / weights[j]), -4.0, 4.0)
        room[j] = max(rest if move[j] > 0.0 else taken, 0.0)
        if move[j] < 0.0 and taken < _STRAIGHT:
            move[j] = 0.0
    return move, room
