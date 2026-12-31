"""Smoothing-parameter search for ``cluster=`` fits under cluster-level shared noise.

``settle`` starts from REML's smoothing parameters and adjusts them until each curve matches the
noise its clusters show, refitting as it goes. ``curves_of`` lists the smoothing components, ``inside_columns`` flags
levels lying within one cluster (or one run under ``horizon=``), ``whole_factors`` gives the
noise factor each smoothing parameter was chosen with, and ``bends_told`` flags curves whose
penalised part carries data information beside the other columns.

Not here: ``SuperGLM``'s fit at given smoothing (``model.cluster_rows``), the fitted mode
(``reml.cluster_mode``), cluster noise measurement
(``reml.cluster_noise``), errors of levels within one cluster (``reml.cluster_inside``), pre-fit
checks and fit publication (``model.cluster_ops``), the persisted object readers ask
(``model.shared_noise``), and the smoothing-estimation allowance (``reml.cluster_allowance``).

Method: starting from REML's solution in log-lambda space (or from ``likeliest`` for any curve
REML drew straight), each smoothing parameter follows a generalised Fellner--Schall step (Wood and
Fasiolo, *Biometrics* 73, 2017) scaled by its curve's noise factor ``c``, with unscaled smoothing
penalty ``S``:
    lambda <- phi c (lambda tr(S_lambda^- S) - lambda tr(A^-1 S)) / (b' S b).
The fixed-working-weight step evaluated at REML's optimum against REML's own dispersion
(``reml_dispersion``) is subtracted at every iteration, while the search uses the rows' Pearson
dispersion ``phi``; unit noise factors therefore reproduce REML's solution when the rows' noise
matches what REML assumed. In a random effect or factor smooth with multi-cluster levels of
degrees of freedom ``f``, all single-cluster levels together count as ``1 / (1 + f)`` of a level
in these sums (``_Curve.weighed``), since each mixes its own effect with its cluster's noise.

NEON: ``settle`` serves any model that offers it ``Refits``; it goes from a ``Start`` to a
``Found``. A ``Mode`` may hold several rows for each row of the model, one per link predictor
(``reml.stacked_rows``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from superglm._lambda_box import LAMBDA_FLOOR, LambdaBox
from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
from superglm.reml.cluster_allowance import likeliest
from superglm.reml.cluster_mode import Mode, Part
from superglm.reml.cluster_noise import Clusters, Noise, measure, noise_factors, told_by
from superglm.reml.penalty_algebra import (
    penalty_component_dense_matrix,
    penalty_component_quadratic,
    penalty_logdet,
)

# Stop when each log smoothing parameter would move under 0.5%, or its curve has under 0.01 df
# left to change in that direction.
_SETTLED, _SETTLED_FREEDOM = 0.005, 0.01
_MOST_STEPS = 100
# Steps after which an unsettled search re-measures noise at every step and caps step multipliers
# at 1 whenever the largest move grows.
_PATIENCE = 10
# Penalised-part df threshold below which a curve is effectively straight.
STRAIGHT = 0.01
# Share of the df its penalty can take that a curve must keep for the rows to inform it. In 372 random
# models, some with several penalties on one curve, it was at most 2e-8 where they do not (rounding
# alone) and at least 6e-5 where they do.
TOLD = 1e-6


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


def inside_columns(
    design, groups, clusters: Clusters, instead: str = "use basis='fs'"
) -> NDArray[np.bool_]:
    """Flag columns of ``(intercept, slopes)`` whose level lies within a single cluster.

    With overlapping responses, that means a single run of consecutive labels left out together.
    Applies to random effects and factor smooths. Raises ``ValueError`` for a ``basis="sz"``
    factor smooth with such a level, because its coefficients do not map one-to-one to levels.
    NEON: ``instead`` ends that message with what the model at hand can do.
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
                    f"basis='sz' requires every level to span more than {span}; {instead}."
                )
            continue
        inside[1 + group.start : 1 + group.end] = np.repeat(~apart, group.size // matrix.n_levels)
    return inside


def penalty_sizes(design, penalties: Sequence) -> list[tuple[slice, float]]:
    """Return ``(slice, penalty_trace)`` in ``(intercept, slopes)`` for each curve component."""
    found = []
    for each in penalties:
        matrix = design.group_matrices[each.group_index]
        if not isinstance(matrix, CategoricalGroupMatrix):
            size = float(np.trace(penalty_component_dense_matrix(each, matrix)))
            found.append((slice(1 + each.group_sl.start, 1 + each.group_sl.stop), size))
    return found


def unseen_columns(
    spread: NDArray[np.float64], sizes: Sequence[tuple[slice, float]], unit: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Flag columns of ``(intercept, slopes)`` belonging to curves with no real data variation.

    A curve on a constant column (or crossed with a constant number) is straight even at
    ``LAMBDA_FLOOR``; excluding its columns stops floating-point rounding from driving the
    shared-noise step. ``spread`` is ``Mode.spread``, ``sizes`` ``penalty_sizes``, and ``unit`` the
    curvature one row brings to each column's link predictor.
    """
    found = np.zeros(len(spread), dtype=bool)
    for at, size in sizes:
        found[at] |= np.sum(spread[at]) <= STRAIGHT * LAMBDA_FLOOR * unit[at.start] * size
    return found


# ── the search ────────────────────────────────────────────────────────────────


class NoFitError(Exception):
    """NEON: ``Refits.fit`` found no fit at the smoothing asked for; ``settle`` keeps the last one."""


class Refits(Protocol):
    """NEON: what the search asks of a model: its curves, and a fit at given smoothing.

    ``design`` holds the matrix of each of ``penalties`` at its ``group_index``. ``fit`` starts from
    an earlier fit and raises ``NoFitError`` where it finds none; ``published`` gives a fit as the
    model publishes it, where ``fit`` stops short of that, with the noise measured there, and
    ``None`` where it does not; ``unseen`` flags the columns of ``(intercept, slopes)`` whose curve sees no
    variation, ``inside`` those of levels that lie within one cluster; ``reml_dispersion`` is the
    dispersion that REML's own smoothing rests on, in the units of ``Mode.phi``.
    """

    @property
    def design(self) -> DesignMatrix: ...

    @property
    def penalties(self) -> list: ...

    def fit(self, lambdas: Mapping[str, float], near: Any) -> tuple[Any, Mode]: ...

    def published(self, near: Any, clusters: Clusters) -> tuple[Any, Mode, Noise] | None: ...

    def unseen(self, mode: Mode) -> NDArray[np.bool_]: ...

    def inside(self, clusters: Clusters) -> NDArray[np.bool_]: ...

    def reml_dispersion(self, start: Start, mode: Mode) -> float: ...


@dataclass(frozen=True)
class Start:
    """NEON: REML's answer, from which the search starts.

    ``fit`` is the coefficient fit at ``lambdas`` (what ``Refits.fit`` starts from);
    ``estimated`` names the smoothing parameters to search; where REML did not converge its step
    at ``lambdas`` is not taken off. ``limited`` names curves never smoothed less than here, and not
    restarted when straight: curves of a parameter whose likelihood flattens towards a limit
    (size, tail, power), where the bare step has no objective that stops it on the way. ``ends``
    are the least and largest smoothing parameter of each curve it names, in that curve's own unit;
    ``box`` holds any other.
    """

    lambdas: Mapping[str, float]
    fit: Any
    estimated: Set[str]
    converged: bool = True
    box: LambdaBox = field(default_factory=LambdaBox)
    limited: Set[str] = frozenset()
    ends: Mapping[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class Found:
    """NEON: where the search stopped: every smoothing parameter, the last fit, the refits after
    the start, and whether it settled."""

    lambdas: dict[str, float]
    fit: Any
    steps: int
    settled: bool


def settle(rows: Refits, start: Start, clusters: Clusters) -> Found | None:
    """NEON: Adjust ``start`` from REML's smoothing to the one the cluster noise factors imply.

    ``clusters`` labels the model's rows, however many rows its ``Mode`` holds for each. Returns
    ``None`` when no smoothing parameter is estimated. A refit that finds no fit ends the search at
    the last one, not settled. The search settles only where it would stay with that fit closed as
    the model publishes it (``Refits.published``).
    """
    labels = clusters
    curves = curves_of(rows.design, rows.penalties, rows.inside(clusters))
    free = np.array([curve.name in start.estimated for curve in curves], dtype=bool)
    if not np.any(free):
        return None
    judged = [curve.judged for curve in curves]
    weights = np.array([float(start.lambdas[curve.name]) for curve in curves])
    result, mode = rows.fit(start.lambdas, start.fit)
    clusters = clusters.repeated(mode.design.n // len(clusters.codes))
    unseen = rows.unseen(mode)
    free &= [not np.all(unseen[curve.at]) for curve in curves]
    limited = free & [curve.name in start.limited for curve in curves]
    box = start.box.floor, start.box.ceiling
    floor, ceiling = np.array([start.ends.get(curve.name, box) for curve in curves]).T
    least, most = np.where(limited, weights, floor), ceiling.copy()
    for j in np.flatnonzero(free).tolist():
        most[j] = _straight(mode, curves[j], ceiling[j])
    neutral = np.zeros(len(curves))
    if start.converged:
        own = _step(rows, mode, curves, weights, None, free)[0]
        own += np.log(rows.reml_dispersion(start, mode) / mode.phi)
        neutral = np.where((weights < most) & (weights > 2.0 * floor), np.clip(own, -1.0, 1.0), 0.0)
    noise = measure(mode, clusters, judged)[0]
    straight = free & (weights >= most)
    most = np.where(limited, np.maximum(most, least), most)
    if np.any(straight & ~limited):
        # Steps back from a straight line are small whatever the curve, and the noise a cluster
        # shares can hide a curve from REML, so a straight one starts where it is likeliest.
        parts = [curve.whole for curve in curves]
        for j in np.flatnonzero(straight & ~limited).tolist():
            found = likeliest(mode, parts, weights, j, mode.phi * float(noise.factor[j]))
            weights[j] = min(found, most[j])
        try:
            result, mode = rows.fit(_named(curves, weights), result)
        except NoFitError:
            return Found(dict(start.lambdas), result, 0, False)
        noise = measure(mode, clusters, judged)[0]
    free &= bends_told(rows, mode, curves, weights)
    at = np.log(np.where(free, weights, 1.0))
    seen = at
    search, steps = _Search(np.log(least), np.log(np.where(free, most, 1.0)), free), 0
    while True:
        if at is not seen and steps >= _PATIENCE:
            noise, seen = measure(mode, clusters, judged)[0], at
        elif at is not seen:
            noise = replace(noise, factor=noise_factors(mode, clusters, judged, noise))
        move, room = _step(rows, mode, curves, weights, noise, free)
        move = move - neutral
        left = search.left(at, move)
        settled = _little(left, room)
        try:
            if settled and (closed := rows.published(result, labels)) is not None:
                result, mode, noise = closed
                seen = at
                continue
        except NoFitError:
            settled = False
            break
        # Absorbed shares and equal clusters shift slowly; reuse them until their estimated drift
        # reaches the remaining step size (or the stopping threshold), and never past _PATIENCE.
        drift = np.abs(at - seen) * np.maximum(noise.absorbed, 1.0 / (1.0 + noise.clusters))
        if np.any(drift >= np.maximum(left, _SETTLED)):
            noise, seen = measure(mode, clusters, judged)[0], at
            continue
        if settled or steps == _MOST_STEPS:
            break
        at = search.next(at, move)
        tried = np.where(free, np.exp(at), weights)
        try:
            result, mode = rows.fit(_named(curves, tried), result)
        except NoFitError:
            settled = False
            break
        weights, steps = tried, steps + 1
    return Found({**start.lambdas, **_named(curves, weights)}, result, steps, settled)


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

    def __init__(self, low: NDArray, high: NDArray, free: NDArray[np.bool_]) -> None:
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
    """Return the smoothing parameter leaving ``STRAIGHT`` df in the curve's penalised part.

    Evaluated on the curve's own columns alone, which can only overstate df, so the full fit
    never retains more df. Returns ``ceiling`` when no penalty direction carries data
    information (or the curve is unpenalised).
    """
    values = mode.against_data(curve.at, curve.penalty, len(curve.whole.root))
    values = values[values > 0.0]
    if not np.any(np.isfinite(values)):
        return ceiling
    low, high = -60.0, float(np.log(ceiling))
    for _ in range(60):
        middle = 0.5 * (low + high)
        left = float(np.sum(1.0 / (1.0 + np.exp(middle) * values)))
        low, high = (middle, high) if left > STRAIGHT else (low, middle)
    return float(np.exp(high))


def bends_told(rows: Refits, mode: Mode, curves: Sequence[_Curve], weights) -> NDArray[np.bool_]:
    """Flag curves whose penalised part carries data information beside the other columns.

    Returns ``False`` where the penalised part keeps at most ``TOLD`` of the df its penalty can
    take: when its own columns do not inform it (such as a spline on a two-valued column), or
    when other columns span it (such as a level of a curve-by-factor interaction seen at one
    value, or a curve beside a factor of the same values). What is left is then rounding noise, so
    the curve is kept out of the shared-noise search and smoothing allowance. Components with no
    active penalty keep ``True`` whenever their columns have positive spread.
    """
    ranks = penalty_logdet(_named(curves, weights), rows.penalties).gradient
    found = np.array([np.any(mode.spread[curve.at] > 0.0) for curve in curves], dtype=bool)
    for j, curve in enumerate(curves):
        if found[j] and len(curve.whole.root) and weights[j] > 0.0:
            most = ranks[curve.name]
            left = most - weights[j] * mode.taken(curve.at, curve.penalty)
            found[j] = left > TOLD * most
    return found


def _step(rows: Refits, mode, curves, weights, noise, free) -> tuple[NDArray, NDArray]:
    """Compute clamped log-lambda moves (within +-4) and df headroom ``room`` in that direction.

    Scales each REML Fellner--Schall step using ``noise`` (or unit factors when ``noise`` is
    ``None``). ``room`` is the df left in the penalised part when smoothing increases and the df
    taken by the penalty when smoothing decreases, so a nearly straight curve that should bend
    does not stop early. Downward moves are zeroed once taken df falls below ``STRAIGHT``.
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
        if move[j] < 0.0 and taken < STRAIGHT:
            move[j] = 0.0
    return move, room
