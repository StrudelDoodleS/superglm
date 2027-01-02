"""Shared-noise measurement and per-predictor publication for finished ``cluster=`` fits.

``Finished.measured`` measures cluster noise and the leave-one-cluster-out covariance once over
every coefficient of a fitted ``Mode``. ``shared_noise_of`` extracts one ``SharedNoise`` per link
``Predictor``. Single-predictor ``SuperGLM`` models call it once, while multi-predictor
``SuperLSS`` models call it per parameter alongside the joint ``Finished.covariances``.

Not here: ``SuperGLM`` entry points and pre-fit checks (``model.cluster_ops``), the smoothing
search (``model.cluster_search``), the persisted reader object (``model.shared_noise``), and the
underlying cluster sums and allowances (``reml.cluster_noise``, ``reml.cluster_inside``,
``reml.cluster_allowance``).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm.features.categorical import Categorical
from superglm.features.missing import BLOCK as BLANK
from superglm.group_matrix import DesignMatrix, FactorSmoothGroupMatrix, RandomEffectGroupMatrix
from superglm.model.cluster_search import TOLD, Refits, bends_told, curves_of, whole_factors
from superglm.model.shared_noise import (
    MeanFreedom,
    SettledAlone,
    SharedNoise,
    Shares,
    Slope,
    freedom_of,
    level_rows,
)
from superglm.reml.cluster_allowance import smoothing_allowance
from superglm.reml.cluster_inside import MixedTerm, inside_errors
from superglm.reml.cluster_mode import Mode, Part, half_of
from superglm.reml.cluster_noise import Clusters, LeftOut, Noise, measure, prior_errors, shares
from superglm.types import GroupSlice


@dataclass(frozen=True)
class Predictor:
    """One linear predictor's layout, terms and curvature on the model's rows for ``SharedNoise``.

    ``intercept`` and ``slopes`` locate this predictor's columns in ``Mode`` over
    ``(intercept, slopes)``, with ``intercept`` set to ``0`` when the predictor has no intercept
    beside other predictors. ``groups``, ``specs`` and ``interactions`` describe this predictor
    alone, indexed from its first slope. After uncentring, the public intercept equals the mode's
    intercept plus ``shift @ slopes`` (for ``StackedRows``, ``shift`` is the public intercept shift
    minus ``middles[k]``). ``curvature`` gives the predictor's per-row curvature, ``weight`` is
    passed to ``cluster_noise.shares``, and ``marks`` names groups representing levels (plus
    single two-valued columns on compressed update rows). When ``constant`` is ``False``, columns
    are uncentred and ``average`` holds their weighted row means.
    """

    intercept: int
    slopes: slice
    design: DesignMatrix
    groups: Sequence[GroupSlice]
    specs: Mapping[Any, Any]
    interactions: Mapping[Any, Any]
    shift: NDArray[np.float64]
    curvature: NDArray[np.float64]
    marks: frozenset[str]
    weight: NDArray[np.float64] | None = None
    constant: bool = True
    average: NDArray[np.float64] | None = None

    @property
    def at(self) -> slice | NDArray[np.intp]:
        """Return this predictor's ``(intercept, slopes)`` column indices in ``Mode``."""
        if self.slopes.start == self.intercept + 1:
            return slice(self.intercept, self.slopes.stop)
        return np.append(self.intercept, np.arange(self.slopes.start, self.slopes.stop))

    @property
    def blocks(self) -> Iterator[tuple[Any, slice]]:
        """Each term block's matrix with its slice of the predictor's ``(intercept, slopes)``."""
        last = 1
        for matrix in self.design.group_matrices:
            first, last = last, last + matrix.shape[1]
            yield matrix, slice(first, last)

    def level_averages(self, matrix, at: slice, centre) -> NDArray[np.float64]:
        """Return the average of each level's own columns over its rows (level, column).

        ``centre`` holds the average of every slope over all rows. A level with no rows gets zeros.
        """
        total = self.curvature
        own = np.bincount(matrix.codes, total, matrix.n_levels + 1)[:-1]
        scale = np.divide(np.sum(total), own, out=np.zeros(len(own)), where=own > 0.0)
        return centre[at.start - 1 : at.stop - 1].reshape(len(own), -1) * scale[:, None]


@dataclass(frozen=True)
class Finished:
    """Published fit at smoothing parameters ``weights``, with measured cluster noise and jackknife.

    Spans every coefficient of ``mode`` across one or more predictors. ``core`` is the mode
    measured (``mode.apart``, with ``bread`` when set), and ``left_out.covariance`` alone stays
    in its columns. ``clusters`` labels the rows of ``mode`` and ``used`` indexes
    positive-weight model rows in label order. ``inside`` flags
    columns of single-cluster levels, ``unseen`` flags curves with no data variation, and ``bends``
    flags curves whose penalised part carries data information (``bends_told``). ``noise`` covers
    ``curves`` followed by unpenalised ``plain`` columns (with factor levels beside per-level
    numeric slopes evaluated at the numeric training average). ``searched`` indicates that
    smoothing parameters were estimated.
    """

    rows: Refits
    mode: Mode
    core: Mode
    clusters: Clusters
    used: NDArray[np.intp]
    curves: list
    weights: NDArray[np.float64]
    bends: NDArray[np.bool_]
    inside: NDArray[np.bool_]
    unseen: NDArray[np.bool_]
    plain: NDArray[np.intp]
    noise: Noise
    left_out: LeftOut
    searched: bool

    @classmethod
    def measured(
        cls, rows: Refits, mode: Mode, clusters: Clusters, predictors, lambdas, searched, core=None
    ) -> Finished:
        """Measure cluster noise and leave-one-cluster-out covariance at ``mode``.

        Curves whose penalised part carries no data information are measured across their column
        block (``_unbent``) rather than their penalty directions, avoiding rounding noise.
        ``clusters`` labels the model's observations and is repeated automatically when ``mode``
        holds multiple pseudo-rows per observation. Pass ``core`` to reuse a prepared
        ``mode.apart`` (such as with ``bread`` set); ``None`` uses ``mode.apart``.
        """
        inside, used = rows.inside(clusters), clusters.order
        clusters = clusters.repeated(mode.design.n // len(clusters.codes))
        curves = curves_of(rows.design, rows.penalties, inside)
        weights = np.array([lambdas[curve.name] for curve in curves])
        bends = bends_told(rows, mode, curves, weights)
        parts, smoothed = [], np.zeros(len(inside), dtype=bool)
        for curve, bent in zip(curves, bends, strict=True):
            smoothed[curve.at] = True
            parts.append(curve.judged if bent else _unbent(mode, curve.at))
        plain, beside = np.flatnonzero(~smoothed), {}
        for its in predictors:
            beside |= _slopes_beside(its)
        for at in plain:
            slopes = beside.get(at, {})
            parts.append(Part(np.array([at, *slopes]), np.array([[1.0, *slopes.values()]])))
        core = mode.apart if core is None else core
        noise, left_out = measure(core, clusters, parts, leave_out=True)
        assert left_out is not None
        if core.turn is not None:
            left_out = replace(left_out, alone=core.given(left_out.alone / core.scale) * mode.scale)
        its = used, curves, weights, bends, inside, rows.unseen(mode), plain
        return cls(rows, mode, core, clusters, *its, noise, left_out, searched)

    @property
    def curve_noise(self) -> Noise:
        """Return the ``Noise`` slice for ``curves`` alone, as expected by ``cluster_search``."""
        noise, count = self.noise, len(self.curves)
        return Noise(noise.factor[:count], noise.clusters[:count], noise.absorbed[:count])

    @cached_property
    def chosen(self) -> NDArray[np.bool_]:
        """Flag curves whose smoothing parameters were selected using cluster noise."""
        estimated = [c.estimated and not np.all(self.unseen[c.at]) for c in self.curves]
        return np.array(estimated, dtype=bool) & self.searched & self.bends

    @cached_property
    def priors(self) -> NDArray:
        """Return the noise factor used for each ``chosen`` smoothing parameter, else ``1``."""
        return np.where(
            self.chosen, whole_factors(self.mode, self.curves, self.weights, self.noise), 1.0
        )

    @cached_property
    def covariances(self) -> tuple[NDArray, NDArray, NDArray, NDArray | None, tuple | None]:
        """Return joint ``(tests, errors, scatter, root, apart)`` over all predictors' columns."""
        return _covariances(self)


def _unbent(mode: Mode, at: slice) -> Part:
    """Return a scale-weighted ``Part`` for a curve whose penalised part has no data information.

    Weights each column of ``at`` by the square root of its curvature-weighted sum of squares so
    any remaining unpenalised part (such as a linear slope on a two-valued column) is measured as
    one block; returns an empty ``Part`` when other columns span the whole block.
    """
    values = np.diag(np.sqrt(mode.spread[at]))
    return Part(at, values if np.sum(mode.freedom[at]) > TOLD else values[:0])


def _slopes_beside(its: Predictor) -> dict[int, dict[int, float]]:
    """Return ``{level's column: {slope's column: evaluation point}}`` for per-level numeric slopes.

    Columns are the mode's; each evaluation point is the numeric input's training average where
    that level is reported (clamped to a held level's range).
    """
    from superglm.inference._term_covariance import slopes_beside

    found: dict[int, dict[int, float]] = {}
    first, groups = its.slopes.start, list(its.groups)
    for group in groups:
        if not isinstance(its.specs.get(group.feature_name), Categorical):
            continue
        slopes = slopes_beside(group.feature_name, its.interactions, groups, groups)
        for averages, _, own in slopes:
            for level, (average, at) in enumerate(zip(averages, own, strict=True)):
                found.setdefault(first + group.start + level, {})[first + int(at)] = float(average)
    return found


def shared_noise_of(
    fit: Finished, its: Predictor, column: Hashable, horizon: int | None, steps: int
) -> SharedNoise:
    """Build the persisted ``SharedNoise`` for predictor ``its`` from the measured ``fit``."""
    mode, noise, at = fit.mode, fit.noise, its.at
    *covariances, root, apart = fit.covariances
    tests, errors, scatter = (each[at][:, at] for each in covariances)
    centre = mode.middle[its.slopes.start - 1 : its.slopes.stop - 1] - its.shift
    # Curves with no data variation have no cluster-identified shape away from their single value.
    alone = np.vstack([fit.left_out.alone, np.eye(len(fit.unseen))[fit.unseen]])[:, at]
    scale = mode.scale[at] / mode.scale[its.intercept]
    alone = SettledAlone.of(alone, scale, centre, fit.inside[at])
    pull, squares = shares(fit.core, fit.clusters, weight=its.weight)
    pull, inside = np.array(fit.core.given(pull)[:, at]), fit.inside[at]
    pull[:, 0] -= pull[:, 1:] @ centre
    # The model judges the levels within one cluster.
    pull[:, inside] = 0.0
    if squares is not None:
        squares = _uncentred(fit.core.spread_out(squares)[at][:, at], centre)
        squares[inside], squares[:, inside] = 0.0, 0.0
        _frozen(squares)
    share = Shares(_frozen(pull), squares, fit.clusters.alike, its.constant)
    average = centre if its.average is None else its.average
    middle = np.append(1.0, average)
    carried = _carried(fit, its, share, middle)
    if its.constant:
        slopes = _slopes(fit, its, carried, average)
    else:  # No column is centred: a predicted mean weighs all the coefficients that it reads.
        width = len(carried) - 1
        slopes = (Slope(slice(1, 1 + width), np.zeros((1, width)), freedom_of(carried[1:])),)
    own = range(its.slopes.start, its.slopes.stop)
    mine = {curve.name: j for j, curve in enumerate(fit.curves) if curve.at.start in own}
    owned: dict[str, tuple[str, ...]] = {}
    for name, j in mine.items():
        group = fit.rows.penalties[j].group_name
        owned[group] = (*owned.get(group, ()), name)
    return SharedNoise(
        column=column,
        horizon=horizon,
        labels=fit.clusters.count,
        owned=owned,
        factors={name: float(noise.factor[j]) for name, j in mine.items()},
        carried={name: float(noise.clusters[j]) for name, j in mine.items()},
        priors={name: float(fit.priors[j]) for name, j in mine.items() if fit.chosen[j]},
        errors=_frozen(_uncentred(errors, -its.shift)),
        tests=_frozen(_uncentred(tests, -its.shift)),
        scatter=_frozen(_uncentred(scatter, centre)),
        clusters=carried,
        means=MeanFreedom(share, slopes, middle),
        silent=alone.moved,
        alone=alone,
        steps=steps,
        root=None if root is None else _frozen(root[its.slopes]),
        apart=None if apart is None else _own_apart(its, *apart),
    )


def _own_apart(its: Predictor, covariance, columns, loadings) -> tuple | None:
    """Return the whole fit's ``apart`` over ``its`` columns and its public intercept.

    ``None`` without an intercept, or where it or another predictor's column is swapped with these.
    """
    at, shift = its.at, np.append(0.0, its.shift)
    own = np.arange(len(covariance))[at]
    mine, loadings = np.isin(columns, own), loadings[at]
    if not its.constant or np.any(loadings[:, ~mine]) or np.any(loadings[1:, columns == own[0]]):
        return None
    columns, loadings = np.searchsorted(own, columns[mine]), loadings[:, mine]
    plain = np.all(loadings[1:] == (np.arange(1, len(own))[:, None] == columns), axis=0)
    loadings[0] += shift @ loadings
    shift[columns] = 0.0
    # Away from the near-copies, a column that moves the mean at zero by less than the average
    # row's own variance loses at most a bit there. So do levels, which rows may hold as codes.
    covariance = covariance[at][:, at]
    still = plain & (loadings[0] ** 2 * np.diag(covariance)[columns] <= covariance[0, 0])
    shift[columns[still]] = loadings[0, still]
    return _frozen(_uncentred(covariance, -shift[1:])), columns[~still], loadings[:, ~still]


def _covariances(fit: Finished) -> tuple:
    """Return ``(tests, errors)`` uncentred, ``(scatter, root)`` centred, and ``apart``.

    The first two add each curve's prior variance ``phi c / lambda`` (with ``c`` in ``fit.priors``)
    to ``scatter``, the leave-one-cluster-out covariance, and work out the levels within one cluster
    separately. ``errors`` also adds the smoothing-estimation allowance of the ``fit.chosen``
    components. Beside near-copies ``root @ root.T`` is ``tests`` in centred coordinates, away from
    solved-out and single-cluster levels, and ``apart`` is as in ``SharedNoise``; otherwise both
    are ``None``.
    """
    mode, curves, chosen, dispersions = fit.mode, fit.curves, fit.chosen, fit.priors * fit.mode.phi
    core, left = fit.core, fit.left_out.covariance
    # Omit single-cluster levels here: cluster deletion already captures their effect on the other
    # coefficients, and ``inside_errors`` fills in their own block afterwards.
    prior = prior_errors(core, [curve.judged for curve in curves], fit.weights * dispersions)
    whole, scatter = left + _through(core, prior), core.spread_out(left)
    alone = SettledAlone.of(fit.left_out.alone, mode.scale, mode.middle, fit.inside).null
    given = fit.inside, _independent(alone), _mixed_terms(fit, dispersions)
    filled = partial(inside_errors, mode, fit.rows.design, fit.clusters)
    tests = errors = filled(_uncentred(core.spread_out(whole), mode.middle), *given)
    allowance = np.zeros_like(whole)
    told = [chose * curve.told(n) for chose, curve, n in zip(chosen, curves, fit.noise.clusters)]
    if np.any(chosen):
        parts = [curve.whole for curve in curves]
        allowance = _through(core, smoothing_allowance(core, parts, fit.weights, dispersions, told))
        # A level with no rows has the spread between levels as its error, as an unseen one does.
        allowance[mode.empty], allowance[:, mode.empty] = 0.0, 0.0
        errors = tests + _uncentred(core.spread_out(allowance), mode.middle)
    if core.turn is None:
        return tests, errors, scatter, None, None
    # Solved-out and single-cluster levels have rows of zeros.
    own = core.turn @ half_of(whole[np.ix_(core.others, core.others)])
    root = np.zeros((len(whole), own.shape[1]))
    root[core.others] = own
    root[fit.inside] = 0.0
    inside, swapped = fit.inside[core.others], core.turn != np.eye(len(core.turn))
    if np.any(swapped[inside]) or np.any(swapped[:, inside]):
        return tests, errors, scatter, root, None
    columns, far = core.others[1:][~inside[1:]], np.array(mode.middle)
    loadings = core.given(1.0 * (np.arange(len(whole)) == columns[:, None])).T
    loadings[0] -= mode.middle @ loadings[1:]
    far[columns - 1] = 0.0
    apart = filled(_uncentred(whole, far), *given, (columns, loadings))
    return tests, errors, scatter, root, (apart + _uncentred(allowance, far), columns, loadings)


def _through(mode: Mode, covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map ``covariance`` through ``mode.bread`` into the fit's terminal curvature, if set."""
    return covariance if mode.bread is None else mode.bread @ covariance @ mode.bread.T


def _independent(null: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return linearly independent columns spanning ``null``, row-scaled before SVD."""
    size = np.max(np.abs(null), axis=1, initial=0.0, keepdims=True)
    size = np.where(size > 0.0, size, 1.0)
    axes, values, _ = np.linalg.svd(null / size, full_matrices=False)
    return size * axes[:, values > 1e-8]


def _mixed_terms(fit: Finished, dispersions: NDArray) -> list[MixedTerm]:
    """Return ``MixedTerm`` entries for terms mixing single-cluster and multi-cluster levels.

    Applies to single-predictor fits whose mode rows correspond one-to-one with model rows.
    """
    found: list[MixedTerm] = []
    own: dict[int, list[int]] = {}
    for j, (curve, component) in enumerate(zip(fit.curves, fit.rows.penalties, strict=True)):
        if curve.inner is not None:
            own.setdefault(component.group_index, []).append(j)
    for index, its in sorted(own.items()):
        matrix: Any = fit.rows.design.group_matrices[index]
        at = fit.curves[its[0]].at
        rows = np.bincount(matrix.codes, fit.mode.curvature > 0.0, matrix.n_levels + 1)[:-1]
        judged = (rows > 0) & ~fit.inside[at].reshape(matrix.n_levels, -1)[:, 0]
        if np.any(judged):
            told = max(fit.curves[j].told(fit.noise.clusters[j]) for j in its)
            spread = np.zeros((at.stop - at.start,) * 2)
            for j in its:
                beyond = dispersions[j] - fit.mode.phi
                spread += beyond * fit.weights[j] * fit.curves[j].inner
            found.append(MixedTerm(at, matrix, judged, told, spread))
    return found


def _carried(fit: Finished, its: Predictor, share: Shares, middle: NDArray) -> NDArray[np.float64]:
    """Return equal clusters behind each coefficient (infinite for single-cluster random levels).

    A curve's columns share its count, staying ``inf`` when other columns span the whole curve.
    Each judged level of a random effect or ``basis="fs"`` factor smooth takes the count behind
    its mean, evaluated at its rows' average in its own columns and ``middle`` elsewhere (leading
    1 for the intercept). Single-cluster random levels stay ``inf`` because their errors come
    from the model or the term's other levels.
    """
    carried, count = np.full(len(fit.inside), np.inf), len(fit.curves)
    carried[fit.plain] = fit.noise.clusters[count:]
    for curve, equal, bent in zip(fit.curves, fit.noise.clusters, fit.bends, strict=False):
        if equal > 0.0 or (bent and curve.inner is None):
            carried[curve.at] = np.minimum(carried[curve.at], equal)
    carried = np.array(carried[its.at])
    for matrix, at in its.blocks:
        if not _by_level(matrix):
            continue
        average = its.level_averages(matrix, at, middle[1:])
        width, seen = average.shape[1], np.any(average != 0.0, axis=1)
        own = None if width == 1 else scipy.linalg.block_diag(*average)
        each = share.clusters(level_rows(middle, at, own))
        carried[at] = np.where(seen, each, carried[at.start]).repeat(width)
    carried[fit.inside[its.at]] = np.inf
    return carried


def _by_level(matrix) -> bool:
    """Return whether ``matrix`` is a per-level random effect or ``basis="fs"`` factor smooth."""
    if isinstance(matrix, FactorSmoothGroupMatrix):
        return matrix.factor_basis != "sz"
    return isinstance(matrix, RandomEffectGroupMatrix)


def _slopes(fit: Finished, its: Predictor, carried: NDArray, centre: NDArray) -> tuple[Slope, ...]:
    """Return ``Slope`` entries for curves and numeric terms, with column means from ``centre``.

    Level blocks (``its.marks``), single two-valued columns, and curves whose penalised part
    carries no data information are omitted because predicted-mean cluster counts evaluate them
    at each row's own values. Each entry also records its term's blank-row level column, if any.
    """
    found, groups = [], its.groups
    bent = {curve.at.start for curve, its in zip(fit.curves, fit.bends, strict=True) if its}
    flat = {curve.at.start for curve in fit.curves} - bent
    blanks = {g.feature_name: 1 + g.start for g in groups if g.subgroup_type == BLANK}
    for group, (matrix, at) in zip(groups, its.blocks, strict=True):
        read = group.name in its.marks or its.slopes.start + at.start - 1 in flat
        if read or _two_valued(matrix, fit.used):
            continue
        middle = centre[None, at.start - 1 : at.stop - 1]
        if _by_level(matrix):
            middle = its.level_averages(matrix, at, centre)
        blank = blanks.get(group.feature_name)
        found.append(Slope(at, middle, freedom_of(carried[at]), blank))
    return tuple(found)


def _two_valued(matrix, row) -> bool:
    """Return whether ``matrix`` is one column with at most two values on rows ``row``."""
    if matrix.shape[1] > 1:
        return False
    value = np.asarray(matrix.matvec(np.ones(1)))[row]
    return not np.any((value != np.min(value)) & (value != np.max(value)))


def _uncentred(covariance: NDArray[np.float64], centre: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform covariance of ``(a, b)`` into covariance of ``(a - centre' b, b)``."""
    moved = np.array(covariance)
    moved[0] -= centre @ covariance[1:]
    moved[:, 0] -= moved[:, 1:] @ centre
    return 0.5 * (moved + moved.T)


def _frozen(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    covariance.setflags(write=False)
    return covariance
