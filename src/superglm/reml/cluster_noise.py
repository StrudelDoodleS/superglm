"""Cluster-level shared-noise measurement and leave-one-cluster-out covariance.

``Clusters`` identifies which rows share noise. At a ``Mode``, ``measure`` computes each ``Part``'s
noise factor, equal clusters and optional leave-one-cluster-out covariance; ``noise_factors``
updates the factors alone in one row pass; ``prior_errors`` forms the smoothing penalties'
contribution; ``shares`` gives each cluster's share of any predicted mean; ``told_by`` maps
equal-cluster counts to a 0-to-1 weight; ``label_sums`` sums rows per label.

Not here: the mode and its row sums (``reml.cluster_mode``), the eliminated levels
(``reml.cluster_levels``), the measured directions (``reml.cluster_directions``), errors of levels
that lie within one cluster (``reml.cluster_inside``), extra variance from estimating smoothing
parameters (``reml.cluster_allowance``), pre-fit checks (``model.cluster_ops``), fit publication
(``model.cluster_finish``), smoothing search (``model.cluster_search``), and the persisted object
readers ask (``model.shared_noise``).

Method: rows ``z_i`` are centred with the intercept first, with score ``s_i``, Fisher curvature
``h_i``, ``H = sum h z z'``, ``A = H + S``, and cluster ``g`` contributing ``H_g`` and ``s_g``.
REML assumes ``Var(s_i) = phi h_i`` with independent rows. For a part with unscaled smoothing
penalty ``D'D`` and ``U = A^-1 D'``:
    E = tr(U'HU)     L = sum_g tr(U'H_g A^-1 H_g U)     c = sum_g |U's_g|^2 / (phi (E - L))
Here ``L`` is the portion of cluster noise absorbed by the fit. The equal-cluster count
``n = (sum a_g)^2 / sum a_g^2`` is the smaller of its values for ``a_g = tr(U'H_g U)`` and for
``a_g`` minus cluster ``g``'s share of ``L``. REML's independence assumption counts as one extra
cluster: ``c <- (1 + n c) / (1 + n)``.

Leave-one-cluster-out changes ``v_g = (A - H_g)^+ s_g`` give the covariance
``(G - 1) / G sum_g v_g v_g'`` (the cluster jackknife CV3; MacKinnon, Nielsen and Webb,
*J. Appl. Econometrics* 38, 2023) with smoothing penalties held fixed. When a single cluster alone
settles a direction, its score there is zero and leaving it out would falsely suggest certainty:
the pseudoinverse drops the direction and records it in ``LeftOut.alone`` so downstream readers
withhold its standard error. For overlapping responses covering ``horizon`` consecutive labels,
runs of ``r`` labels (twice ``horizon``, up to half the labels) start ``step`` labels apart — the
largest divisor of ``r`` up to ``r / 7``, or 1 when fewer than 3 equal runs carry a column during
leave-out — so each label lies in ``cover = r / step`` runs (the block jackknife; Künsch,
*Annals of Statistics* 17, 1989). Leaving each run out scales the sum by
``(1 - r / G) / (cover * kept)``, where ``kept`` is the share of long-run variance those runs
retain. Each cluster enters only through ``H_g`` and ``s_g``; clusters with at most as many rows
as core columns are evaluated row by row, and larger clusters via cross-products, giving the same
values up to rounding.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import scipy.linalg
import scipy.sparse
from numpy.typing import NDArray

from superglm.group_matrix import DesignMatrix
from superglm.reml.cluster_directions import Directions, pulled
from superglm.reml.cluster_levels import eigh, over, times
from superglm.reml.cluster_mode import (
    Mode,
    Part,
    Spread,
    _batches,
    _pieces,
    _Sums,
    summed_rows,
)

# Maximum absorbed share of a part's noise corrected for in the denominator.
_ABSORBED = 0.999
# Equal clusters from which a noise factor counts in full; smaller counts clamp here (1 df).
MIN_CLUSTERS = 2.0
# Fewest runs covering each label when ``run >= _STARTS``. Starting one at every label would make
# their estimates only 1% less variable: 2/3 against 2/3 + 1/(3 n^2) of the variance from runs that
# do not overlap (Welch, *Proc. Winter Simulation Conference*, 1987).
_STARTS = 7
# A column settled by one run has under 2.5 equal runs; below this cutoff, runs start at every
# label so no single-run direction is missed.
_FEW_RUNS = 3.0
# Maximum rows kept in ``Shares.pull``; ``Shares.squares`` still counts single levels exactly.
_SHARE_ROWS = 512
# Minimum fraction of a direction's information remaining without a cluster; below this, that
# cluster alone settles the direction and leaving it out gives no valid error estimate.
_LOST = 1e-8


@dataclass(frozen=True)
class Clusters:
    """Cluster membership for rows that share noise.

    ``codes`` indexes distinct labels in sorted order (``-1`` for zero-weight rows). ``horizon``
    is the number of consecutive labels each response covers (1 without overlap). ``every`` starts
    a run at every label rather than ``step`` labels apart.
    """

    codes: NDArray[np.intp]
    count: int
    horizon: int = 1
    every: bool = False

    def repeated(self, count: int) -> Clusters:
        """Return clusters with each observation label repeated ``count`` times consecutively.

        Used when ``Mode`` holds ``count`` pseudo-rows per observation across ``count`` parameters.
        """
        return self if count == 1 else replace(self, codes=np.repeat(self.codes, count))

    @property
    def run(self) -> int:
        """Labels summed per run: 1 without overlap, or ``2 * horizon`` up to half the labels."""
        return 1 if self.horizon == 1 else min(2 * self.horizon, max(self.count // 2, 1))

    @cached_property
    def step(self) -> int:
        """Labels between consecutive run starts (1 when ``every`` is set).

        Otherwise the largest divisor of ``run`` up to ``run / 7``.
        """
        steps = range(1, 2 if self.every else max(self.run // _STARTS, 1) + 1)
        return max(step for step in steps if self.run % step == 0)

    @property
    def cover(self) -> int:
        """Number of runs each label lies in (1 without overlap)."""
        return self.run // self.step

    @cached_property
    def merged(self) -> Clusters:
        """Clusters with every ``step`` consecutive labels merged into one piece of a run."""
        if self.step == 1:
            return self
        codes = np.where(self.codes < 0, -1, self.codes // self.step)
        return Clusters(codes, -(-self.count // self.step))

    @property
    def kept(self) -> float:
        """Share of long-run variance retained by runs of length ``run`` (1 without overlap)."""
        lag = np.arange(1, self.horizon) / self.horizon
        inside = np.maximum(1.0 - lag * self.horizon / self.run, 0.0)
        return float((1.0 + 2.0 * np.sum((1.0 - lag) * inside)) / (1.0 + 2.0 * np.sum(1.0 - lag)))

    @cached_property
    def alike(self) -> float:
        """Number of runs that tell as much as one would on its own (1 without overlap).

        It is the sum over starts of the squared correlation of two runs' sums, which share labels
        and, near their ends, parts of the same response.
        """
        lag, far = np.arange(1 - self.run, self.run), (self.run + self.horizon) // self.step
        apart = lag + self.step * np.arange(-far, far + 1)[:, None]
        shared = np.maximum(1.0 - np.abs(apart) / self.horizon, 0.0) @ (self.run - np.abs(lag))
        return float(np.sum((shared / np.max(shared)) ** 2))

    @cached_property
    def near(self) -> scipy.sparse.csr_array:
        """Share of the response that each two labels have in common: 1 on the diagonal."""
        reach = min(self.horizon, self.count)
        lag = np.arange(1 - reach, reach)
        shared = (1.0 - np.abs(lag) / self.horizon)[:, None]
        shape = (self.count, self.count)
        return scipy.sparse.diags_array(shared, offsets=lag, shape=shape).tocsr()

    @cached_property
    def order(self) -> NDArray[np.intp]:
        """Row indices of positive-weight rows, ordered cluster by cluster."""
        order = np.argsort(self.codes, kind="stable")
        return order[int(np.count_nonzero(self.codes < 0)) :]

    @cached_property
    def start(self) -> NDArray[np.intp]:
        """Start offsets of each cluster in ``order`` (length ``count + 1``)."""
        sizes = np.bincount(self.codes[self.codes >= 0], minlength=self.count)
        return np.concatenate(([0], np.cumsum(sizes))).astype(np.intp)


@dataclass(frozen=True)
class Noise:
    """Measured shared noise per part.

    ``factor`` is the noise factor ``c`` relative to independent rows, ``clusters`` is the number
    of equal clusters ``n``, and ``absorbed`` is ``L / E``.
    """

    factor: NDArray[np.float64]
    clusters: NDArray[np.float64]
    absorbed: NDArray[np.float64]


@dataclass(frozen=True)
class LeftOut:
    """Leave-one-cluster-out (or leave-one-run-out) jackknife output.

    ``covariance`` is the jackknife covariance over ``(centred intercept, slopes)``. Rows of
    ``alone`` span directions settled by a single cluster or run, scaled by ``Mode.scale``
    (coefficient times column standard deviation); their variance is omitted from ``covariance``.
    """

    covariance: NDArray[np.float64]
    alone: NDArray[np.float64]


@dataclass(frozen=True)
class _Batch:
    """Batch statistics for a set of clusters or label runs (one row per cluster or run).

    Per part: ``shown`` is ``|U' s_g|^2``, ``carried`` is ``tr(U' H_g U)``, and ``absorbed`` is
    ``tr(U' H_g A^+ H_g U)``. When ``leave_out=True``, also holds core ``change``, level change
    ``own`` at ``level``, ``alone`` for directions over ``(centred intercept, slopes)`` settled by
    one cluster or run, and ``settled`` as ``(level_codes, directions)`` for directions settled
    within a solved-out level's own coefficients.
    """

    shown: NDArray[np.float64]
    carried: NDArray[np.float64]
    absorbed: NDArray[np.float64]
    change: NDArray[np.float64] | None = None
    level: NDArray[np.intp] | None = None
    own: NDArray[np.float64] | None = None
    alone: NDArray[np.float64] | None = None
    settled: tuple[NDArray[np.intp], NDArray[np.float64]] | None = None


def noise_factors(
    mode: Mode, clusters: Clusters, parts: Sequence[Part], known: Noise
) -> NDArray[np.float64]:
    """Compute each part's noise factor at ``mode`` in one row pass.

    Equal-cluster counts and absorbed shares are reused from ``known``.
    """
    directions, width = Directions(mode, parts), len(mode.data)
    shown, level = np.zeros(len(parts)), np.arange(mode.levels.count)
    for sums in _runs(_cluster_sums(mode, clusters.merged, mode.score), clusters.cover):
        own = sums[:, width:]
        score = sums[:, :width] + own @ mode.lifts
        own = own.reshape(len(own), -1, mode.levels.size)
        shown += np.sum(directions.shown(score, level, own), axis=0)
    expected = _from_sums(mode, directions, mode.sums).carried[0] * (1.0 - known.absorbed)
    return _counted(mode, clusters, shown, expected, known.clusters)


def measure(
    mode: Mode, clusters: Clusters, parts: Sequence[Part], *, leave_out: bool = False
) -> tuple[Noise, LeftOut | None]:
    """Measure shared noise per part and, if ``leave_out=True``, return a ``LeftOut`` result.

    Without overlap, the jackknife covariance is ``(G - 1) / G sum_g v_g v_g'``, where ``v_g`` is
    the change on leaving out cluster ``g`` of ``G``. With overlapping responses, runs of ``r``
    labels starting ``step`` labels apart are left out in turn, scaled by
    ``(1 - r / G) / (cover * kept)``; if ``leave_out=True`` and any part has fewer than
    ``_FEW_RUNS`` equal runs, repeats with ``every=True`` so no single-run stretch is missed,
    keeping the coarse-step noise factors the smoothing search used.
    """
    directions, count, cover = Directions(mode, parts), len(parts), clusters.cover
    shown, expected, lost = np.zeros(count), np.zeros(count), np.zeros(count)
    before, after = np.zeros(count), np.zeros(count)
    spread, alone = Spread.empty(mode) if leave_out else None, np.zeros((0, len(mode.scale)))
    settled = np.zeros((mode.levels.count, *(mode.levels.size,) * 2))
    # Settled directions are told apart on standardised columns, so no coefficient's units decide.
    unit = mode.scale[mode.levels.columns].reshape(-1, mode.levels.size)
    for batch in (_by_run if cover > 1 else _by_cluster)(mode, clusters, directions, leave_out):
        its, gone = batch.carried / cover, batch.absorbed / cover
        shown += np.sum(batch.shown, axis=0)
        expected += np.sum(its, axis=0)
        lost += np.sum(gone, axis=0)
        before += np.sum(its**2, axis=0)
        after += np.sum(np.maximum(its - gone, 0.0) ** 2, axis=0)
        if spread is not None:
            assert batch.change is not None and batch.level is not None and batch.own is not None
            spread.add(batch.change, batch.level, batch.own)
        if batch.alone is not None:
            alone = _spanned(np.vstack([alone, batch.alone * mode.scale]))
        if batch.settled is not None:
            level, its = batch.settled
            its = its * unit[level]
            its = its / np.linalg.norm(its, axis=1, keepdims=True)
            np.add.at(settled, level, its[:, :, None] * its[:, None])
    values, axes = eigh(settled)
    level, a = np.nonzero(values > 1e-8)
    if len(level):
        still = np.zeros((len(level), len(mode.data)))
        still = mode.every(still, level[:, None], (axes[level, :, a] / unit[level])[:, None])
        alone = _spanned(np.vstack([alone, still * mode.scale]))
    left = np.maximum(expected - lost, 0.0)
    equal = np.minimum(_equal(expected, before), _equal(left, after)) / clusters.alike
    share = np.divide(lost, expected, out=np.zeros(count), where=expected > 0.0)
    share = np.minimum(share, _ABSORBED)
    noise = Noise(_counted(mode, clusters, shown, expected * (1.0 - share), equal), equal, share)
    if spread is None:
        return noise, None
    if clusters.step > 1 and np.any((equal > 0.0) & (equal < _FEW_RUNS)):
        finer, left_out = measure(mode, replace(clusters, every=True), parts, leave_out=True)
        # The factors stay those that the smoothing search saw.
        return replace(finer, factor=noise.factor), left_out
    # Without overlap, (1 - 1 / G) matches a t-interval on cluster means of equal clusters.
    size = (1.0 - clusters.run / clusters.count) / (cover * clusters.kept)
    return noise, LeftOut(size * mode.whole(spread), alone)


def _spanned(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an orthonormal row basis spanning ``rows`` after normalising each non-zero row."""
    size = np.linalg.norm(rows, axis=1, keepdims=True)
    _, values, axes = np.linalg.svd(rows / np.where(size > 0.0, size, 1.0), full_matrices=False)
    return axes[values > 1e-8 * max(float(np.max(values, initial=0.0)), 1e-300)]


def prior_errors(mode: Mode, parts: Sequence[Part], scales: Sequence[float]) -> NDArray[np.float64]:
    """Return ``A^+ (sum_j w_j D_j' D_j) A^+`` over ``(centred intercept, slopes)``.

    ``scales`` supplies the multipliers ``w_j``.
    """
    directions, spread = Directions(mode, parts), Spread.empty(mode)
    each = np.repeat(np.asarray(scales, dtype=np.float64), [len(p.root) for p in directions.parts])
    spread.core += (directions.each * each) @ directions.each.T
    for i, a in directions.mine.items():
        pull = mode.pull[:-1]
        own = scales[i] * directions.weight[:-1, a, None] * pull[:, a]
        spread.core += scales[i] * directions.within[i]
        spread.across += directions.lifted[:-1, a].T @ _blocks(own[:, None])
        spread.own += _blocks(own[:, :, None] * pull[:, a, None])
    return mode.whole(spread)


def _blocks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Assemble a block-diagonal matrix from 3D ``values`` shaped ``(block, row, column)``."""
    count, rows, columns = values.shape
    found = np.zeros((count, rows, count, columns))
    found[np.arange(count), :, np.arange(count)] = values
    return found.reshape(count * rows, count * columns)


def _equal(total, squares) -> NDArray[np.float64]:
    """Return the number of equal clusters giving ``total`` and sum of squares ``squares``."""
    return np.divide(total**2, squares, out=np.zeros(len(total)), where=squares > 0.0)


def told_by(equal) -> NDArray[np.float64]:
    """Return how far ``equal`` clusters judge a term: 0 at 1 cluster, 1 from ``MIN_CLUSTERS``.

    Rises linearly in between so a single stray row in a second cluster cannot flip a rule on.
    """
    return np.clip(np.asarray(equal) - 1.0, 0.0, MIN_CLUSTERS - 1.0)


def _counted(mode, clusters, shown, expected, equal) -> NDArray[np.float64]:
    """Shrink raw noise ratios toward 1, counting REML's independence assumption as one cluster."""
    scale = mode.phi * clusters.cover * clusters.kept
    raw = np.divide(shown, scale * expected, out=np.ones(len(shown)), where=expected > 0.0)
    told = equal * told_by(equal)
    return (1.0 + told * raw) / (1.0 + told)


def _runs(sums: Iterator[NDArray[np.float64]], run: int) -> Iterator[NDArray[np.float64]]:
    """Sum ordered arrays over runs of ``run`` consecutive entries, including partial end runs."""
    if run == 1:
        yield from sums
        return
    each = np.concatenate(list(sums))
    ahead = np.concatenate([each, np.zeros((run - 1, *each.shape[1:]))])
    behind = np.concatenate([np.zeros((run, *each.shape[1:])), each])[: len(ahead)]
    yield np.cumsum(ahead - behind, axis=0)


def shares(
    mode: Mode, clusters: Clusters, *, weight: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return each cluster's share of any predicted mean as ``(pull, squares)``.

    Each row of ``pull`` over ``(centred intercept, all slopes)`` gives how far a design row's
    mean moves if every row of that cluster moves by one; the shares of a mean sum to one, so
    ``1 / sum s^2`` equal clusters do the same work (Kish, *Survey Sampling*, 1965). Under
    ``horizon=``, runs of labels replace clusters and are scaled by ``sqrt(alike) / cover`` so
    that count holds. Past ``_SHARE_ROWS`` clusters, ``pull`` bins several clusters per row
    while ``squares`` keeps the exact unbinned ``pull' pull``.

    ``weight`` specifies the curvature-weighted shift of each row of ``mode`` under a unit shift in
    the target predictor, defaulting to ``mode.curvature`` for a single predictor. For one
    parameter in a multi-predictor ``StackedRows``, pass ``StackedRows.weight(k)`` so shares sum to
    one for that parameter and zero for the others.
    """
    weight = mode.curvature if weight is None else weight
    width, spread, met = len(mode.data), Spread.empty(mode), 0
    pull = np.zeros((_SHARE_ROWS, width + len(mode.lifts)))
    level = np.arange(mode.levels.count)
    for total in _runs(_cluster_sums(mode, clusters.merged, weight), clusters.cover):
        own, at = total[:, width:], np.broadcast_to(level, (len(total), len(level)))
        change = (total[:, :width] + own @ mode.lifts) @ mode.inverse
        own = pulled(mode.pull[:-1], own.reshape(len(own), -1, mode.levels.size))
        spread.add(change, at, own)
        np.add.at(pull, np.arange(met, met + len(total)) % len(pull), mode.every(change, at, own))
        met += len(total)
    scale = np.sqrt(clusters.alike) / clusters.cover
    return scale * pull[:met], scale**2 * mode.whole(spread)


def _cluster_sums(mode: Mode, clusters: Clusters, values: NDArray) -> Iterator[NDArray[np.float64]]:
    """Yield per-cluster ``values``-weighted sums over ``(intercept, centred slopes, levels)``.

    Clusters come in label order, a batch at a time.
    """
    high, low = mode.centre
    middle, levels = high if low is None else high + low, mode.levels
    first = 0
    for total in label_sums(mode.design, clusters, values, middle, 8 * len(mode.lifts)):
        if levels.count:
            start = clusters.start[first : first + len(total) + 1]
            rows, first = clusters.order[start[0] : start[-1]], first + len(total)
            shape = (len(total), levels.count + 1)
            at = levels.code[rows], start - start[0]
            own = np.empty((len(total), levels.count, levels.size))
            for a, each in enumerate(levels.times(values[rows], rows).T):
                own[..., a] = scipy.sparse.csr_array((each, *at), shape=shape).toarray()[:, :-1]
            total = np.hstack([total, own.reshape(len(total), -1)])
        yield total


def label_sums(
    design: DesignMatrix, clusters: Clusters, values: NDArray, centre=0.0, beside: int = 0
) -> Iterator[NDArray[np.float64]]:
    """Yield ``values``-weighted sums of ``(1, design - centre)`` over each cluster's rows.

    Clusters come in label order, a batch at a time, reserving ``beside`` extra bytes per cluster
    in the batch budget.
    """
    from superglm.solvers.centered_system import _design_leaf_parts

    leaves, each = _design_leaf_parts(design).parts, 8 * (1 + design.p) + beside
    for some in _batches(clusters.start[1:], np.full(clusters.count, each, dtype=np.int64)):
        start = clusters.start[some.start : some.stop + 1]
        rows = clusters.order[start[0] : start[-1]]
        yield summed_rows(design, leaves, centre, values[rows], rows, start - start[0])


def _by_cluster(mode: Mode, clusters: Clusters, directions, leave_out) -> Iterator[_Batch]:
    """Yield cluster batches within budget, small clusters row by row and large ones as sums.

    Clusters with at most as many rows as core columns are evaluated row by row.
    """
    width, each_way = len(mode.data), directions.each.shape[1]
    sizes = np.diff(clusters.start)
    few = sizes <= width
    # Sort row-by-row clusters by size to minimise zero-padding within each batch.
    small = np.flatnonzero(few)[np.argsort(sizes[few], kind="stable")]
    padded = sizes[small].astype(np.int64)
    order = _by_level(mode, clusters)
    for some in _batches(padded, 8 * padded * (3 * width + each_way + 3 * padded)):
        if padded[some.stop - 1]:
            yield from _from_rows(mode, clusters, order, small[some], directions, leave_out)
    met = _levels_met(mode, clusters, order)
    # Large clusters likewise by the levels they meet: one that meets them all is padded alone.
    large = np.flatnonzero(~few)[np.argsort(met[~few], kind="stable")]
    each = 8 * width * (4 * width + 3 * each_way + 6 * met[large] * mode.levels.size)
    for some in _batches(large, each):
        sums = _sum_rows(mode, clusters, order, large[some])
        yield _from_sums(mode, directions, sums, leave_out)


def _by_run(mode: Mode, clusters: Clusters, directions, leave_out) -> Iterator[_Batch]:
    """Yield run batches for overlapping responses by differencing running sums.

    Running sums of cross-products and scores per merged piece are maintained over all levels.
    """
    width, run, clusters = len(mode.data), clusters.cover, clusters.merged
    # Extend past the final label so trailing partial runs are included.
    labels = np.arange(clusters.count + run - 1)
    size = width * (width + directions.each.shape[1]) + len(mode.lifts) * (width + 3)
    totals, order = None, _by_level(mode, clusters)
    for some in _batches(labels, np.full(len(labels), 8 * 4 * size, dtype=np.int64)):
        real = labels[some][labels[some] < clusters.count]
        sums = _sum_rows(mode, clusters, order, real, every=True)
        each = [sums.products, sums.score, sums.met, sums.curvature, sums.own]
        more = some.stop - some.start - len(real)
        each = [np.concatenate([a, np.zeros((more, *a.shape[1:]))]) for a in each]
        if totals is None:
            totals = [np.zeros((run, *a.shape[1:])) for a in each]
        totals = [np.concatenate([b, b[-1] + np.cumsum(a, axis=0)]) for a, b in zip(each, totals)]
        products, score, met, curvature, own = (a[run:] - a[:-run] for a in totals)
        level = np.broadcast_to(np.arange(own.shape[1]), own.shape[:2])
        window = _Sums(products, score, level, met, curvature, own)
        yield _from_sums(mode, directions, window, leave_out)
        totals = [a[-run:] for a in totals]


def _by_level(mode: Mode, clusters: Clusters) -> NDArray[np.intp]:
    """Return ``clusters.order`` with each cluster's rows sorted by solved-out level."""
    order = clusters.order
    if not mode.levels.count:
        return order
    return order[np.lexsort((mode.levels.code[order], clusters.codes[order]))]


def _levels_met(mode: Mode, clusters: Clusters, order) -> NDArray[np.int64]:
    """Return how many solved-out levels each cluster encounters."""
    if not mode.levels.count:
        return np.zeros(clusters.count, dtype=np.int64)
    code, cluster = mode.levels.code[order], clusters.codes[order]
    new = np.diff(code, prepend=-1) != 0
    new |= np.diff(cluster, prepend=-1) != 0
    return np.bincount(cluster[new], minlength=clusters.count)


def _from_rows(
    mode: Mode, clusters: Clusters, order, members, directions, leave_out
) -> Iterator[_Batch]:
    """Evaluate small clusters from zero-padded weighted rows and residuals.

    Rows have shape ``(cluster, row, column)`` and residuals ``(cluster, row)``, padded to the
    largest cluster in the batch. Any cluster flagged by ``_may_settle`` delegates its leave-out
    solve to ``_from_sums`` in a second batch, so one path decides every settled direction.
    """
    sizes = np.diff(clusters.start)[members]
    inside = np.arange(int(sizes.max(initial=0))) < sizes[:, None]
    # Padding is a row of weight 0, which writes zeros in place.
    at = order[np.where(inside, clusters.start[members, None] + np.arange(inside.shape[1]), 0)]
    root = np.where(inside, np.sqrt(mode.curvature[at]), 0.0)
    r = over(mode.score[at], root)
    rows = mode.rows(at.ravel(), root.ravel()).reshape(*inside.shape, -1)
    level = np.where(inside, mode.levels.code[at], mode.levels.count)
    through = (rows.reshape(-1, rows.shape[-1]) @ mode.inverse).reshape(rows.shape)
    lever = mode.levels.times(root, at)
    along = directions.along(through, level, lever)
    own = through @ rows.transpose(0, 2, 1)
    pull = pulled(mode.pull[level], lever)
    if mode.levels.count:
        same = level[:, :, None] == level[:, None]
        own += same * (pull @ lever.transpose(0, 2, 1))
    shown = directions.total(np.einsum("gm,gmd->gd", r, along) ** 2)
    carried = directions.total(np.einsum("gmd,gmd->gd", along, along))
    absorbed = directions.total(np.einsum("gmd,gmd->gd", along, own @ along))
    for part, a in directions.mine.items():
        its, weight = pull[..., a], directions.weight[level][..., a]
        across = (its * weight)[..., None] * directions.lifted[level][..., a, :]
        across = rows @ across.transpose(0, 2, 1)
        square = rows @ directions.within[part] @ rows.transpose(0, 2, 1)
        square += across + across.transpose(0, 2, 1)
        square += same * ((weight * its)[:, :, None] * its[:, None])
        shown[:, part] = np.einsum("gm,gmk,gk->g", r, square, r)
        carried[:, part] = np.trace(square, axis1=1, axis2=2)
        absorbed[:, part] = np.sum(own * square, axis=(1, 2))
    if not leave_out:
        yield _Batch(shown, carried, absorbed)
        return
    system = np.eye(own.shape[-1]) - own
    sole = _may_settle(system, np.trace(own, axis1=1, axis2=2))
    kept = np.zeros(r.shape)
    kept[~sole] = np.linalg.solve(system[~sole], r[~sole, :, None])[..., 0]
    change = np.einsum("gm,gmp->gp", kept, through)
    yield _Batch(shown, carried, absorbed, change, level, pull * kept[..., None])
    if np.any(sole):
        sums = _sum_rows(mode, clusters, order, members[sole])
        found, seen = _from_sums(mode, directions, sums, True), np.zeros((len(sums.score), 1))
        yield replace(found, shown=seen, carried=seen, absorbed=seen)


def _may_settle(system: NDArray[np.float64], trace: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Flag clusters that may alone settle a direction, using ``system = I - share``.

    A cluster is checked only if ``trace`` exceeds ``1 - 1e-6``; its determinant falls below
    ``_LOST`` whenever any eigenvalue does.
    """
    sole = trace > 1.0 - 1e-6
    sole[sole] = ~(np.linalg.slogdet(system[sole])[1] > np.log(_LOST))
    return sole


def _without(share: NDArray, right: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Solve ``(I - share) x = right`` per cluster by pseudoinverse for symmetric ``share``.

    Drops eigenvalues with ``1 - value < _LOST`` and returns ``(x, cluster_index, unit_rows)``
    for the dropped directions.
    """
    values, axes = np.linalg.eigh(share)
    left = 1.0 - values
    settled = left < _LOST
    each = np.divide(1.0, left, out=np.zeros_like(left), where=~settled)
    found = np.einsum("gik,gk,gjk,gj->gi", axes, each, axes, right, optimize=True)
    which, at = np.nonzero(settled)
    return found, which, axes[which, :, at]


def _sum_rows(mode: Mode, clusters: Clusters, order, members, *, every: bool = False) -> _Sums:
    """Aggregate row cross-products and scores for whole clusters in ``members``.

    Reads rows in multi-cluster chunks and multiplies cluster by cluster. Set ``every=True`` to
    include all solved-out levels rather than only those each cluster meets.
    """
    width, count = len(mode.data), len(members)
    first = np.concatenate(([0], np.cumsum(np.diff(clusters.start)[members])))
    cluster = np.repeat(np.arange(count), np.diff(first))
    where = np.arange(first[-1]) + np.repeat(clusters.start[members] - first[:-1], np.diff(first))
    at = order[where]
    code = place = mode.levels.code[at]
    level = np.arange(mode.levels.count + 1 if mode.levels.count else 0)
    level = np.broadcast_to(level, (count, len(level)))
    if mode.levels.count and not every:
        new = (np.diff(code, prepend=-1) != 0) | (np.diff(cluster, prepend=-1) != 0)
        begins = np.flatnonzero(new)
        found = np.bincount(cluster[begins], minlength=count)
        place = np.cumsum(new) - 1 - np.repeat(np.cumsum(found) - found, np.diff(first))
        level = np.full((count, int(found.max(initial=0))), mode.levels.count, dtype=np.intp)
        level[cluster[begins], place[begins]] = code[begins]
    products, score = np.zeros((count, width, width)), np.zeros((count, width))
    size = mode.levels.size
    met, curvature, own = (
        np.zeros((*level.shape, size, *more)) for more in ((width,), (size,), ())
    )
    for piece in _pieces(0, first[-1], width):
        rows, g, k = at[piece], cluster[piece], place[piece]
        root = np.sqrt(mode.curvature[rows])
        r = over(mode.score[rows], root)
        each = mode.rows(rows, root)
        cut = np.clip(first[g[0] : g[-1] + 2] - piece.start, 0, len(rows))
        for i, (a, b) in enumerate(zip(cut[:-1], cut[1:]), start=g[0]):
            products[i] += each[a:b].T @ each[a:b]
            score[i] += r[a:b] @ each[a:b]
        if mode.levels.count:
            begin = np.flatnonzero((np.diff(k, prepend=-1) != 0) | (np.diff(g, prepend=-1) != 0))
            lever = mode.levels.times(root, rows)
            met[g[begin], k[begin]] += np.add.reduceat(lever[:, :, None] * each[:, None], begin)
            curvature[g[begin], k[begin]] += np.add.reduceat(
                lever[:, :, None] * lever[:, None], begin
            )
            own[g[begin], k[begin]] += np.add.reduceat(lever * r[:, None], begin)
    return _Sums(products, score, level, met, curvature, own)


def _from_sums(
    mode: Mode,
    directions: Directions,
    sums: _Sums,
    leave_out: bool = False,
) -> _Batch:
    """Evaluate a batch from per-cluster cross-products and scores."""
    inverse, products, met = mode.inverse, sums.products, sums.met
    score, level, curvature = sums.score, sums.level, sums.curvature
    pull, flat = mode.pull[level], (len(met), -1, len(inverse))
    turned = np.swapaxes(met.reshape(flat), 1, 2)
    # H_g A^+ H_g, on the core and, for the levels met, across to it and on their own blocks.
    through, across, bent = products @ inverse, met.reshape(flat) @ inverse, times(pull, met)
    whole = through @ products + turned @ bent.reshape(flat)
    beside = (across @ products).reshape(met.shape) + times(curvature, bent)
    itself = np.einsum("gmad,gmbd->gmab", across.reshape(met.shape), met)
    itself += times(curvature, times(pull, curvature))
    shown = directions.shown(score, level, sums.own)
    carried = directions.quadratic(products, met, curvature, level)
    absorbed = directions.quadratic(whole, beside, itself, level)
    for part, each in directions.overall:
        along, evenly = directions.each[:, directions.first[part]], each[level]
        core = products @ along + _over_levels(evenly, met)
        own = met @ along + pulled(curvature, evenly)
        carried[:, part] = core @ along + np.sum(evenly * own, axis=(1, 2))
        absorbed[:, part] = np.sum(core @ inverse * core, axis=1)
        absorbed[:, part] += np.sum(pulled(pull, own) * own, axis=(1, 2))
    if not leave_out:
        return _Batch(shown, carried, absorbed)
    # Re-eliminate the levels without the cluster, then remove the cluster from the core. Any
    # factor-level direction settled by this cluster alone stays at its core shift, whereas a
    # random effect's level remains held by its smoothing penalty however small.
    half = mode.levels.half[level]
    share, axes = eigh(np.swapaxes(half, 2, 3) @ curvature @ half)
    rest, half = 1.0 - share, half @ axes
    settled = (rest < _LOST) & (not mode.levels.effect)
    weight = over(np.ones(rest.shape), np.where(settled, 0.0, rest))
    left = half * weight[:, :, None] @ np.swapaxes(half, 2, 3)
    g, m, a = np.nonzero(settled)
    settled = level[g, m], half[g, m, :, a]
    now = products + turned @ times(left, met).reshape(flat)
    moved = score + _over_levels(pulled(left, sums.own), met)
    system, alone = np.eye(len(inverse)) - now @ inverse, None
    sole = _may_settle(system, np.sum(now * inverse, axis=(1, 2)))
    change = np.empty(moved.shape)
    change[~sole] = np.linalg.solve(system[~sole], moved[~sole, :, None])[..., 0] @ inverse
    if np.any(sole):
        half = mode.half
        found, which, gone = _without(half.T @ now[sole] @ half, moved[sole] @ half)
        change[sole], gone = found @ half.T, gone @ half.T
        at = np.flatnonzero(sole)[which]
        alone = mode.every(gone, level[at], pulled(left[at], _along_core(met[at], gone)))
    own = pulled(left, sums.own + _along_core(met, change))
    return _Batch(shown, carried, absorbed, change, level, own, alone, settled)


def _over_levels(own: NDArray[np.float64], met: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sum each cluster's level rows ``met`` weighted by its level entries ``own``."""
    return np.einsum("gma,gmad->gd", own, met)


def _along_core(met: NDArray[np.float64], change: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project each cluster's core vector ``change`` onto its level rows ``met``."""
    return np.einsum("gmad,gd->gma", met, change)
