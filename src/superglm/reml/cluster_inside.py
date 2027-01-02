"""Errors of random effect and factor smooth levels whose rows all lie within one cluster.

Leaving out its only cluster removes every row of such a level, so jackknife deletion cannot
say how far its effect may be off. ``inside_errors`` works out those errors from the spread
between levels and the noise rows of one cluster share (``row_noise``), as the term's other
levels show; ``MixedTerm`` carries each mixed term's metadata.

Not here: which levels lie within one cluster and their weight in smoothing search
(``model.cluster_search``), the fitted mode (``reml.cluster_mode``), leave-one-cluster-out
covariances (``reml.cluster_noise``), and fit publication (``model.cluster_finish``).

Method: given the other coefficients, the effect ``u`` of a level with rows ``Z`` errs by
``B (Z' s - S u)``, where ``s`` is the row score noise, ``H`` the curvature, ``S`` the level's
smoothing penalty and ``B = (H + S)^-1``. Let a row at label ``l`` with curvature ``h`` carry
linear-predictor noise of variance ``phi a / h`` of its own, plus shared linear-predictor noise
of variance ``phi b`` (weighted by ``K_lm``) with rows of its own level at label ``m`` and
``phi b_0`` with rows of other levels there, where ``K_lm`` is the share of the response labels
``l`` and ``m`` have in common. The levels' conditional covariance is then
    B (phi a H + phi sum_lm K_lm (b_0 t_l t_m' + (b - b_0) sum_w t_wl t_wm')
       + sum_j phi c_j lambda_j P_j) B,
with ``t_wl`` the sum of ``h z`` over level ``w``'s rows at label ``l``, ``t_l`` its sum over
levels, and ``phi c_j / lambda_j`` the between-level variance of component ``j`` (blended from
``phi B`` by ``told``). The multipliers ``a``, ``b`` and ``b_0`` come from moments of the Pearson
residuals ``r = residual / sqrt(phi)`` with each judged level's mean removed by ``M``, as in the
exchangeable working correlation of Liang and Zeger (*Biometrika* 73, 1986). With ``Q`` holding
``sqrt(h_i h_k) K_lm`` for rows of the same level and ``O`` equal to ``Q`` with zero diagonal,
only distinct pairs of rows identify what is shared:
    E[r' r] = a tr(M) + b tr(Q M)     E[r' O r] = a tr(O M) + b tr(O M Q M).
Pairs of rows from different levels give ``b_0`` in the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from superglm.group_matrix import DesignMatrix
from superglm.reml.cluster_mode import Mode
from superglm.reml.cluster_noise import Clusters, label_sums


@dataclass(frozen=True)
class MixedTerm:
    """Random effect or factor smooth with levels inside one cluster beside multi-cluster ones.

    ``matrix`` holds its columns ``at`` of ``(intercept, slopes)``, level by level. ``judged``
    marks observed levels spanning several clusters, and ``told`` scales the adjustment from 0 to
    1 by how far clusters judge them. ``spread`` is ``sum_j phi (c_j - 1) lambda_j P_j`` over
    those columns: the prior variance beyond what the model's own dispersion claims.
    """

    at: slice
    matrix: Any
    judged: NDArray[np.bool_]
    told: float
    spread: NDArray[np.float64]


def inside_errors(
    mode: Mode,
    design: DesignMatrix,
    clusters: Clusters,
    covariance: NDArray[np.float64],
    inside: NDArray[np.bool_],
    alone: NDArray[np.float64],
    terms: Sequence[MixedTerm],
    swap: tuple[NDArray[np.intp], NDArray[np.float64]] | None = None,
) -> NDArray[np.float64]:
    """Return ``covariance`` with single-cluster levels' variances filled in from ``terms``.

    ``covariance`` is over uncentred ``(intercept, slopes)``. Given the other coefficients, each
    level flagged in ``inside`` gets the conditional variance under *Method*, plus propagation
    from the other coefficients' errors. Terms in ``terms`` estimate shared row noise from their
    multi-cluster levels; any remaining single-cluster level keeps the model's own conditional
    variance ``phi (H + S)^-1``, because its levels absorb their clusters' noise. ``design`` is
    the full design matrix over all terms, and the columns of ``alone`` span directions of other
    coefficients settled by one cluster (such as fixed site effects). Because ``covariance`` holds
    no error along ``alone``, those directions are solved as unknown alongside the single-cluster
    levels so a level beside a fixed effect for its own cluster carries that uncertainty too.
    ``swap`` holds ``(columns, loadings)`` as in ``SharedNoise.apart``, over all of ``mode``, where
    ``covariance`` is in those columns.
    """
    if not np.any(inside):
        return covariance
    data, penalty, _ = mode.dense()
    data[0, 1:] += data[0, 0] * mode.middle
    data[1:] += np.outer(mode.middle, data[0])
    own, rest = np.flatnonzero(inside), np.flatnonzero(~inside)

    def taken(matrix):
        """Return ``matrix`` over the levels and then the directions ``alone``."""
        across = matrix[own] @ alone
        return np.block([[matrix[np.ix_(own, own)], across], [across.T, alone.T @ matrix @ alone]])

    whole = data + penalty
    solve = np.linalg.inv(taken(whole))
    moves = -solve @ np.vstack([whole[np.ix_(own, rest)], alone.T @ whole[:, rest]])
    beyond = np.zeros_like(solve)
    for term in terms:
        columns = np.arange(term.at.start, term.at.stop)[inside[term.at]]
        here, each = np.searchsorted(own, columns), columns - term.at.start
        beyond[np.ix_(here, here)] += term.told * term.spread[np.ix_(each, each)]
        noise = _noise_beyond(mode, design, clusters, term, inside)
        beyond += term.told * mode.phi * taken(noise)
    given = (mode.phi * solve + solve @ beyond @ solve)[: len(own), : len(own)]
    found, moves = np.empty_like(covariance), moves[: len(own)]
    if swap is not None:
        moves[:, np.searchsorted(rest, swap[0])] = moves @ swap[1][rest]
    about = covariance[np.ix_(rest, rest)]
    across = moves @ about
    found[np.ix_(rest, rest)] = about
    found[np.ix_(own, rest)], found[np.ix_(rest, own)] = across, across.T
    found[np.ix_(own, own)] = across @ moves.T + given
    return found


def row_noise(
    mode: Mode, clusters: Clusters, level: NDArray[np.intp], judged: NDArray[np.bool_]
) -> tuple[float, float, float]:
    """Return ``(a, b, common)``: a row's own noise and the parts shared within its cluster.

    ``a`` multiplies the row's model variance ``phi / h`` on the linear predictor; ``b`` is the
    shared linear-predictor variance (in multiples of ``phi``) with rows of the same level in that
    cluster, and ``common`` (at most ``b``) with rows of other levels there. ``level`` gives each
    row's level code, and only levels marked in ``judged`` are read after removing each level's
    mean from its residuals. Cross-level pairs estimate ``common`` (with one synthetic pair
    sharing all its noise) and same-level pairs estimate ``b`` (with one synthetic pair sharing
    ``common``), keeping both defined when no such pairs exist. ``a`` is floored at what ``b``
    leaves of ``phi`` at average curvature, since other terms can absorb part of the row noise.
    """
    rows = clusters.order[np.append(judged, False)[level[clusters.order]]]
    label, level, curvature = clusters.codes[rows], level[rows], mode.curvature[rows]
    count, typical = len(rows), float(np.mean(curvature))
    weight = curvature / typical
    whole = np.bincount(level, weight, len(judged))
    whole = np.where(whole > 0.0, whole, 1.0)
    score = mode.score[rows] / np.sqrt(mode.phi * typical)
    # The smoothing penalty leaves some of each level's mean in its rows' residuals.
    score -= weight * (np.bincount(level, score, len(judged)) / whole)[level]
    size_of_rows = np.sum(np.divide(score**2, weight, out=np.zeros(count), where=weight > 0.0))

    # Sums over each level's rows at each label, and what the levels' means take from the moments.
    noise, size, square = (
        scipy.sparse.csr_array((values, (label, level)), shape=(clusters.count, len(judged)))
        for values in (score, weight, weight**2)
    )
    near = clusters.near
    twice, met = near * near, near @ size
    lost, itself = (size * met).sum(axis=0) / whole, square.sum(axis=0) / whole
    left, across = count - np.count_nonzero(judged), count - np.sum(lost)
    each = size_of_rows / left

    # Rows of different levels, as if the levels' means had taken the same share from every row.
    pairs, spread = (noise * (near @ noise)).sum(), (size * (twice @ size)).sum()
    every, many = noise.sum(axis=1), size.sum(axis=1)
    others, wide = every @ (near @ every) - pairs, many @ (twice @ many) - spread
    common = (others + 2.0 * each) / (wide * (across / count) ** 2 + 2.0)
    common = float(np.clip(common, 0.0, each))

    # Rows of one level, exactly. A row with itself is no pair.
    pairs -= np.sum(score**2)
    spread += lost @ lost - np.sum(weight**2) - itself @ lost
    spread -= 2.0 * np.sum(((size * met * met).sum(axis=0) - (square * met).sum(axis=0)) / whole)
    system = np.array([[left + 2.0, across + 2.0], [np.sum(itself - lost), spread + 2.0]])
    shown = np.array([size_of_rows + 2.0 * each, pairs + 2.0 * common])
    own, shared = np.linalg.solve(system, shown)
    # Neither is negative, and together they account for the size of the residuals.
    if own < 0.0:
        own, shared = 0.0, shown[0] / system[0, 1]
    if shared < 0.0:
        own, shared = shown[0] / system[0, 0], 0.0
    own, shared = max(float(own), 1.0 - float(shared)), float(shared)
    return own, shared / typical, min(common, shared) / typical


def _noise_beyond(
    mode: Mode,
    design: DesignMatrix,
    clusters: Clusters,
    term: MixedTerm,
    inside: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return score covariance beyond ``H`` (in multiples of ``phi``) from ``term``'s inner rows.

    Covers all columns of ``(intercept, slopes)``, not only ``term``'s slice, so a cluster effect
    elsewhere in the model and a level seen only in that cluster share those rows' noise once
    rather than each taking it in full.
    """
    level, width = term.matrix.codes, term.matrix.shape[1] // len(term.judged)
    own, shared, common = row_noise(mode, clusters, level, term.judged)
    held = np.append(inside[term.at][::width], False)[level] & (clusters.codes >= 0)
    curvature = np.where(held, mode.curvature, 0.0)
    moments = design.execution_plan.moments(curvature, include_xtw=True)
    across = np.asarray(moments.xtw)[None]
    unrelated = np.block(
        [[np.sum(curvature, keepdims=True)[None], across], [across.T, moments.gram]]
    )
    # One sum for each level at each label, numbered so that no two levels' labels are near.
    stride = clusters.count + clusters.horizon
    cell, code = np.unique(level[held] * stride + clusters.codes[held], return_inverse=True)
    codes = np.full(design.n, -1, dtype=np.intp)
    codes[held] = code
    sums = label_sums(design, Clusters(codes, len(cell)), curvature)
    total = scipy.sparse.vstack([scipy.sparse.csr_array(some) for some in sums])
    of_level = total.T @ (_near(cell, clusters.horizon) @ total)
    at = np.ones(len(cell)), (cell % stride, np.arange(len(cell)))
    total = scipy.sparse.csr_array(at, shape=(clusters.count, len(cell))) @ total
    of_cluster = total.T @ (clusters.near @ total)
    alike = (shared - common) * of_level + common * of_cluster
    return (own - 1.0) * unrelated + alike.toarray()


def _near(at: NDArray[np.intp], horizon: int) -> scipy.sparse.csr_array:
    """Return the share of the response that labels at sorted places ``at`` have in common."""
    ahead = at[:, None] + np.arange(horizon)
    other = np.minimum(np.searchsorted(at, ahead), len(at) - 1)
    first, lag = np.nonzero(at[other] == ahead)
    shape = (len(at), len(at))
    half = scipy.sparse.csr_array((1.0 - lag / horizon, (first, other[first, lag])), shape=shape)
    return half + half.T - scipy.sparse.eye_array(len(at), format="csr")
