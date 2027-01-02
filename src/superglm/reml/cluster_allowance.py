"""Extra covariance from estimating smoothing parameters under shared cluster noise.

Entry points: ``smoothing_allowance`` for the extra covariance and ``likeliest`` for the smoothing
parameter preferred by the same restricted likelihood.

Not here: shared-noise measurement (``reml.cluster_noise``), ``Mode`` (``reml.cluster_mode``),
single-cluster level errors (``reml.cluster_inside``), and publication (``model.cluster_finish``).

Method: integrates over one log smoothing parameter at a time on a grid using the restricted
likelihood times Jeffreys' prior (empirical Bayes variance correction for estimated
hyperparameters; Morris, *JASA* 78, 1983; Kass and Steffey, *JASA* 84, 1989).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm.reml.cluster_directions import _across
from superglm.reml.cluster_mode import Mode, Part, Spread


def smoothing_allowance(
    mode: Mode,
    parts: Sequence[Part],
    weights: Sequence[float] | NDArray[np.float64],
    noise: Sequence[float] | NDArray[np.float64],
    told: Sequence[float] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return extra covariance of ``(intercept, slopes)`` from estimating smoothing parameters.

    Evaluates one estimated smoothing parameter at a time while holding the others fixed.
    ``parts`` lists every smoothing penalty with its smoothing parameter in ``weights``, ``noise``
    gives each part's dispersion ``phi c``, and ``told`` the share of its allowance to add: 0 for a
    parameter the caller fixed, below 1 where clusters barely judge the term.
    After profiling out the rest of the model, the part's coefficients are refitted along
    ``log lambda`` and averaged under the restricted likelihood times Jeffreys' prior; the
    allowance adds their posterior variance, the squared shift of their mean from the fitted
    values, and the increase in conditional variance.
    """
    own, mine = mode.parts(parts)
    found, extra = Spread.empty(mode), np.zeros((1 + len(mode.beta),) * 2)
    for j, part in enumerate(parts):
        many = part.at == mode.effect and len(part.root) > _KNOWN
        if many or not (told[j] > 0.0 and len(part.root) and noise[j] > 0.0):
            continue
        if j not in mine:
            system = mode.told, mode.penalty, mode.right
            found.core += told[j] * _one_allowance(system, own, weights, j, float(noise[j]))
        else:
            extra += told[j] * _one_allowance(mode.dense(), parts, weights, j, float(noise[j]))
    return mode.whole(found) + extra


# Above this many random effect levels, smoothing uncertainty shifts errors by under 0.5%. Applied
# only to the widest random effect of a ``SuperGLM`` (``Mode.effect``).
_KNOWN = 500


# Log-lambda grid spanning beyond the least and most penalised directions.
_GRID = 121
_BELOW, _ABOVE = 8.0, 14.0
# Small ridge relative to each column's information so dropped profiled-out columns stay solvable.
_HELD = 1e-10
# Minimum fraction of its standalone information below which a block is treated as spanned by other
# columns (for example a curve-by-factor level seen at one value). Across 142 random models, spanned
# curves retained at most 1e-10 (from ``_HELD`` above) while non-spanned curves retained >= 4e-6.
_REPEATED = 1e-8
# Two penalties on the same columns share a direction when their cross-norm exceeds this.
_SHARED = 1e-8


def likeliest(
    mode: Mode, parts: Sequence[Part], weights: NDArray[np.float64], j: int, noise: float
) -> float:
    """Return the smoothing parameter of ``parts[j]`` maximising restricted likelihood.

    Evaluates at dispersion ``noise`` with the other parameters fixed, over the same grid as
    ``smoothing_allowance``. Returns ``inf`` when the data carry no information on the part or
    another penalty shares its directions.
    """
    others, mine = mode.parts(parts)
    system = mode.dense() if j in mine else (mode.told, mode.penalty, mode.right)
    alone = _alone(system, parts if j in mine else others, weights, j)
    *_, information, right, penalty, beside = alone
    if np.any(beside) or not np.any(information):
        return np.inf
    *_, grid, _, fit = _scored(information, right, penalty, noise)
    return float(np.exp(grid[np.argmax(fit)])) if len(grid) else np.inf


def _one_allowance(system, parts, weights, j: int, scale: float) -> NDArray:
    """Compute ``smoothing_allowance`` for ``parts[j]``.

    ``system`` holds ``(information, penalty, rhs)`` of the penalised normal equations.
    """
    own, moves, information, right, penalty, beside = _alone(system, parts, weights, j)
    if not np.any(information):
        return np.zeros((len(own),) * 2)
    weight = float(weights[j])
    if np.any(beside):
        basis, added = _along_shared(information, right, penalty, beside, weight, scale)
    else:
        basis, added = _along_one(information, right, penalty, weight, scale)
    lift = np.empty((len(own), basis.shape[1]))
    lift[own], lift[~own] = basis, moves @ basis
    return lift @ added @ lift.T


def _alone(system, parts, weights, j: int) -> tuple:
    """Return ``parts[j]``'s profiled block after eliminating all other columns.

    Returns ``(own, moves, information, right, penalty, beside)``: boolean mask of the block's
    columns, sensitivity matrix mapping block changes to other columns, profiled information
    (zeroed when other columns span the block) and right-hand side, unscaled ``penalty``, and any
    scaled penalties sharing its directions.
    """
    data, prior, target = system
    part, width = parts[j], len(target)
    penalty = part.root.T @ part.root
    own = np.zeros(width, dtype=bool)
    own[part.at] = True
    whole = data + prior
    # Re-sum block information directly rather than subtracting lambda S, which can swamp data.
    block = np.array(data[np.ix_(own, own)])
    beside = np.zeros_like(penalty)
    for k, other in enumerate(parts):
        if k == j or not np.any(own[other.at]):
            continue
        root, same = _across(width, other)[own].T, np.array_equal(other.at, part.at)
        along = float(np.linalg.norm(root @ part.root.T)) * same
        size = float(np.linalg.norm(other.root) * np.linalg.norm(part.root))
        its = float(weights[k]) * (root.T @ root)
        # Penalties on other columns or orthogonal to ``part`` act as data; the rest are prior.
        if along > _SHARED * size:
            beside += its
        else:
            block += its
    held, across = whole[np.ix_(~own, ~own)], whole[np.ix_(~own, own)]
    # Scale each profiled-out column by its own information so covariate units do not affect it.
    size = np.sqrt(np.maximum(np.diag(held), 0.0))
    size = np.where(size > 0.0, size, 1.0)[:, None]
    held = held / size / size.T
    held[np.diag_indices_from(held)] += _HELD
    try:
        moves = -scipy.linalg.solve(held, across / size, assume_a="pos", check_finite=False) / size
    except np.linalg.LinAlgError:
        # Columns sharing a single informed direction (such as an all-zero hurdle level across
        # mean and zero predictors) can leave a non-positive Cholesky pivot from rounding.
        moves = -scipy.linalg.solve(held, across / size, assume_a="sym", check_finite=False) / size
    information = _symmetric(block + across.T @ moves)
    information *= np.trace(information) > _REPEATED * np.trace(block)
    right = target[own] + moves.T @ target[~own]
    return own, moves, information, right, penalty, beside


def _against(penalty: NDArray, information: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return basis ``V``, penalty ``m`` and information ``i`` with ``i + t m = 1``.

    Decomposes against the sum rather than ``information`` alone, so directions already explained
    by other terms (for example levels beside a cluster-constant column) remain well-defined.
    """
    size = max(float(np.trace(information)), 0.0) / float(np.trace(penalty))
    whole = information + size * penalty
    whole[np.diag_indices_from(whole)] += 1e-12 * max(float(np.trace(whole)) / len(whole), 1e-300)
    values, basis = scipy.linalg.eigh(penalty, whole, check_finite=False)
    share = np.clip(size * values, 0.0, 1.0)
    seen = share > 1e-10
    return basis[:, seen], values[seen], 1.0 - share[seen]


def _grid(pull: NDArray[np.float64], known: NDArray[np.float64]) -> NDArray[np.float64]:
    """Build a ``log lambda`` grid spanning informative directions only.

    Directions with negligible information do not set the endpoints; returns empty if none remain.
    """
    told = known > 1e-7
    if not np.any(told):
        return np.zeros(0)
    ratios = pull[told] / known[told]
    low, high = -np.log(np.max(ratios)) - _BELOW, -np.log(np.min(ratios)) + _ABOVE
    return np.linspace(low, high, _GRID)


def _along_one(information, right, penalty, weight, scale) -> tuple[NDArray, NDArray]:
    """Return ``(basis, added)`` for an isolated penalty.

    In the diagonalised basis, each coefficient is ``t / (i + lambda m)`` with variance
    ``scale / (i + lambda m)``.
    """
    basis, pull, known, target, grid, each, fit = _scored(information, right, penalty, scale)
    if not len(grid):
        return np.zeros((len(right), 0)), np.zeros((0, 0))
    chance = _normalised(fit + 0.5 * np.log(np.sum((known * each) ** 2, axis=1)))
    fitted, mean = 1.0 / (known + weight * pull), chance @ each
    moved, away = (each - mean) * target, (fitted - mean) * target
    added = np.diag(np.maximum(mean - fitted, 0.0) * scale)
    return basis, added + (moved * chance[:, None]).T @ moved + np.outer(away, away)


def _scored(information, right, penalty, scale) -> tuple:
    """Return the restricted log-likelihood of an isolated penalty across a ``log lambda`` grid.

    Returns ``(V, m, i, t, grid, each, fit)``: the diagonalised basis, penalty and information
    from ``_against``, rotated right-hand side ``t``, ``log lambda`` values ``grid``, inverse
    precisions ``1 / (i + lambda m)`` in ``each``, and restricted log-likelihood ``fit``.
    """
    basis, pull, known = _against(penalty, information)
    grid, target = _grid(pull, known), basis.T @ right
    prior = np.exp(grid)[:, None] * pull
    each = 1.0 / (known + prior)
    fit = 0.5 * np.sum(each * target**2 / scale - np.log1p(known / prior), axis=1)
    return basis, pull, known, target, grid, each, fit


def _along_shared(information, right, penalty, beside, weight, scale) -> tuple[NDArray, NDArray]:
    """As ``_along_one`` when ``beside`` (at fitted smoothing parameters) shares directions.

    Applies to cases such as tensor-product margins. The joint prior precision is ``P``, so its
    determinant and Jeffreys' information ``tr(((P^-1 - A^-1) lambda S)^2) / 2`` (with
    ``A = information + P``) are evaluated on ``P`` after profiling out unpenalised directions.
    """
    size = penalty / np.linalg.norm(penalty) + beside / np.linalg.norm(beside)
    values, axes = np.linalg.eigh(_symmetric(size))
    seen = values > 1e-10 * float(values[-1])
    inside, outside = axes[:, seen], axes[:, ~seen]
    basis = inside
    if outside.shape[1]:
        free = outside.T @ information @ outside
        free[np.diag_indices_from(free)] += _HELD * max(float(np.trace(information)), 1e-300)
        basis = inside - outside @ np.linalg.solve(free, outside.T @ information @ inside)
    told = _symmetric(basis.T @ information @ inside)
    right = basis.T @ right
    penalty, beside = inside.T @ penalty @ inside, _symmetric(inside.T @ beside @ inside)
    grid = _grid(*_against(_symmetric(penalty), told + beside)[1:])
    if not len(grid):
        return basis[:, :0], np.zeros((0, 0))
    score = np.full(_GRID, -np.inf)
    each, inverses = np.zeros((_GRID, len(told))), np.zeros((_GRID, *told.shape))
    for i, at in enumerate(np.exp(grid)):
        prior = beside + at * penalty
        try:
            inverse = np.linalg.inv(told + prior)
            felt = np.linalg.solve(prior, told @ inverse @ (at * penalty))
            sizes = np.linalg.slogdet(prior)[1] - np.linalg.slogdet(told + prior)[1]
        except np.linalg.LinAlgError:
            continue
        inverses[i], each[i] = inverse, inverse @ right
        told_by = max(float(np.sum(felt * felt.T)), 1e-300)
        score[i] = 0.5 * (float(right @ each[i]) / scale + sizes + np.log(told_by))
    chance = _normalised(score)
    fitted = np.linalg.inv(told + beside + weight * penalty)
    mean = chance @ each
    root = np.linalg.cholesky(np.linalg.inv(fitted))
    rise = root.T @ np.tensordot(chance, inverses, axes=1) @ root - np.eye(len(root))
    values, axes = np.linalg.eigh(_symmetric(rise))
    back = scipy.linalg.solve_triangular(root.T, axes * np.sqrt(np.maximum(values, 0.0)))
    away = fitted @ right - mean
    added = scale * back @ back.T + np.outer(away, away)
    return basis, added + ((each - mean) * chance[:, None]).T @ (each - mean)


def _normalised(score: NDArray[np.float64]) -> NDArray[np.float64]:
    chance = np.exp(score - np.max(score))
    return chance / np.sum(chance)


def _symmetric(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.5 * (matrix + matrix.T)
