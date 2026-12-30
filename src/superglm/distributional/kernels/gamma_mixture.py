"""Numerical kernels for the two-component gamma mixture family.

Evaluates row-law derivatives and helpers in ``(mean, high_share, mean_ratio, scale)`` or,
with separate group CVs, ``(mean, high_share, mean_ratio, low_scale, high_scale)``.

Entry points: ``carrier``, ``density_jets``, ``split_groups``, ``high_chance``,
``log_scale_density``, ``quantile_between``, ``two_group_start`` and ``varying_share_start``.

Not here: symbolic row-law declarations (``tools/generate_severity_families.py``) and
per-group distribution functions (delegated to ``GammaLS``).

Method: EM for two gammas with a shared shape follows He and Chen (2020, arXiv:2011.04058),
section 5.1.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import NamedTuple

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy.special import expit, gammaln, softmax

from superglm.distributional.kernels._declared import gamma_mixture, gamma_mixture_scales
from superglm.distributional.kernels._declared_adapter import ScalarJetResult, generated_density
from superglm.links import Link, between_walls

# Maximum equal-mass summary points passed to the constant-share EM start.
_START_POINTS = 2000
# Initial larger-group shares tried by the constant-share EM start.
_START_SHARES = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97])
_EM_STEPS = 200
# Floor mass (He and Chen's epsilon) preventing either group from emptying during EM.
_EM_MASS = 1e-3
# Log-likelihood margin treating overlapping EM ends as tied; ties prefer the more even split.
_TIED_ENDS = 0.5
# Share grid, grid-spacing variance floor, candidate mean ratios, grid rounds and scoring rounds
# for varying_share_start.
_SHARE_GRID = expit(np.linspace(-4.0, 4.0, 9))
_GRID_ERROR = 0.15
_START_RATIOS = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
_GRID_ROUNDS, _SHARE_ROUNDS = 3, 10
# Target cells per coefficient in each term block.
_CELLS = 8
# Ridge weight on the mean squared linear predictor of each block.
_START_RIDGE = 0.01
# Newton stopping step in log(y): with quadratic convergence the next step is below rounding.
_LAST_STEP = 1e-9


def carrier(y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
    """Return the parameter-independent gamma carrier ``-multiplier * log(y)``."""
    return -np.asarray(multiplier) * np.log(y)


def density_jets(y, theta, multiplier, *, order: int) -> ScalarJetResult:
    """Return packed natural-parameter derivatives up to ``order`` (at most 4), excluding ``carrier``."""
    law = gamma_mixture if np.shape(theta)[1] == 4 else gamma_mixture_scales
    return generated_density(law, y, theta, multiplier, order=order)


def split_groups(theta: NDArray) -> tuple[tuple[NDArray, NDArray], ...]:
    """Split mixture parameters into ``((low_weight, low_gamma), (high_weight, high_gamma))`` with ``GammaLS`` parameters."""
    mean, share, ratio = theta[:, :3].T
    low = mean / (1.0 + share * (ratio - 1.0))
    return (
        (1.0 - share, np.column_stack((low, theta[:, 3]))),
        (share, np.column_stack((ratio * low, theta[:, -1]))),
    )


def high_chance(y: NDArray, groups) -> NDArray[np.float64]:
    """Return each row's posterior probability of belonging to the larger group given ``y`` (``NaN`` where ``y <= 0``)."""
    amount, logs = np.where(y > 0.0, y, 1.0), []
    for weight, own in groups:
        shape, z = own[:, 1] ** -2, amount / own[:, 0]
        logs.append(np.log(weight) + shape * (np.log(shape * z) - z) - gammaln(shape))
    return np.where(y > 0.0, expit(logs[1] - logs[0]), np.nan)


def log_scale_density(groups) -> Callable[[NDArray, NDArray], NDArray[np.float64]]:
    """Return a callable mapping ``(log_y, rows)`` to the density of ``log Y``, the CDF's derivative in ``log y``."""
    parts = []
    for weight, own in groups:
        shape = own[:, 1] ** -2
        rate = shape / own[:, 0]
        parts.append((np.log(weight) + shape * np.log(rate) - gammaln(shape), shape, rate))

    def density(log_y: NDArray, rows: NDArray) -> NDArray[np.float64]:
        y, total = np.exp(log_y), np.zeros(len(rows))
        for level, shape, rate in parts:
            total += np.exp(level[rows] + shape[rows] * log_y - rate[rows] * y)
        return total

    return density


def quantile_between(
    start: NDArray,
    low: NDArray,
    high: NDArray,
    read: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]],
) -> NDArray[np.float64]:
    """Solve for ``y`` in ``[low, high]`` where an increasing function of ``log y`` equals zero.

    ``read(log_y, rows)`` returns ``(value, slope)``. Starts Newton iterations from ``start`` and
    falls back to interval bisection whenever a step leaves the bracket or exceeds half the
    previous step, ensuring termination across flat stretches between well-separated groups.
    """
    at, low, high = (np.log(np.maximum(y, 5e-324)) for y in (start, low, high))
    slack = 1e-12 * (1.0 + np.abs(low))  # Relative margin for float64 rounding of the endpoints.
    low, high = low - slack, high + slack
    rows, last = np.arange(len(at)), np.full(len(at), np.inf)
    while len(rows):
        z = at[rows]
        value, slope = read(z, rows)
        low[rows] = np.where(value <= 0.0, z, low[rows])
        high[rows] = np.where(value >= 0.0, z, high[rows])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = np.where(value == 0.0, 0.0, -value / slope)
        ends = ~(np.abs(step) > _LAST_STEP)
        kept = (z + step > low[rows]) & (z + step < high[rows]) & (np.abs(step) <= 0.5 * last[rows])
        step = np.where(ends | kept, step, 0.5 * (low[rows] + high[rows]) - z)
        at[rows], last[rows] = z + step, np.abs(step)
        rows = rows[~ends & (high[rows] - low[rows] > slack[rows])]
    return np.exp(at)


def _equal_masses(amounts: NDArray, mass: NDArray) -> tuple[NDArray, NDArray]:
    """Sort ``amounts`` and merge them into at most ``_START_POINTS`` equal-mass weighted means."""
    order = np.argsort(amounts, kind="stable")
    amounts, mass = amounts[order], mass[order]
    if len(amounts) <= _START_POINTS:
        return amounts, mass
    before = np.cumsum(mass) - mass
    piece = np.minimum(before * (_START_POINTS / mass.sum()), _START_POINTS - 1).astype(np.intp)
    starts = np.flatnonzero(np.diff(piece, prepend=-1))
    merged = np.add.reduceat(mass, starts)
    return np.add.reduceat(mass * amounts, starts) / merged, merged


def _em_shape(spread: NDArray, largest: float) -> NDArray[np.float64]:
    """Approximate the gamma shape ``k`` solving ``log(k) - digamma(k) = spread``, capped at ``largest``.

    Uses the rational approximation ``(3k + 1) / (k * (6k + 1))`` to ``log(k) - digamma(k)``,
    whose closed-form root lies within 1.5% of the true ``k``.
    """
    spread = np.maximum(spread, 1e-12)
    k = (3.0 - spread + np.sqrt((3.0 - spread) ** 2 + 24.0 * spread)) / (12.0 * spread)
    return np.minimum(k, largest)


def two_group_start(
    amounts: NDArray, mass: NDArray, *, shared_scale: bool, largest_shape: float
) -> tuple[float, float, float, float]:
    """Return ``(high_share, mean_ratio, low_cv, high_cv)`` from the best constant-share EM start.

    Fits a two-component gamma mixture to ``amounts`` with weights ``mass`` across the grid
    ``_START_SHARES``, capping each group's shape at ``largest_shape``. Each start places the
    largest values in the higher-mean group; ties within ``_TIED_ENDS`` prefer the more even split.
    """
    z, mass = _equal_masses(amounts, mass)
    size = mass.sum()
    mass = mass / size
    log_z = np.log(z)
    above = np.cumsum(mass[::-1])[::-1] - 0.5 * mass
    high = (above <= _START_SHARES[:, None]).astype(np.float64)
    spare = _EM_MASS / len(z)
    for _ in range(_EM_STEPS):
        # Axis 0: smaller then larger group; axis 1: candidate initial shares.
        weight = np.stack((mass * (1.0 - high), mass * high)) + spare * mass
        share = weight.sum(axis=2)
        mean = weight @ z / share
        spread = np.log(mean) - weight @ log_z / share
        if shared_scale:
            spread = np.broadcast_to((share * spread).sum(axis=0) / share.sum(axis=0), spread.shape)
        k = _em_shape(spread, largest_shape)
        level = np.log(share / share.sum(axis=0)) + k * np.log(k / mean) - gammaln(k)
        rate = k / mean
        odds = np.subtract(*level[::-1])[:, None] + np.multiply.outer(np.subtract(*k[::-1]), log_z)
        odds -= np.multiply.outer(np.subtract(*rate[::-1]), z)
        high = expit(odds)
    value = level[0] + (k[0] - 1.0) * (mass @ log_z) - rate[0] * (mass @ z)
    value = value + np.logaddexp(0.0, odds) @ mass
    tied = size * (np.max(value) - value) <= _TIED_ENDS
    best = np.argmax(tied * share.min(axis=0) / share.sum(axis=0))
    low, high = np.argsort(mean[:, best], kind="stable")
    share, mean, cv = share[:, best], mean[:, best], 1.0 / np.sqrt(k[:, best])
    return share[high] / share.sum(), mean[high] / mean[low], cv[low], cv[high]


def _cells(rows: NDArray, count: NDArray, size: float) -> NDArray[np.intp]:
    """Assign each distinct design row in ``rows`` (observed ``count`` times) to a cell.

    Recursively splits along the widest column at its median until each cell holds at most
    ``size`` observations or a single distinct row.
    """
    label, todo, made = np.empty(len(rows), np.intp), [np.arange(len(rows))], 0
    while todo:
        at = todo.pop()
        spread = np.ptp(rows[at], axis=0)
        if count[at].sum() <= size or not spread.max() > 0.0:
            label[at] = made
            made += 1
            continue
        x = rows[at, np.argmax(spread)]
        below = x <= np.median(x)
        below = x < x.max() if below.all() else below
        todo += [at[below], at[~below]]
    return label


class _Block(NamedTuple):
    """Centred and scaled design block for coupled terms in ``varying_share_start``."""

    at: NDArray  # Column indices of this block in the predictor.
    back: NDArray  # Map from centred/scaled block coefficients back to predictor coefficients.
    rows: NDArray  # Unique centred/scaled design rows in this block.
    row: NDArray  # Index into ``rows`` for each observation.
    cell: NDArray  # Cell assignment for each observation.
    centre: NDArray  # Weighted mean design row per cell.
    prior: NDArray  # Transformed penalty matrix plus ridge.

    def solve(self, weight: NDArray, right: NDArray) -> NDArray[np.float64]:
        """Solve penalised weighted least squares on cell centres with per-cell ``weight``."""
        gram = (self.centre * weight[:, None]).T @ self.centre
        return np.linalg.solve(gram + self.prior, right)


def _block(at: NDArray, columns: NDArray, penalty: NDArray, mass: NDArray) -> _Block:
    # Deduplicate identical rows so each factor level or repeated value appears once.
    rows, row = np.unique(columns[:, at], axis=0, return_inverse=True)
    spread = rows.std(axis=0)
    back = np.diag(1.0 / np.where(spread > 0.0, spread, 1.0))
    # Absorb centring shifts into the intercept when column 0 is constant 1.
    if np.all(rows[:, 0] == 1.0):
        middle = np.append(0.0, rows[:, 1:].mean(axis=0))
        rows, back[0, 1:] = rows - middle, -(middle @ back)[1:]
    rows = rows * back.diagonal()
    size = len(mass) / (_CELLS * len(at))
    cell = _cells(rows, np.bincount(row), size)[row]
    sums = np.stack([np.bincount(cell, mass * x[row]) for x in rows.T], axis=1)
    gram = (rows * np.bincount(row, mass)[:, None]).T @ rows
    level = gram.diagonal()
    prior = back.T @ penalty[np.ix_(at, at)] @ back + _START_RIDGE / len(mass) * gram
    # Small diagonal floor handles collinearity with the intercept and empty levels.
    prior += np.diag(np.where(level > 0.0, 1e-9 * level, 1.0))
    centre = sums / np.bincount(cell, mass)[:, None]
    return _Block(at, back, rows, row, cell, centre, prior)


class _Groups(NamedTuple):
    """Two-group gamma mixture state (unit overall mean) used inside ``varying_share_start``."""

    amounts: NDArray
    ratio: float
    k: NDArray  # Gamma shapes for the smaller and larger groups.

    def read(self, share: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Return the smaller group's mean at ``share`` and each group's weighted log density."""
        low = 1.0 / (1.0 + share * (self.ratio - 1.0))
        y = self.amounts.reshape(-1, *[1] * (share.ndim - 1))
        ends = ((1.0 - share, low, self.k[0]), (share, self.ratio * low, self.k[1]))
        below, above = (
            np.log(p) + k * np.log(k * y / m) - k * y / m - gammaln(k) for p, m, k in ends
        )
        return low, below, above

    def em_step(self, mass, low, below, above, one_scale, largest) -> tuple[_Groups, float]:
        """Update ratio and shapes from row responsibilities and return the rescaled mean level."""
        split = mass * (expit([below - above, above - below]) + 1e-6)
        size, y = split.sum(axis=1), self.amounts / low
        mean = split @ y / size
        spread = np.log(mean) - split @ np.log(y) / size
        if one_scale:
            spread = np.full(2, size @ spread / size.sum())
        ratio = max(mean[1] / mean[0], 1.05)
        return _Groups(self.amounts / mean[0], ratio, _em_shape(spread, largest)), mean[0]


def _grid_fit(block: _Block, others: NDArray, mass: NDArray, link: Link, groups: _Groups):
    """Fit one block's coefficients from cell log-likelihoods over ``_SHARE_GRID``.

    ``others`` is the rest of the linear predictor. Each cell forms a grid mean and variance
    minus the flat grid's own precision (expectation-propagation site, Minka 2001), giving
    zero weight to uninformative cells.
    """
    grid, centre = link.link(_SHARE_GRID), others.mean()
    share = between_walls(link.inverse((others - centre)[:, None] + grid), 0.0, 1.0)
    score = np.logaddexp(*groups.read(share)[1:])
    sums = np.stack([np.bincount(block.cell, mass * one) for one in score.T], axis=1)
    chance = softmax(sums, axis=1)
    mean = chance @ grid
    spread = chance @ grid**2 - mean**2 + _GRID_ERROR
    weight = np.maximum(1.0 / spread - 1.0 / grid.var(), 0.0)
    pull = mean / spread - grid.mean() / grid.var() - weight * centre
    return block.solve(weight, block.centre.T @ np.where(weight > 0.0, pull, 0.0))


def _scoring_step(
    block: _Block, own: NDArray, eta: NDArray, mass: NDArray, link: Link, groups: _Groups
):
    """Take one penalised Fisher-like scoring step for ``block`` at linear predictor ``eta``.

    Uses the true log-likelihood gradient with complete-data information aggregated by cell.
    """
    share, rise = between_walls(link.inverse(eta), 0.0, 1.0), link.deriv_inverse(eta)
    low, below, above = groups.read(share)
    high, (one, other) = expit(above - below), groups.k
    pull, fall = rise / (share * (1.0 - share)), (groups.ratio - 1.0) * low * rise
    y = groups.amounts / low
    away = (1.0 - high) * one * (y - 1.0) + high * other * (y / groups.ratio - 1.0)
    slope = pull * (high - share) - fall * away
    bend = pull * rise + fall**2 * ((1.0 - high) * one + high * other)
    right = block.rows.T @ np.bincount(block.row, mass * slope) - block.prior @ own
    return own + block.solve(np.bincount(block.cell, mass * bend), right)


# Non-finite candidate ends fail the comparison and are skipped.
@np.errstate(all="ignore")
def varying_share_start(
    amounts: NDArray,
    mass: NDArray,
    columns: NDArray,
    penalty: NDArray,
    terms: Sequence[NDArray],
    offset: NDArray,
    link: Link,
    *,
    shared_scale: bool,
    largest_shape: float,
) -> tuple[NDArray[np.float64], float, float, NDArray[np.float64]] | None:
    """Return ``(high_share_coef, level, mean_ratio, cvs)`` when ``high_share`` has covariate terms.

    ``amounts`` are responses divided by the fitted per-row mean, and ``level`` adjusts that
    overall mean. ``terms`` lists column indices for each coupled block of terms (each including
    the intercept when present), and ``offset`` is the linear predictor at zero coefficients.
    Returns ``None`` if no candidate achieves a finite log-likelihood.

    Each round updates blocks one at a time (backfitting): first via grid-based cell fits to
    reduce the chance of one-group stretches flipping onto the wrong side, then via scoring
    steps, followed by an EM update of level, mean ratio and group CVs. Candidates span ``_START_RATIOS`` (and
    shared as well as separate CVs when ``shared_scale=False``), keeping the highest penalised
    log-likelihood. Centring and scaling each block makes the start invariant to shifting or
    rescaling covariate columns.
    """
    mass = mass / mass.mean()
    blocks = [_block(at, columns, penalty, mass) for at in terms]
    first = 1.0 / (0.36 * (mass @ (amounts - 1.0) ** 2) / len(mass) + 1e-12)
    first = np.full(2, min(first, largest_shape))
    best, found = -np.inf, None
    for ratio, one_scale in product(_START_RATIOS, {True, shared_scale}):
        groups, level = _Groups(amounts, ratio, first), 1.0
        own = [np.zeros(len(block.at)) for block in blocks]
        parts = np.zeros((len(blocks), len(amounts)))
        for step in range(_GRID_ROUNDS + _SHARE_ROUNDS):
            for j, block in enumerate(blocks):
                eta = offset + parts.sum(axis=0)
                if step < _GRID_ROUNDS:
                    own[j] = _grid_fit(block, eta - parts[j], mass, link, groups)
                else:
                    own[j] = _scoring_step(block, own[j], eta, mass, link, groups)
                parts[j] = (block.rows @ own[j])[block.row]
            beta = np.zeros(columns.shape[1])
            for block, one in zip(blocks, own):
                beta[block.at] += block.back @ one
            share = between_walls(link.inverse(offset + parts.sum(axis=0)), 0.0, 1.0)
            low, below, above = groups.read(share)
            value = mass @ np.logaddexp(below, above) - 0.5 * beta @ penalty @ beta
            if value > best:
                best, found = value, (beta, level, groups.ratio, 1.0 / np.sqrt(groups.k))
            groups, moved = groups.em_step(mass, low, below, above, one_scale, largest_shape)
            level *= moved
    return found


__all__ = [
    "carrier",
    "density_jets",
    "high_chance",
    "log_scale_density",
    "quantile_between",
    "split_groups",
    "two_group_start",
    "varying_share_start",
]
