"""Check whether a converged smoothing search left a lower REML criterion elsewhere.

Used by both :class:`~superglm.SuperGLM` and :class:`~superglm.SuperLSS`. ``another_start``
reads a ``SuperGLM`` dense working model at the end of a search (``SearchEnd``) and returns
smoothing parameters in a lower basin, or ``None``. ``lower_basin`` asks the same question on
plain arrays without reading any data row. ``agreed_basin`` compares against the given strengths
rather than their basin's bottom and keeps only curves that a calmer target moves the same way;
``SuperLSS`` calls it from ``distributional/smoothing/initialization.py:lower_start``.

Method: A REML criterion can have more than one minimum (Welham, S. J. and Thompson, R. 2009, "A
note on bimodality in the log-likelihood function for penalized spline mixed models", Computational
Statistics & Data Analysis 53(4)). At the converged coefficient mode the log-likelihood is close to
the quadratic working model ``r'b - b'Ab / 2`` at fixed working weights (or fixed predictor
curvature in ``SuperLSS``), whose negative criterion ``-r'H^-1 r / 2 + log|H| / 2 - log|S|_+ / 2``
with ``H = A + S`` is known at any smoothing parameters (Wood, S. N., Goude, Y. and Shaw, S. 2015,
"Generalized additive models for large data sets", JRSS C 64(1)). Along one scaled smoothing
penalty ``S_j = R R'`` with the others fixed, the criterion changes by sums over the eigenvalues
of ``R'H^-1 R``, so all local minima along that line are seen at once. Joint minima follow by
cyclic coordinate descent; candidate basins are compared bottom to bottom (Rinnooy Kan, A. H. G.
and Timmer, G. T. 1987, "Stochastic global optimization methods part I: clustering methods",
Mathematical Programming 39), and ``agreed_basin`` also accepts the starting basin's bottom when
``strengths`` stopped on a slope.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular

from superglm._lambda_box import LambdaBox
from superglm._roundoff import EPS, PENALTY_RANK_CUT, TINY
from superglm.reml.penalty_algebra import penalty_component_dense_matrix
from superglm.types import PenaltyComponent

# Maximum coefficient count checked for a second search: slope coefficients in ``SuperGLM``, and
# all coefficients (intercepts included) in ``SuperLSS``, keeping dense working-model
# factorisations small relative to the fit.
_SECOND_SEARCH_MAX_COEFFICIENTS = 300
# Upper grid multiplier: at 1e4 times the largest block curvature, at most 1e-4 of a coefficient
# remains free.
_FLAT = 1e4
_STEP = np.log(10.0) / 8.0
_ROUNDS = 20
# Number of candidate off-basin minima explored by cyclic descent, lowest first.
_TRIES = 3
# Change in a curve's effective degrees of freedom below which it draws the same curve.
_BEND = 0.1


def _factor(matrix: NDArray, shift: float) -> tuple[NDArray, NDArray]:
    """Return the diagonal equilibration scale for ``matrix`` and its shifted Cholesky factor.

    Adds ``shift`` to the equilibrated diagonal before factorising, so a smallest equilibrated
    eigenvalue at or below ``-shift`` raises ``LinAlgError``.
    """
    scale = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(matrix)), TINY))
    return scale, np.linalg.cholesky(scale[:, None] * matrix * scale + shift * np.eye(len(scale)))


@dataclass(frozen=True)
class _Line:
    """One-parameter slice of the working-model criterion along parameter ``j`` from ``strength``.

    Every other smoothing parameter is held fixed. ``seen`` and ``shares`` are parameter ``j``'s
    fractions of each direction's penalised Hessian ``H`` and block smoothing penalty ``S``, and
    ``pull`` is the coefficient mode's projection along each direction.
    """

    j: int
    strength: float
    seen: NDArray
    shares: NDArray
    pull: NDArray

    def change(self, places: NDArray) -> NDArray:
        """Return the working-model criterion at ``places`` minus its value at ``strength``."""
        ratio = places[:, None] / self.strength
        grown = 1.0 - self.seen + ratio * self.seen
        owned = 1.0 - self.shares + ratio * self.shares
        fit = np.sum(np.log(grown) + (ratio - 1.0) * self.pull**2 / grown, axis=1)
        return 0.5 * (fit - np.sum(np.log(owned), axis=1))

    def minima(self, grid: NDArray) -> list[tuple[float, float]]:
        """Return each local minimum along the line as a ``(place, change)`` pair."""
        height = self.change(grid)
        padded = np.concatenate(([np.inf], height, [np.inf]))
        found = []
        for i in np.flatnonzero((height <= padded[:-2]) & (height < padded[2:])):
            near = np.geomspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 33)
            finer = self.change(near)
            best = int(np.argmin(finer))
            found.append((float(near[best]), float(finer[best])))
        return found


class _WorkingModel:
    """Working model at one set of smoothing parameters; ``moved`` builds another.

    In whitened coordinates where ``H`` is the identity, ``seen_roots`` hold the smoothing-penalty
    roots and ``mode`` holds ``H^-1 r``. Each move factorises ``H`` afresh because low-rank updates
    to ``H^-1`` lose the digits of ``1 - seen`` needed when stepping back down.
    """

    def __init__(self, curvature, columns, roots, blocks, strengths) -> None:
        self.data, self.strengths = (curvature, columns, roots, blocks), strengths
        self.roots, self.blocks = roots, blocks
        penalized = curvature.copy()
        for root, (start, stop), strength in zip(roots, blocks, strengths):
            penalized[start:stop, start:stop] += strength * (root @ root.T)
        scale, factor = _factor(penalized, 4 * len(curvature) * EPS)
        solved = solve_triangular(factor, scale[:, None] * columns, lower=True)
        ends = np.cumsum([1] + [root.shape[1] for root in roots])
        self.mode, self.seen_roots = solved[:, 0], np.split(solved, ends, axis=1)[1:-1]

    def _shares(self, j: int) -> NDArray:
        """Return parameter ``j``'s share of each penalty direction on its block."""
        parts = {
            k: strength * (self.roots[k] @ self.roots[k].T)
            for k, strength in enumerate(self.strengths)
            if self.blocks[k] == self.blocks[j] and strength > 0.0
        }
        own, rest = parts.pop(j), sum(parts.values())
        if not parts:
            return np.ones(self.roots[j].shape[1])
        # Normalise both matrices to trace one so neither subspace is lost in rounding.
        own_size, rest_size = np.trace(own), np.trace(rest)
        values, vectors = np.linalg.eigh(own / own_size + rest / rest_size)
        kept = values > PENALTY_RANK_CUT * values[-1]
        basis = vectors[:, kept] / np.sqrt(values[kept])
        part = np.linalg.eigvalsh(basis.T @ (own / own_size) @ basis)
        part[part < PENALTY_RANK_CUT] = 0.0
        part[part > 1.0 - PENALTY_RANK_CUT] = 1.0
        return own_size * part / (own_size * part + rest_size * (1.0 - part))

    def line(self, j: int) -> _Line:
        """Return the one-parameter criterion slice along smoothing parameter ``j``."""
        root = np.sqrt(self.strengths[j]) * self.seen_roots[j]
        seen, vectors = np.linalg.eigh(root.T @ root)
        pull = vectors.T @ (root.T @ self.mode)
        return _Line(j, self.strengths[j], np.clip(seen, 0.0, 1.0), self._shares(j), pull)

    def moved(self, j: int, place: float) -> _WorkingModel:
        """Return a working model with smoothing parameter ``j`` moved to ``place``."""
        strengths = np.where(np.arange(len(self.strengths)) == j, place, self.strengths)
        return _WorkingModel(*self.data, strengths)


def _settle(model: _WorkingModel, order, grids, margin: float, *, nearest: bool):
    """Return the working model after cyclic coordinate descent over ``order`` and the total drop.

    With ``nearest=True``, each parameter takes the minimum closest to its current strength to stay
    in the same basin; otherwise it takes the lowest minimum on its line.
    """
    total = 0.0
    for _ in range(_ROUNDS):
        before = total
        for j in order:
            line = model.line(j)
            place, change = min(
                line.minima(grids[j]),
                key=lambda pair: abs(np.log(pair[0] / line.strength)) if nearest else pair[1],
            )
            if change < -0.01 * margin:
                model = model.moved(j, place)
                total += change
        if total > before - 0.1 * margin:
            break
    return model, total


def lower_basin(
    curvature: NDArray,
    target: NDArray,
    penalties: Sequence[NDArray],
    blocks: Sequence[tuple[int, int]],
    strengths: Sequence[float],
    bounds: Sequence[tuple[float, float] | None],
    margin: float,
) -> tuple[NDArray, float] | None:
    """Return the smoothing strengths at the lowest lower basin and the drop, or ``None``.

    Compares candidate basins bottom to bottom against the bottom of the basin containing
    ``strengths``, returning ``None`` unless a basin is lower by more than ``margin``. ``target``
    is ``r = Ab + u`` where ``u`` is the log-likelihood score at coefficient vector ``b``; a
    ``None`` entry in ``bounds`` leaves that strength fixed. Raises ``LinAlgError`` if ``curvature``
    has a negative direction, where no positive-semidefinite working model stands for the
    log-likelihood.
    """
    return _lowest(curvature, target, penalties, blocks, strengths, bounds, margin, False)


def agreed_basin(
    curvature: NDArray,
    target: NDArray,
    calmer: Callable[[], NDArray | None],
    penalties: Sequence[NDArray],
    blocks: Sequence[tuple[int, int]],
    strengths: Sequence[float],
    bounds: Sequence[tuple[float, float] | None],
    margin: float,
) -> tuple[NDArray, float] | None:
    """Return lower smoothing strengths and their drop where a calmer target agrees, or ``None``.

    Unlike ``lower_basin``, measures the drop from ``strengths`` themselves rather than from their
    basin's bottom, so a search that stopped on a slope is moved too. ``calmer`` returns the target
    with excess noise removed, or ``None`` when there is none; it is called only once ``target``
    finds a lower place. Both targets must fall by more than ``margin`` over the same curves, each
    bending the same way; a curve they disagree on keeps its strengths and both are asked again.
    Raises ``LinAlgError`` if ``curvature`` has a negative direction.
    """

    def lower(asked: NDArray, curves: Collection[tuple[int, int]]):
        limits = [on if at in curves else None for at, on in zip(blocks, bounds)]
        return _lowest(curvature, asked, penalties, blocks, strengths, limits, margin, True)

    def freedom(places: Sequence[float] | NDArray) -> dict[tuple[int, int], float]:
        total = curvature.copy()
        for penalty, (first, last), strength in zip(penalties, blocks, places):
            total[first:last, first:last] += strength * penalty
        shares = np.diag(np.linalg.solve(total, curvature))
        return {(first, last): float(shares[first:last].sum()) for first, last in blocks}

    def ways(places: NDArray) -> dict[tuple[int, int], bool]:
        """Whether each curve that changes gains effective degrees of freedom."""
        now = freedom(places)
        return {at: now[at] > df for at, df in own.items() if abs(now[at] - df) > _BEND}

    own, curves, calm = freedom(strengths), set(blocks), None
    while (said := lower(target, curves)) is not None:
        calm = calmer() if calm is None else calm
        if calm is None:
            return said
        # A curve that keeps its strength can still bend a little beside one that moves. Counting
        # only the curves asked about, each round has fewer than the last, so the rounds end.
        moved = {at: way for at, way in ways(said[0]).items() if at in curves}
        shown = lower(calm, moved)
        agreed = {} if shown is None else ways(shown[0]).items() & moved.items()
        if len(agreed) == len(moved):
            return said if moved else None
        curves = dict(agreed)
    return None


def _lowest(
    curvature: NDArray, target: NDArray, penalties, blocks, strengths, bounds, margin, sloping: bool
) -> tuple[NDArray, float] | None:
    """Return ``lower_basin``'s answer; if ``sloping``, count the way down to its own bottom too."""
    _factor(curvature, 4 * len(curvature) * EPS)
    roots, grids, start = [], {}, np.array(strengths, dtype=np.float64)
    for j, (penalty, (first, last), limits) in enumerate(zip(penalties, blocks, bounds)):
        values, vectors = np.linalg.eigh(penalty)
        kept = values > PENALTY_RANK_CUT * values[-1]
        roots.append(vectors[:, kept] * np.sqrt(values[kept]))
        inverse = vectors[:, kept] / np.sqrt(values[kept])
        largest = np.linalg.norm(inverse.T @ curvature[first:last, first:last] @ inverse, 2)
        if limits is None or largest <= limits[0]:  # fixed, or curvature below search box floor
            continue
        low, high = limits[0], min(_FLAT * largest, limits[1])
        start[j] = np.clip(start[j], low, high)
        grids[j] = np.geomspace(low, high, int(np.ceil(np.log(high / low) / _STEP)) + 1)
    # Rotating each block into its penalty eigenbasis makes heavily smoothed blocks nearly diagonal
    # after scaling, preserving digits in ``1 - seen``.
    turn = np.eye(len(target))
    for first, last in set(blocks):
        own = [np.sqrt(start[j]) * roots[j] for j, at in enumerate(blocks) if at == (first, last)]
        turn[first:last, first:last] = np.linalg.svd(np.hstack(own))[0]
    lifted = [turn[first:last].T @ root for (first, last), root in zip(blocks, roots)]
    roots = [whole[first:last] for (first, last), whole in zip(blocks, lifted)]
    columns = np.column_stack([turn.T @ target, *lifted])
    home = _WorkingModel(turn.T @ curvature @ turn, columns, roots, blocks, start)
    home, change = _settle(home, grids, grids, margin, nearest=True)
    slope = float(-change) if sloping else 0.0
    others = [
        (change, j, place)
        for j, grid in grids.items()
        for place, change in home.line(j).minima(grid)
        if abs(np.log(place / home.strengths[j])) > 2.0 * _STEP
    ]
    found = (home.strengths, slope) if slope > margin else None
    for change, j, place in sorted(others)[:_TRIES]:
        # Place the moved parameter last so the others settle into the new basin before it returns.
        order = sorted(grids, key=lambda k: k == j)
        trial, more = _settle(home.moved(j, place), order, grids, margin, nearest=False)
        drop = slope - float(change + more)
        if drop > (margin if found is None else found[1]):
            found = trial.strengths, drop
    return found


@dataclass(frozen=True)
class SearchEnd:
    """Dense working model captured at the end of a converged smoothing search.

    ``objective`` is the criterion under the curvature the search stepped on. ``curvatures`` hold
    the data curvature matrices with the intercept profiled out; each falls back to the next if it
    has a negative direction. ``phi`` is the criterion's dispersion, and ``excluded`` lists the
    unpenalised slopes omitted from the Laplace determinant.
    """

    objective: float
    curvatures: Sequence[NDArray]
    coefficients: NDArray
    components: Sequence[PenaltyComponent]
    phi: float
    excluded: NDArray


def another_start(
    end: SearchEnd, lambdas: dict[str, float], box: LambdaBox, estimated: Collection[str], margin
) -> dict[str, float] | None:
    """Return smoothing parameters for a second search expected to drop by ``margin``, or ``None``.

    ``lambdas`` are the search's terminal estimates, where the penalised mode stationarity sets the
    log-likelihood score equal to the smoothing penalty gradient.
    """
    penalties = [penalty_component_dense_matrix(component) for component in end.components]
    blocks = [(part.group_sl.start, part.group_sl.stop) for part in end.components]
    strengths = [lambdas[part.name] / end.phi for part in end.components]
    limits = box.floor / end.phi, box.ceiling / end.phi
    bounds = [limits if part.name in estimated else None for part in end.components]
    force = np.zeros(len(end.coefficients))
    for penalty, (start, stop), strength in zip(penalties, blocks, strengths):
        force[start:stop] += strength * (penalty @ end.coefficients[start:stop])
    seen = np.ones(len(force))
    seen[end.excluded] = 0.0
    for curvature in end.curvatures:
        data = seen[:, None] * curvature * seen / end.phi + np.diag(1.0 - seen)
        # Give directions the data leave open a small curvature (negligible beside the data's);
        # forming ``target`` afterwards holds them at ``end.coefficients`` rather than zero.
        data += PENALTY_RANK_CUT * np.diag(np.abs(np.diag(data)))
        target = data @ end.coefficients + force
        model = data, target, penalties, blocks, strengths, bounds
        try:
            found = lower_basin(*model, margin)
        except np.linalg.LinAlgError:
            continue
        if found is None:
            return None
        named = zip(end.components, found[0], strict=True)
        return {p.name: box.clip(end.phi * value) for p, value in named if p.name in estimated}
    return None
