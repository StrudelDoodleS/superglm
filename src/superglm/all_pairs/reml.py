"""REML for named terms beside every pair: the outer loop and the public entry ``fit_pairs``.

``fit_pairs`` validates, fits the named terms alone (which needs no kernel product and gives the
start), and then takes the direct route or the iterative one. ``climb`` moves the smoothing values
to the maximum of the restricted likelihood inside whatever problem it is given: the whole one on
the direct route, the stored space on the iterative one, where it costs no product. ``solve_space``
is one iterative solve; its settings (probes, tolerance, start) are its arguments.

Method: the outer step is the generalised Fellner-Schall step (Wood and Fasiolo 2017, *Biometrics*
73) with the average information (Gilmour, Thompson and Cullis 1995, *Biometrics* 51) in place of
its diagonal bound. The shrinkage is not stepped: ``profile.best_shrinkage`` takes the largest
restricted likelihood over all of its values each time.

The solve's error: with the named coefficients exact for approximate pair coefficients ``u`` and
``r = h - (C + lam I) u``, the weighted sum of squared errors of the fit is at most
``r'H^-1 C H^-1 r <= |r|^2 / (4 lam)``, because ``t / (t + lam)^2`` is at most ``1 / (4 lam)``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.direct import DirectPairs, DirectProfile, direct_is_cheaper
from superglm.all_pairs.krylov import SPACE_FLOOR, PairSpace, ProjectedProfile, Projection
from superglm.all_pairs.named import NamedDesign, Penalty, Smoothing, SmoothingPoint
from superglm.all_pairs.profile import Point, best_shrinkage, nearby_shrinkage

__all__ = ["NamedDesign", "PairsFit", "Penalty", "fit_pairs"]

#: A smoothing step divides by at least this share of the Fellner-Schall curvature, so it is at
#: most ten Fellner-Schall steps long, and no log parameter moves by more than ``_LONGEST``.
_CURVATURE_FLOOR, _LONGEST = 0.1, 4.0
_MOST_STEPS = 100  # smoothing steps in one climb
#: A probe's regression is solved until its error adds this share of the probes' own standard
#: error to the effective coefficients.
_PROBE_SHARE = 0.1
#: A direction is left out of the next block when it holds less than this share of what the targets
#: are allowed together. It stays in the residual and returns if it matters later.
_LEFT_OUT = 0.1
_BLOCKS = 24  # blocks of the space held before it is compressed to half
_MOST_BLOCKS = 200  # blocks in one solve
_RESTARTS, _MOST_CORRECTIONS = 3, 50  # of the final conjugate gradients
_EPS = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class PairsFit:
    """NEON: result of ``fit_pairs``.

    Facts: ``coefficients`` named terms; ``lambdas`` one per penalty; ``shrinkage`` inf when REML
    wants no pairs or there are none; ``pair_rows`` a, so that the pair coefficients are ``Z' a``;
    ``fitted`` every row, zero-weight rows included; ``scale`` noise variance at weight one, nan
    when not estimable; ``named_edf`` one per penalty, effective coefficients of its penalised
    directions, so unpenalised directions are not counted; ``pairs_edf`` the same for the pairs;
    ``log_shrinkage_error`` standard error of log shrinkage from the random probes, 0 on the direct
    route, nan when the iterative route chose no pairs; ``solve_error`` bound on the weighted root
    mean square distance of ``fitted`` from the converged fit at these smoothing values;
    ``rounds`` times the smoothing was re-estimated; ``products`` vectors passed to the kernel;
    ``route`` "named only" when no pair is left to fit; ``converged`` false when a limit stopped it.
    """

    coefficients: NDArray
    lambdas: NDArray
    shrinkage: float
    pair_rows: NDArray
    fitted: NDArray
    scale: float
    named_edf: NDArray
    pairs_edf: float
    log_shrinkage_error: float
    solve_error: float
    rounds: int
    products: int
    route: Literal["direct", "krylov", "named only"]
    converged: bool


@dataclass(frozen=True)
class _Data:
    """The weighted regression both routes solve, in its own units.

    The response and the weights are divided by powers of two near their sizes, which rounds
    nothing and keeps the single-precision space in range, and the unpenalised fit is taken off.
    """

    named: NamedDesign
    smoothing: Smoothing
    response: NDArray
    weights: NDArray
    root: NDArray
    rows: int  # rows with positive weight
    freedom: int
    shift: NDArray  # the unpenalised coefficients taken off
    shift_rows: NDArray
    response_unit: float
    weight_unit: float

    def eliminate(self, fixed: SmoothingPoint, rows: NDArray) -> NDArray:
        """``P rows``, ``P = I - W^(1/2) X A^-1 X' W^(1/2)``: the named terms taken off."""
        named = fixed.solve(self.named.gather((self.root * rows)[:, None]))
        return rows - self.root * self.named.multiply(named)[:, 0]

    def error_bound(self, rest: NDArray, image: NDArray, shrinkage: float) -> float:
        """The weighted rms distance from the converged fit that a pair residual allows."""
        size = np.sqrt(max(float(rest @ image), 0.0))
        return float(size / (2.0 * np.sqrt(self.rows * shrinkage)))

    def typical_error(self, point: Point) -> float:
        """The root mean square statistical error of the fitted values."""
        edf = float(point.edf.sum()) + self.smoothing.fixed_rank
        return float(np.sqrt(point.scale * max(edf, 0.0) / self.rows))


class _Stored:
    """The regression with the pairs kept to a ``PairSpace``."""

    def __init__(self, data: _Data, space: PairSpace):
        self.data, self.space, self.small = data, space, space.project()

    def profile(self, lambdas: NDArray) -> ProjectedProfile:
        return ProjectedProfile(self.small, self.data.smoothing, lambdas, self.data.freedom)

    def distance(self, one: Point, two: Point) -> float:
        pairs = self.small.whiten @ (one.pairs - two.pairs)
        return self.space.spread(one.named - two.named, pairs)


class _Whole:
    """The regression with every pair coefficient."""

    def __init__(self, data: _Data, direct: DirectPairs):
        self.data, self.direct = data, direct

    def profile(self, lambdas: NDArray) -> DirectProfile:
        return DirectProfile(self.direct, self.data.smoothing, lambdas, self.data.freedom)

    def distance(self, one: Point, two: Point) -> float:
        gram = self.data.smoothing.gram
        return self.direct.spread(gram, one.named - two.named, one.pairs - two.pairs)


class _NamedOnly:
    """The regression without pairs."""

    def __init__(self, data: _Data):
        self.data = data
        right = data.named.gather((data.weights * data.response)[:, None])
        nothing = np.zeros((0, 0))
        self.small = Projection(
            whiten=nothing,
            outer=nothing,
            named=np.zeros((len(right), 0)),
            right=np.zeros((0, 1)),
            named_targets=right,
            target_squares=np.array([data.weights @ data.response**2]),
        )

    profile = _Stored.profile

    def distance(self, one: Point, two: Point) -> float:
        gap = one.named - two.named
        return max(float(gap @ self.data.smoothing.gram @ gap), 0.0)


def _step(point: Point) -> tuple[NDArray, float]:
    """The step in the named log smoothing values, and twice the gain it predicts."""
    ratio = point.energy / point.scale
    on = ratio > 0.0
    root = np.sqrt(ratio[on])
    values, vectors = np.linalg.eigh(point.information[np.ix_(on, on)] / root / root[:, None])
    turned = vectors.T @ (point.score[on] / root)
    move = np.zeros(len(ratio))
    move[on] = vectors @ (turned / np.maximum(values, _CURVATURE_FLOOR)) / root
    gain = float(point.score @ move)
    return np.clip(move[:-1], -_LONGEST, _LONGEST), gain


def climb(problem, lambdas: NDArray, tolerance: float) -> tuple[Point, bool]:
    """The maximum of the restricted likelihood in ``problem``, and whether the steps settled.

    They have settled when the last one moved the fitted values by less than ``tolerance`` times
    their typical statistical error and no other shrinkage is better there. Steps in between
    follow one maximum of the shrinkage; the first and the last compare them all.
    """
    data = problem.data
    profile = problem.profile(lambdas)
    point = profile.at(best_shrinkage(profile))
    if not len(lambdas):
        return point, True
    move, gain = _step(point)
    for _ in range(_MOST_STEPS):
        for _ in range(4):  # a step that leaves a larger predicted gain went too far
            profile = problem.profile(data.smoothing.clip(point.lambdas * np.exp(move)))
            trial = profile.at(nearby_shrinkage(profile, point.shrinkage))
            next_move, next_gain = _step(trial)
            if next_gain <= gain:
                break
            move = move / 2.0
        allowed = tolerance * data.typical_error(trial) * np.sqrt(data.rows)
        settled = np.sqrt(problem.distance(point, trial)) <= allowed
        if settled:
            best = profile.at(best_shrinkage(profile))
            if np.sqrt(problem.distance(best, trial)) <= allowed:
                return trial, True
            trial, (next_move, next_gain) = best, _step(best)
        point, move, gain = trial, next_move, next_gain
    return point, False


@dataclass(frozen=True)
class _TrueFit:
    """A fit recomputed from its row vector ``a``, with the pairs' true residual."""

    rows: NDArray
    named: NDArray
    fitted: NDArray
    loss: float
    error: float  # bound on the weighted rms distance of ``fitted`` from the converged fit
    rest: NDArray  # W^(1/2)-scaled residual, whose pair residual is Z' W^(1/2) rest
    image: NDArray  # M rest


def _true_fit(data: _Data, product, point: Point, core: NDArray) -> _TrueFit:
    """Recompute the fit with ``a = W^(1/2) core`` in double precision, at a cost of two products.

    The named coefficients are exact for these pairs, which the error bound needs.
    """
    shrinkage, root = point.shrinkage, data.root
    rows = root * core
    pairs = product(rows[:, None])[:, 0]
    fixed = data.smoothing.at(point.lambdas)
    right = data.named.gather((data.weights * (data.response - pairs))[:, None])[:, 0]
    named = fixed.solve(right)
    fitted = data.named.multiply(named[:, None])[:, 0] + pairs
    noise = root * (data.response - fitted)
    rest = noise - shrinkage * core
    image = root * product((root * rest)[:, None])[:, 0]
    loss = noise @ noise + float((named @ fixed.apply(named)).sum()) + shrinkage * (rows @ pairs)
    error = data.error_bound(rest, image, shrinkage)
    return _TrueFit(rows, named, fitted, float(loss), error, rest, image)


def _result(data: _Data, point: Point, true: _TrueFit | None, **counts) -> PairsFit:
    """The public result; without ``true`` the fit has no pairs."""
    if true is None:
        rows = np.zeros(len(data.response))
        named, fitted = point.named, data.named.multiply(point.named[:, None])[:, 0]
        scale, error = point.scale, 0.0
    else:
        rows, named, fitted = true.rows, true.named, true.fitted
        scale, error = true.loss / data.freedom, true.error
    unit, weight = data.response_unit, data.weight_unit
    return PairsFit(
        coefficients=unit * (named + data.shift),
        lambdas=weight * point.lambdas,
        shrinkage=weight * point.shrinkage,
        pair_rows=unit * rows,
        fitted=unit * (fitted + data.shift_rows),
        scale=unit**2 * weight * scale,
        named_edf=point.edf[:-1],
        pairs_edf=float(point.edf[-1]),
        solve_error=unit * float(np.sqrt(weight)) * error,
        **counts,
    )


def _shrinkage_error(point: Point) -> float:
    """The standard error of log shrinkage that the random probes leave.

    The probes disturb every score; the information carries that to all parameters together.
    """
    probes = len(point.probe_scores)
    if probes < 2 or not np.isfinite(point.shrinkage):
        return np.nan
    ratio = point.energy / point.scale
    on = ratio > 0.0
    root = np.sqrt(ratio[on])
    weights = np.zeros(int(on.sum()))
    weights[-1] = 1.0 / root[-1]
    scaled = point.information[np.ix_(on, on)] / root / root[:, None]
    row = np.linalg.solve(scaled, weights) / root
    return float(np.std(point.probe_scores[:, on] @ row, ddof=1) / np.sqrt(probes))


class _Search:
    """The iterative route's state: the growing space and the fit inside it."""

    def __init__(self, data: _Data, kernel, lambdas, shrinkage, probes: int, seed: int):
        signs = np.asarray(kernel.signs(probes, seed), dtype=np.float64)
        targets = data.root[:, None] * np.column_stack([data.response, signs])
        capacity = _BLOCKS * (probes + 1)
        self.data, self.lambdas, self.rounds = data, lambdas, 0
        self.space = PairSpace(
            kernel, data.named, data.smoothing.gram, data.root, targets, capacity
        )
        plain = data.smoothing.at(lambdas).solve(self.space.named_targets)
        left = self.space.target_squares - np.sum(self.space.named_targets * plain, axis=0)
        reach = float(np.mean(left[1:]))  # the trace of C, from the probes
        whole = float(np.mean(self.space.target_squares[1:]))
        self.empty = reach <= data.rows * _EPS * whole
        # Pairs that explain a fifth of the variance: used only while REML wants no pairs.
        self.working = 4.0 * reach / data.rows if shrinkage is None else shrinkage
        self.named, self.pairs = plain, np.zeros((0, probes + 1))
        self.point: Point | None = None  # what REML chose
        self.at: Point | None = None  # the fit at the working shrinkage
        self.settled = True

    def choose(self, tolerance: float, max_rounds: int) -> float:
        """Re-choose the parameters inside the space; the rms change of the fitted values."""
        problem, before = _Stored(self.data, self.space), (self.named[:, 0], self.pairs[:, 0])
        was_off = self.point is not None and not np.isfinite(self.point.shrinkage)
        if self.rounds < max_rounds:
            self.point, self.settled = climb(problem, self.lambdas, _PROBE_SHARE * tolerance)
            self.lambdas, self.rounds = self.point.lambdas, self.rounds + 1
            if np.isfinite(self.point.shrinkage):
                self.working = self.point.shrinkage
        self.profile = profile = problem.profile(self.lambdas)
        self.at = profile.at(self.working)
        if self.point is None or np.isfinite(self.point.shrinkage):
            self.point = self.at
        self.named, pairs = profile.solutions(self.working)
        self.pairs = problem.small.whiten @ pairs
        if was_off and not np.isfinite(self.point.shrinkage):
            return 0.0  # the fit without pairs, twice
        change = self.pairs[:, 0].copy()
        change[: len(before[1])] -= before[1]
        return float(np.sqrt(self.space.spread(self.named[:, 0] - before[0], change)))

    def shortfall(self, tolerance: float) -> NDArray:
        """Each target's predicted loss still to gain, over what it is allowed.

        The next gains are predicted to fall geometrically at the last ratio. For the response the
        gain bounds the fit's weighted squared error; for a probe, over the shrinkage, it is the
        error of its share of the effective coefficients. While REML wants no pairs, the two
        together may take off half of what the working shrinkage's criterion lies above that:
        larger shrinkages, closer to it, are resolved much sooner.
        """
        gains = self.space.gains(self.profile.fixed, self.working)
        if len(gains) < 2:
            return np.full(gains.shape[1], np.inf)
        tiny = np.finfo(float).tiny
        ratio = np.clip(gains[-1] / np.maximum(gains[-2], tiny), 0.0, 0.9)
        left = gains[-1] * ratio / (1.0 - ratio)
        allowed = np.empty(len(left))
        if np.isfinite(self.point.shrinkage):
            shares = self.at.probe_scores[:, -1]
            error = max(np.std(shares, ddof=1) / np.sqrt(len(shares)), 0.01 * self.at.edf[-1])
            allowed[1:] = self.working * _PROBE_SHARE * error
            allowed[0] = self.data.rows * (tolerance * self.data.typical_error(self.at)) ** 2
        else:
            here, off = self.profile.criterion(np.array([self.working, np.inf]))
            allowed[:] = 0.25 * max(here - off, 0.0) * self.working
            allowed[0] *= self.at.scale / self.working
        return left / np.maximum(allowed, tiny)

    def _compress(self) -> None:
        """Keep every solution and the leading Ritz vectors in half of a full space."""
        solutions = self.profile.solutions(self.working)[1]
        joined = np.column_stack([solutions, self.profile.vectors[:, ::-1]])
        turn = np.linalg.qr(joined)[0][:, : self.space.capacity // 2]
        scale = self.space.compress(self.profile.small.whiten @ turn)
        self.pairs = turn.T @ solutions / scale

    def grow(self, shortfall: NDArray) -> None:
        """Extend the space by the residual directions that some target still needs."""
        rest = self.space.residual(self.named, self.pairs, self.working)
        sizes = np.sqrt(np.einsum("ij,ij->j", rest, rest))
        rest *= np.sqrt(np.minimum(shortfall, 1.0 / _EPS)) / np.maximum(sizes, _EPS)
        values, vectors = np.linalg.eigh(rest.T @ rest)
        kept = values > max(_LEFT_OUT, SPACE_FLOOR * values[-1])
        kept[-1] = True
        block = rest @ (vectors[:, kept] / np.sqrt(values[kept]))
        if self.space.size + block.shape[1] > self.space.capacity:
            self._compress()
        self.space.grow(block)

    def polish(self, allowed: float) -> _TrueFit:
        """The chosen fit in double precision, with its true residual, improved until it is allowed.

        One product for the fit and one for its residual, and usually no more. Otherwise conjugate
        gradients on the pair coefficients take over from that residual, one product a step, with
        the stored space and ``1 / lam`` outside it as preconditioner. Row vectors stand for pair
        coefficients throughout: ``<x, y>`` is ``x' M y``.
        """
        data, space, shrinkage = self.data, self.space, self.point.shrinkage
        core = space.combine(self.pairs[:, 0])[0]
        true = _true_fit(data, space.product, self.point, core)
        for _ in range(_RESTARTS):
            if true.error <= allowed:
                break
            core, rest, image = core.copy(), true.rest, true.image
            step, step_image, old = np.zeros_like(rest), np.zeros_like(rest), np.inf
            for _ in range(_MOST_CORRECTIONS):
                near, near_image = space.combine(
                    self.profile.correction(space.against(rest), shrinkage)
                )
                near, near_image = near + rest / shrinkage, near_image + image / shrinkage
                gain = rest @ near_image
                step = near + (gain / old) * step
                step_image = near_image + (gain / old) * step_image
                slope = data.eliminate(self.profile.fixed, step_image) + shrinkage * step
                length, old = gain / (step_image @ slope), gain
                core += length * step
                rest = rest - length * slope
                image = data.root * space.product((data.root * rest)[:, None])[:, 0]
                if data.error_bound(rest, image, shrinkage) <= 0.5 * allowed:
                    break
            better = _true_fit(data, space.product, self.point, core)
            if better.error >= true.error:
                break
            true = better
        return true


def solve_space(
    data: _Data,
    kernel,
    lambdas: NDArray,
    shrinkage: float | None,
    *,
    probes: int,
    seed: int,
    tolerance: float,
    max_rounds: int,
) -> PairsFit | None:
    """The iterative route; ``None`` when the named terms leave nothing for the pairs.

    Each turn grows the space by the residuals and re-chooses every parameter inside it. When the
    gains predict that no more is needed, the fit is recomputed from its row vector, and it is
    accepted if its true residual bounds the error by ``tolerance`` statistical errors. The
    settings are arguments so that a cheap solve can start a full one.
    """
    search = _Search(data, kernel, lambdas, shrinkage, probes, seed)
    if search.empty:
        return None
    shortfall = np.full(probes + 1, np.inf)
    for turn in range(_MOST_BLOCKS):
        search.grow(shortfall)
        moved = search.choose(tolerance, max_rounds)
        shortfall = search.shortfall(tolerance)
        error, last = tolerance * data.typical_error(search.at), turn == _MOST_BLOCKS - 1
        still = max_rounds == 0 or moved <= error * np.sqrt(data.rows)
        if not last and not (still and np.all(shortfall <= 1.0)):
            continue
        point, counts = search.point, {"rounds": search.rounds, "route": "krylov"}
        if not np.isfinite(point.shrinkage):
            counts |= {"products": search.space.products, "log_shrinkage_error": np.nan}
            return _result(data, point, None, converged=search.settled and not last, **counts)
        true = search.polish(error)
        counts |= {
            "products": search.space.products,
            "log_shrinkage_error": _shrinkage_error(point),
        }
        done = search.settled and not last and true.error <= error
        return _result(data, point, true, converged=done, **counts)
    raise AssertionError("the last turn returns")


def solve_direct(
    data: _Data, kernel, lambdas: NDArray, shrinkage: float | None, *, tolerance, max_rounds
) -> PairsFit | None:
    """The exact route; ``None`` when the named terms leave nothing for the pairs."""
    direct = DirectPairs(kernel.columns, data.named, data.weights, data.response)
    problem = _Whole(data, direct)
    profile = problem.profile(lambdas)
    if not profile.largest > 0.0:
        return None
    converged = True
    if max_rounds:
        point, converged = climb(problem, lambdas, _PROBE_SHARE * tolerance)
    else:
        if shrinkage is None:
            shrinkage = best_shrinkage(profile)
        point = profile.at(shrinkage)
    rounds = min(max_rounds, 1)
    counts = {"log_shrinkage_error": 0.0, "rounds": rounds, "route": "direct"}
    if not np.isfinite(point.shrinkage):
        return _result(data, point, None, products=0, converged=converged, **counts)
    fitted = data.named.multiply(point.named[:, None])[:, 0] + direct.fitted(point.pairs)
    # At the solution lam u = Z'W(y - fitted), so the noise over lam gives u its row vector.
    core = data.root * (data.response - fitted) / point.shrinkage
    true = _true_fit(data, kernel.product, point, core)
    return _result(data, point, true, products=2, converged=converged, **counts)


def fit_pairs(
    named: NamedDesign,
    penalties: Sequence[Penalty],
    kernel,
    response: NDArray,
    *,
    weights: NDArray | None = None,
    probes: int = 15,
    seed: int = 0,
    start: tuple[NDArray, float] | None = None,
    route: Literal["auto", "direct", "krylov"] = "auto",
    tolerance: float = 0.01,
    max_rounds: int = 50,
) -> PairsFit:
    """NEON: fit named terms beside every pair of columns, all smoothing and shrinkage by REML.

    NEON facts, parameters: ``named`` a ``NamedDesign``; ``penalties`` its quadratic penalties;
    ``kernel`` a ``PairKernel`` over the same rows (the direct route also reads
    ``kernel.columns``); ``response`` one value a row, ignored where the weight is zero;
    ``weights`` precision weights, default one, noise variance is scale / weight, only rows with
    positive weight count; ``probes`` random regressions behind the effective coefficients on the
    iterative route, more probes give a smaller ``log_shrinkage_error``; ``seed`` fixes them, the
    same seed gives the same fit; ``start`` smoothing values and shrinkage to begin from;
    ``route`` "auto" picks the cheaper by predicted work, "direct" is exact, "krylov" iterative;
    ``tolerance`` share of the fitted values' typical statistical error allowed to the solve and
    to the last change; ``max_rounds`` most times the smoothing is re-estimated, 0 keeps
    ``start`` and only solves.

    NEON facts, warns: ``RuntimeWarning`` when the named terms fit the response exactly; the scale
    is then nan and no pairs are fitted.
    """
    if route not in ("auto", "direct", "krylov"):
        raise ValueError(f'NEON: route must be "auto", "direct" or "krylov"; it is {route!r}.')
    response = np.asarray(response, dtype=np.float64)
    weights = np.ones(len(response)) if weights is None else np.asarray(weights, dtype=np.float64)
    if response.ndim != 1 or weights.shape != response.shape or kernel.n != len(response):
        raise ValueError(
            "NEON: response and weights need one value for each row of the pair columns; "
            f"rows {kernel.n}, response {response.shape}, weights {weights.shape}."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or not np.any(weights > 0.0):
        raise ValueError("NEON: weights must be finite, not negative, and not all zero.")
    used = weights > 0.0
    if not np.all(np.isfinite(response[used])):
        raise ValueError("NEON: response must be finite on every row with positive weight.")
    if probes < 2 and route != "direct":
        raise ValueError(f"NEON: probes must be at least 2; it is {probes}.")

    data = _prepare(named, penalties, np.where(used, response, 0.0), weights)
    smoothing, whole = data.smoothing, response[used] / data.response_unit
    shrinkage = None
    lambdas = smoothing.unit.copy()
    if start is not None:
        lambdas = np.array(start[0], dtype=np.float64, ndmin=1) / data.weight_unit
        shrinkage = float(start[1]) / data.weight_unit
        if len(lambdas) != len(smoothing.penalties) or not np.all(lambdas > 0.0):
            raise ValueError("NEON: start needs one positive smoothing value for each penalty.")
    alone = _NamedOnly(data)
    if _fits_exactly(data, alone, data.weights[used] @ whole**2):
        return _exact_fit(data, alone)
    settled = True
    if max_rounds:
        point, settled = climb(alone, lambdas, _PROBE_SHARE * tolerance)
        lambdas = point.lambdas if start is None else lambdas
    else:
        point = alone.profile(lambdas).at(np.inf)
    fit = None
    if kernel.cells and (shrinkage is None or np.isfinite(shrinkage) or max_rounds):
        shrinkage = None if shrinkage is None or not np.isfinite(shrinkage) else shrinkage
        settings = {"tolerance": tolerance, "max_rounds": max_rounds}
        if route == "auto":
            route = "direct" if direct_is_cheaper(kernel) else "krylov"
        if route == "direct":
            fit = solve_direct(data, kernel, lambdas, shrinkage, **settings)
        else:
            settings |= {"probes": probes, "seed": seed}
            fit = solve_space(data, kernel, lambdas, shrinkage, **settings)
    if fit is not None:
        return fit
    return _result(
        data, point, None, log_shrinkage_error=0.0, rounds=min(max_rounds, 1), products=0,
        route="named only", converged=settled,
    )  # fmt: skip


def _power_of_two(size: float) -> float:
    """The power of two nearest a positive size, one for zero."""
    return float(2.0 ** np.round(np.log2(size))) if size > 0.0 else 1.0


def _prepare(named: NamedDesign, penalties, response: NDArray, weights: NDArray) -> _Data:
    """The weighted regression in its own units, with the unpenalised columns' fit taken off.

    A response with a large mean would otherwise lose digits in every sum of squares.
    """
    rows = int(np.count_nonzero(weights))
    weight_unit = _power_of_two(float(np.max(weights)))
    response_unit = _power_of_two(float(np.max(np.abs(response))))
    weights, response = weights / weight_unit, response / response_unit
    smoothing = Smoothing(penalties, named.gram(weights), rows)
    shift = smoothing.unpenalised_fit(named.gather((weights * response)[:, None])[:, 0])
    shift_rows = named.multiply(shift[:, None])[:, 0]
    return _Data(
        named=named,
        smoothing=smoothing,
        response=np.where(weights > 0.0, response - shift_rows, 0.0),
        weights=weights,
        root=np.sqrt(weights),
        rows=rows,
        freedom=rows - smoothing.fixed_rank,
        shift=shift,
        shift_rows=shift_rows,
        response_unit=response_unit,
        weight_unit=weight_unit,
    )


def _fits_exactly(data: _Data, alone: _NamedOnly, square: float) -> bool:
    """Whether the named terms leave nothing but rounding of the response's sum of squares."""
    if data.freedom <= 0:
        return True
    lowest = data.smoothing.clip(np.zeros(len(data.smoothing.penalties)))
    named = data.smoothing.at(lowest).solve(alone.small.named_targets)
    noise = data.root * (data.response - data.named.multiply(named)[:, 0])
    return bool(noise @ noise <= data.rows * _EPS * square)


def _exact_fit(data: _Data, alone: _NamedOnly) -> PairsFit:
    """The named terms' interpolating fit, with a warning that no noise is left to estimate."""
    warnings.warn(
        "NEON: the named terms fit the response exactly, so the noise variance cannot be "
        "estimated: scale is nan, and no pairs were fitted.",
        RuntimeWarning,
        stacklevel=3,
    )
    lambdas = data.smoothing.clip(np.zeros(len(data.smoothing.penalties)))
    fixed = data.smoothing.at(lambdas)
    edf = np.append(fixed.rank_terms - fixed.traces(fixed.inverse), 0.0)
    nothing = np.zeros((len(edf),) * 2)
    point = Point(
        lambdas=lambdas,
        shrinkage=np.inf,
        scale=np.nan,
        freedom=data.freedom,
        named=fixed.solve(alone.small.named_targets)[:, 0],
        pairs=np.zeros(0),
        edf=edf,
        energy=np.zeros(len(edf)),
        coupling=nothing,
        probe_scores=nothing[:0],
    )
    return _result(
        data, point, None, log_shrinkage_error=0.0, rounds=0, products=0, route="named only",
        converged=True,
    )  # fmt: skip
