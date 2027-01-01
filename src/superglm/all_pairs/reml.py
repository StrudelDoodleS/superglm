"""REML for named terms beside every pair of columns: the entry ``fit_pairs``.

``fit_pairs`` validates, fits the named terms alone (which needs no kernel product and gives the
start), and then takes the direct route (``direct``) or the iterative one (``iterative``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.climb import Climb
from superglm.all_pairs.direct import DirectPairs, DirectProfile, coordinates, direct_is_cheaper
from superglm.all_pairs.iterative import solve_space
from superglm.all_pairs.named import NamedDesign, Penalty, Smoothing
from superglm.all_pairs.passes import Threads
from superglm.all_pairs.profile import Point, best_shrinkage
from superglm.all_pairs.projected import ProjectedProfile, Projection
from superglm.all_pairs.regression import FINER, Data, PairsFit, result, true_fit

__all__ = ["NamedDesign", "PairsFit", "Penalty", "fit_pairs"]

_EPS = float(np.finfo(np.float64).eps)
#: The named terms' smoothing on their own, which the pairs start from, settles to this share of the
#: statistical error. On the tables of ``climb`` 0.3 saved a factorisation at most, 0.003 took up to 8
#: more, and all three took the same kernel calls.
_ALONE = 0.03
#: Centring wipes out a random probe of one pair of two-level columns three times in eight, and a fit
#: whose probes are all wiped out finds no pairs: one time in seven with 2 probes, in 2,500 with 8.
_LEAST_PROBES = 8
#: A residual is rounding when its root mean square is below this many units of the raw response's.
#: Exact fits left 0.2 to 0.9 of one, on bases from an intercept to raw powers up to the fifth.
_ROUNDING = 16.0
#: Named terms that leave a larger share of the response than this at their lowest smoothing do not
#: fit it exactly. An exact fit leaves 1e-8 of it there, more where the penalty outweighs the data.
_NEAR_EXACT = 1e-3


class _Whole:
    """The regression with every pair coefficient."""

    def __init__(self, data: Data, direct: DirectPairs):
        self.data, self.direct = data, direct

    def profile(self, lambdas: NDArray) -> DirectProfile:
        return DirectProfile(self.direct, self.data.smoothing, lambdas, self.data.freedom)

    def distance(self, one: Point, two: Point) -> float:
        gram = self.data.smoothing.gram
        return self.direct.spread(gram, one.named - two.named, one.pairs - two.pairs)


class _NamedOnly:
    """The regression without pairs."""

    def __init__(self, data: Data):
        self.data = data
        self.square = float(data.weights @ data.response**2)
        self._last: ProjectedProfile | None = None

    def profile(self, lambdas: NDArray) -> ProjectedProfile:
        if self._last is None or not np.array_equal(self._last.fixed.lambdas, lambdas):
            fixed, right = self.data.at(lambdas), self.data.right[:, None]
            half = fixed.half(right)
            nothing = np.zeros((0, 0))
            small = Projection(
                whiten=nothing,
                outer=nothing,
                solved=np.zeros((len(right), 0)),
                right=np.zeros((0, 1)),
                plain=fixed.back(half),
                squares=np.maximum(self.square - np.sum(half**2, axis=0), 0.0),
            )
            self._last = ProjectedProfile(small, fixed, self.data.freedom)
        return self._last

    def distance(self, one: Point, two: Point) -> float:
        gap = one.named - two.named
        return max(float(gap @ self.data.smoothing.gram @ gap), 0.0)


def solve_direct(
    data: Data,
    kernel,
    lambdas: NDArray,
    shrinkage: float | None,
    *,
    tolerance: float,
    max_rounds: int,
) -> PairsFit | None:
    """The exact route; ``None`` when the named terms leave nothing for the pairs."""
    direct = DirectPairs(kernel.columns, data.named, data.weights, data.response)
    problem = _Whole(data, direct)
    profile = problem.profile(lambdas)
    if not profile.largest > 0.0:
        return None
    if max_rounds:
        point, converged = Climb(problem).top(lambdas, FINER * tolerance)
    else:
        point = profile.at(best_shrinkage(profile) if shrinkage is None else shrinkage)
        converged = True
    true = None
    if np.isfinite(point.shrinkage):
        fitted = data.named.multiply(point.named[:, None])[:, 0] + direct.fitted(point.pairs)
        # At the solution lam u = Z'W(y - fitted), so the noise over lam gives u its row vector.
        core = data.root * (data.response - fitted) / point.shrinkage
        pairs = kernel.product((data.root * core)[:, None])[:, 0]
        true = true_fit(data, data.smoothing.at(point.lambdas), point.shrinkage, core, pairs)
        # The trace of Z'WZ is more than its norm, and the residual is rounding alone.
        size = np.sqrt(direct.values.sum()) * np.linalg.norm(true.rest)
        true = replace(true, error=data.error_bound(size, point.shrinkage))
    return result(
        data, point, true, route="direct", rounds=min(max_rounds, 1),
        products=0 if true is None else 1, converged=converged,
    )  # fmt: skip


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
    iterative route, 8 or more, more probes give a smaller ``log_shrinkage_error``; ``seed`` fixes them, the
    same seed gives the same fit; ``start`` smoothing values and shrinkage to begin from;
    ``route`` "auto" picks the cheaper by predicted work, "direct" is exact, "krylov" iterative;
    ``tolerance`` share of the fitted values' typical statistical error allowed to the solve and
    to the last change; ``max_rounds`` most times the smoothing is re-estimated, 0 keeps
    ``start`` and only solves. The fit runs on ``kernel.threads`` threads; their number changes
    no bit of it below 2,000 named coefficients, and rounding alone above.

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
    if probes < _LEAST_PROBES and route != "direct":
        raise ValueError(f"NEON: probes must be at least {_LEAST_PROBES}; it is {probes}.")
    if not tolerance > 0.0:
        raise ValueError(f"NEON: tolerance must be above zero; it is {tolerance}.")
    if max_rounds < 0 or (max_rounds == 0 and start is None):
        raise ValueError(
            "NEON: max_rounds must be 1 or more, or 0 to keep the smoothing values and shrinkage "
            f"given as start; it is {max_rounds}, and start is {start}."
        )
    if start is not None:
        start = np.array(start[0], dtype=np.float64, ndmin=1), float(start[1])
        if len(start[0]) != len(penalties) or not np.all((start[0] > 0.0) & np.isfinite(start[0])):
            raise ValueError(
                "NEON: start needs one finite smoothing value above zero for each of the "
                f"{len(penalties)} penalties; it has {start[0]}."
            )
        if not start[1] > 0.0:
            raise ValueError(
                f"NEON: start's shrinkage must be above zero, inf for no pairs; it is {start[1]}."
            )

    values, threads = np.where(used, response, 0.0), Threads(kernel.threads)
    with threads.pool():
        data = _prepare(named, penalties, values, weights, threads)
        lambdas, shrinkage = data.smoothing.unit.copy(), None
        if start is not None:
            lambdas, shrinkage = (value / data.weight_unit for value in start)
            lambdas = data.smoothing.clip(lambdas) if max_rounds else lambdas
        alone = _NamedOnly(data)
        square = float(data.weights @ (values / data.response_unit) ** 2)
        if _fits_exactly(data, alone, square, held=max_rounds == 0):
            return _exact_fit(
                data, lambdas if max_rounds == 0 else data.smoothing.clip(0.0 * lambdas)
            )
        if start is None and max_rounds:
            lambdas = Climb(alone).top(lambdas, _ALONE)[0].lambdas
        fit = None
        if kernel.cells and (max_rounds or shrinkage is None or np.isfinite(shrinkage)):
            shrinkage = None if shrinkage is None or not np.isfinite(shrinkage) else shrinkage
            settings = {"tolerance": tolerance, "max_rounds": max_rounds}
            if route == "auto":
                route = "direct" if direct_is_cheaper(kernel, named.size, used) else "krylov"
            if route == "direct":
                with threads.dense(coordinates(kernel.columns)):
                    fit = solve_direct(data, kernel, lambdas, shrinkage, **settings)
            else:
                fit = solve_space(
                    data, kernel, lambdas, shrinkage, probes=probes, seed=seed, **settings
                )
        if fit is not None:
            return fit
        point, settled = alone.profile(lambdas).at(np.inf), True
        if max_rounds:
            point, settled = Climb(alone).top(lambdas, FINER * tolerance)
        return result(
            data, point, None, route="named only", rounds=min(max_rounds, 1), products=0,
            converged=settled,
        )  # fmt: skip


def _power_of_two(size: float) -> float:
    """The power of two nearest a positive size, one for zero."""
    return float(2.0 ** np.round(np.log2(size))) if size > 0.0 else 1.0


def _prepare(
    named: NamedDesign, penalties, response: NDArray, weights: NDArray, threads: Threads
) -> Data:
    """The weighted regression in its own units, with the unpenalised columns' fit taken off.

    A response with a large mean would otherwise lose digits in every sum of squares. The second
    pass takes off what rounding left of the first, which grows with the columns' collinearity.
    """
    rows = int(np.count_nonzero(weights))
    weight_unit = _power_of_two(float(np.max(weights)))
    response_unit = _power_of_two(float(np.max(np.abs(response))))
    weights, response = weights / weight_unit, response / response_unit
    smoothing = Smoothing(penalties, named.gram(weights), rows)
    shift, rest = np.zeros(named.size), response
    for _ in range(2):
        shift = shift + smoothing.unpenalised_fit(named.gather((weights * rest)[:, None])[:, 0])
        shift_rows = named.multiply(shift[:, None])[:, 0]
        rest = np.where(weights > 0.0, response - shift_rows, 0.0)
    return Data(
        named=named,
        smoothing=smoothing,
        response=rest,
        right=named.gather((weights * rest)[:, None])[:, 0],
        weights=weights,
        root=np.sqrt(weights),
        rows=rows,
        freedom=rows - smoothing.fixed_rank,
        shift=shift,
        shift_rows=shift_rows,
        response_unit=response_unit,
        weight_unit=weight_unit,
        threads=threads,
    )


def _fits_exactly(data: Data, alone: _NamedOnly, square: float, held: bool) -> bool:
    """Whether the named terms leave nothing but rounding to estimate the noise from.

    ``square`` is the sum of squares of the raw response, whose rounding stays in every residual.
    With the smoothing ``held`` the penalised loss is zero only when the unpenalised columns fit the
    response. Otherwise it also falls to zero when all named columns together do, with rows to
    spare: columns that could fit any response show nothing by it, and REML smooths them as usual.
    """
    rounding = (_ROUNDING * _EPS) ** 2 * square
    if data.freedom <= 0 or alone.square <= rounding:
        return True
    if held:
        return False
    with data.threads.dense(data.smoothing.size):
        fixed = data.smoothing.at(data.smoothing.clip(np.zeros(len(data.smoothing.penalties))))
    if alone.square - data.right @ fixed.solve(data.right) > _NEAR_EXACT * alone.square:
        return False
    rest = data.root * data.response
    for _ in range(3):  # each pass takes off what the lowest smoothing left of the one before
        rest = data.eliminate(fixed, rest)
    spare = data.freedom - np.sum(fixed.rank_terms - fixed.traces)
    return bool(rest @ rest <= rounding and spare > 0.5)


def _exact_fit(data: Data, lambdas: NDArray) -> PairsFit:
    """The named terms' fit, with a warning that it leaves no noise to estimate."""
    warnings.warn(
        "NEON: the named terms fit the response exactly, so the noise variance cannot be "
        "estimated: scale is nan, and no pairs were fitted.",
        RuntimeWarning,
        stacklevel=3,
    )
    fixed = data.at(lambdas)
    edf = np.append(fixed.rank_terms - fixed.traces, 0.0)
    nothing = np.zeros((len(edf),) * 2)
    point = Point(
        lambdas=lambdas,
        shrinkage=np.inf,
        scale=np.nan,
        freedom=data.freedom,
        named=fixed.solve(data.right),
        pairs=np.zeros(0),
        edf=edf,
        energy=np.zeros(len(edf)),
        coupling=nothing,
        probe_scores=nothing[:0],
    )
    return result(data, point, None, route="named only", rounds=0, products=0, converged=True)
