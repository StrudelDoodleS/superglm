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
from superglm.all_pairs.direct import direct_is_cheaper, solve_direct
from superglm.all_pairs.iterative import solve_space
from superglm.all_pairs.krylov import SmallSpace
from superglm.all_pairs.named import NamedDesign, Penalty, Smoothing
from superglm.all_pairs.passes import Threads
from superglm.all_pairs.projected import Stored
from superglm.all_pairs.regression import FINER, Data, PairsFit, result

__all__ = ["NamedDesign", "PairsFit", "Penalty", "fit_pairs"]

_EPS = float(np.finfo(np.float64).eps)
#: The named terms' smoothing on their own, which the pairs start from, settles to this share of the
#: statistical error. On the tables of ``climb`` 0.3 saved a factorisation at most, 0.003 took up to 8
#: more, and all three took the same kernel calls.
_ALONE = 0.03
#: NEON: centring wipes out a random probe of one pair of two-level columns three times in eight, and a
#: fit whose probes are all wiped out finds no pairs: one time in seven with 2 probes, in 2,500 with 8.
_LEAST_PROBES = 8
#: NEON: a residual is rounding when its root mean square is below this many units of the raw response's.
#: Exact fits left 0.1 to 0.9 of one, on bases from an intercept to raw powers up to the fifth.
_ROUNDING = 16.0
#: NEON: named terms that leave a larger share of the response than this at their lowest smoothing do not
#: fit it exactly. An exact fit leaves 1e-8 of it there, more where the penalty outweighs the data.
_NEAR_EXACT = 1e-3


def _alone(data: Data) -> Stored:
    """The regression without pairs, as ``climb`` steps in it."""
    square = np.array([data.weights @ data.response**2])
    space = SmallSpace(data.smoothing.gram, data.right[:, None], square)
    return Stored(data, space)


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
    iterative route, 8 or more, more probes give a smaller ``log_shrinkage_error``; ``seed`` fixes
    them, the same seed gives the same fit; ``start`` smoothing values and shrinkage (inf for no
    pairs) to begin from, moved into the range that is searched; ``route`` "auto" picks the cheaper
    by predicted work, "direct" is exact, "krylov" iterative; ``tolerance`` share of the fitted
    values' typical statistical error allowed to the solve and to the last change; ``max_rounds``
    most times the smoothing is re-estimated, 0 keeps ``start`` as it is and only solves. The fit
    runs on ``kernel.threads`` threads; their number changes no bit of it.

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
        lambdas, shrinkage = data.smoothing.unit.copy(), np.inf
        if start is not None:
            lambdas, shrinkage = start[0] / data.weight_unit, start[1] / data.weight_unit
            lambdas = data.smoothing.clip(lambdas) if max_rounds else lambdas
        alone, held = _alone(data), max_rounds == 0
        square = float(data.weights @ (values / data.response_unit) ** 2)
        if _fits_exactly(data, alone, square, held):
            return _exact_fit(data, alone, lambdas if held else data.smoothing.lowest)
        if start is None:
            lambdas = Climb(alone).top(lambdas, _ALONE)[0].lambdas
        fit = None
        if kernel.cells and not (held and np.isinf(shrinkage)):
            settings = {"tolerance": tolerance, "max_rounds": max_rounds}
            if route == "auto":
                route = "direct" if direct_is_cheaper(kernel, named.size, used) else "krylov"
            if route == "direct":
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

    A response with a large mean would otherwise lose digits in every sum of squares. NEON: the
    second pass takes off what rounding left of the first, which grows with the columns' collinearity.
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


def _fits_exactly(data: Data, alone: Stored, square: float, held: bool) -> bool:
    """NEON: whether the named terms leave nothing but rounding to estimate the noise from.

    ``square`` is the sum of squares of the raw response, whose rounding stays in every residual.
    With the smoothing ``held`` the penalised loss is zero only when the unpenalised columns fit the
    response. Otherwise it also falls to zero when all named columns together do, with rows to
    spare: columns that could fit any response show nothing by it, and REML smooths them as usual.
    """
    rounding, whole = (_ROUNDING * _EPS) ** 2 * square, alone.space.target_squares[0]
    if data.freedom <= 0 or whole <= rounding:
        return True
    if held or not data.smoothing.penalties:
        return False
    fixed = alone.profile(data.smoothing.lowest).fixed
    if alone.squares[0] > _NEAR_EXACT * whole:
        return False
    rest = data.root * data.response
    for _ in range(3):  # NEON: each takes off what the lowest smoothing left of the last
        rest = data.eliminate(fixed, rest)
    spare = data.freedom - np.sum(fixed.rank_terms - fixed.traces)
    return bool(rest @ rest <= rounding and spare > 0.5)


def _exact_fit(data: Data, alone: Stored, lambdas: NDArray) -> PairsFit:
    """NEON: the named terms' fit, with a warning that it leaves no noise to estimate."""
    warnings.warn(
        "NEON: the named terms fit the response exactly, so the noise variance cannot be "
        "estimated: scale is nan, and no pairs were fitted.",
        RuntimeWarning,
        stacklevel=3,
    )
    point = replace(alone.profile(lambdas).at(np.inf), scale=np.nan)
    return result(data, point, None, route="named only", rounds=0, products=0, converged=True)
