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
#: Tolerance for the initial named-only REML fit supplying the starting smoothing values.
_ALONE = 0.03
#: Minimum probes on the iterative route: centring zeroes a 2x2 pair's Rademacher probe with
#: probability 3/8, so all probes vanish with probability ~1/7 at 2 probes vs ~1/2,500 at 8.
_LEAST_PROBES = 8
#: Multiplier of machine epsilon for classifying a residual RMS as rounding noise relative to the
#: raw response norm (exact fits across simple to degree-5 polynomial bases left 0.1-0.9 of eps).
_ROUNDING = 16.0
#: Residual energy share at lowest smoothing above which named terms cannot fit the response exactly.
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
    """Fit named terms beside all pairs of coded columns, choosing smoothing values and shrinkage by REML.

    Fits ``y = X b + Z u + e`` with quadratic smoothing penalties ``penalties`` on the named terms
    ``named`` and one shared shrinkage on the pairs represented by ``kernel`` (whose ``columns``
    are also read on the direct route). ``response`` has one entry per row and is ignored where
    ``weights`` is zero. ``weights`` are non-negative precision weights (default ones; noise
    variance is ``scale / weight``), and only positive-weight rows enter the fit.

    ``route`` selects ``"direct"`` (forms and diagonalises ``Z' W Z`` for exact REML traces),
    ``"krylov"`` (iterative pair space using ``probes >= 8`` Rademacher probes seeded by ``seed``;
    more probes reduce ``log_shrinkage_error``), or ``"auto"`` (picks the faster predicted route).
    ``start`` supplies initial ``(lambdas, shrinkage)`` (use ``inf`` for no pairs); smoothing
    values are clipped to the search range when ``max_rounds > 0`` and held unclipped when
    ``max_rounds == 0``. ``tolerance`` caps ``solve_error`` and the final step change as a share
    of the fitted values' typical statistical error. ``max_rounds`` limits outer smoothing updates
    (``0`` requires ``start`` and solves at fixed parameters). Execution uses ``kernel.threads``
    threads with bit-identical results across thread counts.

    Emits ``RuntimeWarning`` when the named terms fit the response exactly (zero residual up to
    rounding), returning ``scale=nan`` and fitting no pairs.
    """
    if route not in ("auto", "direct", "krylov"):
        raise ValueError(
            f'route must be "auto", "direct" or "krylov"; got {route!r}. '
            "Pass one of those three route names."
        )
    response = np.asarray(response, dtype=np.float64)
    weights = np.ones(len(response)) if weights is None else np.asarray(weights, dtype=np.float64)
    if response.ndim != 1 or weights.shape != response.shape or kernel.n != len(response):
        raise ValueError(
            "response and weights must supply one value for each row of the pair columns "
            f"({kernel.n} rows); got response shape {response.shape} and weights shape "
            f"{weights.shape}."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or not np.any(weights > 0.0):
        raise ValueError("weights must be finite, non-negative and positive on at least one row.")
    used = weights > 0.0
    if not np.all(np.isfinite(response[used])):
        raise ValueError("response must be finite on every row with positive weight.")
    if probes < _LEAST_PROBES and route != "direct":
        raise ValueError(
            f"probes must be at least {_LEAST_PROBES} on the iterative route; got {probes}. "
            'Increase probes or pass route="direct".'
        )
    if not tolerance > 0.0:
        raise ValueError(f"tolerance must be greater than zero; got {tolerance}.")
    if max_rounds < 0 or (max_rounds == 0 and start is None):
        raise ValueError(
            "max_rounds must be at least 1, or 0 together with start to hold smoothing values "
            f"and shrinkage fixed; got max_rounds={max_rounds} and start={start}."
        )
    if start is not None:
        start = np.array(start[0], dtype=np.float64, ndmin=1), float(start[1])
        if len(start[0]) != len(penalties) or not np.all((start[0] > 0.0) & np.isfinite(start[0])):
            raise ValueError(
                "start must provide one finite positive smoothing value for each of the "
                f"{len(penalties)} penalties; got {start[0]}."
            )
        if not start[1] > 0.0:
            raise ValueError(
                f"start's shrinkage must be greater than zero (use inf for no pairs); got {start[1]}."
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
    """Scale the regression by powers of two and project out the unpenalised columns.

    Removing the unpenalised fit prevents cancellation when the response has a large mean; the
    second pass removes rounding error left by collinear unpenalised columns on the first.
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
    """Return whether the named terms leave only rounding noise, preventing scale estimation.

    ``square`` is the raw weighted response norm squared. When smoothing is ``held``, only an
    exact unpenalised fit qualifies; otherwise an exact fit across all named columns with spare
    degrees of freedom also triggers (saturated named columns are smoothed normally by REML).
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
    for _ in range(3):  # each pass removes what lowest smoothing left in range(X)
        rest = data.eliminate(fixed, rest)
    spare = data.freedom - np.sum(fixed.rank_terms - fixed.traces)
    return bool(rest @ rest <= rounding and spare > 0.5)


def _exact_fit(data: Data, alone: Stored, lambdas: NDArray) -> PairsFit:
    """Return the named-only fit and warn that zero residual prevents noise estimation."""
    warnings.warn(
        "The named terms fit the response exactly, so the noise variance cannot be estimated; "
        "returning scale=nan with no pairs fitted.",
        RuntimeWarning,
        stacklevel=3,
    )
    point = replace(alone.profile(lambdas).at(np.inf), scale=np.nan)
    return result(data, point, None, route="named only", rounds=0, products=0, converged=True)
