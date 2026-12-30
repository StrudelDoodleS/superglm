"""Window jets of declared severity laws, for truncated and censored rows.

:func:`declared_window_jets` gives ``log P(lower < Y <= upper)`` and its
packed derivatives to order 4 from a generated module's log survival, log CDF
and log density kernels: from ``log F`` where asked and whenever the lower end
is the support's start, otherwise from the upper tail by reflection.

A two-ended window with ``log(upper/lower) * rate <= NARROW_WINDOW`` uses
:func:`quadrature_window_jets` on ``s = log y`` (nodes
``lower + lower expm1(fraction w)``), where ``rate >= max(1, sqrt(|l''|), |l'|)``
for ``l(s) = log f_s`` holds the three-point rule's error to about
``5e-7 NARROW_WINDOW^6`` (Abramowitz and Stegun 25.4.30).

:func:`gamma_window_jets` is ``GammaLS``'s window: ``l' = a (1 - r)`` and
higher derivatives ``-a r``, ``r = y/m``. Tail points with shape above
:data:`UNIFORM_SHAPE` (``1e4``, the incomplete-gamma engine's tested
envelope) inside Temme's uniform domain use the ``*_uniform`` laws, whose cost
does not grow with shape (``kernels/_gg_uniform_tail.py``).

:func:`gamma_cdf` and :func:`gamma_quantile` are ``GammaLS``'s distribution
function and its inverse, read from the same expansion at large shape.
"""

from __future__ import annotations

from collections.abc import Callable
from math import comb
from types import ModuleType

import numpy as np
import numpy.random
import scipy.linalg
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy import special

from superglm._parallel import on_pool_thread, pool_workers, section_threads
from superglm.distributional.kernels._common import PARALLEL_MIN_ROWS, blocked_rows, whole_rows
from superglm.distributional.kernels._curvature_direction import compose_derivatives
from superglm.distributional.kernels._declared import (
    box_cox_normal,
    box_cox_t,
    gamma,
    gamma_log,
    generalized_pareto,
    law_jets,
    log_logistic,
    lomax,
    normal,
    student_t,
)
from superglm.distributional.kernels._gg_log_tail import gg_log_tail_jets
from superglm.distributional.kernels._gg_uniform_tail import gg_uniform_domain
from superglm.distributional.kernels._response_tails import (
    NARROW_WINDOW,
    Jet,
    log_window_jets,
    quadrature_window_jets,
)
from superglm.distributional.kernels.gamma import small_gamma_log_inverse
from superglm.distributional.kernels.generalized_gamma import (
    LARGE_GAMMA_SHAPE,
    location_rows,
    location_third_fourth,
    log_tail_cdf,
    mean_exists,
    mean_location_map,
    series_e1,
    standard_quantile,
)

_HALF_LOG_TWO_PI = 0.5 * np.log(2.0 * np.pi)
_LOG_TWO = np.log(2.0)
_TINY = np.finfo(np.float64).tiny

UNIFORM_SHAPE = 1e4
_MAX_SHARED_WINDOWS = 16


def _tail_jets(module, law, order, points, theta, columns, uniform):
    """``law``'s jets at ``points``; the entries ``uniform`` flags read ``<law>_uniform``."""
    flagged = (
        np.zeros(len(points), dtype=bool) if uniform is None else uniform(points, theta, columns)
    )
    if not flagged.any():
        return law_jets(module, law, order, points, theta, columns)[0]
    jets = (np.empty(len(points)),) + tuple(
        np.empty((len(points), comb(theta.shape[1] + level - 1, level)))
        for level in range(1, order + 1)
    )
    routed = np.flatnonzero(flagged)
    sub, valid = law_jets(
        module,
        f"{law}_uniform",
        order,
        points[routed],
        theta[routed],
        tuple(c[routed] for c in columns),
    )
    for target, source in zip(jets, sub, strict=True):
        target[routed] = source
    # A point the kernel's own domain test rejects is read by the engine.
    flagged[routed[~valid]] = False
    rest = np.flatnonzero(~flagged)
    if len(rest):
        sub, _ = law_jets(
            module, law, order, points[rest], theta[rest], tuple(c[rest] for c in columns)
        )
        for target, source in zip(jets, sub, strict=True):
            target[rest] = source
    return jets


def tail_window_jets(
    lower: NDArray,
    upper: NDArray,
    n_parameters: int,
    *,
    order: int,
    from_lower: NDArray,
    tail_jets: Callable[[str, NDArray, NDArray], Jet],
    support_start: float = 0.0,
) -> Jet:
    """``log P(lower < Y <= upper)`` and its packed jet from the two ends' log tails.

    ``lower`` at or below ``support_start`` is the support's start and
    ``upper = inf`` an open end, not both on one row.  A window open below is
    read from the lower tail, one open above from the upper tail, and a
    two-ended one from the lower tail where ``from_lower``.
    ``tail_jets(law, points, rows)`` is the ``"logcdf"`` or ``"logsf"`` jet at
    ``points`` under those rows' laws.
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    n_rows = len(lo)
    open_below = ~(lo > support_start)
    open_above = ~(hi < np.inf)
    lower_tail = open_below | (np.asarray(from_lower, dtype=bool) & ~open_above)
    near_point = np.where(lower_tail, hi, lo)
    far_point = np.where(lower_tail, lo, hi)
    far_present = np.where(lower_tail, ~open_below, ~open_above)
    one_sided = not far_present.any()
    laws = [("logcdf", np.flatnonzero(lower_tail)), ("logsf", np.flatnonzero(~lower_tail))]
    if one_sided and n_rows and len(laws[1][1]) in (0, n_rows):
        # Every row is one tail under one law: the window is that tail's jet.
        law, rows = laws[0] if len(laws[1][1]) == 0 else laws[1]
        return tuple(tail_jets(law, near_point, rows)[: order + 1])

    widths = [comb(n_parameters + level - 1, level) for level in range(1, order + 1)]
    near = [np.zeros(n_rows), *(np.zeros((n_rows, width)) for width in widths)]
    far = None if one_sided else [np.full(n_rows, -np.inf), *(np.zeros_like(a) for a in near[1:])]
    for law, near_rows in laws:
        far_rows = near_rows[far_present[near_rows]]
        rows = np.concatenate((near_rows, far_rows))
        if len(rows) == 0:
            continue
        points = np.concatenate((near_point[near_rows], far_point[far_rows]))
        jets = tail_jets(law, points, rows)
        split = len(near_rows)
        for level, values in enumerate(jets[: order + 1]):
            near[level][near_rows] = values[:split]
            if far is not None:
                far[level][far_rows] = values[split:]
    if far is None:
        return tuple(near)
    return log_window_jets(tuple(near), tuple(far), order=order)


def split_window_jets(
    lower: NDArray,
    upper: NDArray,
    n_parameters: int,
    *,
    order: int,
    whole: NDArray,
    narrow: NDArray,
    from_lower: NDArray,
    tail_jets: Callable[[str, NDArray, NDArray], Jet],
    log_density_jets: Callable[[NDArray, NDArray], Jet],
    own: tuple[NDArray, Callable[[NDArray], Jet]] | None = None,
) -> tuple[Jet, NDArray[np.bool_]]:
    """Return ``log P(lower < Y <= upper)`` and its packed jet on the real line, plus a finite-derivative mask.

    Routes ``narrow`` rows through Gauss-Legendre density quadrature, sets ``whole`` rows to 0,
    evaluates remaining rows via :func:`tail_window_jets`, and dispatches optional ``own``
    ``(mask, reader)`` rows to a family-supplied handler.
    """
    apart = np.zeros(len(lower), dtype=bool) if own is None else own[0]

    def tails(rows: NDArray) -> Jet:
        return tail_window_jets(
            lower[rows],
            upper[rows],
            n_parameters,
            order=order,
            from_lower=from_lower[rows],
            tail_jets=lambda name, points, at: tail_jets(name, points, rows[at]),
            support_start=-np.inf,
        )

    def inside(rows: NDArray) -> Jet:
        lo, hi = lower[rows], upper[rows]
        return quadrature_window_jets(
            0.5 * (hi - lo),
            lambda fraction: log_density_jets(lo + fraction * (hi - lo), rows),
            order=order,
        )

    result = tuple(
        np.zeros((len(lower), comb(n_parameters + level - 1, level)) if level else len(lower))
        for level in range(order + 1)
    )
    groups = [(tails, ~whole & ~narrow & ~apart), (inside, narrow & ~apart)]
    for read, group in groups if own is None else [*groups, own[::-1]]:
        if len(rows := np.flatnonzero(group)):
            for target, source in zip(result, read(rows), strict=True):
                target[rows] = source
    finite = np.ones(len(lower), dtype=bool)
    for channel in result[1:]:
        finite &= whole_rows(np.isfinite(channel))
    return result, finite


def _integrated(result: Jet, rows: NDArray, half_width: NDArray, node_jets, order: int) -> Jet:
    """``result`` with ``rows`` replaced by the narrow-window quadrature of ``node_jets``."""
    quadrature = quadrature_window_jets(half_width, node_jets, order=order)
    for target, source in zip(result, quadrature, strict=True):
        target[rows] = source
    return result


def window_jets(
    lower: NDArray,
    upper: NDArray,
    n_parameters: int,
    *,
    order: int,
    from_lower: NDArray,
    rate: NDArray,
    tail_jets: Callable[[str, NDArray, NDArray], Jet],
    log_density_jets: Callable[[NDArray, NDArray], Jet],
) -> Jet:
    """:func:`tail_window_jets` on positive support, narrow windows integrated on ``log y``.

    ``log_density_jets(y, rows)`` is the jet of the density of ``log Y`` at
    ``y`` under those rows' laws.
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    result = tail_window_jets(
        lo, hi, n_parameters, order=order, from_lower=from_lower, tail_jets=tail_jets
    )
    two_ended = np.flatnonzero((lo > 0.0) & (hi < np.inf))
    if len(two_ended) == 0:
        return result
    with np.errstate(over="ignore", invalid="ignore"):
        relative = (hi[two_ended] - lo[two_ended]) / lo[two_ended]
        width = np.where(
            relative <= 1.0,
            np.log1p(np.minimum(relative, 1.0)),
            np.log(hi[two_ended]) - np.log(lo[two_ended]),
        )
        narrow = width * np.asarray(rate, dtype=np.float64)[two_ended] <= NARROW_WINDOW
    rows, width = two_ended[narrow], width[narrow]
    if len(rows) == 0:
        return result
    start = lo[rows]

    def node_jets(fraction: float) -> Jet:
        return log_density_jets(start + start * np.expm1(fraction * width), rows)

    return _integrated(result, rows, 0.5 * width, node_jets, order)


def declared_window_jets(
    module: ModuleType,
    lower: NDArray,
    upper: NDArray,
    parameters: NDArray,
    data: tuple[NDArray, ...],
    *,
    order: int,
    from_lower: NDArray,
    rate: NDArray,
    uniform=None,
) -> Jet:
    """:func:`window_jets` under a generated module's law, in its own coordinates.

    ``parameters`` are ``(n, K)`` in the module's coordinates and ``data`` its
    per-row data columns.  ``uniform``, given, maps ``(points, parameters,
    data)`` to the tail points read from the module's ``<law>_uniform`` laws.
    """
    theta = np.asarray(parameters, dtype=np.float64)
    columns = tuple(np.asarray(column, dtype=np.float64) for column in data)

    def tail_jets(law: str, points: NDArray, rows: NDArray) -> Jet:
        row_data = tuple(c[rows] for c in columns)
        return _tail_jets(module, law, order, points, theta[rows], row_data, uniform)

    def log_density_jets(y: NDArray, rows: NDArray) -> Jet:
        row_data = tuple(np.ascontiguousarray(c[rows]) for c in columns)
        jets, _ = law_jets(module, "density", order, y, theta[rows], row_data)
        carrier = np.empty(len(rows))
        module.carrier(y, *row_data, np.ones(len(rows)), carrier)
        return (jets[0] + carrier + np.log(y), *jets[1:])

    return window_jets(
        lower,
        upper,
        theta.shape[1],
        order=order,
        from_lower=from_lower,
        rate=rate,
        tail_jets=tail_jets,
        log_density_jets=log_density_jets,
    )


@njit(cache=True, inline="always", nogil=True)
def _same_window(lower, upper, theta, weight, left, right):
    """Compare uint64 views of the inputs, including the signs of zeros."""
    if lower[left] != lower[right] or upper[left] != upper[right]:
        return False
    for column in range(theta.shape[1]):
        if theta[left, column] != theta[right, column]:
            return False
    return weight is None or weight[left] == weight[right]


@njit(cache=True, nogil=True)
def _shared_window_rows(lower, upper, theta, weight):
    """Return the representative count, row indices and inverse map for one window batch.

    A uniform batch needs no indices. Count zero means use the original batch,
    either because nothing repeats or because the number of classes exceeds the cap.
    """
    n = len(lower)
    first_distinct = 1
    while first_distinct < n and _same_window(lower, upper, theta, weight, 0, first_distinct):
        first_distinct += 1
    if first_distinct == n:
        return 1, None, None

    rows = np.empty(_MAX_SHARED_WINDOWS, dtype=np.intp)
    rows[0] = 0
    count = 1
    # An all-distinct batch hits the cap before allocating a full inverse map.
    inverse = np.empty(min(n, _MAX_SHARED_WINDOWS), dtype=np.intp)
    for row in range(first_distinct, n):
        for group in range(count):
            if _same_window(lower, upper, theta, weight, rows[group], row):
                break
        else:
            if count == _MAX_SHARED_WINDOWS:
                return 0, None, None
            group = count
            rows[group] = row
            count += 1
        if row >= len(inverse):
            full = np.empty(n, dtype=np.intp)
            # An element loop: a slice copy compiles Numba's shape-mismatch message, seconds
            # of a cold start.
            for k in range(first_distinct, row):
                full[k] = inverse[k]
            inverse = full
        inverse[row] = group
    if count == n:
        return 0, None, None
    inverse[:first_distinct] = 0
    return count, rows[:count], inverse


def _evaluate_shared_windows(
    evaluate: Callable[..., Jet],
    lower: NDArray,
    upper: NDArray,
    parameters: NDArray,
    *,
    weight: NDArray | None = None,
    block_rows: int | None = None,
    **options,
) -> Jet:
    """Evaluate one law and derivative order with reuse local to this call.

    With ``block_rows``, the windows left to evaluate after reuse run in row blocks on the
    worker pool (``blocked_rows``); each row's window is its own, so its bits do not change.
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    theta = np.asarray(parameters, dtype=np.float64)
    data = () if weight is None else (np.asarray(weight, dtype=np.float64),)

    def run(pick) -> Jet:
        if block_rows is None:
            return evaluate(lo[pick], hi[pick], theta[pick], *(c[pick] for c in data), **options)
        n_pick = len(lo) if isinstance(pick, slice) and pick == slice(None) else len(lo[pick])
        order = int(options.get("order", 0))
        # Conservative workspace per block (near + far + combined jets + indices + quadrature).
        item_bytes = block_rows * 8 * (16 + 14 * order)
        blocks = -(-n_pick // block_rows) if n_pick else 0
        if (
            n_pick < PARALLEL_MIN_ROWS
            or on_pool_thread()
            or min(pool_workers(blocks, item_bytes), section_threads()) <= 1
        ):
            return evaluate(lo[pick], hi[pick], theta[pick], *(c[pick] for c in data), **options)
        at = np.arange(len(lo))[pick]
        parts: dict[int, Jet] = {}

        def block(start: int, stop: int) -> None:
            rows = at[start:stop]
            parts[start] = evaluate(
                lo[rows], hi[rows], theta[rows], *(c[rows] for c in data), **options
            )

        blocked_rows(block, len(at), block_rows, item_bytes=item_bytes, long_items=True)
        ordered = [parts[start] for start in sorted(parts)]
        if len(ordered) == 1:
            return ordered[0]
        return tuple(
            None if jet is None else np.concatenate([part[k] for part in ordered])
            for k, jet in enumerate(ordered[0])
        )

    if len(lo) > 1:
        count, rows, inverse = _shared_window_rows(
            lo.view(np.uint64),
            hi.view(np.uint64),
            theta.view(np.uint64),
            data[0].view(np.uint64) if data else None,
        )
        if count == 1:
            jets = evaluate(lo[:1], hi[:1], theta[:1], *(c[:1] for c in data), **options)
            return tuple(np.repeat(jet, len(lo), axis=0) for jet in jets)
        if count > 1:
            return tuple(jet[inverse] for jet in run(rows))
    return run(slice(None))


def gamma_window_jets(
    lower: NDArray,
    upper: NDArray,
    parameters: NDArray,
    weight: NDArray,
    *,
    order: int,
    coordinates: str = "natural",
    block_rows: int | None = None,
) -> Jet:
    """``GammaLS``'s window jets: shape ``weight/cv^2``, mean ``mean``.

    ``parameters`` are ``(mean, cv)``, or ``(log mean, log cv)`` with
    ``coordinates="log"``, the predictor scale of its log links. ``block_rows`` runs the
    windows left after reuse in row blocks of that size on the worker pool.
    """
    return _evaluate_shared_windows(
        _gamma_window_jets,
        lower,
        upper,
        parameters,
        weight=weight,
        block_rows=block_rows,
        order=order,
        coordinates=coordinates,
    )


def _gamma_window_jets(
    lower: NDArray, upper: NDArray, theta: NDArray, weight: NDArray, *, order: int, coordinates: str
) -> Jet:
    natural = np.exp(theta) if coordinates == "log" else theta
    mean, cv = natural[:, 0], natural[:, 1]
    lo, hi = np.maximum(lower, 0.0), upper
    with np.errstate(over="ignore", invalid="ignore"):
        shape = weight / (cv * cv)
        r_lower, r_upper = lo / mean, hi / mean
        rate = np.maximum(
            np.maximum(1.0, np.sqrt(shape * r_upper)),
            shape * np.maximum(np.abs(1.0 - r_lower), np.abs(1.0 - r_upper)),
        )
        from_lower = lo + hi < 2.0 * mean
    log_coordinates = coordinates == "log"

    def uniform(points, row_theta, columns):
        row_mean = np.exp(row_theta[:, 0]) if log_coordinates else row_theta[:, 0]
        row_cv = np.exp(row_theta[:, 1]) if log_coordinates else row_theta[:, 1]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            routed = columns[0] / (row_cv * row_cv) > UNIFORM_SHAPE
            if routed.any():
                rows = np.flatnonzero(routed)
                q = row_cv[rows] / np.sqrt(columns[0][rows])
                # The kernels' centred log(y/mean), so the route sees their w.
                y, mean = points[rows], row_mean[rows]
                near = (0.5 * mean <= y) & (y <= 2.0 * mean)
                log_ratio = np.where(near, np.log1p((y - mean) / mean), np.log(y) - np.log(mean))
                routed[rows] = gg_uniform_domain(log_ratio / q, q)
        return routed

    return declared_window_jets(
        gamma_log if log_coordinates else gamma,
        lower,
        upper,
        theta,
        (weight,),
        order=order,
        from_lower=from_lower,
        rate=rate,
        uniform=uniform,
    )


def _scale_exponent(mean: NDArray, *formed: NDArray) -> NDArray[np.int64]:
    """``e`` with ``mean 2^-e`` in ``[1/2, 1)`` where a ``formed`` intermediate overflows, else 0.

    ``GammaLS``'s scale ``mean cv^2 / weight``, and the point's ``weight y``, can pass the
    float64 maximum while the law's quantiles and the ratio ``y / scale`` do not; scaling
    ``mean`` and ``y`` by the same power of two is exact.
    """
    overflow = ~np.logical_and.reduce([np.isfinite(value) for value in formed])
    return np.where(overflow, np.frexp(mean)[1], 0)


def gamma_cdf(y: NDArray, parameters: NDArray, weight: NDArray) -> NDArray[np.float64]:
    """``GammaLS``'s ``P(Y <= y)`` at ``y > 0``: shape ``weight/cv^2``, mean ``mean``.

    Above :data:`LARGE_GAMMA_SHAPE` the law is read as the generalised gamma it
    is, ``log(Y/mean) = Q W`` with ``sigma = Q = cv/sqrt(weight)``, from that
    law's log tail.  Where ``weight y`` or ``mean cv^2`` overflows, ``y`` and ``mean`` are
    both scaled by ``2^-e`` (:func:`_scale_exponent`).  Where the point
    ``weight y/(mean cv^2)``, or a factor rounded on the way, lies below the smallest normal
    float64, it keeps too few bits, or is 0; those rows read the generated lower tail, which
    keeps the point's log.
    """
    mean, cv = parameters[:, 0], parameters[:, 1]
    cv2 = cv * cv
    with np.errstate(divide="ignore", over="ignore"):
        shape = weight / cv2
    large = shape > LARGE_GAMMA_SHAPE
    rest = ~large
    out = np.empty_like(shape)
    with np.errstate(over="ignore"):
        exponent = _scale_exponent(mean[rest], weight[rest] * y[rest], mean[rest] * cv2[rest])
        weighted_y = weight[rest] * np.ldexp(y[rest], -exponent)
        scaled_mean = np.ldexp(mean[rest], -exponent) * cv2[rest]
        x = weighted_y / scaled_mean
    out[rest] = special.gammainc(shape[rest], x)
    # A product by one rounds nothing.
    rounded = np.minimum(x, scaled_mean)
    rounded = np.where(weight[rest] == 1.0, rounded, np.minimum(rounded, weighted_y))
    subnormal = np.flatnonzero(rest)[rounded < _TINY]
    if len(subnormal):
        jets, _ = law_jets(
            gamma, "logcdf", 0, y[subnormal], parameters[subnormal], (weight[subnormal],)
        )
        out[subnormal] = np.exp(jets[0])
    q = cv[large] / np.sqrt(weight[large])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out[large] = log_tail_cdf(np.log1p((y[large] - mean[large]) / mean[large]) / q, q)
    return out


def gamma_quantile(p: NDArray, parameters: NDArray, weight: NDArray) -> NDArray[np.float64]:
    """``GammaLS``'s ``p``-quantile: the generalized gamma's of ``sigma = Q = cv / sqrt(weight)``.

    From ``Q = 2`` it inverts the incomplete gamma, and a standardised root below the smallest
    normal float64 is read from its leading term (:func:`small_gamma_log_inverse`).  Where the
    scale ``mean cv^2 / weight`` overflows, it is formed on the mean scaled by ``2^-e`` and the
    quantile scaled back (:func:`_scale_exponent`).
    """
    mean, cv = parameters[:, 0], parameters[:, 1]
    cv2 = cv * cv
    out = np.empty_like(mean)
    with np.errstate(divide="ignore", over="ignore"):
        shape = weight / cv2
        q = cv / np.sqrt(weight)
        large = shape > 0.25
        # e^(Q w) can lie below float64's normals where the quantile does not, its root cannot.
        root = np.exp(0.5 * (q[large] * standard_quantile(p[large], q[large])))
        out[large] = mean[large] * root * root
        rows = np.flatnonzero(~large)
        if rows.size:
            exponent = _scale_exponent(mean[rows], mean[rows] * cv2[rows] / weight[rows])
            scale = np.ldexp(mean[rows], -exponent) * cv2[rows] / weight[rows]
            out[rows] = np.ldexp(scale * special.gammaincinv(shape[rows], p[rows]), exponent)
            small, log_root = small_gamma_log_inverse(shape[rows], np.log(p[rows]))
            log_scale = np.log(scale[small]) + exponent[small] * _LOG_TWO
            out[rows[small]] = np.exp(log_scale + log_root)
    return out


def normal_window_jets(
    lower: NDArray,
    upper: NDArray,
    location: NDArray,
    scale: NDArray,
    root: NDArray,
    *,
    order: int,
    width: NDArray | None = None,
) -> Jet:
    """``log P(lower < X <= upper)`` for ``X ~ N(location, (scale/root)^2)``, in ``(location, scale)``.

    ``lower`` may be ``-inf`` or ``upper`` ``+inf``, not both. Tails are taken
    at the residual ``c - location`` (translation invariance cancels a common
    offset). A two-ended window reads the lower tail when its midpoint is below
    the location; one whose standardised width times ``max(1, |midpoint|)`` is
    at most :data:`NARROW_WINDOW` uses quadrature. ``width`` overrides
    ``upper - lower`` when known more accurately.
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    mu = np.asarray(location, dtype=np.float64)
    sigma = np.asarray(scale, dtype=np.float64)
    k = np.asarray(root, dtype=np.float64)
    inverse = 1.0 / sigma
    with np.errstate(invalid="ignore", over="ignore"):
        z_lo = (lo - mu) * k * inverse
        z_hi = (hi - mu) * k * inverse
        from_lower = z_lo + z_hi < 0.0

    def law(name: str, residual: NDArray, rows: NDArray) -> Jet:
        theta = np.column_stack((np.zeros(len(rows)), sigma[rows]))
        return law_jets(normal, name, order, residual, theta, (k[rows],))[0]

    def tail_jets(name: str, points: NDArray, rows: NDArray) -> Jet:
        jets = law(name, points - mu[rows], rows)
        # Where Phi rounds to one the tail is flat in float64 and its
        # derivatives are zero, though the point's own derivatives may overflow.
        flat = jets[1][:, 0] == 0.0 if order >= 1 else ()
        for level in jets[1:]:
            level[flat] = 0.0
        return jets

    result = tail_window_jets(
        lo,
        hi,
        2,
        order=order,
        from_lower=from_lower,
        tail_jets=tail_jets,
        support_start=-np.inf,
    )
    two_ended = np.flatnonzero(np.isfinite(z_lo) & np.isfinite(z_hi))
    if len(two_ended) == 0:
        return result
    span = (hi - lo if width is None else np.asarray(width, dtype=np.float64))[two_ended]
    with np.errstate(invalid="ignore", over="ignore"):
        extent = span * (k * inverse)[two_ended]
        reach = extent * np.maximum(1.0, 0.5 * np.abs(z_lo + z_hi)[two_ended])
    narrow = reach <= NARROW_WINDOW
    rows, span, extent = two_ended[narrow], span[narrow], extent[narrow]
    if len(rows) == 0:
        return result
    start, spread = z_lo[rows], sigma[rows] / k[rows]
    carrier = np.empty(len(rows))
    normal.carrier(np.zeros(len(rows)), np.ascontiguousarray(k[rows]), np.ones(len(rows)), carrier)
    carrier -= _HALF_LOG_TWO_PI

    def node_jets(fraction: float) -> Jet:
        jets = law("density", (start + fraction * extent) * spread, rows)
        return (jets[0] + carrier, *jets[1:])

    return _integrated(result, rows, 0.5 * span, node_jets, order)


def log_normal_window_jets(
    lower: NDArray,
    upper: NDArray,
    parameters: NDArray,
    *,
    order: int,
    mean_form: bool,
) -> Jet:
    """``LogNormalLS``'s window jets: the normal window on ``log y``.

    ``parameters`` are ``(mu, sigma)``, or ``(m, sigma)`` with ``mean_form``
    (``mu = log m - sigma^2/2`` to order two; higher orders via
    :func:`normal_predictor_jets`). A lower end ``<= 0`` is the support's
    start. The log width is ``log1p`` of the relative width where
    ``log(upper) - log(lower)`` would cancel.
    """
    if mean_form and order > 2:
        raise ValueError(
            "mean-form window jets are formed to order two; compose higher orders "
            "from the location form with normal_predictor_jets"
        )
    theta = np.asarray(parameters, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    sigma = theta[:, 1]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_lower = np.log(np.maximum(lo, 0.0))
        log_upper = np.log(hi)
        relative = (hi - lo) / lo
        width = np.where(
            relative <= 1.0, np.log1p(np.minimum(relative, 1.0)), log_upper - log_lower
        )
        mu = np.log(theta[:, 0]) - 0.5 * sigma * sigma if mean_form else theta[:, 0]
    location = normal_window_jets(
        log_lower, log_upper, mu, sigma, np.ones(len(mu)), order=order, width=width
    )
    if not mean_form or order == 0:
        return location
    # mu_m = 1/m, mu_s = -sigma, mu_mm = -1/m^2, mu_ss = -1, mu_ms = 0.
    inverse = 1.0 / theta[:, 0]
    l_mu, l_sigma = location[1][:, 0], location[1][:, 1]
    score = np.column_stack((l_mu * inverse, l_sigma - sigma * l_mu))
    if order == 1:
        return location[0], score
    h_mm, h_ms, h_ss = location[2][:, 0], location[2][:, 1], location[2][:, 2]
    hessian = np.column_stack(
        (
            (h_mm - l_mu) * inverse * inverse,
            (h_ms - sigma * h_mm) * inverse,
            h_ss - 2.0 * sigma * h_ms + sigma * sigma * h_mm - l_mu,
        )
    )
    return location[0], score, hessian


def normal_predictor_jets(
    jets: Jet, scale: NDArray, increment: NDArray, *, mean_form: bool = False
) -> Jet:
    """``(mu, sigma)`` jets to the predictors ``(a, b)``, ``sigma = floor + kappa``, ``kappa = e^b``.

    ``mu = a``, or ``mu = a - sigma^2/2`` in the log-normal mean form (``a =
    log m``).  Every derivative of ``sigma`` in ``b`` is ``kappa`` and ``d^j
    mu/d b^j = -((2^(j-1) - 1) kappa^2 + sigma kappa)``, sums of positive
    terms, so the inner map rounds each factor once.
    """
    sigma = np.asarray(scale, dtype=np.float64)
    kappa = np.asarray(increment, dtype=np.float64)
    order = len(jets) - 1
    inner: dict = {level: {(1, (1,) * level): kappa} for level in range(1, order + 1)}
    inner.setdefault(1, {})[(0, (0,))] = 1.0
    if mean_form:
        for level in range(1, order + 1):
            inner[level][(0, (1,) * level)] = -(
                (2 ** (level - 1) - 1) * kappa * kappa + sigma * kappa
            )
    outer = dict(enumerate(jets[1:], start=1))
    return (jets[0], *(compose_derivatives(outer, inner, level, 2) for level in outer))


def gpd_window_jets(
    lower: NDArray,
    upper: NDArray,
    scale: NDArray,
    shape: NDArray,
    *,
    order: int,
) -> Jet:
    """``log(S(lower) - S(upper))`` of ``GeneralizedParetoLSS``'s law, in ``(scale, shape)``.

    ``lower <= 0`` is the support's start and ``upper = +inf`` open. Both ends
    use ``logsf``, which never rounds to one at the far end on ``y >= 0``. A
    window at most :data:`NARROW_WINDOW` of the scale ``(psi + xi y)/(1 + |xi|)``
    wide at its steeper end uses quadrature in ``y``.
    """
    lo = np.maximum(np.asarray(lower, dtype=np.float64), 0.0)
    hi = np.asarray(upper, dtype=np.float64)
    psi = np.asarray(scale, dtype=np.float64)
    xi = np.asarray(shape, dtype=np.float64)
    theta = np.column_stack((psi, xi))

    def tail_jets(name: str, points: NDArray, rows: NDArray) -> Jet:
        return law_jets(generalized_pareto, name, order, points, theta[rows])[0]

    result = tail_window_jets(
        lo,
        hi,
        2,
        order=order,
        from_lower=np.zeros(len(lo), dtype=bool),
        tail_jets=tail_jets,
        support_start=-np.inf,
    )
    span = hi - lo
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        support = psi + xi * lo
        reach = span * (1.0 + xi) / support
    # The density kernel marks a shape outside ``[0, 1]`` as the array route's, so such a window
    # reads its tails.
    inside = (xi >= 0.0) & (xi <= 1.0)
    rows = np.flatnonzero(inside & (support > 0.0) & (reach <= NARROW_WINDOW))
    if len(rows) == 0:
        return result

    def node_jets(fraction: float) -> Jet:
        points = lo[rows] + fraction * span[rows]
        return law_jets(generalized_pareto, "density", order, points, theta[rows])[0]

    return _integrated(result, rows, 0.5 * span[rows], node_jets, order)


def _through_w(jets: Jet, w: NDArray, sigma: NDArray, order: int) -> Jet:
    """``(w, Q)`` jets to ``(mu, sigma, Q)`` through ``w = (log y - mu)/sigma``.

    ``d^b w/d sigma^b = (-1)^b b! w/sigma^b`` and ``d^(1+b) w/(d mu d sigma^b) =
    (-1)^(b+1) b!/sigma^(b+1)``; every other derivative of ``w`` is zero.
    """
    inner: dict = {1: {(1, (2,)): 1.0}}
    factorial = 1.0
    for b in range(order + 1):
        sign = -1.0 if b % 2 else 1.0
        if b >= 1:
            factorial *= b
            inner.setdefault(b, {})[(0, (1,) * b)] = sign * factorial * w / sigma**b
        if b + 1 <= order:
            inner.setdefault(b + 1, {})[(0, (0,) + (1,) * b)] = -sign * factorial / sigma ** (b + 1)
    outer = dict(enumerate(jets[1 : order + 1], start=1))
    return (
        jets[0],
        *(compose_derivatives(outer, inner, level, 3, components=2) for level in outer),
    )


def gg_window_jets(
    lower: NDArray,
    upper: NDArray,
    parameters: NDArray,
    *,
    order: int,
    mean_form: bool,
) -> Jet:
    """``GeneralizedGammaLSS``'s window jets in ``(mean | mu, sigma, Q)``.

    Tails are :func:`gg_log_tail_jets` at ``w = (log y - mu)/sigma``; a
    two-ended window reads the lower tail when its midpoint lies below
    ``w = -Q/3`` (the first-order median of ``W``). On ``s = log y``,
    ``l' = -expm1(Q w)/(Q sigma)`` and ``l^(k) = -Q^(k-2) e^(Q w)/sigma^k``, so
    the narrow-window ``rate`` is ``max(1, |l'|, max(|Q|, e^(Q w/2))/sigma)``
    at an end. The mean form composes through ``mu = log m - log C(sigma, Q)``;
    rows without a mean are NaN.
    """
    return _evaluate_shared_windows(
        _gg_window_jets, lower, upper, parameters, order=order, mean_form=mean_form
    )


def _gg_window_jets(
    lower: NDArray, upper: NDArray, theta: NDArray, *, order: int, mean_form: bool
) -> Jet:
    n_rows = len(theta)
    sigma, q = theta[:, 1], theta[:, 2]
    rows = np.flatnonzero(mean_exists(sigma, q)) if mean_form else np.arange(n_rows)
    result: list[NDArray] = [np.full(n_rows, np.nan)]
    result += [np.full((n_rows, (k + 1) * (k + 2) // 2), np.nan) for k in range(1, order + 1)]
    if len(rows) == 0:
        return tuple(result)
    sigma, q = sigma[rows], q[rows]
    if mean_form:
        mu, mean_inner, _ = mean_location_map(theta[rows, 0], sigma, q, max(order, 1))
    else:
        mu = theta[rows, 0]
    lo, hi = lower[rows], upper[rows]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        w_lo = (np.log(lo) - mu) / sigma
        w_hi = (np.log(hi) - mu) / sigma
        ends = np.column_stack((w_lo, w_hi))
        slope = np.abs(ends * series_e1(q[:, None] * ends))
        curvature = np.exp(0.5 * np.max(q[:, None] * ends, axis=1))
        steepest = np.maximum(np.max(slope, axis=1), np.maximum(np.abs(q), curvature))
        rate = np.maximum(1.0, steepest / sigma)

    def tail_jets(law: str, points: NDArray, at: NDArray) -> Jet:
        w = (np.log(points) - mu[at]) / sigma[at]
        jets = gg_log_tail_jets(w, q[at], upper=law == "logsf", order=order)
        return _through_w(jets, w, sigma[at], order)

    def log_density_jets(y: NDArray, at: NDArray) -> Jet:
        unit = np.ones(len(at))
        args = (y, mu[at], sigma[at], q[at], unit)
        rows_2 = location_rows(*args, derivative_order=min(order, 2))
        jets = [rows_2.optimizing_log_likelihood - _HALF_LOG_TWO_PI, rows_2.score]
        jets = [*jets, rows_2.hessian_packed][: order + 1]
        if order >= 3:
            jets += list(location_third_fourth(*args))[: order - 2]
        return tuple(jets)

    location = window_jets(
        lo,
        hi,
        3,
        order=order,
        from_lower=0.5 * (w_lo + w_hi) < -q / 3.0,
        rate=rate,
        tail_jets=tail_jets,
        log_density_jets=log_density_jets,
    )
    if mean_form:
        outer = dict(enumerate(location[1:], start=1))
        location = (
            location[0],
            *(compose_derivatives(outer, mean_inner, level, 3) for level in outer),
        )
    for target, source in zip(result, location, strict=True):
        target[rows] = source
    return tuple(result)


def _warmup_declared_bounds(*parts: str) -> None:
    """Compile the window kernels a bounded fit of a declared-bounds family calls.

    ``GammaLS``: orders 0-2 in ``(mean, cv)`` and 3-4 in ``(log mean, log cv)``
    on both tails, the narrow window and the carrier. The other declared
    families: each kernel once (order is a run-time argument) on both tail
    routes and a narrow window. ``parts`` (``"gamma"``, ``"generalized_gamma"``,
    ``"others"``; default all, in that order) lets ``warmup()`` compile them in
    separate processes.
    """
    lower = np.array([1.0, 0.0, 1.0])
    upper = np.array([np.inf, 1.0, 1.0 + 1e-6])
    weight = np.ones(3)
    ones = np.ones(3)
    parts = parts or ("gamma", "generalized_gamma", "others")
    if "gamma" in parts:
        for order in (0, 1, 2):
            gamma_window_jets(lower, upper, np.ones((3, 2)), weight, order=order)
        for order in (3, 4):
            gamma_window_jets(
                lower, upper, np.zeros((3, 2)), weight, order=order, coordinates="log"
            )
    if "generalized_gamma" in parts:
        # GeneralizedGammaLSS: one row kernel for every order, on both tail routes.
        # A positive first column is a valid mean and a valid location.
        theta = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, -0.5]])
        for mean_form in (False, True):
            gg_window_jets(lower, upper, theta, order=4, mean_form=mean_form)
    if "others" in parts:
        normal_window_jets(
            np.array([-np.inf, 1.0, 0.0]),
            np.array([0.0, np.inf, 1e-6]),
            np.zeros(3),
            ones,
            ones,
            order=4,
        )
        gpd_window_jets(lower, upper, ones, np.array([0.0, 0.5, 0.2]), order=4)
        for module in (lomax, log_logistic):
            declared_window_jets(
                module,
                lower,
                upper,
                np.ones((3, 2)),
                (),
                order=4,
                from_lower=np.zeros(3, bool),
                rate=np.full(3, 12.0),
            )
        # StudentTLSS: warm up both log tails, which kernels/student_t.py combines into windows.
        for law in ("logsf", "logcdf"):
            law_jets(student_t, law, 4, ones, np.ones((3, 3)), (ones,))
        # Warm BoxCoxTLSS log-truncation and log-tail kernels for both forms.
        for module, width in ((box_cox_t, 4), (box_cox_normal, 3)):
            for law in ("kept", "logsf", "logcdf"):
                law_jets(module, law, 4, ones, np.ones((3, width)))


__all__ = [
    "declared_window_jets",
    "gamma_cdf",
    "gamma_quantile",
    "gamma_window_jets",
    "gg_window_jets",
    "gpd_window_jets",
    "log_normal_window_jets",
    "normal_predictor_jets",
    "normal_window_jets",
    "tail_window_jets",
    "window_jets",
]
