"""Cluster-aware fitting, smoothing search and covariance publication for ``SuperGLM``.

``validate_cluster`` checks constructor arguments; ``read_clusters`` and ``refuse_unsupported``
validate labels and model features before any solve; ``settle`` adjusts REML smoothing parameters
so each curve's step reflects its measured noise factor; ``publish_shared_noise`` attaches the
resulting covariances and summary metadata to a fitted model; and ``warn_shared_noise`` emits one
warning when few clusters back the errors. ``SharedNoise`` holds the persisted results, which
``state_ops`` supplies to inference readers.

Not here: per-cluster sums and jackknife covariance (``reml.cluster_noise``), smoothing
uncertainty allowance (``reml.cluster_allowance``), and post-fit
``sandwich_covariance(cluster=...)`` (which leaves the fitted smoothing unchanged).

Method: starting from REML's solution in log-lambda space, each smoothing parameter follows a
generalised Fellner--Schall step (Wood and Fasiolo, *Biometrics* 73, 2017) scaled by its curve's
noise factor:
    lambda <- phi c (lambda tr(S_lambda^- S) - lambda tr(A^-1 S)) / (b' S b).
The fixed-working-weight step evaluated at REML's optimum with all noise factors equal to 1 is
subtracted at every iteration, so unit noise factors reproduce REML's solution. A smoothing
parameter shared with random effect levels lying within a single cluster keeps factor 1, because
clusters cannot judge those levels.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import NDArray

from superglm._lambda_box import LambdaBox
from superglm._parallel import resolve_max_memory
from superglm._warn import warn_caller
from superglm._weight_units import covariance_exponent, solved_weights, solver_dispersion
from superglm.distributions import scale_is_known
from superglm.features.points import finds_points
from superglm.group_matrix import DesignMatrix
from superglm.reml.cluster_allowance import smoothing_allowance
from superglm.reml.cluster_noise import (
    MIN_CLUSTERS,
    Clusters,
    Mode,
    Part,
    has_levels,
    measure,
    noise_factors,
    prior_errors,
)
from superglm.reml.penalty_algebra import (
    build_penalty_context,
    build_penalty_matrix,
    penalty_component_dense_matrix,
    penalty_component_quadratic,
    penalty_logdet,
    resolve_component_lambda,
)
from superglm.solvers.centered_system import _FisherDataReuse, _InitialDataReuse
from superglm.solvers.dispersion import model_weight_semantics
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import (
    centred_warm_start,
    linear_predictor,
    mode_certification_bar,
)
from superglm.terms import check_column_label

# Warn when fewer than FEW_LABELS labels, or FEW_CARRIED equal clusters on a curve, are present.
FEW_LABELS = 20
FEW_CARRIED = 10.0
# Stop when each log smoothing parameter would move under 0.5%, or its curve has under 0.01 df
# left to change in that direction.
_SETTLED, _SETTLED_FREEDOM = 0.005, 0.01
_MOST_STEPS = 100
# Penalised-part df threshold below which a curve is effectively straight.
_STRAIGHT = 0.01


@dataclass(frozen=True)
class SharedNoise:
    """Persisted shared-noise results for a ``cluster=`` fit, in physical covariance units.

    ``factors`` and ``carried`` map each smoothing component to its noise factor and equal-cluster
    count. ``errors`` is the covariance of ``(public intercept, coefficients)`` used for printed
    standard errors and confidence bands; ``tests`` omits the smoothing-estimation allowance and
    feeds curve tests; ``scatter`` is the data-noise part without smoothing penalties (the null
    variance for closed-curve tests). ``clusters`` gives equal clusters per coefficient, and
    ``silent`` marks coefficients for which clusters provide no variance estimate.
    """

    column: Hashable
    horizon: int | None
    labels: int
    factors: dict[str, float]
    carried: dict[str, float]
    errors: NDArray[np.float64]
    tests: NDArray[np.float64]
    scatter: NDArray[np.float64]
    clusters: NDArray[np.float64]
    silent: NDArray[np.bool_]
    steps: int = 0

    def freedom(self, at: NDArray[np.intp] | int) -> float:
        """Return degrees of freedom for coefficients ``at`` of ``(intercept, slopes)``.

        Uses the fewest equal clusters behind any of those coefficients, minus one.
        """
        return max(float(np.min(self.clusters[at], initial=np.inf)) - 1.0, 0.0)

    def unscaled(self, result) -> NDArray[np.float64]:
        """Divide ``errors`` by the fit's dispersion in solver objective units.

        Matches the unscaled inverse format stored by ``state_ops``.
        """
        return _unscaled(self.errors, result)


def _unscaled(covariance: NDArray[np.float64], result) -> NDArray[np.float64]:
    scale, exponent = float(solver_dispersion(result)), int(covariance_exponent(result))
    found = covariance / scale if scale > 0.0 else np.zeros_like(covariance)
    return np.ldexp(found, -exponent) if exponent else found


# ── before a solve ────────────────────────────────────────────────────────────


def validate_cluster(
    cluster: Hashable | None, horizon: int | None
) -> tuple[Hashable | None, int | None]:
    """Validate the ``cluster`` and ``horizon`` constructor arguments."""
    if cluster is not None:
        check_column_label(cluster)
    if horizon is None:
        return cluster, None
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError(
            f"horizon must be an integer >= 1 (number of cluster labels covered by each response), "
            f"got {horizon!r}."
        )
    if cluster is None:
        raise ValueError(
            "horizon requires cluster to be set (for example cluster='date') so consecutive labels "
            "can be ordered."
        )
    return cluster, int(horizon)


def require_cluster_column(frame, column: Hashable) -> None:
    """Raise ``ValueError`` if ``frame`` is missing the ``cluster`` column."""
    if column not in frame.columns:
        raise ValueError(f"X has no column {column!r}, which was named by cluster=.")


def read_clusters(model, X, weights: NDArray[np.float64]) -> Clusters | None:
    """Extract ``Clusters`` from ``X`` for a ``cluster=`` model, or ``None`` if inactive.

    Returns ``None`` when ``cluster`` is unset or during a trial fit inside a power search.
    """
    column = getattr(model, "_cluster", None)
    if column is None or getattr(model, "_in_power_search", False):
        return None
    from superglm._frame import as_eager_frame

    frame = as_eager_frame(X)
    require_cluster_column(frame, column)
    codes, labels = pd.factorize(frame.column_labels(column), sort=True)
    on = np.asarray(weights) > 0.0
    blank = int(np.count_nonzero((codes < 0) & on))
    if blank:
        raise ValueError(
            f"{blank} positive-weight row(s) have a missing label in {column!r} (named by "
            "cluster=); assign each row a label (its own if unrelated to other rows)."
        )
    codes = np.where(on, codes, -1).astype(np.intp)
    if len(np.unique(codes[on])) < 2:
        raise ValueError(
            f"cluster={column!r} requires at least two different labels among positive-weight rows."
        )
    horizon = getattr(model, "_horizon", None) or 1
    if horizon > 1 and not _in_time_order(labels):
        raise ValueError(
            f"horizon= orders the labels of {column!r}, and text values such as {str(labels[0])!r} "
            "do not sort in time; convert the column with pandas.to_datetime or use numeric dates."
        )
    return Clusters(codes, len(labels), horizon)


def _in_time_order(labels) -> bool:
    """Return whether sorted labels are time-ordered (numbers, dates, or ISO 8601 strings)."""
    if not any(isinstance(label, str) for label in labels):
        return True
    try:
        return pd.to_datetime(list(labels), format="ISO8601").is_monotonic_increasing
    except (ValueError, TypeError):
        return False


def held_out_together(model, X):
    """Return cluster labels for ``fit_ncv`` to hold out together, or ``None`` without ``cluster=``.

    Raises ``ValueError`` when ``horizon=`` is set, because adjacent overlapping labels must also
    be excluded explicitly via ``neighbours=`` or ``cv=``.
    """
    column = getattr(model, "_cluster", None)
    if column is None:
        return None
    if getattr(model, "_horizon", None):
        raise ValueError(
            "fit_ncv cannot leave out single labels when horizon= is set, because neighbouring "
            "responses overlap; pass neighbours= or cv= with the required gap, or use fit_reml()."
        )
    from superglm._frame import as_eager_frame

    frame = as_eager_frame(X)
    require_cluster_column(frame, column)
    return frame.column_array(column)


def refuse_unsupported(model, *, selects: bool = False) -> None:
    """Raise ``ValueError`` before solving if ``cluster=`` does not yet support this design.

    Inspects the built design matrix; ``selects`` flags an active selection penalty.
    """
    if selects:
        raise ValueError(
            "cluster= does not yet support a selection penalty; set selection_penalty=None or fit "
            "without cluster=."
        )
    ruled = {
        repr(group.feature_name): None
        for group in model._groups
        if group.monotone_engine is not None or group.constraints is not None
    }
    ruled |= {repr(name): None for name, spec in model._specs.items() if finds_points(spec)}
    if ruled:
        raise ValueError(
            f"cluster= does not yet support shape rules or estimated change points "
            f"({', '.join(ruled)}); remove the rule, or fit without cluster= and call "
            "model.sandwich_covariance(cluster=...)."
        )
    width = 1 + int(model._dm.p)
    needed, held = 8 * 8 * width**2, resolve_max_memory()
    if needed > held:
        raise ValueError(
            f"cluster= stores the full coefficient covariance ({width:,} coefficients need "
            f"{needed / 1e9:.1f} GB, above max_memory={held / 1e9:.1f} GB); increase max_memory "
            "or reduce the number of levels."
        )


# ── a fit at given smoothing ──────────────────────────────────────────────────


@dataclass(frozen=True)
class _Rows:
    """Fixed inputs and reuse caches shared across fixed-smoothing coefficient fits."""

    design: DesignMatrix
    y: NDArray[np.float64]
    weights: NDArray[np.float64]
    offset: NDArray[np.float64] | None
    distribution: Any
    link: Any
    groups: list
    penalties: list
    weight_semantics: str
    bar: float
    pirls_tol: float
    max_pirls_iter: int
    #: Cached data cross-products, reused while working weights are bit-for-bit identical.
    kept: _FisherDataReuse = field(default_factory=_FisherDataReuse)
    begun: _InitialDataReuse = field(default_factory=_InitialDataReuse)
    levels_kept: dict = field(default_factory=dict)

    def fit(self, lambdas: Mapping[str, float], near) -> tuple[Any, Mode]:
        """Fit the penalised mode at ``lambdas`` from ``near`` and return ``(result, Mode)``."""
        cache: dict[str, Any] = {}
        beside = has_levels(self.design)
        solved = fit_irls_direct(
            X=self.design,
            y=self.y,
            weights=self.weights,
            family=self.distribution,
            link=self.link,
            groups=self.groups,
            lambda2=dict(lambdas),
            offset=self.offset,
            reml_penalties=self.penalties,
            beta_init=near.beta,
            intercept_init=float(near.intercept),
            _centred_init=centred_warm_start(near),
            max_iter=self.max_pirls_iter,
            tol=self.pirls_tol,
            convergence="mode_score",
            _mode_bar=self.bar,
            return_xtwx=True,
            cache_out=cache,
            compute_rank_info=False,
            # Beside a random effect Mode builds its own sums; otherwise it uses the solver inverse.
            direct_solve="auto" if beside else "gram",
            separation="record",
            weight_semantics=self.weight_semantics,
            _fisher_data_reuse=self.kept,
            _initial_data_reuse=self.begun,
            # No downstream reader here needs compensated centred-intercept accuracy.
            _compensate_centred_intercept=False,
        )
        return solved[0], self._mode(lambdas, solved[0], None if beside else solved[1], cache)

    def _mode(self, lambdas, result, slopes, cache) -> Mode:
        """Build a ``Mode`` from the solved fit.

        Uses the solver inverse ``slopes``, or solves out the widest random effect when ``None``.
        """
        width = 1 + int(self.design.p)
        penalty = np.zeros((width, width))
        penalty[1:, 1:] = build_penalty_matrix(
            list(self.design.group_matrices),
            self.groups,
            dict(lambdas),
            width - 1,
            reml_penalties=self.penalties,
        )
        score, curvature = _score_and_curvature(self, result)
        phi = 1.0 if scale_is_known(self.distribution) else float(result.phi)
        beta = np.asarray(result.beta, dtype=np.float64)
        if slopes is None:
            return Mode.beside_levels(
                self.design, score, curvature, beta, penalty, phi, self.levels_kept
            )
        inverse, data = np.zeros((2, width, width))
        inverse[0, 0], data[0, 0] = 1.0 / float(cache["sum_W"]), float(cache["sum_W"])
        inverse[1:, 1:], data[1:, 1:] = slopes, cache["centered_XtWX"]
        centre = cache["centre_pair"]
        return Mode.solved(self.design, centre, score, curvature, beta, inverse, data, penalty, phi)


def _score_and_curvature(rows: _Rows, result) -> tuple[NDArray, NDArray]:
    """Compute per-row weighted score and Fisher curvature, zeroing zero-weight rows."""
    from superglm._family_link import working_mean
    from superglm.inference.sandwich import _observed_score_and_curvature
    from superglm.solvers.irls_state import working_eta
    from superglm.solvers.working_rows import fisher_working_weights

    raw = linear_predictor(rows.design, result, rows.offset)
    eta = working_eta(rows.distribution, rows.link, raw, rows.weights)
    mu = np.asarray(working_mean(rows.distribution, rows.link, eta), dtype=np.float64)
    curvature = fisher_working_weights(
        distribution=rows.distribution, link=rows.link, mu=mu, eta=eta, sample_weight=rows.weights
    )
    unit = _observed_score_and_curvature(rows.distribution, rows.link, rows.y, mu, eta)
    if unit is None:
        slope = np.asarray(rows.link.deriv_inverse(eta), dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            each = (rows.y - mu) * slope / np.asarray(rows.distribution.variance(mu))
    else:
        each = unit[0]
    on = (rows.weights > 0.0) & (curvature > 0.0)
    return np.where(on, rows.weights * each, 0.0), np.where(on, curvature, 0.0)


# ── the curves ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Curve:
    """One smoothing component on slice ``at`` of ``(intercept, coefficients)``.

    Holds the unscaled smoothing ``penalty``, all penalty directions (``whole``), and the subset
    of directions spanning multiple clusters (``judged``). ``estimated`` is ``False`` when the
    smoothing parameter was fixed by the caller.
    """

    name: str
    at: slice
    penalty: NDArray[np.float64]
    whole: Part
    judged: Part
    estimated: bool

    @property
    def local(self) -> bool:
        """Return whether any level of this component lies within a single cluster."""
        return len(self.judged.root) < len(self.whole.root)


def _curves(design, penalties: Sequence, inside: NDArray[np.bool_]) -> list[_Curve]:
    """Build ``_Curve`` records; ``inside`` marks columns of single-cluster levels."""
    found = []
    for component in penalties:
        columns = component.group_sl
        at = slice(1 + columns.start, 1 + columns.stop)
        penalty = np.asarray(
            penalty_component_dense_matrix(component, design.group_matrices[component.group_index]),
            dtype=np.float64,
        )
        whole = judged = Part(at, _root(penalty))
        own = inside[at]
        if np.any(own):
            judged = Part(at, _root(np.where(own[:, None] | own, 0.0, penalty)))
        policy = component.lambda_policy
        given = policy is not None and policy.mode == "fixed"
        found.append(_Curve(component.name, at, penalty, whole, judged, not given))
    return found


def _root(penalty: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return square-root factor ``D`` with ``D' D = penalty``, one row per positive direction."""
    diagonal = np.diag(penalty)
    if np.count_nonzero(penalty) == np.count_nonzero(diagonal):
        return np.diag(np.sqrt(np.maximum(diagonal, 0.0)))[diagonal > 0.0]
    values, axes = np.linalg.eigh(0.5 * (penalty + penalty.T))
    seen = values > 1e-10 * max(float(values[-1]), 0.0)
    return (axes[:, seen] * np.sqrt(values[seen])).T


def _inside_columns(design, groups, clusters: Clusters) -> NDArray[np.bool_]:
    """Flag columns of ``(intercept, coefficients)`` whose level lies within a single cluster.

    Applies to random effects and factor smooths. Raises ``ValueError`` for a ``basis="sz"``
    factor smooth with a single-cluster level because its coefficients do not map one-to-one to
    levels.
    """
    from superglm._group_matrix._group_matrix_core import FactorSmoothGroupMatrix
    from superglm.inference._sandwich_prior import GROUPED

    inside = np.zeros(1 + int(design.p), dtype=bool)
    rows = clusters.order
    for group, matrix in zip(groups, design.group_matrices, strict=True):
        if not isinstance(matrix, GROUPED):
            continue
        level, cluster = np.asarray(matrix.codes)[rows], clusters.codes[rows]
        met = level < matrix.n_levels
        first = np.full(matrix.n_levels, -1, dtype=np.intp)
        first[level[met]] = cluster[met]
        apart = np.bincount(level[met], cluster[met] != first[level[met]], matrix.n_levels) > 0
        if isinstance(matrix, FactorSmoothGroupMatrix) and matrix.factor_basis == "sz":
            if not np.all(apart):
                raise ValueError(
                    f"cluster= does not yet support {group.feature_name!r}: a factor smooth with "
                    "basis='sz' requires every level to span more than one cluster; use basis='fs'."
                )
            continue
        inside[1 + group.start : 1 + group.end] = np.repeat(~apart, group.size // matrix.n_levels)
    return inside


# ── the search ────────────────────────────────────────────────────────────────


def settle(
    model,
    best,
    clusters: Clusters,
    *,
    y,
    sample_weight,
    offset_arr,
    penalties: Sequence,
    estimated: set[str],
    pirls_tol: float,
    max_pirls_iter: int,
    reml_tol: float | None,
    profile: dict,
):
    """Adjust ``best`` from REML's smoothing to the smoothing implied by cluster noise factors.

    Records step count and settlement status in ``profile``; if the search does not settle, the
    returned result is marked unconverged.
    """
    rows = _Rows(
        model._dm,
        np.asarray(y, dtype=np.float64),
        np.asarray(sample_weight, dtype=np.float64),
        offset_arr,
        model._distribution,
        model._link,
        model._groups,
        list(best.reml_penalties or penalties),
        model_weight_semantics(model),
        mode_certification_bar(reml_tol),
        pirls_tol,
        max_pirls_iter,
    )
    inside = _inside_columns(rows.design, rows.groups, clusters)
    curves = _curves(rows.design, rows.penalties, inside)
    free = np.array([curve.name in estimated for curve in curves], dtype=bool)
    if not np.any(free):
        return best
    local = np.array([curve.local for curve in curves], dtype=bool)
    judged = [curve.judged for curve in curves]
    weights = np.array([float(best.lambdas[curve.name]) for curve in curves])
    result, mode = rows.fit(best.lambdas, best.pirls_result)
    box = best.lambda_box if isinstance(best.lambda_box, LambdaBox) else LambdaBox()
    most = np.array([_straight(mode, curve, box.ceiling) for curve in curves])
    neutral = np.zeros(len(curves))
    if best.converged:
        own, _ = _step(rows, mode, curves, weights, np.ones(len(curves)), free)
        neutral = np.where(
            (weights < most) & (weights > 2.0 * box.floor), np.clip(own, -1.0, 1.0), 0.0
        )
    start = np.where(free, np.minimum(weights, most), weights)
    if np.any(start != weights):
        weights = start
        result, mode = rows.fit(_named(curves, weights), result)
    at = np.log(weights)
    noise, seen = measure(mode, clusters, judged)[0], at
    search, steps = _Search(np.log(box.floor), np.log(most), free), 0
    while True:
        if at is not seen and np.max(noise.absorbed, initial=0.0) > _MUCH:
            noise, seen = measure(mode, clusters, judged)[0], at
        factor = noise.factor if at is seen else noise_factors(mode, clusters, judged, noise)
        move, room = _step(rows, mode, curves, weights, np.where(local, 1.0, factor), free)
        move = move - neutral
        left = search.left(at, move)
        settled = _little(left, room)
        # Absorbed shares and equal clusters shift slowly: reuse until near the end, then refresh
        # whenever drift since the last measurement could still move a smoothing parameter.
        drift = np.abs(at - seen) * np.maximum(noise.absorbed, 1.0 / (1.0 + noise.clusters))
        if np.max(left) < _NEAR and not _little(drift, room):
            noise, seen = measure(mode, clusters, judged)[0], at
            continue
        if settled or steps == _MOST_STEPS:
            break
        at = search.next(at, move)
        weights = np.where(free, np.exp(at), weights)
        result, mode = rows.fit(_named(curves, weights), result)
        steps += 1
    lambdas = {**best.lambdas, **_named(curves, weights)}
    profile["shared_noise_steps"], profile["shared_noise_settled"] = steps, settled
    return replace(
        best,
        lambdas=lambdas,
        pirls_result=result,
        converged=bool(best.converged) and settled,
        lambda_history=[*(best.lambda_history or ()), dict(lambdas)],
        termination_reason="shared_noise_settled" if settled else "shared_noise_unsettled",
        bound_pressure=(),
        objective=None,
        stop_evidence=None,
    )


# Search nears its end when no log smoothing parameter would move past _NEAR; above _MUCH
# absorbed share, re-measure noise at every step.
_NEAR, _MUCH = 0.5, 0.1


def _little(move: NDArray[np.float64], room: NDArray[np.float64]) -> bool:
    """Return whether the search may stop at log-lambda moves ``move`` and df headroom ``room``.

    Stops when every parameter would move by under 0.5%, or its curve has under 0.01 df left to
    change in that direction (``room`` from ``_step``).
    """
    return bool(np.all((move < _SETTLED) | (room < _SETTLED_FREEDOM)))


class _Search:
    """Secant step controller updating log smoothing parameters from step-rule proposals.

    Tracks each parameter separately: consecutive moves estimate the contraction rate, and where
    a move fails to shrink the step doubles so a nearly flat region does not stall convergence
    toward a straight curve.
    """

    #: Maximum multiplier on a single rule step; near a straight curve each step shrinks slower.
    _LONGEST = 200.0

    def __init__(self, low: float, high: NDArray[np.float64], free: NDArray[np.bool_]) -> None:
        self.low, self.high, self.free = low, high, free
        self.last: tuple[NDArray, NDArray] | None = None
        self.length = np.ones(len(free))

    def left(self, at: NDArray[np.float64], move: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return remaining move magnitude per parameter.

        Fixed parameters and parameters pushed outward against a search box bound return zero.
        """
        held = ((at >= self.high - 1e-9) & (move > 0.0)) | ((at <= self.low + 1e-9) & (move < 0.0))
        return np.where(self.free & ~held, np.abs(move), 0.0)

    def next(self, at: NDArray[np.float64], move: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute the next log smoothing parameters from ``at`` given rule proposal ``move``."""
        if self.last is not None:
            gone, turn = at - self.last[0], move - self.last[1]
            shrinks = gone * turn < 0.0
            secant = np.divide(-gone, turn, out=np.zeros(len(at)), where=shrinks)
            ahead = np.where(shrinks, secant, 2.0 * self.length)
            most = np.minimum(4.0 * self.length, self._LONGEST)
            self.length = np.where(gone != 0.0, np.clip(ahead, 0.1, most), self.length)
        self.last = at, move
        step = np.where(self.free, np.clip(self.length * move, -4.0, 4.0), 0.0)
        return np.clip(at + step, self.low, self.high)


def _named(curves: Sequence[_Curve], weights) -> dict[str, float]:
    return {curve.name: float(weight) for curve, weight in zip(curves, weights, strict=True)}


def _straight(mode: Mode, curve: _Curve, ceiling: float) -> float:
    """Return the smoothing parameter leaving ``_STRAIGHT`` df in the curve's penalised part.

    Evaluated on the curve's own columns alone, which can only overstate df, so the full fit
    never retains more df.
    """
    root = curve.whole.root
    if not len(root):
        return ceiling
    values = np.sort(mode.against_data(curve.at, curve.penalty))[-len(root) :]
    values = values[values > 0.0]
    low, high = -60.0, float(np.log(ceiling))
    for _ in range(60):
        middle = 0.5 * (low + high)
        left = float(np.sum(1.0 / (1.0 + np.exp(middle) * values)))
        low, high = (middle, high) if left > _STRAIGHT else (low, middle)
    return float(np.exp(high))


def _step(rows, mode, curves, weights, factor, free) -> tuple[NDArray, NDArray]:
    """Compute clamped log-lambda moves (within +-4) and df headroom ``room`` in that direction.

    Scales each REML Fellner--Schall step by its noise factor. ``room`` is the df left to the
    penalised part when smoothing increases and the df taken by the penalty when smoothing
    decreases, so a nearly straight curve that should bend does not count as settled merely
    because its steps are small. Downward moves are zeroed once taken df falls below ``_STRAIGHT``.
    """
    ranks = penalty_logdet(_named(curves, weights), rows.penalties).gradient
    move, room = np.zeros(len(curves)), np.zeros(len(curves))
    for j, (curve, component) in enumerate(zip(curves, rows.penalties, strict=True)):
        if not free[j]:
            continue
        taken = weights[j] * mode.taken(curve.at, curve.penalty)
        rest = max(float(ranks[curve.name]) - taken, 1e-12)
        size = penalty_component_quadratic(
            component,
            mode.beta[component.group_sl],
            rows.design.group_matrices[component.group_index],
        )
        wanted = mode.phi * factor[j] * rest / max(float(size), 1e-300)
        move[j] = np.clip(np.log(wanted / weights[j]), -4.0, 4.0)
        room[j] = max(rest if move[j] > 0.0 else taken, 0.0)
        if move[j] < 0.0 and taken < _STRAIGHT:
            move[j] = 0.0
    return move, room


# ── what a finished fit keeps ─────────────────────────────────────────────────


def publish_shared_noise(model, clusters: Clusters | None, y: NDArray[np.float64]) -> None:
    """Attach cluster-adjusted covariances and summary metadata to a fitted ``model``.

    Call after public coefficients are set and before row state is released. No-op without
    clusters or on score-only / rank-discarded fits.
    """
    if (
        clusters is None
        or getattr(model, "_scored_only", False)
        or getattr(model, "_discard_rank_info", False)
    ):
        return
    from superglm.model.fit_state import fitted_lambda2
    from superglm.model.reml_setup import collect_reml_groups

    solver = model._solver_pirls_result()
    matrices = list(model._dm.group_matrices)
    penalties = getattr(model, "_reml_penalties", None)
    if penalties is None:
        groups: Any = collect_reml_groups(model._groups, matrices)
        penalties = build_penalty_context(matrices, groups)[0]
    given = fitted_lambda2(model)
    lambdas = {part.name: _weight_of(given, part) for part in penalties}
    rows = _Rows(
        model._dm,
        np.asarray(y, dtype=np.float64),
        np.asarray(solved_weights(model._fit_weights, solver), dtype=np.float64),
        model._fit_offset,
        model._distribution,
        model._link,
        model._groups,
        list(penalties),
        model_weight_semantics(model),
        mode_certification_bar(None),
        1e-10,
        model._max_iter,
    )
    _, mode = rows.fit(lambdas, solver)
    model._shared_noise = _shared_noise(model, rows, mode, clusters, lambdas)
    for name in ("_coef_covariance", "_fit_inference_info"):
        model.__dict__.pop(name, None)
    model._summary_cache = None


def _weight_of(given, component) -> float:
    """Resolve a component's smoothing parameter from a scalar or a component/term mapping."""
    if isinstance(given, Mapping) and component.name in given:
        return float(given[component.name])
    suffix = component.name.removeprefix(f"{component.group_name}:")
    return resolve_component_lambda(
        dict(given) if isinstance(given, Mapping) else given, component.group_name, suffix
    )


def _shared_noise(model, rows: _Rows, mode: Mode, clusters: Clusters, lambdas) -> SharedNoise:
    """Compute measured noise factors, equal clusters and covariances at the published fit."""
    from superglm.model.reml_finalize import variance_component_scale
    from superglm.model.state_ops import _public_intercept_shift

    width = 1 + len(mode.beta)
    inside = _inside_columns(rows.design, rows.groups, clusters)
    curves = _curves(rows.design, rows.penalties, inside)
    smoothed = np.zeros(width, dtype=bool)
    for curve in curves:
        smoothed[curve.at] = True
    plain = np.flatnonzero(~smoothed)
    parts = [curve.judged for curve in curves]
    parts += [Part(slice(at, at + 1), np.ones((1, 1))) for at in plain]
    noise, spread = measure(mode, clusters, parts, leave_out=True)
    assert spread is not None
    count = len(curves)
    if clusters.run > 1:
        # Overlapping runs cannot be left out individually; restore the absorbed share per part.
        back = np.ones(width)
        for part, absorbed in zip(parts, noise.absorbed, strict=True):
            back[part.at] = np.maximum(back[part.at], 1.0 / np.sqrt(1.0 - absorbed))
        spread = spread * np.outer(back, back)
    weights = [lambdas[curve.name] for curve in curves]
    # Prior variance is phi * c / lambda where lambda was selected with c, else phi / lambda.
    searched = getattr(model, "_reml_result", None) is not None
    dispersions = np.empty(count)
    for j, (curve, component) in enumerate(zip(curves, rows.penalties, strict=True)):
        own = 1.0 if mode.phi == 1.0 else float(variance_component_scale(model, component).phi)
        moved = searched and curve.estimated and not curve.local
        dispersions[j] = own * (noise.factor[j] if moved else 1.0)
    # Single-cluster levels take no prior term here: cluster deletion already reflects their spread.
    scales = np.array(weights) * dispersions
    prior = prior_errors(mode, [curve.judged for curve in curves], scales)
    centre = mode.middle
    tests = _uncentred(spread + prior, centre)
    tests = _with_inside_levels(mode, tests, inside, centre)
    errors = tests
    if searched:
        errors = tests + _uncentred(
            smoothing_allowance(
                mode,
                [curve.whole for curve in curves],
                weights,
                dispersions,
                # Terms with single-cluster levels keep fixed smoothing; cluster noise covers them.
                [curve.estimated and not curve.local for curve in curves],
            ),
            centre,
        )
    shift = _public_intercept_shift(model, rows.groups, width - 1)
    carried = np.full(width, np.inf)
    carried[plain] = noise.clusters[count:]
    # Collinear columns and held levels have no variance of their own; defer to the fit's mask.
    shown = np.ones(width, dtype=bool)
    shown[mode.others] = np.diag(mode.inverse) > 0.0
    silent = (carried < MIN_CLUSTERS) & shown
    silent[plain] |= noise.lost[count:]
    for curve, equal in zip(curves, noise.clusters[:count], strict=True):
        carried[curve.at] = np.minimum(carried[curve.at], equal)
        if len(curve.judged.root) and equal < MIN_CLUSTERS:
            silent[curve.at] = ~inside[curve.at]
    names = [curve.name for curve in curves]
    return SharedNoise(
        column=model._cluster,
        horizon=model._horizon,
        labels=int(np.count_nonzero(np.diff(clusters.start))),
        factors=dict(zip(names, noise.factor[:count].tolist(), strict=True)),
        carried=dict(zip(names, noise.clusters[:count].tolist(), strict=True)),
        errors=_frozen(_uncentred(errors, -shift)),
        tests=_frozen(_uncentred(tests, -shift)),
        scatter=_frozen(_uncentred(spread, centre - shift)),
        clusters=carried,
        silent=silent,
        steps=int((getattr(model, "_reml_profile", None) or {}).get("shared_noise_steps", 0)),
    )


def _uncentred(covariance: NDArray[np.float64], centre: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform covariance of ``(a, b)`` into covariance of ``(a - centre' b, b)``."""
    moved = np.array(covariance)
    moved[0] -= centre @ covariance[1:]
    moved[:, 0] -= moved[:, 1:] @ centre
    return 0.5 * (moved + moved.T)


def _frozen(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    covariance.setflags(write=False)
    return covariance


def _with_inside_levels(mode: Mode, covariance, inside, centre) -> NDArray[np.float64]:
    """Replace single-cluster level variances in raw ``(intercept, slopes)`` covariance.

    Cluster deletion drops all rows of a single-cluster level, leaving no cluster estimate.
    Its conditional variance is ``phi (H_uu + S_uu)^-1`` plus propagation ``M Cov(a) M'`` from
    the remaining coefficients, where ``M = -(H_uu + S_uu)^-1 H_ua`` in raw coordinates.
    """
    if not np.any(inside):
        return covariance
    data, penalty, _ = mode.dense()
    whole = data + penalty
    whole[0, 1:] += whole[0, 0] * centre
    whole[1:] += np.outer(centre, whole[0])
    own, rest = np.flatnonzero(inside), np.flatnonzero(~inside)
    solve = np.linalg.inv(whole[np.ix_(own, own)])
    moves = -solve @ whole[np.ix_(own, rest)]
    found = np.empty_like(covariance)
    about = covariance[np.ix_(rest, rest)]
    across = moves @ about
    found[np.ix_(rest, rest)] = about
    found[np.ix_(own, rest)] = across
    found[np.ix_(rest, own)] = across.T
    found[np.ix_(own, own)] = across @ moves.T + mode.phi * solve
    return found


def warn_shared_noise(model) -> None:
    """Emit a single warning if few clusters back the errors or some coefficients lack errors."""
    shared = getattr(model, "_shared_noise", None)
    if shared is None or getattr(model, "_suppress_convergence_warning", False):
        return
    said = []
    # Overlapping responses reduce the number of non-overlapping stretches by horizon.
    spans = shared.labels // (shared.horizon or 1)
    if spans < FEW_LABELS:
        covers = f" ({spans} stretches of {shared.horizon})" if (shared.horizon or 1) > 1 else ""
        said.append(f"only {shared.labels} distinct labels{covers}")
    thin = [
        f"{name!r} ({equal:.1f})"
        for name, equal in shared.carried.items()
        if 0.0 < equal < FEW_CARRIED
    ]
    if thin and spans >= FEW_LABELS:
        said.append(f"few equal clusters on {', '.join(thin)}")
    blank = int(np.count_nonzero(shared.silent))
    if blank:
        said.append(
            f"{blank} coefficient(s) depend on fewer than two clusters and have no standard error"
        )
    if said:
        warn_caller(
            f"cluster={shared.column!r}: {'; '.join(said)}. "
            "Confidence bands and p-values may be unreliable."
        )
