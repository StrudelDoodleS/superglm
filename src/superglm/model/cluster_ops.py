"""Pre-fit checks and post-fit publication for ``cluster=`` models in ``SuperGLM``.

``validate_cluster`` checks the constructor arguments; ``read_clusters`` reads the labels,
``held_out_together`` supplies the groups for ``fit_ncv`` and ``refuse_unsupported`` rejects
unsupported designs before any solve. After a fit, ``publish_shared_noise`` computes and
attaches ``SharedNoise``, and ``warn_shared_noise`` emits one warning when few clusters carry a
curve or a coefficient rests on one cluster.

Not here: the smoothing search (``model.cluster_search``), the object readers ask
(``model.shared_noise``), the fitted mode and row sums (``reml.cluster_mode``), cluster sums and
leave-one-cluster-out covariances (``reml.cluster_noise``), errors of levels within one cluster
(``reml.cluster_inside``), the smoothing uncertainty allowance (``reml.cluster_allowance``), and
post-fit ``sandwich_covariance(cluster=...)``, which leaves the fitted smoothing unchanged.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory
from superglm._warn import warn_caller
from superglm._weight_units import solved_weights
from superglm.features.categorical import Categorical
from superglm.features.constraint import declared_rules
from superglm.features.interaction import CategoricalInteraction
from superglm.features.missing import BLOCK as BLANK
from superglm.features.points import finds_points
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    FactorSmoothGroupMatrix,
    RandomEffectGroupMatrix,
)
from superglm.model.cluster_search import (
    TOLD,
    Rows,
    bends_told,
    curves_of,
    inside_columns,
    whole_factors,
)
from superglm.model.shared_noise import (
    MeanFreedom,
    SettledAlone,
    SharedNoise,
    Shares,
    Slope,
    freedom_of,
    level_rows,
)
from superglm.reml.cluster_allowance import smoothing_allowance
from superglm.reml.cluster_inside import MixedTerm, inside_errors
from superglm.reml.cluster_mode import Mode, Part
from superglm.reml.cluster_noise import (
    Clusters,
    LeftOut,
    Noise,
    measure,
    prior_errors,
    shares,
)
from superglm.reml.penalty_algebra import build_penalty_context, resolve_component_lambda
from superglm.solvers.dispersion import model_weight_semantics
from superglm.solvers.mode_score import mode_certification_bar
from superglm.terms import check_column_label

# Equal clusters behind a curve below which its shape can swing wildly between clusters. On
# simulated curves of a column with one value per cluster (6 to 60 clusters, equal and uneven),
# the average error exceeded the noise itself in 31% of fits at 3 equal clusters or fewer, 1% to
# 10% at 3 to 10 and at most 0.4% above, while the 95% confidence band held the truth in 95% to
# 97% throughout.
FEW_CARRIED = 10.0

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
    codes, labels = read_labels(frame, column, np.asarray(weights) > 0.0)
    if len(labels) < 2:
        raise ValueError(
            f"cluster={column!r} requires at least two different labels among positive-weight rows."
        )
    horizon = getattr(model, "_horizon", None) or 1
    if horizon > 1:
        require_time_order(column, labels, "horizon=")
    return Clusters(codes, len(labels), horizon)


def read_labels(
    frame, column: Hashable, on: NDArray[np.bool_], named: str = "cluster="
) -> tuple[NDArray[np.intp], pd.Index]:
    """Factorise ``column`` on rows ``on`` into sorted label codes (``-1`` outside ``on``).

    Raises ``ValueError`` if any row in ``on`` has a missing label. Labels on rows outside ``on``
    are ignored and do not enter the sorted label sequence or pad runs.
    """
    found, labels = pd.factorize(frame.column_labels(column)[on], sort=True)
    blank = int(np.count_nonzero(found < 0))
    if blank:
        raise ValueError(
            f"{blank} positive-weight row(s) have a missing label in {column!r} (named by "
            f"{named}); assign each row a label (its own if unrelated to other rows)."
        )
    codes = np.full(len(on), -1, dtype=np.intp)
    codes[on] = found
    return codes, pd.Index(labels)


def require_time_order(column: Hashable, labels, asked: str) -> None:
    """Raise ``ValueError`` if ``labels`` contains text that does not sort in chronological order.

    ``asked`` names the caller argument (such as ``"horizon="`` or ``"last="``) requiring order.
    """
    if not _in_time_order(labels):
        raise ValueError(
            f"{asked} orders the labels of {column!r}, and text values such as {str(labels[0])!r} "
            "do not sort in time or two values name the same time. Convert the column with "
            "pandas.to_datetime or use numeric dates."
        )


def _in_time_order(labels) -> bool:
    """Return whether sorted labels are strictly time-ordered (numbers, dates or ISO 8601 text).

    Distinct strings that parse to the same instant (such as ``2025-01-03`` and
    ``2025-01-03T00:00``) return ``False``. Strings with UTC offsets are compared as instants,
    so timestamps from one time zone remain valid across a clock change.
    """
    if not any(isinstance(label, str) for label in labels):
        return True
    try:
        times = pd.to_datetime(list(labels), format="ISO8601", utc=True)
    except (ValueError, TypeError):
        return False
    return times.is_monotonic_increasing and times.is_unique


def held_out_together(model, X, groups):
    """Return the labels ``fit_ncv`` holds out together: ``groups`` if given, else the clusters.

    Raises ``ValueError`` when ``horizon > 1``, because adjacent overlapping labels must be
    excluded explicitly via ``neighbours=`` or ``cv=`` even when ``groups`` is supplied.
    """
    column = getattr(model, "_cluster", None)
    if (getattr(model, "_horizon", None) or 1) > 1:
        raise ValueError(
            "fit_ncv cannot leave out single labels when horizon= is set, because neighbouring "
            "responses overlap; pass neighbours= or cv= with the required gap, or use fit_reml()."
        )
    if groups is not None or column is None:
        return groups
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
    ruled |= {
        repr(name): None
        for name, spec in model._specs.items()
        if finds_points(spec) or declared_rules(spec)
    }
    if ruled:
        raise ValueError(
            f"cluster= does not yet support fit-time or post-fit shape rules or estimated change "
            f"points ({', '.join(ruled)}); remove the rule, or fit without cluster= and call "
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
    rows = Rows(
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
    model._shared_noise = None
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


@dataclass(frozen=True)
class _Finished:
    """Published fit at smoothing parameters ``weights``, with measured cluster noise and jackknife.

    ``inside`` flags columns of levels lying within one cluster, and ``bends`` the curves whose
    penalised part carries data information beside the other columns (``bends_told``). ``noise``
    covers ``curves``, then the unpenalised ``plain`` columns; a factor level with per-level
    numeric slopes is measured at the numeric training average where it is reported. ``marks``
    names the groups whose columns indicate levels (``marks_levels``); on squeezed rows
    (``SuperGLM.update``), it also includes single columns with at most two real values.
    """

    rows: Rows
    mode: Mode
    clusters: Clusters
    curves: list
    weights: NDArray[np.float64]
    bends: NDArray[np.bool_]
    inside: NDArray[np.bool_]
    plain: NDArray[np.intp]
    noise: Noise
    left_out: LeftOut
    marks: frozenset[str]

    @classmethod
    def measured(cls, model, rows: Rows, mode: Mode, clusters: Clusters, lambdas) -> _Finished:
        """Measure cluster noise and leave-one-cluster-out covariance at ``mode``.

        Curves whose penalised part carries no data information are measured across their column
        block (``_unbent``) rather than their penalty directions, avoiding rounding noise.
        """
        inside = inside_columns(rows.design, rows.groups, clusters)
        curves = curves_of(rows.design, rows.penalties, inside)
        weights = np.array([lambdas[curve.name] for curve in curves])
        bends = bends_told(rows, mode, curves, weights)
        parts, smoothed = [], np.zeros(len(inside), dtype=bool)
        for curve, bent in zip(curves, bends, strict=True):
            smoothed[curve.at] = True
            parts.append(curve.judged if bent else _unbent(mode, curve.at))
        plain, beside = np.flatnonzero(~smoothed), _slopes_beside(model)
        for at in plain:
            slopes = beside.get(at, {})
            parts.append(Part(np.array([at, *slopes]), np.array([[1.0, *slopes.values()]])))
        noise, left_out = measure(mode, clusters, parts, leave_out=True)
        assert left_out is not None
        prepared = getattr(model, "_prepared_rows", None)
        marks = _levels(model, rows) if prepared is None else prepared.marks
        return cls(
            rows, mode, clusters, curves, weights, bends, inside, plain, noise, left_out, marks
        )

    @property
    def blocks(self) -> Iterator[tuple[Any, slice]]:
        """Each term block's matrix with its slice of ``(intercept, slopes)``."""
        last = 1
        for matrix in self.rows.design.group_matrices:
            first, last = last, last + matrix.shape[1]
            yield matrix, slice(first, last)

    def level_averages(self, matrix, at: slice, centre) -> NDArray[np.float64]:
        """Return the average of each level's own columns over its rows (level, column).

        ``centre`` holds the average of every slope over all rows. A level with no rows gets zeros.
        """
        total = self.mode.curvature
        own = np.bincount(matrix.codes, total, matrix.n_levels + 1)[:-1]
        scale = np.divide(np.sum(total), own, out=np.zeros(len(own)), where=own > 0.0)
        return centre[at.start - 1 : at.stop - 1].reshape(len(own), -1) * scale[:, None]


def marks_levels(group, matrix, spec) -> bool:
    """Return whether the columns of ``group`` represent factor or special levels.

    Checks ``spec`` and ``group.subgroup_type`` alongside ``CategoricalGroupMatrix`` so level
    blocks stored densely (for example under ``missing="average"``) still count as levels.
    """
    levels = isinstance(spec, Categorical | CategoricalInteraction)
    return levels or group.subgroup_type == "special" or isinstance(matrix, CategoricalGroupMatrix)


def _levels(model, rows: Rows) -> frozenset[str]:
    """Return the names of groups in ``model`` whose columns represent levels."""
    specs, blocks = {**model._specs, **model._interaction_specs}, rows.design.group_matrices
    marked = [marks_levels(g, m, specs[g.feature_name]) for g, m in zip(rows.groups, blocks)]
    return frozenset(g.name for g, its in zip(rows.groups, marked) if its)


def _unbent(mode: Mode, at: slice) -> Part:
    """Return a scale-weighted ``Part`` for a curve whose penalised part has no data information.

    Weights each column of ``at`` by the square root of its curvature-weighted sum of squares so
    any remaining unpenalised part (such as a linear slope on a two-valued column) is measured as
    one block; returns an empty ``Part`` when other columns span the whole block.
    """
    values = np.diag(np.sqrt(mode.spread[at]))
    return Part(at, values if np.sum(mode.freedom[at]) > TOLD else values[:0])


def _slopes_beside(model) -> dict[int, dict[int, float]]:
    """Return ``{level's column: {slope's column: evaluation point}}`` for per-level numeric slopes.

    Columns index ``(intercept, slopes)``; each evaluation point is the numeric input's training
    average where that level is reported (clamped to a held level's range).
    """
    from superglm.inference._term_covariance import slopes_beside

    found: dict[int, dict[int, float]] = {}
    for group in model._groups:
        spec = model._specs.get(group.feature_name)
        if not isinstance(spec, Categorical):
            continue
        slopes = slopes_beside(
            group.feature_name, model._interaction_specs, model._groups, model._groups
        )
        for averages, _, own in slopes:
            for level, (average, at) in enumerate(zip(averages, own, strict=True)):
                found.setdefault(1 + group.start + level, {})[1 + int(at)] = float(average)
    return found


def _shared_noise(model, rows: Rows, mode: Mode, clusters: Clusters, lambdas) -> SharedNoise:
    """Compute measured noise factors, equal clusters and covariances at the published fit."""
    from superglm.model.state_ops import _public_intercept_shift

    fit = _Finished.measured(model, rows, mode, clusters, lambdas)
    curves, noise, count = fit.curves, fit.noise, len(fit.curves)
    searched, unseen = getattr(model, "_reml_result", None) is not None, rows.unseen(mode)
    chosen = [searched and curve.estimated and not np.all(unseen[curve.at]) for curve in curves]
    chosen = np.array(chosen, dtype=bool) & fit.bends
    priors = np.where(chosen, whole_factors(mode, curves, fit.weights, noise), 1.0)
    tests, errors = _covariances(fit, priors, chosen)
    shift = _public_intercept_shift(model, rows.groups, len(mode.beta))
    errors, centre = _uncentred(errors, -shift), mode.middle - shift
    # Curves with no data variation have no cluster-identified shape away from their single value.
    alone = np.vstack([fit.left_out.alone, np.eye(len(unseen))[unseen]])
    alone = SettledAlone.of(alone, mode.scale, centre, fit.inside)
    pull, squares = shares(mode, clusters)
    pull[:, 0] -= pull[:, 1:] @ centre
    squares = _uncentred(squares, centre)
    # The model judges the levels within one cluster.
    pull[:, fit.inside], squares[fit.inside], squares[:, fit.inside] = 0.0, 0.0, 0.0
    share = Shares(_frozen(pull), _frozen(squares), clusters.alike)
    middle = np.append(1.0, centre)
    carried = _carried(fit, share, middle)
    owned: dict[str, tuple[str, ...]] = {}
    for component in rows.penalties:
        owned[component.group_name] = (*owned.get(component.group_name, ()), component.name)
    names = [curve.name for curve in curves]
    return SharedNoise(
        column=model._cluster,
        horizon=model._horizon,
        labels=clusters.count,
        owned=owned,
        factors=dict(zip(names, noise.factor[:count].tolist(), strict=True)),
        carried=dict(zip(names, noise.clusters[:count].tolist(), strict=True)),
        priors={name: float(priors[j]) for j, name in enumerate(names) if chosen[j]},
        errors=_frozen(errors),
        tests=_frozen(_uncentred(tests, -shift)),
        scatter=_frozen(_uncentred(fit.left_out.covariance, centre)),
        clusters=carried,
        means=MeanFreedom(share, _slopes(fit, carried, centre), middle),
        silent=alone.moved,
        alone=alone,
        steps=int((getattr(model, "_reml_profile", None) or {}).get("shared_noise_steps", 0)),
    )


def _covariances(
    fit: _Finished, priors: NDArray, chosen: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return uncentred ``(intercept, slopes)`` covariances: ``(tests, errors)``.

    Both add each curve's prior variance ``phi c / lambda`` (with ``c`` in ``priors``) to the
    leave-one-cluster-out covariance, and work out the levels within one cluster separately.
    ``errors`` also adds the smoothing-estimation allowance of the ``chosen`` components.
    """
    mode, curves, dispersions = fit.mode, fit.curves, priors * fit.mode.phi
    # Omit single-cluster levels here: cluster deletion already captures their effect on the other
    # coefficients, and ``inside_errors`` fills in their own block afterwards.
    prior = prior_errors(mode, [curve.judged for curve in curves], fit.weights * dispersions)
    tests = inside_errors(
        mode,
        fit.rows.design,
        fit.clusters,
        _uncentred(fit.left_out.covariance + prior, mode.middle),
        fit.inside,
        _independent(SettledAlone.of(fit.left_out.alone, mode.scale, mode.middle, fit.inside).null),
        _mixed_terms(fit, dispersions),
    )
    if not np.any(chosen):
        return tests, tests
    told = [chose * curve.told(n) for chose, curve, n in zip(chosen, curves, fit.noise.clusters)]
    parts = [curve.whole for curve in curves]
    allowance = smoothing_allowance(mode, parts, fit.weights, dispersions, told)
    # A level with no rows has the spread between levels as its error, as an unseen one does.
    allowance[mode.empty], allowance[:, mode.empty] = 0.0, 0.0
    return tests, tests + _uncentred(allowance, mode.middle)


def _independent(null: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return linearly independent columns spanning ``null``, row-scaled before SVD."""
    size = np.max(np.abs(null), axis=1, initial=0.0, keepdims=True)
    size = np.where(size > 0.0, size, 1.0)
    axes, values, _ = np.linalg.svd(null / size, full_matrices=False)
    return size * axes[:, values > 1e-8]


def _mixed_terms(fit: _Finished, dispersions: NDArray) -> list[MixedTerm]:
    """Return ``MixedTerm`` entries for terms mixing single-cluster and multi-cluster levels."""
    found = []
    for matrix, at in fit.blocks:
        its = [j for j, c in enumerate(fit.curves) if c.at == at and c.inner is not None]
        if not its:
            continue
        rows = np.bincount(matrix.codes, fit.mode.curvature > 0.0, matrix.n_levels + 1)[:-1]
        judged = (rows > 0) & ~fit.inside[at].reshape(matrix.n_levels, -1)[:, 0]
        if np.any(judged):
            told = max(fit.curves[j].told(fit.noise.clusters[j]) for j in its)
            spread = np.zeros((at.stop - at.start,) * 2)
            for j in its:
                beyond = dispersions[j] - fit.mode.phi
                spread += beyond * fit.weights[j] * fit.curves[j].inner
            found.append(MixedTerm(at, matrix, judged, told, spread))
    return found


def _carried(fit: _Finished, share: Shares, middle: NDArray) -> NDArray[np.float64]:
    """Return equal clusters behind each coefficient (infinite for single-cluster random levels).

    A curve's columns share its count, staying ``inf`` when other columns span the whole curve.
    Each judged level of a random effect or ``basis="fs"`` factor smooth takes the count behind
    its mean, evaluated at its rows' average in its own columns and ``middle`` elsewhere (leading
    1 for the intercept). Single-cluster random levels stay ``inf`` because their errors come
    from the model or the term's other levels.
    """
    carried, count = np.full(len(share.squares), np.inf), len(fit.curves)
    carried[fit.plain] = fit.noise.clusters[count:]
    for curve, equal, bent in zip(fit.curves, fit.noise.clusters, fit.bends, strict=False):
        if equal > 0.0 or (bent and curve.inner is None):
            carried[curve.at] = np.minimum(carried[curve.at], equal)
    for matrix, at in fit.blocks:
        if not _by_level(matrix):
            continue
        average = fit.level_averages(matrix, at, middle[1:])
        width, seen = average.shape[1], np.any(average != 0.0, axis=1)
        own = None if width == 1 else scipy.linalg.block_diag(*average)
        each = share.clusters(level_rows(middle, at, own))
        carried[at] = np.where(seen, each, carried[at.start]).repeat(width)
    carried[fit.inside] = np.inf
    return carried


def _by_level(matrix) -> bool:
    """Return whether ``matrix`` is a per-level random effect or ``basis="fs"`` factor smooth."""
    if isinstance(matrix, FactorSmoothGroupMatrix):
        return matrix.factor_basis != "sz"
    return isinstance(matrix, RandomEffectGroupMatrix)


def _slopes(fit: _Finished, carried: NDArray, centre: NDArray) -> tuple[Slope, ...]:
    """Return ``Slope`` entries for curves and numeric terms, with column means from ``centre``.

    Level blocks (``fit.marks``), single two-valued columns, and curves whose penalised part
    carries no data information are omitted because predicted-mean cluster counts evaluate them
    at each row's own values. Each entry also records its term's blank-row level column, if any.
    """
    found, groups = [], fit.rows.groups
    bent = {curve.at.start for curve, its in zip(fit.curves, fit.bends, strict=True) if its}
    flat = {curve.at.start for curve in fit.curves} - bent
    blanks = {g.feature_name: 1 + g.start for g in groups if g.subgroup_type == BLANK}
    for group, (matrix, at) in zip(groups, fit.blocks, strict=True):
        read = group.name in fit.marks or at.start in flat
        if read or _two_valued(matrix, fit.clusters.order):
            continue
        middle = centre[None, at.start - 1 : at.stop - 1]
        if _by_level(matrix):
            middle = fit.level_averages(matrix, at, centre)
        blank = blanks.get(group.feature_name)
        found.append(Slope(at, middle, freedom_of(carried[at]), blank))
    return tuple(found)


def _two_valued(matrix, row) -> bool:
    """Return whether ``matrix`` is one column with at most two values on rows ``row``."""
    if matrix.shape[1] > 1:
        return False
    value = np.asarray(matrix.matvec(np.ones(1)))[row]
    return not np.any((value != np.min(value)) & (value != np.max(value)))


def _uncentred(covariance: NDArray[np.float64], centre: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform covariance of ``(a, b)`` into covariance of ``(a - centre' b, b)``."""
    moved = np.array(covariance)
    moved[0] -= centre @ covariance[1:]
    moved[:, 0] -= moved[:, 1:] @ centre
    return 0.5 * (moved + moved.T)


def _frozen(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    covariance.setflags(write=False)
    return covariance


def warn_shared_noise(model) -> None:
    """Emit one warning if few clusters carry a curve or any coefficient lacks a standard error."""
    shared = getattr(model, "_shared_noise", None)
    if shared is None or getattr(model, "_suppress_convergence_warning", False):
        return
    said = []
    thin = [
        f"{name!r} ({equal:.1f})"
        for name, equal in shared.carried.items()
        if 0.0 < equal < FEW_CARRIED
    ]
    if thin:
        said.append(
            f"fewer than {FEW_CARRIED:g} equal clusters carry {', '.join(thin)}, so the shape can "
            "swing between clusters (its confidence band allows for that)"
        )
    blank = int(np.count_nonzero(shared.silent))
    if blank:
        run = Clusters(np.empty(0, np.intp), shared.labels, shared.horizon or 1).run
        alone = "a single cluster" if run == 1 else f"a single stretch of {run} labels"
        said.append(f"{blank} coefficient(s) depend on {alone} and have no standard error")
    if said:
        warn_caller(f"cluster={shared.column!r}: {'; '.join(said)}.")
