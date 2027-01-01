"""Pre-fit checks and post-fit publication for ``cluster=`` models in ``SuperGLM``.

``validate_cluster`` and ``read_clusters`` validate and parse ``cluster`` and ``horizon`` for both
``SuperGLM`` and ``SuperLSS``; ``clusters_of`` wraps ``read_clusters`` for ``SuperGLM``.
``held_out_together`` supplies the groups for ``fit_ncv``, and ``refuse_unsupported`` rejects
unsupported designs before any solve. After a fit, ``publish_shared_noise`` computes and attaches
``SharedNoise``, and ``warn_shared_noise`` emits ``few_clusters_note`` when few clusters carry a
curve or a coefficient rests on one cluster.

Not here: the smoothing search (``model.cluster_search``), what a finished fit keeps and how it is
measured (``model.cluster_finish``), the object readers ask (``model.shared_noise``), and
post-fit ``sandwich_covariance(cluster=...)``, which leaves the fitted smoothing unchanged.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory
from superglm._warn import warn_caller
from superglm._weight_units import solved_weights
from superglm.features.categorical import Categorical
from superglm.features.constraint import declared_rules
from superglm.features.interaction import CategoricalInteraction
from superglm.features.points import finds_points
from superglm.group_matrix import CategoricalGroupMatrix
from superglm.model.cluster_finish import Finished, Predictor, shared_noise_of
from superglm.model.cluster_rows import Rows
from superglm.reml.cluster_mode import Mode
from superglm.reml.cluster_noise import Clusters
from superglm.reml.penalty_algebra import build_penalty_context, resolve_component_lambda
from superglm.terms import check_column_label

if TYPE_CHECKING:
    from superglm.distributional.shared_noise import JointNoise
    from superglm.model.shared_noise import SharedNoise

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


def clusters_of(model, X, weights: NDArray[np.float64]) -> Clusters | None:
    """Read ``model``'s cluster labels from ``X``, or ``None`` without ``cluster=`` or in search."""
    if getattr(model, "_in_power_search", False):
        return None
    column, horizon = getattr(model, "_cluster", None), getattr(model, "_horizon", None)
    return read_clusters(X, weights, column, horizon)


def read_clusters(
    X, weights: NDArray[np.float64], column: Hashable | None, horizon: int | None
) -> Clusters | None:
    """Read positive-weight labels from ``column`` in ``X`` as ``Clusters``, or ``None``."""
    if column is None:
        return None
    from superglm._frame import as_eager_frame

    frame = as_eager_frame(X)
    require_cluster_column(frame, column)
    codes, labels = read_labels(frame, column, np.asarray(weights) > 0.0)
    if len(labels) < 2:
        raise ValueError(
            f"cluster={column!r} requires at least two different labels among positive-weight rows."
        )
    horizon = horizon or 1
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
    refuse_rules(ruled_terms(model._groups, model._specs))
    refuse_too_wide(1 + int(model._dm.p))


def ruled_terms(groups, specs: Mapping[Hashable, Any]) -> list[Hashable]:
    """Return the names of terms with shape rules or estimated change points, once each."""
    ruled = [
        g.feature_name for g in groups if g.monotone_engine is not None or g.constraints is not None
    ]
    ruled += [name for name, spec in specs.items() if finds_points(spec) or declared_rules(spec)]
    return list(dict.fromkeys(ruled))


def refuse_rules(ruled) -> None:
    """Raise ``ValueError`` when any term is ``ruled`` (``ruled_terms``)."""
    if ruled:
        raise ValueError(
            f"cluster= does not yet support fit-time or post-fit shape rules or estimated change "
            f"points ({', '.join(map(repr, ruled))}); remove the rule, or fit without cluster= and call "
            "model.sandwich_covariance(cluster=...)."
        )


def refuse_too_wide(width: int) -> None:
    """Raise ``ValueError`` when ``width`` coefficients need more than ``max_memory`` dense."""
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
    weights = solved_weights(model._fit_weights, solver)
    settings = {"pirls_tol": 1e-10, "max_pirls_iter": model._max_iter}
    rows = Rows.of(model, y, weights, model._fit_offset, penalties, **settings)
    _, mode = rows.fit(lambdas, solver)
    model._shared_noise = None
    its = _only_predictor(model, rows, mode)
    searched = getattr(model, "_reml_result", None) is not None
    fit = Finished.measured(rows, mode, clusters, [its], lambdas, searched)
    steps = int((getattr(model, "_reml_profile", None) or {}).get("shared_noise_steps", 0))
    model._shared_noise = shared_noise_of(fit, its, model._cluster, model._horizon, steps)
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


def _only_predictor(model, rows: Rows, mode: Mode) -> Predictor:
    """Build the single ``Predictor`` descriptor for a fitted ``SuperGLM``."""
    from superglm.model.state_ops import _public_intercept_shift

    prepared, specs = getattr(model, "_prepared_rows", None), model._specs
    interactions, width = model._interaction_specs, len(mode.beta)
    marks = level_groups(rows, {**specs, **interactions}) if prepared is None else prepared.marks
    shift = _public_intercept_shift(model, rows.groups, width)
    own = rows.design, rows.groups, specs, interactions
    return Predictor(0, slice(1, 1 + width), *own, shift, mode.curvature, marks)


def marks_levels(group, matrix, spec) -> bool:
    """Return whether the columns of ``group`` represent factor or special levels.

    Checks ``spec`` and ``group.subgroup_type`` alongside ``CategoricalGroupMatrix`` so level
    blocks stored densely (for example under ``missing="average"``) still count as levels.
    """
    levels = isinstance(spec, Categorical | CategoricalInteraction)
    return levels or group.subgroup_type == "special" or isinstance(matrix, CategoricalGroupMatrix)


def level_groups(rows: Any, specs: Mapping[Hashable, Any]) -> frozenset[str]:
    """Return the names of groups in ``rows`` whose columns represent levels.

    ``rows`` holds the ``groups`` of one link predictor and the ``design`` with their matrices.
    """
    blocks = rows.design.group_matrices
    marked = [marks_levels(g, m, specs[g.feature_name]) for g, m in zip(rows.groups, blocks)]
    return frozenset(g.name for g, its in zip(rows.groups, marked) if its)


def warn_shared_noise(model) -> None:
    """Emit one warning if few clusters carry a curve or any coefficient lacks a standard error."""
    shared = getattr(model, "_shared_noise", None)
    if shared is None or getattr(model, "_suppress_convergence_warning", False):
        return
    if (said := few_clusters_note(shared, shared.carried, shared.silent)) is not None:
        warn_caller(said)


def few_clusters_note(
    shared: SharedNoise | JointNoise, carried: Mapping[str, float], silent: NDArray[np.bool_]
) -> str | None:
    """Return the shared-noise warning for ``warn_shared_noise``, or ``None`` if none applies.

    ``carried`` maps each smoothing parameter to its equal-cluster count, and ``silent`` flags
    coefficients with withheld standard errors across one or more predictors.
    """
    said = []
    thin = [
        f"{name!r} ({equal:.1f})" for name, equal in carried.items() if 0.0 < equal < FEW_CARRIED
    ]
    if thin:
        said.append(
            f"fewer than {FEW_CARRIED:g} equal clusters carry {', '.join(thin)}, so the shape can "
            "swing between clusters (its confidence band allows for that)"
        )
    blank = int(np.count_nonzero(silent))
    if blank:
        run = Clusters(np.empty(0, np.intp), shared.labels, shared.horizon or 1).run
        alone = "a single cluster" if run == 1 else f"a single stretch of {run} labels"
        said.append(f"{blank} coefficient(s) depend on {alone} and have no standard error")
    return f"cluster={shared.column!r}: {'; '.join(said)}." if said else None
