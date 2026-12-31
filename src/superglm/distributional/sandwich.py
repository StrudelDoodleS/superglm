"""Joint robust (sandwich) covariance for a fitted ``SuperLSS`` across all parameters.

Entry point: :func:`compute_superlss_sandwich_covariance`.

Not here: clustered robust covariance beside ``RandomEffect`` or ``FactorSmooth`` terms
(implemented for single-predictor ``SuperGLM`` in ``inference/_sandwich_prior.py``).

Method: ``V = B (sum_u (g_u - m)(g_u - m)' + S) B`` (Huber 1967; White, *Econometrica* 50(1),
1982; Stefanski and Boos, *Am. Stat.* 56(1), 2002; distributional models: Meurer,
arXiv:2608.10727, 2026). Here ``g_u`` is the score of row or cluster ``u`` across all
parameters, ``m`` is the mean score on a penalised fit (0 otherwise), ``S`` is the quadratic
smoothing penalty and ``B = (-l'' + S)^+`` is the fit's observed joint covariance. For
coefficients held by ``fit_reml`` (``StackedLayout.held``, such as a scale, size, shape or
power), the estimate sits where the LAML criterion is stationary rather than the likelihood;
their row scores therefore subtract each row's share of the half-log-determinant slope
(``determinant_shares``) so they are the criterion's scores and sum to zero (for a Gaussian
``scale``, ``r^2 / sigma^2 - 1 + h``, where ``h`` is the row's leverage in the mean).
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray

import superglm.inference._sandwich_core as core
from superglm._warn import warn_caller
from superglm.curve_diagnostics import _LssRows
from superglm.distributional.fit_state import _separated
from superglm.distributional.link_predictors import opened
from superglm.distributional.posterior import fit_binding
from superglm.distributional.smoothing.derivatives import determinant_shares
from superglm.inference._sandwich_prior import GROUPED, LevelShares
from superglm.inference.sandwich import _chunk_rows, _dense_workspace_bytes


def _refusal(fitted: Any, clustered: bool) -> tuple[core.UnavailableReason, str] | None:
    """Return the first ``(unavailable_reason, message)`` preventing robust covariance, or ``None``."""
    state = fitted.fit_state
    edit, shape = state.hand_edit, state.shape_fit
    if edit is not None and edit.edited_terms:
        return (
            "editor_stale",
            "This model's curves were edited by hand after fitting; refit the model before calling "
            "sandwich_covariance().",
        )
    if edit is not None:
        return (
            "shape_repaired",
            "Terms repaired after fitting with Constraint.postfit do not satisfy the estimating "
            "equations; refit without post-fit repair.",
        )
    if state.retained_rows is None:
        return (
            "missing_fit_state",
            "This model was fitted with retain_rows=False, so row scores cannot be replayed; "
            "refit with retain_rows=True.",
        )
    if not state.result.converged:
        return (
            "not_converged",
            "The fit did not converge, so robust standard errors are unavailable; inspect "
            "diagnose() and refit.",
        )
    if shape is not None and shape.binds:
        return "active_constraints", (
            "A fit-time shape rule binds at the fitted coefficients, where the unconstrained "
            "sandwich formula does not apply. Use summary() without covariance=, or refit "
            "without the binding rule."
        )
    if (source := state.inference.covariance_curvature_source) != "observed":
        return "indefinite_bread", (
            "The observed curvature is indefinite at the fit, so the model covariance uses a "
            f"{source.replace('_', ' ')} fallback instead. Inspect diagnose() for the affected "
            "parameter, merge sparse levels and refit, or use summary() without covariance=."
        )
    groups = [group for part in state.layout.predictors for group in part.design.group_matrices]
    if clustered and any(isinstance(group, GROUPED) for group in groups):
        return "clustered_groups", (
            "Clustered robust covariance (cluster=) is not available for a SuperLSS with a "
            "RandomEffect or FactorSmooth. Call sandwich_covariance() without cluster= for "
            "row-level robust errors, or use SuperGLM for clustered errors on the mean."
        )
    return None


def _thin_levels(fitted: Any, codes: NDArray[np.intp], information: NDArray) -> str | None:
    """Return per-parameter cluster-concentration notes for levels concentrated in one or two clusters."""
    said = []
    for state, own in zip(fitted.layout.predictors, fitted.compiled_predictors, strict=True):
        terms = SimpleNamespace(
            _specs=own.compiled.specs, _interaction_specs=own.compiled.interaction_specs
        )
        weight = np.maximum(information[:, state.parameter_index], 0.0)
        shares = LevelShares(terms, state.design, list(state.groups), codes, weight)
        if note := shares.note(False):
            said.append(f"{state.name}: {note}")
    return " ".join(said) or None


def compute_superlss_sandwich_covariance(
    fitted: Any, cluster: Any, correction: bool, center: Any, max_memory: int | str | None
) -> core.SandwichCovariance:
    """Return the joint robust (sandwich) covariance of ``fitted`` across all parameters."""
    if not isinstance(correction, bool):
        raise ValueError(f"correction must be a bool, got {correction!r}")
    core.resolve_center_mode(center, penalized=False)
    budget = core.resolve_workspace_budget(max_memory)
    state, layout, q = fitted.fit_state, fitted.layout, fitted.layout.n_coefficients
    parts = layout.predictors
    semantics, n_obs = state.weight_contract.semantics, state.weight_provenance.original_count
    clustered, binding = cluster is not None, fit_binding(fitted)
    refuse = partial(
        core.build_unavailable_covariance, binding=binding, n_obs=n_obs, weight_semantics=semantics
    )
    if (refusal := _refusal(fitted, clustered)) is not None:
        return refuse(unavailable_reason=refusal[0], message=refusal[1])
    weights = state.retained_rows.likelihood_weights
    clusters = core.retained_clusters(cluster, weights) if clustered else None
    n_clusters = clusters[1] if clusters else None
    n = len(weights.values)
    # Under frequency weights, a row represents ``copies`` identical units, contributing ``g g' / copies``.
    copies = weights.values if semantics == "frequency" else np.broadcast_to(1.0, n)
    units = float(np.sum(copies))
    penalized = frozenset(
        part.group_name
        for part in layout.penalties
        if state.lambdas[part.name] > 0.0 or part.name in state.exact_face_components
    )
    centered = core.resolve_center_mode(center, penalized=bool(penalized))
    # Mark aliased and limit-bound directions non-estimable; held and separated entries are blanked below.
    estimable = ~opened(fitted, np.arange(q), robust=True)
    cov_type, factor = core.small_sample_multiplier(
        clustered=clustered,
        correction=correction,
        n_units=units,
        n_params=q,
        n_clusters=n_clusters,
        penalized=bool(penalized),
        full_rank=state.result.rank == q and bool(estimable.all()),
    )

    cap = budget if max_memory is not None else min(budget // 2, 1 << 30)
    # Retain per-row working information only when clustered, for the thin-level concentration note.
    information = np.empty((n if clustered else 0, len(parts)))
    # fit() estimates every column on the penalised likelihood, with no determinant correction.
    on_criterion = np.isin(np.arange(q), layout.held if fitted.smoothing is not None else ())
    kept = 8 * n * len(parts) * bool(on_criterion.any())
    fixed = _dense_workspace_bytes(q, n_clusters, 0) + information.nbytes + kept
    if (size := _chunk_rows(q, cap - fixed)) < 1:
        needed = (fixed + 48 * q) / (1 << 20)
        message = (
            f"Workspace exceeds max_memory: needs at least {needed:.1f} MiB "
            f"(q={q}, clusters={n_clusters}); pass a larger max_memory."
        )
        return refuse(unavailable_reason="workspace_budget_exceeded", message=message)
    # The fit's own covariance, also under ``cluster=``, whose errors are no inverse curvature.
    reader, bread = _LssRows(fitted), fitted.inference.covariance
    fit = (fitted.family, layout, reader.y, reader.plan, fitted.result)
    shares = determinant_shares(*fit) if kept else np.broadcast_to(0.0, (n, len(parts)))
    chunks = [slice(at, min(at + size, n)) for at in range(0, n, size)]

    def scores(rows: slice | NDArray[np.intp]) -> NDArray:
        """Evaluate per-row log-likelihood scores across all parameters for ``rows``."""
        read, at = reader.read(rows)[0], np.r_[rows]
        out = np.empty((len(at), q))
        for own in parts:
            block, first = out[:, own.coefficient_slice], int(own.intercept_index is not None)
            score, curvature = read[own.parameter_index]
            block[:, :first] = 1.0
            if own.design.p:
                block[:, first:] = own.design.row_subset(at).toarray()
            share = np.outer(shares[at, own.parameter_index], on_criterion[own.coefficient_slice])
            block *= score[:, None] - share
            if clustered:
                information[rows, own.parameter_index] = curvature
        return out

    mean = np.zeros(q)
    if centered and not clustered:
        mean = sum(scores(rows).sum(axis=0) for rows in chunks) / units

    def unit_scores(rows: slice) -> NDArray:
        root = np.sqrt(copies[rows, None])
        return scores(rows) / root - mean * root

    covariance = core.replayed_covariance(
        scores if clustered else unit_scores,
        lambda found: found @ bread,
        (n, q),
        size,
        clusters=clusters,
        centered=centered,
        factor=factor,
    )
    if covariance is None:
        message = "Row or cluster scores are not finite at the fitted state; inspect diagnose()."
        return refuse(unavailable_reason="non_finite_scores", message=message)
    if penalized:
        prior = bread @ fitted.result.penalty @ bread
        covariance += 0.5 * (prior + prior.T)
    note = _thin_levels(fitted, clusters[0], information) if clusters else None
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    held = np.diag(bread) <= 0.0
    separated = _separated(layout, state.compiled_predictors)
    se[~estimable | held | separated] = np.nan
    if note:
        warn_caller(note)
    return core.build_available_covariance(
        binding=binding,
        message=note,
        cov_type=cov_type,
        clustered=clustered,
        correction=correction,
        correction_factor=factor,
        centered=centered,
        penalized=bool(penalized),
        weight_semantics=semantics,
        bread_curvature="observed",
        n_obs=n_obs,
        n_units=units,
        n_clusters=n_clusters,
        n_params=q,
        bread_rank=state.result.rank,
        covariance=covariance,
        se=se,
        coefficient_estimable=estimable,
        penalized_group_names=penalized,
        telemetry=core.SandwichTelemetry(
            scored_rows=n,
            positive_weight_rows=n,
            n_chunks=len(chunks),
            n_factorizations=0,
            backend="dense",
            bread_reused=True,
            peak_bytes=fixed + 48 * size * q,
            retained_bytes=covariance.nbytes + se.nbytes + estimable.nbytes,
        ),
    )


__all__ = ["compute_superlss_sandwich_covariance"]
