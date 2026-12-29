"""Dense reference helpers for prediction-error tests (designs from ``predict`` and fitted covariances)."""

from __future__ import annotations

import copy
import dataclasses
import warnings

import numpy as np


def design_by_predict(model, X, offset=None):
    """Build the public prediction design matrix (intercept first) by probing ``predict_eta_raw_exact`` with unit vectors."""
    from superglm.model.base import predict_eta_raw_exact

    offset = np.zeros(len(X)) if offset is None else offset
    probe = copy.copy(model)
    width = len(model.result.beta)

    def predictor(beta):
        probe._result = dataclasses.replace(
            model._result,
            beta=beta,
            intercept=0.0,
            centred_intercept=None,
            state_center=None,
            centred_intercept_lo=None,
        )
        return predict_eta_raw_exact(probe, X, offset, warn=False)

    zero = predictor(np.zeros(width))
    columns = [predictor(unit) - zero for unit in np.eye(width)]
    return np.column_stack([np.ones(len(X)), *columns])


def dense_covariance(model):
    """Return the fitted covariance over ``(intercept, all coefficients)``, zeroing dropped groups.

    Computes ``phi * B + sum((phi_REML - phi) * B @ S_g @ B)`` over REML-smoothed
    random-effect and factor-smooth penalties.
    """
    from superglm._weight_units import coefficient_covariance

    record = model._fit_inference_info
    active = np.asarray(
        coefficient_covariance(record["XtWX_inv_aug"], model._solver_pirls_result())
    )
    phi, reml = model.result.phi, getattr(model.result, "phi_likelihood", None)
    if reml not in (None, phi):
        terms, noise = {**model._specs, **model._interaction_specs}, active
        position = {group.name: group for group in record["active_groups"]}
        for component in model._reml_penalties or ():
            term = terms[model._groups[component.group_index].feature_name]
            if getattr(term, "requires_reml", False):
                its = position[component.group_name]
                moved = dataclasses.replace(component, group_sl=slice(its.start, its.end))
                S = model._reml_lambdas[component.name] * penalty_matrix(moved, len(noise))
                active = active + (reml - phi) * noise @ S @ noise / phi**2
    start = {group.name: group.start for group in model._groups}
    at = [0]
    for group in record["active_groups"]:
        at.extend(range(start[group.name] + 1, start[group.name] + 1 + group.size))
    full = np.zeros((len(model.result.beta) + 1,) * 2)
    full[np.ix_(at, at)] = active
    return full


def designs_by_predict(model, X):
    """Build per-parameter prediction designs ``{name: rows}`` for a ``SuperLSS`` model using unit coefficients."""
    fitted = model._require_fitted()
    width = len(fitted.prediction_coefficients)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zero = fitted.predict_eta_at(np.zeros(width), X)
        columns = np.stack(
            [fitted.predict_eta_at(unit, X) - zero for unit in np.eye(width)], axis=2
        )
    return {
        state.name: columns[:, index, state.coefficient_slice]
        for index, state in enumerate(fitted.layout.predictors)
    }


def blocks_of(model):
    """Return per-parameter diagonal covariance blocks ``{parameter: block}`` from ``SuperLSS.covariance_``."""
    covariance = np.asarray(model.covariance_)
    return {
        state.name: covariance[state.coefficient_slice, state.coefficient_slice]
        for state in model._require_fitted().layout.predictors
    }


def errors_of(T, V):
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", T, V, T), 0.0))


def penalty_matrix(component, width):
    """Place a penalty component's ``Omega`` into a ``(width, width)`` matrix with the intercept first."""
    at = np.arange(component.group_sl.start, component.group_sl.stop) + 1
    omega = np.eye(len(at)) if component.penalty_kind == "identity" else component.omega_ssp
    levels = len(at) // len(omega)
    across = np.eye(levels) + (component.penalty_kind == "sum_to_zero")
    full = np.zeros((width, width))
    full[np.ix_(at, at)] = np.kron(across, omega)
    return full


def penalised_rows(model, X, design, power=1.0):
    """Stack weighted log-link design rows over penalty square roots so ``A' A = X' W X + S`` for ``V(mu) = mu**power``."""
    rows = [model.predict(X)[:, None] ** (1.0 - 0.5 * power) * design]
    for component in model._reml_penalties:
        at = np.arange(component.group_sl.start, component.group_sl.stop) + 1
        weight = model._reml_lambdas[component.name]
        if component.penalty_kind == "identity":
            root = np.sqrt(weight) * np.eye(len(at))
        else:
            values, vectors = np.linalg.eigh(np.asarray(component.omega_ssp))
            kept = values > 1e-10 * values[-1]
            root = np.sqrt(weight * values[kept, None]) * vectors[:, kept].T
        if root.shape[1] != len(at):
            levels = len(at) // root.shape[1]
            by_level = np.eye(levels)
            if component.penalty_kind == "sum_to_zero":
                by_level = np.vstack([by_level, -np.ones(levels)])
            root = np.kron(by_level, root)
        full = np.zeros((len(root), design.shape[1]))
        full[:, at] = root
        rows.append(full)
    return np.vstack(rows)


def solved(A):
    """Return a contrast evaluator giving ``(outside_row_space, sqrt(t' (A' A)^+ t))`` from QR/SVD of ``A``."""
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0.0] = 1.0
    _, values, right = np.linalg.svd(np.linalg.qr(A / scale, mode="r"))
    kept = values > 1e-9 * values[0]

    def read(T):
        T = T / scale
        along = T @ right.T
        size, outside = np.linalg.norm(T, axis=1), np.linalg.norm(along[:, ~kept], axis=1)
        left_open = (outside > 1e-7 * size) & (size > 1e-12 * size.max(initial=0.0))
        return left_open, np.linalg.norm(along[:, kept] / values[kept], axis=1)

    return read


def columns_of(model, term):
    at = [np.arange(g.start, g.end) + 1 for g in model._groups if g.feature_name == term]
    return np.concatenate(at)


def said_by(call):
    """Run ``call()`` and return ``(result, warning_messages)``."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        # Python's GC closing handles left open by an earlier test emits this, not ``call``.
        warnings.simplefilter("ignore", ResourceWarning)
        value = call()
    return value, [warning.message for warning in seen]
