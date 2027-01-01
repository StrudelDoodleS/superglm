"""REML gradient and Hessian w.r.t. log-lambdas.

Wood (2011) Appendix B / Eq 6.2.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributions import scale_is_known
from superglm.reml.penalty_algebra import (
    coerce_reml_penalties,
    compute_logdet_s_derivatives,
    compute_penalty_nullity,
    compute_total_penalty_rank,
    penalty_component_matvec,
    penalty_component_quadratic,
    penalty_component_right_product,
)
from superglm.solvers._structured.operators import (
    CompactSymmetricOperator,
)
from superglm.solvers.hessian_factor import (
    DenseHessianFactor,
    DerivativeCrossTraceFactor,
    HessianFactor,
    as_hessian_factor,
)
from superglm.solvers.pirls import PIRLSResult
from superglm.types import PenaltyComponent


def _dense_derivative_products(
    factor: DenseHessianFactor,
    penalties: Sequence[PenaltyComponent],
    lambdas: dict[str, float],
    group_matrices: Sequence,
    dH_extra: Mapping[int, NDArray | CompactSymmetricOperator] | None,
) -> list[NDArray]:
    """Return the products H⁻¹ dHᵢ needed for pairwise traces.

    With fixed weights only the diagonal block is needed for penalties on
    the same slice. The factor handles pairs on different slices. A weight
    derivative can touch every column, so that route keeps full products.
    """
    products = []
    for i, pc in enumerate(penalties):
        group = (
            group_matrices[pc.group_index] if 0 <= pc.group_index < len(group_matrices) else None
        )
        columns = pc.group_sl
        inverse = (
            factor.inverse[:, columns] if dH_extra is not None else factor.inverse[columns, columns]
        )
        block = penalty_component_right_product(pc, inverse, lambdas[pc.name], group)
        if dH_extra is None:
            products.append(block)
            continue

        extra = dH_extra.get(i)
        if extra is None:
            product = np.zeros(factor.shape)
            product[:, columns] = block
        else:
            if not isinstance(extra, np.ndarray):
                raise TypeError("Dense Hessian correction requires a dense matrix.")
            product = factor.solve(extra)
            if type(factor) is not DenseHessianFactor:
                # A custom solve can return a view or reuse its output buffer.
                product = product.copy()
            product[:, columns] += block
        products.append(product)
    return products


def _derivative_cross_traces(
    factor: HessianFactor,
    penalties: Sequence[PenaltyComponent],
    lambdas: dict[str, float],
    group_matrices: Sequence,
    dH_extra: Mapping[int, NDArray | CompactSymmetricOperator] | None,
) -> NDArray:
    """Return tr(H⁻¹ dHᵢ H⁻¹ dHⱼ) with dHᵢ = λᵢ Ωᵢ plus the weight correction."""
    if isinstance(factor, DerivativeCrossTraceFactor):
        directions = []
        for i, pc in enumerate(penalties):
            extra = None if dH_extra is None else dH_extra.get(i)
            if isinstance(extra, np.ndarray):
                raise TypeError("Structured Hessian correction received a dense operator.")
            directions.append((pc, lambdas[pc.name], extra))
        return factor.derivative_cross_traces(directions)

    products = None
    if isinstance(factor, DenseHessianFactor):
        products = _dense_derivative_products(factor, penalties, lambdas, group_matrices, dH_extra)

    m = len(penalties)
    traces = np.empty((m, m))
    for i, j in itertools.combinations_with_replacement(range(m), 2):
        left, right = penalties[i], penalties[j]
        if products is not None and (dH_extra is not None or left.group_sl == right.group_sl):
            trace = float(np.sum(products[i] * products[j].T))
        else:
            lam_i, lam_j = lambdas[left.name], lambdas[right.name]
            trace = factor.penalty_cross_trace(left, right, lam_i, lam_j)
            if dH_extra is not None:
                left_extra, right_extra = dH_extra.get(i), dH_extra.get(j)
                if isinstance(left_extra, np.ndarray) or isinstance(right_extra, np.ndarray):
                    raise TypeError("Structured Hessian correction received a dense operator.")
                if left_extra is not None:
                    trace += factor.penalty_operator_cross_trace(right, lam_j, left_extra)
                if right_extra is not None:
                    trace += factor.penalty_operator_cross_trace(left, lam_i, right_extra)
                if left_extra is not None and right_extra is not None:
                    trace += factor.operator_cross_trace(left_extra, right_extra)
        traces[i, j] = traces[j, i] = trace
    return traces


def isolated_penalties(penalties: list[PenaltyComponent]) -> NDArray:
    """Only one penalty acts on each of these coefficient blocks."""
    counts = Counter(pc.group_index for pc in penalties)
    return np.array([counts[pc.group_index] == 1 for pc in penalties], dtype=bool)


def reml_direct_gradient(
    group_matrices: Sequence,
    result: PIRLSResult,
    XtWX_S_inv: NDArray | HessianFactor,
    lambdas: dict[str, float],
    reml_groups=None,
    penalty_ranks: dict[str, float] | None = None,
    phi_hat: float = 1.0,
    *,
    inverse_phi: float | None = None,
    reml_penalties: list[PenaltyComponent] | None = None,
    penalty_caches: dict | None = None,
    tensor_pair_evaluations: dict | None = None,
    penalty_fit_out: NDArray | None = None,
) -> NDArray:
    """Partial gradient of the LAML objective w.r.t. log-lambdas (fixed W)."""
    factor = as_hessian_factor(XtWX_S_inv)
    penalties = coerce_reml_penalties(
        reml_groups=reml_groups,
        reml_penalties=reml_penalties,
        group_matrices=group_matrices,
        penalty_caches=penalty_caches,
    )

    # Pre-compute log-det derivatives for multi-penalty groups.
    # For single-penalty groups, r_j = rank(Omega_j) (fast shortcut).
    # For multi-penalty groups sharing a block, r_j = lambda_j tr(S^{-1} S_j).
    r_dict, _ = compute_logdet_s_derivatives(
        lambdas,
        penalties,
        tensor_pair_evaluations=tensor_pair_evaluations,
    )

    grad = np.zeros(len(penalties), dtype=np.float64)
    inv_phi = 1.0 / max(phi_hat, 1e-10) if inverse_phi is None else float(inverse_phi)
    if not np.isfinite(inv_phi) or inv_phi <= 0.0:
        raise ValueError("inverse_phi must be positive and finite")
    for i, pc in enumerate(penalties):
        gm = group_matrices[pc.group_index] if 0 <= pc.group_index < len(group_matrices) else None
        beta_g = result.beta[pc.group_sl]
        quad = penalty_component_quadratic(pc, beta_g, gm)
        trace_term = factor.trace_inverse_penalty(pc)
        lam = float(lambdas[pc.name])
        if penalty_fit_out is not None:
            penalty_fit_out[i] = lam * (inv_phi * quad)
        r_j = r_dict.get(pc.name, pc.rank)
        if r_j <= 0 and penalty_ranks is not None:
            r_j = penalty_ranks.get(pc.name, 0.0)
        grad[i] = 0.5 * (lam * (inv_phi * quad + trace_term) - r_j)
    return grad


def reml_direct_hessian(
    group_matrices: Sequence,
    distribution: Any,
    XtWX_S_inv: NDArray | HessianFactor,
    lambdas: dict[str, float],
    reml_groups=None,
    gradient: NDArray | None = None,
    penalty_ranks: dict[str, float] | None = None,
    penalty_caches: dict | None = None,
    pirls_result: PIRLSResult | None = None,
    # The weight contract's likelihood size (`sum(w)` under "frequency", the
    # positive-row count under "prior"): the `n` of the scale term, which must
    # match the objective's `n`.
    n_obs: float = 0.0,
    phi_hat: float = 1.0,
    penalty_nullity: float | None = None,
    dH_extra: Mapping[int, NDArray | CompactSymmetricOperator] | None = None,
    dH2_cross: NDArray | None = None,
    *,
    inverse_phi: float | None = None,
    d_inverse_phi_d_penalized_deviance: float | None = None,
    reml_penalties: list[PenaltyComponent] | None = None,
    tensor_pair_evaluations: dict | None = None,
) -> NDArray:
    """Outer Hessian of the REML criterion w.r.t. log-lambdas.

    Wood (2011) Appendix B / Eq 6.2.  Uses implicit-differentiation
    Jacobian (outer products of H^{-1} dH_j) rather than explicit K/T
    matrices from Appendix B.

    Parameters
    ----------
    dH2_cross : NDArray or None
        Second-order W(rho) Hessian correction from ``reml_w_correction``
        with ``w_correction_order=2``.  An (m, m) matrix of
        0.5 * tr(H^{-1} X'diag(d2w/(drho_j drho_k))X) values,
        added directly to the Hessian.  With ``leverage_hessian=True`` it is
        instead the first-order cross terms ``-(P + P')/2``,
        ``P_ij = tr(H^{-1} S_i H^{-1} X'diag(dw/drho_j)X)``, passed with
        ``dH_extra=None``, and is added the same way.
    """
    penalties = coerce_reml_penalties(
        reml_groups=reml_groups,
        reml_penalties=reml_penalties,
        group_matrices=group_matrices,
        penalty_caches=penalty_caches,
    )
    if gradient is None:
        raise ValueError("gradient is required for the direct REML Hessian")
    factor = as_hessian_factor(XtWX_S_inv)
    m = len(penalties)
    p = factor.shape[0]

    # First and second derivatives of log|S|_+ in rho. Single penalties have
    # r_i = rank and no cross term; shared blocks need h_ij for the anisotropy.
    r_logdet, h_logdet = compute_logdet_s_derivatives(
        lambdas,
        penalties,
        tensor_pair_evaluations=tensor_pair_evaluations,
    )

    hess = -0.5 * _derivative_cross_traces(factor, penalties, lambdas, group_matrices, dH_extra)

    # Wood (2011) Eq 6.2: diagonal includes g_i + 0.5 * r_i.
    for i in range(m):
        r_i = r_logdet.get(penalties[i].name, penalties[i].rank)
        if r_i <= 0 and penalty_ranks is not None:
            r_i = penalty_ranks.get(penalties[i].name, 0.0)
        hess[i, i] += gradient[i] + 0.5 * r_i

    # Shared-block log|S|_+ correction -0.5 d2(log|S|_+)/(drho_i drho_j); zero
    # for single penalties, where log|lambda Omega|_+ is linear in rho.
    for (name_i, name_j), h_ij in h_logdet.items():
        if h_ij == 0.0:
            continue
        i = next(k for k, pc in enumerate(penalties) if pc.name == name_i)
        j = next(k for k, pc in enumerate(penalties) if pc.name == name_j)
        hess[i, j] -= 0.5 * h_ij

    quad_per_group: list[float] = []
    if pirls_result is not None:
        inv_phi = 1.0 / max(phi_hat, 1e-10) if inverse_phi is None else float(inverse_phi)
        if not np.isfinite(inv_phi) or inv_phi <= 0.0:
            raise ValueError("inverse_phi must be positive and finite")
        S_beta = np.zeros((p, m))
        for i, pc in enumerate(penalties):
            gm = (
                group_matrices[pc.group_index]
                if 0 <= pc.group_index < len(group_matrices)
                else None
            )
            lam = lambdas[pc.name]
            beta_g = pirls_result.beta[pc.group_sl]
            quad_per_group.append(lam * penalty_component_quadratic(pc, beta_g, gm))
            S_beta[pc.group_sl, i] = lam * penalty_component_matvec(pc, beta_g, gm)
        HinvSbeta = factor.solve(S_beta)
        hess -= inv_phi * (S_beta.T @ HinvSbeta)

    scale_known = scale_is_known(distribution)
    if d_inverse_phi_d_penalized_deviance is not None and pirls_result is not None:
        inverse_phi_derivative = float(d_inverse_phi_d_penalized_deviance)
        if not np.isfinite(inverse_phi_derivative):
            raise ValueError("profiled inverse-scale derivative must be finite")
        q = np.asarray(quad_per_group, dtype=np.float64)
        hess += 0.5 * inverse_phi_derivative * np.outer(q, q)
    elif not scale_known and pirls_result is not None and n_obs > 0:
        if penalty_nullity is None:
            hessian_rank = getattr(pirls_result, "reml_hessian_rank", None)
            if hessian_rank is not None:
                M_p = compute_penalty_nullity(
                    hessian_rank=hessian_rank,
                    penalties=penalties,
                    lambdas=lambdas,
                    coefficient_width=p,
                )
            else:
                # Callers without identified full-H rank metadata.
                M_p = compute_total_penalty_rank(
                    penalties,
                    tensor_pair_evaluations=tensor_pair_evaluations,
                )
                if M_p <= 0 and penalty_ranks is not None:
                    M_p = sum(penalty_ranks[pc.name] for pc in penalties)
        else:
            M_p = penalty_nullity
        pq_total = sum(quad_per_group)
        d_plus_pq = max(pirls_result.deviance + pq_total, 1e-300)
        q = np.array(quad_per_group)
        hess -= 0.5 * max(n_obs - M_p, 1.0) * np.outer(q, q) / d_plus_pq**2

    # Second-order W(rho) cross-term from d2W/(drho_j drho_k)
    if dH2_cross is not None:
        hess += dH2_cross

    return hess
