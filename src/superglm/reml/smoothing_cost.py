"""Degrees of freedom added by estimating smoothing parameters, read from a finished fit.

Method: the fitted coefficients move with the log smoothing parameters via
``J = d beta / d log lambda``, and the log smoothing parameters have approximate
covariance ``K`` (the inverse curvature of the REML criterion). Adding ``J K J'``
to the coefficient covariance adds ``tr(K G)`` with ``G = J' X' W X J / phi`` to
the parameter count — the first-order term of Wood, Pya and Säfken (2016,
*JASA* 111(516), 1548–1563, arXiv:1511.03864). ``K`` holds the working weights
fixed, matching REML's Newton step.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm.reml.gradient import reml_direct_gradient, reml_direct_hessian
from superglm.reml.penalty_algebra import total_penalty_matvec
from superglm.solvers.hessian_factor import HessianFactor, as_hessian_factor
from superglm.types import PenaltyComponent


def smoothing_shares(
    group_matrices: list,
    distribution,
    factor: NDArray | HessianFactor,
    beta: NDArray,
    lambdas: dict[str, float],
    penalties: Sequence[PenaltyComponent],
    estimated: Collection[str],
    *,
    phi: float = 1.0,
    deviance: float | None = None,
) -> dict[str, float]:
    """Return the degrees of freedom added by estimating each smoothing parameter in ``estimated``.

    Uses ``factor`` of ``X' W X + S`` at ``beta`` without reading training rows.
    Pass ``deviance`` when ``phi`` was estimated alongside the smoothing, or
    ``None`` when the dispersion is known. At a known dispersion the total lies
    between 0 and 2 per parameter; estimating the dispersion adds a rank-one
    term that vanishes in large samples and is bounded by 2 plus 1 per
    coefficient. Individual shares sum to the total and may be slightly negative.
    """
    factor, penalties = as_hessian_factor(factor), list(penalties)
    pull = np.column_stack(
        [total_penalty_matvec(beta, lambdas, [c], group_matrices) for c in penalties]
    )
    moves = -factor.solve(pull)
    spread = np.column_stack(
        [total_penalty_matvec(move, lambdas, penalties, group_matrices) for move in moves.T]
    )
    # J' X' W X J = J' H J - J' S J, with H J = -pull.
    cost = -(moves.T @ (pull + spread)) / phi

    fit = cast(Any, SimpleNamespace(beta=beta))
    gradient = reml_direct_gradient(
        group_matrices, fit, factor, lambdas, inverse_phi=1.0 / phi, reml_penalties=penalties
    )
    curvature = reml_direct_hessian(
        group_matrices,
        distribution,
        factor,
        lambdas,
        gradient=gradient,
        pirls_result=fit,
        inverse_phi=1.0 / phi,
        reml_penalties=penalties,
    )

    chosen = [k for k, c in enumerate(penalties) if c.name in estimated]
    curvature, cost = (matrix[np.ix_(chosen, chosen)] for matrix in (curvature, cost))
    size = np.sqrt(np.abs(np.diag(curvature)))
    size[size == 0.0] = 1.0
    values, vectors = np.linalg.eigh(curvature / np.outer(size, size))
    # Use curvature magnitude rather than sign so a search stopping slightly past a flat
    # optimum fades smoothly instead of dropping abruptly to zero.
    firm = np.abs(values) > 1e-8
    root = vectors[:, firm] / np.sqrt(np.abs(values[firm])) / size[:, None]
    # K = axes @ axes.T diagonalises G into per-direction shares in [0, 2] at known dispersion.
    share, turn = np.linalg.eigh(root.T @ cost @ root)
    axes = root @ turn
    kept = np.divide(np.clip(share, 0.0, 2.0), share, out=np.zeros_like(share), where=share > 0.0)
    inverse = (axes * kept) @ axes.T
    if deviance is not None:
        # Profiling out an estimated dispersion reduces the REML curvature by q q' / (2 * rows),
        # where q = lambda * b' S b / phi and rows = (deviance + sum(lambda * b' S b)) / phi
        # (a Gaussian's rows less its unpenalised coefficients; a stand-in in other families).
        q = beta @ pull / phi
        rows = deviance / phi + float(np.sum(q))
        along = inverse @ q[chosen]
        taken = 0.5 * float(q[chosen] @ along)
        # Cap the rows absorbed by smoothing so flat criteria (e.g. one row per level) or
        # poorly converged searches cannot drive the dispersion denominator to zero or below.
        most = float(np.clip(rows - 2.0, 0.0, 0.5 * (rows + beta.size)))
        if taken > most:
            along, taken = along * np.sqrt(most / taken), most
        inverse += np.outer(along, along) / (2.0 * (rows - taken))
    shares = np.sum(inverse * cost, axis=1)
    return {penalties[k].name: float(v) for k, v in zip(chosen, shares, strict=True)}
