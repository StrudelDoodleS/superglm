"""Fully penalized smooth deviations by factor level."""

from __future__ import annotations

import copy
import math
import os
import warnings
from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._lambda_box import LAMBDA_CEILING
from superglm._row_arrays import label_values
from superglm._warn import quiet_warnings, warn_caller
from superglm.factor_smooth_geometry import expand_sum_to_zero_blocks
from superglm.features.missing import numbers_of, refuse_option
from superglm.features.points import points_of
from superglm.types import GroupInfo, LambdaPolicy

if TYPE_CHECKING:
    from superglm.features.spline import PSpline


_MARGINAL_QR_CHUNK_ROWS = 65_536
# The prediction warning's text, before the named terms and levels; SuperGLM
# (``model.base``) and SuperLSS (``prediction_design``) give the same one.
SZ_POPULATION_PREDICTION = (
    "FactorSmooth basis='sz' levels whose rows hold fewer distinct x values than the "
    "penalty's null space keep the curve their rows identify and follow the population "
    "curve's shape where their rows say nothing; levels whose unpenalized line separates "
    "the response follow the population curve along that line, which has no finite "
    "estimate; levels without weight, or whose every row separates, are predicted at the "
    "population value: "
)
# Warnings about a declaration point at the first frame outside the package.
_PACKAGE_DIRECTORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The values each enumerated option of ``FactorSmooth`` takes.
BASES = ("fs", "sz")
KINDS = ("ps",)
UNSEEN_POLICIES = ("population", "error")


def _combine_qr_r(
    current: NDArray | None,
    basis_chunk: sp.csr_matrix,
) -> NDArray:
    """Merge one bounded basis chunk into a tall-skinny QR factor."""
    chunk_r = np.asarray(np.linalg.qr(basis_chunk.toarray(), mode="r"), dtype=np.float64)
    if current is None:
        return chunk_r
    return np.asarray(
        np.linalg.qr(np.vstack((current, chunk_r)), mode="r"),
        dtype=np.float64,
    )


def _fs_coordinates(
    R: NDArray, m: int, *, penalized_wiggle: bool = True
) -> tuple[NDArray, NDArray]:
    """fs's coordinates in the metric ``R'R``: unit-penalty wiggle columns, then ``null_j``.

    Returns the map and each wiggle column's squared norm over the weighted rows.
    ``null_j`` is degree ``j`` of the coefficient polynomials (the m-th difference
    penalty's null space), orthonormal over the weighted rows with a positive leading
    term, whatever the frame, row order, QR route or platform.  The wiggle spans their
    complement in that metric with the raw penalty ``D'D``, applying ``R`` and ``D``
    forward only, so it holds for rows that leave a knot span all but empty and for a
    high order.  With ``penalized_wiggle`` False (its lambda fixed at zero) it is the
    complement's row-orthonormal basis, built without ``D``.
    """
    k = R.shape[0]
    # For m=2 this is Wood, Scheipl & Faraway's (2013, sec. 2.5) null-space
    # reparameterization; for m >= 3 degree order departs on purpose from their
    # centred-null-Gram eigenvectors, which are free within a repeated eigenvalue.
    # Weighted Arnoldi in the design inner product (Vandermonde with Arnoldi: Brubeck,
    # Nakatsukasa & Trefethen, SIAM Rev. 63(2), 2021, in the metric R'R): degree j is the
    # index, scaled to [-1, 1], times degree j - 1, orthogonalized over the rows against
    # the lower degrees.  The recurrence keeps the high degrees that a sampled power or
    # Legendre frame loses as m nears k; the second Gram-Schmidt pass keeps the columns
    # orthogonal to rounding.
    grid = np.linspace(-1.0, 1.0, k)
    null = np.empty((k, m))
    whitened_null = np.empty((k, m))
    for degree in range(m):
        direction = grid * null[:, degree - 1] if degree else np.ones(k)
        whitened = R @ direction
        for _ in range(2):
            overlap = whitened_null[:, :degree].T @ whitened
            whitened -= whitened_null[:, :degree] @ overlap
            direction -= null[:, :degree] @ overlap
        norm = np.linalg.norm(whitened)
        null[:, degree] = direction / norm
        whitened_null[:, degree] = whitened / norm

    # The wiggle: the generalized SVD of (R, D) on the complement of the null axes over
    # the rows (Van Loan, SIAM J. Numer. Anal. 13(1), 1976), the SVD of R B^-1 for B the
    # difference operator on an orthonormal basis of that complement, the vectors
    # orthogonal to R'R null_j.  B^-1 is applied through B's own SVD, so the directions are
    # exact for B perturbed by u ||B||: the strongly penalized ones keep their penalty to
    # rounding, where an explicit inverse of D loses cond(D) u on them, and the weakest
    # carry u cond(B), which rows bunched or weighted toward part of the range make far
    # larger than cond(D).  The triangular factor of a QR of their penalty image, the
    # Cholesky factor of its Gram without forming the Gram (which squares its condition),
    # re-whitens them strongest first, so each column takes in only the smaller, more
    # strongly penalized ones before it; the rounding of the float64 differences it reads
    # is rough, and that order leaves it on the strong columns.  An orthogonal rotation,
    # which leaves every penalty alone, then diagonalizes them over the rows.
    complement = np.linalg.qr(R.T @ whitened_null, mode="complete")[0][:, m:]
    if not penalized_wiggle:
        _, row_norms, rotation = la.svd(R @ complement, full_matrices=False)
        wiggle = (complement @ rotation.T) / row_norms
        return np.column_stack((wiggle, null)), np.ones(k - m)
    _, singular_values, right = la.svd(np.diff(np.eye(k), n=m, axis=0) @ complement)
    unit_penalty = complement @ (right.T / singular_values)
    triangle = np.linalg.qr(np.diff(unit_penalty, n=m, axis=0), mode="r")
    unit_penalty = la.solve_triangular(triangle, unit_penalty.T, trans="T").T
    _, row_norms, rotation = la.svd(R @ unit_penalty, full_matrices=False)
    # Ascending norm over the rows: the order of descending whitened-penalty eigenvalues.
    natural_map = np.column_stack(((unit_penalty @ rotation.T)[:, ::-1], null))
    return natural_map, row_norms[::-1] ** 2


# Maximum entrywise error in ``natural_map.T @ S @ natural_map`` allowed for ``sz`` to keep
# its eigenbasis instead of taking ``fs`` coordinates. This rule preserves well-conditioned
# ``sz`` fits bit for bit and is not an error bound on the fitted curve.
_SZ_PENALTY_TOLERANCE = 1e-6


def _sz_coordinates(R: NDArray, S: NDArray, rank: int) -> tuple[NDArray, NDArray] | None:
    """Return ``sz`` coordinates from the eigenbasis of ``S`` whitened by ``R``, or ``None``.

    Precondition: the caller has checked that ``R`` has full numerical rank. Inverting ``R``
    squares its condition number, so a poorly informed column can return a map whose
    recovered penalty ``natural_map.T @ S @ natural_map`` drifts from ``diag(I_rank, 0)``;
    returns ``None`` when any positive eigenvalue is lost or the largest entrywise difference
    from that target exceeds ``_SZ_PENALTY_TOLERANCE``.
    """
    k = R.shape[0]
    R_inv = la.solve_triangular(R, np.eye(k), lower=False)
    transformed_penalty = R_inv.T @ S @ R_inv
    eigenvalues, eigenvectors = la.eigh(
        0.5 * (transformed_penalty + transformed_penalty.T),
        driver="evr",
    )
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    positive = eigenvalues[:rank]
    if np.any(positive <= 0.0):
        return None
    natural_map = R_inv @ eigenvectors
    natural_map[:, :rank] /= np.sqrt(positive)
    error = natural_map.T @ S @ natural_map - np.diag(np.arange(k) < rank)
    if np.max(np.abs(error)) > _SZ_PENALTY_TOLERANCE:
        return None
    return natural_map, 1.0 / positive


def _fixes_curve(R: NDArray, m: int) -> bool:
    """Decide whether the row factor ``R`` and order-``m`` difference penalty determine all coefficients.

    Normalising each block before stacking prevents row count from drowning out the penalty.
    """
    k = R.shape[1]
    pair = [R, np.diff(np.eye(k), n=m, axis=0)]
    return np.linalg.matrix_rank(np.vstack([each / np.linalg.norm(each) for each in pair])) == k


def _values_fix_curve(values: NDArray, spline: Any) -> bool:
    """Decide whether sorted, distinct ``values`` determine a curve on cubic ``spline`` without a penalty.

    Checks the Schoenberg-Whitney condition on evenly spaced knots by matching each basis
    function in order to the earliest free value inside its basis-function support
    ``(t_j, t_{j+4})``. Both ends are trimmed where a cubic B-spline sits below float64
    rounding, so knot roundoff cannot treat a boundary value as interior.
    """
    knots, j = spline._knots, np.arange(spline._n_basis)
    edge = np.cbrt(np.finfo(np.float64).eps) * (knots[1] - knots[0])
    first = np.searchsorted(values, knots[:-4] + edge, side="right")
    taken = j + np.maximum.accumulate(first - j)
    return taken[-1] < len(values) and bool(np.all(values[taken] < knots[4:] - edge))


def _natural_parameterization_from_r(
    R: NDArray,
    penalty: NDArray,
    *,
    rank: int,
    n_rows: int,
    normalization_mass: float | None = None,
    difference_order: int | None = None,
    penalized_wiggle: bool = True,
) -> tuple[NDArray, tuple[tuple[str, NDArray], ...]]:
    """Build a QR-whitened natural parameterisation without materialising ``Q``.

    When ``difference_order`` is set (``fs``, or rank-deficient ``sz``), ``_fs_coordinates``
    orders the null coordinates by degree because ``fs`` gives each its own smoothing
    parameter. When it is ``None`` (full-rank ``sz``), ``sz`` penalises the null space as one
    block, so ``_sz_coordinates`` tries the whitened eigenbasis and falls back to
    ``_fs_coordinates`` if that loses the penalty. Every ``_fs_coordinates`` path requires
    ``penalty`` to be the standard ``D'D``, since ``_fs_coordinates`` rebuilds ``D`` itself.
    ``penalized_wiggle=False`` means the wiggle smoothing parameter is fixed at zero.
    """
    R_array = np.asarray(R, dtype=np.float64)
    S = np.asarray(penalty, dtype=np.float64)
    if R_array.ndim != 2 or R_array.shape[0] != R_array.shape[1]:
        raise ValueError("factor-smooth QR factor must be square")
    if S.shape != R_array.shape:
        raise ValueError("factor-smooth QR factor and penalty dimensions do not agree")
    k = R_array.shape[0]
    mass = float(n_rows) if normalization_mass is None else float(normalization_mass)
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("factor-smooth normalization mass must be finite and positive")
    if rank < 1 or rank > k:
        raise ValueError("FactorSmooth marginal penalty has an invalid numerical rank")

    null_dim = k - rank
    natural = _sz_coordinates(R_array, S, rank) if difference_order is None else None
    if natural is None:
        from superglm.features._spline_penalties import build_difference_penalty

        order = null_dim if difference_order is None else difference_order
        if null_dim != order or not np.array_equal(S, build_difference_penalty(k, order)):
            raise ValueError(
                "FactorSmooth fs coordinates need the standard difference penalty of order m"
            )
        natural = _fs_coordinates(R_array, order, penalized_wiggle=penalized_wiggle)
    natural_map, wiggle_squared_norms = natural
    penalized_scale = np.sqrt(mass * rank / np.sum(wiggle_squared_norms))
    natural_map[:, :rank] *= penalized_scale
    if null_dim:
        natural_map[:, rank:] *= np.sqrt(mass)

    wiggle = np.zeros((k, k), dtype=np.float64)
    wiggle[np.arange(rank), np.arange(rank)] = penalized_scale**2
    components: list[tuple[str, NDArray]] = [("wiggle", wiggle)]
    for null_index in range(null_dim):
        component = np.zeros_like(wiggle)
        coordinate = rank + null_index
        component[coordinate, coordinate] = 1.0
        components.append((f"null_{null_index}", component))
    return natural_map, tuple(components)


class FactorSmoothGroupTermWarning(UserWarning):
    """A term on a factor smooth's group repeats the level intercepts the factor smooth carries."""


def check_terms_on_factor_smooth_groups(
    features: Any,
    smooths: Any,
    where: Any,
    *,
    refused: tuple[type, ...] = (),
    note: Any = None,
) -> None:
    """Refuse or warn about a main term on a factor smooth's group column.

    Both bases give every level its own intercept, so with the model intercept the
    per-level indicator columns lie in the factor smooth's column space (``fs``
    keeps each level's constant in its penalized null space; ``sz`` leaves it
    uncentered and sums it to zero across levels).  Any term on the group column
    is a function of the level alone, so the design is rank deficient whatever the
    term's type (mgcv documents the same for ``sz``).

    A term of a ``refused`` type is refused; any other fits with a warning.
    ``where(group, spec)`` names the declaration to drop in the form the model was
    declared in; ``note(group, spec, smooth)`` adds a caller's sentence.
    """
    for smooth in smooths:
        if smooth.group not in features:
            continue
        group = smooth.group
        spec = features[group]
        if isinstance(spec, refused):
            raise ValueError(
                f"FactorSmooth {smooth.name!r} gives every level of {group!r} its own "
                f"intercept, so the {type(spec).__name__} term on {group!r} duplicates "
                f"that group-intercept geometry; remove {where(group, spec)}; the factor "
                "smooth reads its group column itself."
            )
        from superglm.features.random_effect import RandomEffect

        competing = (
            " A random effect there competes with the factor smooth's penalty for those "
            "columns: measured, its smoothing parameter runs to the upper bound and "
            "smoothing selection can fail to converge."
            if isinstance(spec, RandomEffect)
            else ""
        )
        extra = "" if note is None else note(group, spec, smooth)
        held = (
            " Beside an sz term, predict gives a held (zero-claim, weightless or "
            "separated) level this term's mean over the identified levels, and its "
            "reports read it there; its coefficients for that level are not an estimate."
            if smooth.basis == "sz"
            else ""
        )
        warnings.warn(
            f"The {type(spec).__name__} term on {group!r} is redundant: FactorSmooth "
            f"{smooth.name!r} already carries each level's intercept, so the term repeats "
            f"columns the factor smooth has. Drop {where(group, spec)}.{competing}{held}{extra}",
            FactorSmoothGroupTermWarning,
            skip_file_prefixes=(_PACKAGE_DIRECTORY,),
        )


def disclose_factors_of_groups(terms: Iterable[tuple[str, Any]]) -> None:
    """Emit one warning when a ``Categorical`` main term is constant within an ``sz`` group."""
    found = [
        f"{factor!r} beside {name!r} by {spec.group!r}"
        for name, spec in terms
        for factor in getattr(spec, "_group_factors", ())
    ]
    if found:
        warn_caller(
            "A Categorical main term is constant within every level of a FactorSmooth group: "
            f"{'; '.join(found)}. Each curve carries an unpenalised level of its own, so the "
            "data cannot identify the factor's relativities or predictions for unseen group "
            "levels (predictions for fitted levels are unaffected). Use select=True on the "
            "FactorSmooth, fit the factor as a RandomEffect, or drop the factor.",
            FactorSmoothGroupTermWarning,
        )


# fs refuses an m-th difference penalty when a closed-form lower bound on its condition
# number reaches 2^47, 1/(64u) (``_difference_condition_log2``), a decision every platform
# makes alike.  The rows set how much worse conditioned the difference operator is on the
# null axes' complement than D itself, and the QR that re-whitens the weak directions
# (``_fs_coordinates``) holds while their penalty image's condition number stays below
# 1/u.  Measured at the orders next to the refused band for k <= 300, over uniform,
# bunched and steeply weighted rows and four OpenBLAS kernels, it reached 2.4e6 below the
# band and 1.2e13 above it (k=120, rows bunched into part of the range), where the
# whitened smoother still matched a 100-digit raw-penalty one to 2.2e-8 (cond(R) 1.9e13).
_DIFFERENCE_CONDITION_LIMIT_LOG2 = 47.0
# Nor may the wiggle penalty's scale, about k 4^m, overflow beside the REML ceiling.
_PENALTY_SCALE_LIMIT_LOG2 = 1000.0


def _difference_condition_log2(k: int, m: int) -> float:
    """``log2`` of a lower bound on the condition number of ``D``, the m-th difference of k.

    The square root of the ratio of two Rayleigh quotients of ``D'D``: the alternating
    sequence's, ``4^m (k - m) / k``, and the degree-m discrete Chebyshev (Gram)
    polynomial's, whose m-th difference is constant, ``(2m + 1) ((2m)! / m!)^2 (k - m)! /
    (k + m)!``.
    """
    log_smoothest = (
        math.log(2 * m + 1)
        + 2.0 * (math.lgamma(2 * m + 1) - math.lgamma(m + 1))
        + math.lgamma(k - m + 1)
        - math.lgamma(k + m + 1)
    )
    log_roughest = m * math.log(4.0) + math.log((k - m) / k)
    return 0.5 * (log_roughest - log_smoothest) / math.log(2.0)


def _fs_order_refusal(k: int, m: int) -> str | None:
    """Why float64 cannot hold fs's m-th difference penalty on k basis functions, or None."""
    log2_condition = _difference_condition_log2(k, m)
    if log2_condition >= _DIFFERENCE_CONDITION_LIMIT_LOG2:
        return (
            f"a lower bound on its condition number is 2^{log2_condition:.1f}, past "
            f"2^{_DIFFERENCE_CONDITION_LIMIT_LOG2:g}, where rounding can swamp the penalty "
            "on its smoothest curves"
        )
    log2_scale = 2 * m + math.log2(k)
    if log2_scale + math.log2(LAMBDA_CEILING) >= _PENALTY_SCALE_LIMIT_LOG2:
        return (
            f"its scale, about 2^{log2_scale:.0f}, times the largest smoothing parameter "
            "leaves float64's range"
        )
    return None


def _check_fs_declaration(name: str, k: int, m: int, lambda_policy: Any) -> None:
    """Refuse an fs difference order float64 cannot represent, unless its wiggle is off."""
    reason = _fs_order_refusal(k, m)
    if reason is None or _fixed_at_zero(_declared_policy(lambda_policy, "wiggle")):
        return
    refused = [order for order in range(1, k) if _fs_order_refusal(k, order)]
    supported = f"m <= {refused[0] - 1}"
    if refused[-1] < k - 1:
        supported += f" or m >= {refused[-1] + 1}"
    raise ValueError(
        f"FactorSmooth {name!r}: basis='fs' with k={k} cannot represent an m={m} difference "
        f"penalty reliably in float64; {reason}. With k={k}, use {supported}, or a smaller k."
    )


def check_fs_level_constants(name: str, null_0: float, floor: float) -> None:
    """Refuse an fs term's ``null_0`` fixed at zero beside the intercept; disclose one below ``floor``.

    The data cannot tell the levels' constants from the intercept, so only ``null_0``
    identifies them. At zero they are aliased, which the structured route refuses too.
    Below the REML floor (``_lambda_box``) its penalty can be lost in the rounding of the
    data's curvature, so the unseen-level prediction may follow the order the levels are
    listed in: the fit goes ahead and says so.
    """
    if null_0 <= 0.0:
        raise ValueError(
            f"FactorSmooth term {name!r} is aliased with the fitted intercept: null_0, each "
            "level's constant, is fixed at 0, so the levels' constants and the intercept "
            "trade off freely, and the unseen-level prediction and the curves' standard "
            "errors would follow the order the levels are listed in. Estimate null_0, or "
            "fix it above 0."
        )
    if null_0 < floor:
        warnings.warn(
            f"FactorSmooth term {name!r}: null_0, each level's constant, is fixed at "
            f"{null_0:g}, below {floor:g}, the smallest smoothing parameter this fit "
            "resolves. The data cannot tell the levels' constants from the intercept, so the "
            "unseen-level prediction and the curves' standard errors may follow the order "
            f"the levels are listed in. Estimate null_0, or fix it at {floor:g} or above.",
            UserWarning,
            stacklevel=3,
        )


def _declared_policy(lambda_policy: Any, component: str) -> LambdaPolicy | None:
    """The policy a declaration's ``lambda_policy`` gives ``component``, None to estimate."""
    if isinstance(lambda_policy, LambdaPolicy):
        return lambda_policy
    return (lambda_policy or {}).get(component)


def _fixed_at_zero(policy: LambdaPolicy | None) -> bool:
    """Whether ``policy`` fixes its smoothing parameter at zero (``LambdaPolicy.off()``)."""
    return policy is not None and policy.mode == "fixed" and float(cast(float, policy.value)) == 0.0


class FactorSmooth:
    """A factor-by-P-spline interaction: one smooth curve of ``variable`` per level of ``group``.

    Both bases store each level's curve in the natural parameterization of the
    marginal P-spline: per level, the coordinates in which the wiggle penalty is
    diagonal, then the unpenalized polynomial coordinates.  The coefficients are
    neither the B-spline coefficients nor mgcv's ``s(x, g, bs="sz")`` coordinates;
    read a level's curve through ``SuperGLM.factor_smooth``.  (An ``sz`` model
    saved by 0.35.0 or earlier keeps the marginal-basis coordinates.)

    Parameters
    ----------
    variable : hashable
        The numeric column each level's curve is a function of.
    group : hashable
        The grouping column; one curve per level.
    basis : {"fs", "sz"}, default "fs"
        ``"fs"`` penalizes every level's curve fully, its polynomial part through
        one ``null_j`` component per degree: ``null_0`` the level's constant,
        ``null_1`` its line, and so on, each orthogonal over the training rows to
        the lower degrees.  The degree is that of the B-spline coefficients as a
        polynomial in their index, which through ``null_3`` is the curve's degree
        in x; from ``null_4`` (``m >= 5``) the curve stays piecewise cubic.  An fs
        model saved before 0.44.0 keeps the null axes it was fitted on and
        predicts as before, but its ``null_j`` smoothing parameters belong to those
        axes and do not compare with a fresh fit's.  ``"sz"`` fits sum-to-zero
        deviations from a population curve and leaves each level's polynomial part
        (its line, with ``m=2``) unpenalised, as mgcv's ``sz`` does.  Without
        ``select=True``, each level's deviation holds constant beyond the range of its
        own positive-weight rows (following the population curve plus a constant outside
        that range).  For count, Tweedie, and binary responses, a level whose non-zero
        responses (binary: 0s or 1s; Tweedie: positive-response rows) sit at fewer than
        ``max(m, 3)`` distinct values of ``variable`` — or at 2 values with 10 or fewer
        when ``m <= 2`` — keeps the population curve plus a level offset shrunk towards
        it with weight equivalent to 10 counts.  On aggregated Tweedie cells, 10 positive
        rows weigh more than 10 individual events; prefer ``select=True`` or one row per
        observation.  In ``SuperLSS``, a level without a curve on the mean has none on
        any other parameter (where a curve requires more than 10 counts at ``max(m, 3)``
        or more values); for unbounded continuous responses (normal, gamma), a level with
        uncensored observations at fewer than ``m`` values keeps the population curve plus
        a level offset (unpenalised on the mean, or shrunk with weight 10 on other
        parameters and when every observation is censored).
    kind : {"ps"}, default "ps"
        The marginal basis, a cubic P-spline.
    k : int, default 6
        Basis functions per level, at least 5. ``variable`` needs at least ``k``
        distinct values on rows with positive ``sample_weight``. Over a gap (a
        range of ``variable`` that no row falls in, such as no policy with an
        excess between 0 and 500), the wiggle smoothing penalty joins the two
        sides smoothly for every level with rows on both sides, and standard
        errors there assume the curve is as smooth as where rows are observed
        (under ``basis="sz"`` without ``select=True``, a level with rows on one
        side only follows the population curve plus a constant beyond its own rows). When the
        wiggle smoothing parameter is fixed at zero, the observed values alone
        must determine the curve.
    m : int, default 2
        Difference order of the wiggle penalty, between 1 and ``k - 1``; each
        level's polynomial part has ``m`` coordinates.  ``basis="fs"`` refuses an
        ``m`` that float64 does not reliably represent, where a closed-form lower
        bound on its difference penalty's condition number reaches ``2^47``: none
        below ``k=73``, then a band of middle orders (``k=100``: ``17 <= m <= 75``),
        and orders near 480 and above, whose penalty's scale leaves float64's range;
        the error names the orders ``k`` supports.  With the wiggle's smoothing
        parameter fixed at zero the penalty's condition does not enter, and
        every ``m`` in ``1 <= m < k`` is accepted.
    levels : list | tuple | Series | ndarray | CategoricalDtype, optional
        The grouping column's level universe.  Under ``basis="fs"`` a declared
        level with no training rows keeps its curve block and shrinks to zero
        through the penalty.  ``basis="sz"`` rejects one unless ``select=True``,
        since the sum-to-zero contrast cannot identify the deviations with an empty
        level; with ``select=True`` the empty level is predicted at the population
        curve.
    unseen : {"population", "error"}, default "population"
        Predict-time policy for group levels outside the universe.
        ``"population"`` predicts those rows at the population curve; ``"error"``
        raises.
    missing : {"error"}, default "error"
        Missing values in either column, or a non-finite ``variable``, raise.
    lambda_policy : LambdaPolicy, dict of str to LambdaPolicy, or None
        Control of the smoothing parameters.  One ``LambdaPolicy`` applies to every
        component; a mapping names components, ``"wiggle"`` and
        ``"null_0"`` ... ``"null_{m-1}"`` under ``basis="fs"``, ``"wiggle"`` (and
        ``"null"`` with ``select=True``) under ``basis="sz"``, and estimates the
        ones it does not name.  None estimates every component by REML.
        Under ``basis="fs"``, in a predictor with an intercept, a fit refuses
        ``null_0`` fixed at zero (the levels' constants would alias it) and warns
        when it is fixed below the REML floor.
    name : str or None
        The term's name; defaults to ``"{variable}:{group}:{basis}"``.
    select : bool, default False
        ``basis="sz"`` only.  Adds a second penalty component ``"null"`` on every
        level's line (Marra & Wood 2011, as mgcv's ``select=TRUE``) with its own
        smoothing parameter, reading the lines as random effects shrunk toward the
        population curve as ``fs`` does with its ``null_j`` components.  It makes
        curves finite and unique for a level whose line separates the response or a
        term whose levels hold fewer distinct ``x`` values than the line has
        coefficients.  Without it, the line of every level that keeps a curve
        stays unpenalised, and the fit warns about levels with too few non-zero
        responses to support a curve of their own.
    """

    # The weights its build learns from (``_predictor_compiler._Build.weight``).
    # Its marginal follows the model geometry.
    _build_weight = "geometry"

    structured_kind = "factor_smooth"
    requires_reml = True

    # Build-time state for ``basis="sz"`` without ``select=True`` (defaults keep older saves valid):
    # per-level positive-weight x bounds (_own_rows), curveless codes (_curveless), level codes
    # owned by this term's level block (_level_columns), per-level counts (_level_claims), totals
    # [rows, weight, effective weight, min-boundary count] (_level_totals), and constant-in-group
    # Categorical main terms (_group_factors).
    _own_rows: NDArray | None = None
    _curveless: tuple[int, ...] = ()
    _level_columns: tuple[int, ...] = ()
    _level_claims: NDArray | None = None
    _level_totals: NDArray | None = None
    _group_factors: tuple[Hashable, ...] = ()
    # Trained levels from other pieces of a splice (``distributional.splice_levels``);
    # they use the population value even when ``unseen="error"``.
    _levels_elsewhere: tuple = ()

    def __init__(
        self,
        variable: Hashable,
        *,
        group: Hashable,
        basis: Literal["fs", "sz"] = "fs",
        kind: Literal["ps"] = "ps",
        k: int = 6,
        m: int = 2,
        levels=None,
        unseen: Literal["population", "error"] = "population",
        missing: Literal["error"] = "error",
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        name: str | None = None,
        select: bool = False,
    ):
        from superglm.features._level_source import resolve_level_source
        from superglm.terms import check_column_label

        # Column labels under the rule main terms follow.
        check_column_label(variable)
        check_column_label(group)
        if variable == group:
            raise ValueError("variable and group must name different columns")
        if basis not in BASES:
            raise ValueError(f"basis must be 'fs' or 'sz', got {basis!r}")
        if kind not in KINDS:
            raise NotImplementedError("FactorSmooth currently supports only kind='ps'.")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 5:
            raise ValueError("k must be at least 5 for a cubic P-spline basis")
        if isinstance(m, bool) or not isinstance(m, int):
            raise TypeError("m must be an integer")
        if not 1 <= m < k:
            raise ValueError(f"m must be between 1 and k - 1, got m={m}, k={k}")
        if unseen not in UNSEEN_POLICIES:
            raise ValueError(f"unseen must be 'population' or 'error', got {unseen!r}")
        refuse_option(missing)
        if name is not None and (not isinstance(name, str) or not name):
            raise ValueError("name must be a non-empty string when supplied")
        if not isinstance(select, bool):
            raise TypeError("select must be a bool")
        if select and basis != "sz":
            raise ValueError(
                "select=True applies to basis='sz'. basis='fs' already penalizes every "
                "level's polynomial part, with one smoothing parameter per null_j component."
            )

        if basis == "fs":
            valid_components = {"wiggle", *(f"null_{index}" for index in range(m))}
        else:
            valid_components = {"wiggle", "null"} if select else {"wiggle"}
        if isinstance(lambda_policy, dict):
            unknown = set(lambda_policy) - valid_components
            if unknown:
                raise ValueError(
                    "lambda_policy contains unknown component names "
                    f"{sorted(unknown)!r}; valid names are {sorted(valid_components)!r}"
                )
            invalid = {
                component
                for component, policy in lambda_policy.items()
                if not isinstance(policy, LambdaPolicy)
            }
            if invalid:
                raise TypeError(
                    "lambda_policy values must be LambdaPolicy instances; "
                    f"invalid components: {sorted(invalid)!r}"
                )
        elif lambda_policy is not None and not isinstance(lambda_policy, LambdaPolicy):
            raise TypeError("lambda_policy must be a LambdaPolicy, a component mapping, or None")
        if select:
            # A smoothing parameter fixed at zero leaves part of every level
            # unpenalized: the lines themselves ("null"), or the wiggle, along
            # which a separated level still has no finite estimate.
            unpenalized = [
                component
                for component in ("wiggle", "null")
                if _fixed_at_zero(_declared_policy(lambda_policy, component))
            ]
            if unpenalized:
                raise ValueError(
                    f"select=True penalizes every level's line beside its wiggle, but "
                    f"lambda_policy fixes {unpenalized!r} at zero, which leaves part of every "
                    "level unpenalized. Use select=False for unpenalized lines, or estimate "
                    "that smoothing parameter or fix it above zero."
                )

        # Any column label; typed by the str convention the interaction classes share.
        self.variable = cast(str, variable)
        self.group = cast(str, group)
        self.basis: Literal["fs", "sz"] = basis
        self.kind = kind
        self.k = k
        self.m = m
        self.unseen = unseen
        self.missing = missing
        self.select = select
        self._lambda_policy = lambda_policy
        self.name = name or f"{variable}:{group}:{basis}"
        if basis == "fs":
            _check_fs_declaration(self.name, k, m, lambda_policy)

        self._declared_levels: list | None = (
            None if levels is None else resolve_level_source(levels, context="FactorSmooth")
        )
        self._level_source: str = "declared" if levels is not None else "inferred"
        self._levels: list[Any] = []
        self._level_to_code: dict[Any, int] = {}
        self._spline: PSpline | None = None
        self._natural_map = None
        self._base_penalty_components: tuple[tuple[str, Any], ...] = ()
        # What the fit's data identify of each sz level (``_record_unidentified_levels``;
        # ``_free_directions`` None until a fit records it): thin levels, the null-space
        # directions each leaves free, weightless levels, and levels whose unpenalized
        # line separates the response.
        self._unidentified_levels: tuple[int, ...] = ()
        self._free_directions: tuple[NDArray, ...] | None = None
        self._weightless_levels: tuple[int, ...] = ()
        self._separated_levels: tuple[int, ...] = ()
        # Each separated level's span of directions of recession, natural basis.
        self._separated_directions: tuple[NDArray, ...] = ()
        # How a level left out of the population splits its line (``_free_projectors``).
        self._free_complement: str = "lowest_order"
        self._population_null_space: NDArray | None = None
        # What the group's sz terms decide together (``share_group_levels``):
        # the levels any of them leaves out of the population or holds at it,
        # and whether this term folds the group's redundant main term.
        self._group_left_out: tuple[int, ...] = ()
        self._group_held: tuple[int, ...] = ()
        self._folds_group: bool = False

    @property
    def parent_names(self) -> tuple[str, str]:
        """The numeric marginal and grouping columns read by this interaction."""
        return (self.variable, self.group)

    def _reach_corners(self, parent: str, spec: Any, partner: Any, intervals: int) -> Any:
        """Refuse a rule on either column that reaches this term (``_reach.UnreachableError``).

        Its curves are drawn on a basis of their own, so the rows of a rule on
        the variable's term or of a cap on the group's are not stated on them.
        """
        from superglm.features._reach import UnreachableError

        raise UnreachableError(
            "it is a factor smooth, which draws its curves on its own basis and is fitted "
            f"without rule rows; declare a curve per level (SplineCategorical({self.variable!r}, "
            f"{self.group!r})) for the rule to reach, or drop .with_interactions"
        )

    def _validate_numeric(self, values: NDArray) -> NDArray[np.float64]:
        try:
            numeric = numbers_of(self, values)
        except (TypeError, ValueError) as exc:
            raise TypeError("FactorSmooth variable must be numeric.") from exc
        if not np.all(np.isfinite(numeric)):
            raise ValueError("FactorSmooth variable contains missing or non-finite values.")
        return numeric

    def adopt_dtype_categories(self, categories: list) -> None:
        """Adopt a dtype-declared universe unless one is already declared.

        Not reached by the main-loop hooks this release: FactorSmooth lives in
        the interaction specs, and dm_builder/binding_ops bind main-loop
        features only. Declare ``levels=`` explicitly; this hook exists so the
        wiring lands in one place when interaction binding is added.
        """
        if self._declared_levels is None:
            from superglm.features._level_source import resolve_level_source

            self._declared_levels = resolve_level_source(list(categories), context="FactorSmooth")
            self._level_source = "dtype"

    def apply_level_binding(self, binding) -> None:
        """Adopt a full-frame universe when nothing more specific declared one.

        Only the levels are read: a penalized term has no base level, so its
        bindings carry ``base=None`` and there is nothing to pin.
        """
        if self._declared_levels is None and binding.levels is not None:
            self._declared_levels = list(binding.levels)
            self._level_source = "full-frame"

    def resolve_binding(self, values: NDArray, sample_weight=None):
        """Compute this spec's full-frame group binding without mutating the spec."""
        import copy

        from superglm.types import LevelBinding

        del sample_weight
        # Factorize on a throwaway copy so the universe and its NaN checks stay
        # single-sourced in `_factorize_group`.
        probe = copy.deepcopy(self)
        probe._factorize_group(values)
        return LevelBinding(levels=tuple(probe._levels), base=None)

    def _declared_codes(
        self,
        group_values: NDArray,
        sample_weight: NDArray[np.floating] | None = None,
    ) -> NDArray[np.intp]:
        """Code group values against the bound universe, rejecting anything outside it.

        Missing values are rejected by the caller, so a -1 here means data the
        declaration does not admit.  ``sample_weight`` is read only for the ``sz``
        empty-level guard, which asks whether a declared level has any effective rows.
        """
        codes = pd.Index(self._levels).get_indexer(group_values).astype(np.intp, copy=False)
        if np.any(codes < 0):
            outside = group_values[codes < 0]
            raise ValueError(
                f"Training data contains levels outside the declared level universe: "
                f"{sorted(set(outside.tolist()), key=str)}. Declared: "
                f"{sorted(self._levels, key=str)}. Widen levels= or fix the column."
            )
        if self.basis == "sz" and not self._selects_lines:
            # select=True penalizes every level's line beside its wiggle, so an empty block
            # is proper there: recorded as weightless and predicted at the population curve.
            # Without it, an empty level breaks sz: the sum-to-zero constraint identifies
            # the deviations against the population smooth, and a level with no rows absorbs
            # any common curve.  fs has no such gap since every coordinate carries a penalty.
            # Effective rows, not physical ones: a level whose every row has weight 0 is as
            # empty as one with no rows (as in `Categorical.build`).
            if sample_weight is None:
                effective = np.bincount(codes, minlength=len(self._levels)).astype(np.float64)
            else:
                weights = np.asarray(sample_weight, dtype=np.float64).ravel()
                if weights.size != codes.size:
                    raise ValueError(
                        f"FactorSmooth sample_weight length {weights.size} != group length "
                        f"{codes.size}."
                    )
                effective = np.bincount(codes, weights=weights, minlength=len(self._levels))
            unobserved = [
                level
                for level, weight in zip(self._levels, effective, strict=True)
                if weight <= 0.0
            ]
            if unobserved:
                raise ValueError(
                    f"FactorSmooth basis='sz' cannot carry a declared group level with "
                    f"no training rows: {sorted(unobserved, key=str)}. Its sum-to-zero "
                    f"contrast stops identifying the deviations once a level is empty. "
                    f"Use select=True, which penalizes every level's line, basis='fs', which "
                    f"penalizes every coordinate, or narrow levels=."
                )
        return codes

    def _factorize_group(
        self,
        values: NDArray,
        sample_weight: NDArray[np.floating] | None = None,
    ) -> NDArray[np.intp]:
        group_values = label_values(np.asarray(values).ravel())
        if np.any(pd.isna(group_values)):
            raise ValueError("FactorSmooth group contains missing values (NaN or None).")
        if self._declared_levels is not None:
            # A declared universe is >= 2 labels by construction, so the fitted
            # minimums below are already satisfied.
            self._levels = list(self._declared_levels)
            codes = self._declared_codes(group_values, sample_weight)
        else:
            codes, uniques = pd.factorize(group_values, sort=True)
            if len(uniques) < 1:
                raise ValueError("FactorSmooth requires at least one fitted group level.")
            if self.basis == "sz" and len(uniques) < 2:
                raise ValueError(
                    "FactorSmooth basis='sz' requires at least two fitted group levels."
                )
            self._levels = uniques.tolist()
        self._level_to_code = {level: code for code, level in enumerate(self._levels)}
        return codes.astype(np.intp, copy=False)

    def _record_own_rows(self, x: NDArray, codes: NDArray, weight: NDArray | None) -> None:
        """Record each level's ``(min, max)`` x range on positive-weight rows for unpenalised ``sz``.

        Stored as shape ``(2, K + 1)``, with ``NaN`` for weightless levels and in the trailing
        column read by unseen code ``-1``. Resets per-level curveless state on every build.
        """
        self._curveless, self._level_columns = (), ()
        self._own_rows = self._level_claims = self._level_totals = None
        if self.basis != "sz" or self._selects_lines:
            return
        held = slice(None) if weight is None else np.asarray(weight).ravel() > 0.0
        own = pd.Series(x[held]).groupby(codes[held]).agg(["min", "max"])
        self._own_rows = own.reindex([*range(len(self._levels)), -1]).to_numpy(dtype=np.float64).T

    def _on_own_rows(self, x: NDArray, codes: NDArray) -> NDArray:
        """Clamp ``x`` to each level's positive-weight training range for unpenalised-line ``sz``.

        Beyond its own rows, a level's deviation stays at the nearest endpoint; returns ``x``
        unchanged for other terms, levels evaluated at the population curve, and older saves.
        """
        own = self._own_rows
        if own is None:
            return x
        if at_average := self._levels_at_population():
            codes = np.where(np.isin(codes, at_average), -1, codes)
        low, high = own[:, codes]
        return np.where(x < low, low, np.where(x > high, high, x))

    def _resolve_lambda_policies(self) -> dict[str, LambdaPolicy] | None:
        if self._lambda_policy is None:
            return None
        names = [name for name, _component in self._base_penalty_components]
        if isinstance(self._lambda_policy, LambdaPolicy):
            return {name: self._lambda_policy for name in names}
        return {name: self._lambda_policy.get(name, LambdaPolicy.estimate()) for name in names}

    def _initialize_marginal_spline(
        self,
        x: NDArray,
        geometry_weight: NDArray | None,
    ) -> tuple[PSpline, NDArray]:
        """Place the shared marginal knots and return its raw penalty."""
        from superglm.features.spline import PSpline, Spline

        spline = cast(PSpline, Spline(kind="ps", k=self.k, penalty="none", m=self.m))
        spline._place_knots(x, geometry_weight)
        # Factor-smooth marginals place one equally spaced knot sequence across
        # boundaries expanded by 0.1% of the data range; ordinary P-splines keep their
        # pre-expansion interior knots for compatibility, so align this marginal.
        boundary = spline.fitted_boundary
        if boundary is None:  # pragma: no cover - populated by _place_knots
            raise RuntimeError("FactorSmooth marginal spline has no fitted boundary.")
        lo, hi = boundary
        x_range = hi - lo
        expanded_lo = lo - 0.001 * x_range
        expanded_hi = hi + 0.001 * x_range
        interior = np.linspace(
            expanded_lo,
            expanded_hi,
            self.k - 2,
        )[1:-1]
        spline._assemble_knot_vector(interior)
        spline._validate_m_orders_build()
        return spline, np.asarray(spline._build_penalty(), dtype=np.float64)

    def _build_marginal(
        self,
        x: NDArray,
        *,
        retain_basis: bool,
        geometry_weight: NDArray | None,
    ) -> sp.csr_matrix | None:
        """Build the marginal from a streamed QR of its rows, in bounded memory."""
        if self.basis == "fs":
            # A model saved before the declaration checks existed meets them on a refit.
            _check_fs_declaration(self.name, self.k, self.m, self._lambda_policy)
        if geometry_weight is None:
            weights = None
            normalization_mass = float(len(x))
        else:
            weights = np.asarray(geometry_weight, dtype=np.float64).ravel()
            if weights.shape != x.shape:
                raise ValueError("FactorSmooth geometry weights must match its numeric rows.")
            if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
                raise ValueError("FactorSmooth geometry weights must be finite and non-negative.")
            if not np.any(weights > 0.0):
                raise ValueError("FactorSmooth geometry weights must retain at least one row.")
            normalization_mass = float(np.sum(weights, dtype=np.float64))
        spline, penalty = self._initialize_marginal_spline(x, weights)
        qr_r: NDArray | None = None
        chunks: list[sp.csr_matrix] | None = [] if retain_basis else None
        for start in range(0, len(x), _MARGINAL_QR_CHUNK_ROWS):
            basis_chunk = sp.csr_matrix(
                spline._basis_matrix(x[start : start + _MARGINAL_QR_CHUNK_ROWS]),
                dtype=np.float64,
            )
            if weights is None:
                qr_basis = basis_chunk
            else:
                row_scale = np.sqrt(weights[start : start + _MARGINAL_QR_CHUNK_ROWS])
                qr_basis = basis_chunk.multiply(row_scale[:, None]).tocsr()
            qr_r = _combine_qr_r(qr_r, qr_basis)
            if chunks is not None:
                chunks.append(basis_chunk)
        if qr_r is None:  # pragma: no cover - group validation rejects zero rows
            raise RuntimeError("FactorSmooth marginal QR received no rows.")
        exact_basis = (
            sp.csr_matrix(sp.vstack(chunks, format="csr"), dtype=np.float64)
            if chunks is not None
            else None
        )

        penalized_wiggle = not _fixed_at_zero(_declared_policy(self._lambda_policy, "wiggle"))
        full_rank = self._check_stretch_without_rows(qr_r, x, weights, penalized_wiggle)
        natural_map, components = _natural_parameterization_from_r(
            qr_r,
            penalty,
            rank=self.k - self.m,
            n_rows=len(x),
            normalization_mass=normalization_mass,
            difference_order=None if self.basis == "sz" and full_rank else self.m,
            penalized_wiggle=penalized_wiggle,
        )
        if self.basis == "sz":
            # sz takes a natural parameterization like fs's, from the eigenbasis: its
            # sum-to-zero constraint is coefficientwise, so the per-level change of basis
            # preserves it, the wiggle penalty becomes diagonal and the polynomial null
            # coordinates separate.  sz penalizes the wiggle alone, unless the term selects
            # its lines (#444): then one ``"null"`` component, the indicator of the null
            # coordinates (Marra & Wood 2011 null-space penalty; the sum of fs's
            # ``null_j``), penalizes them all.  Those coordinates are orthonormal over the
            # weighted rows, so ``beta_l' S* beta_l`` is the mean square of level ``l``'s
            # line over the data.
            lines = [component for _, component in components[1:]]
            components = components[:1]
            if self._selects_lines:
                components += (("null", np.sum(lines, axis=0)),)
        self._spline = spline
        self._natural_map = natural_map
        self._base_penalty_components = components
        return exact_basis

    def _check_stretch_without_rows(
        self, R: NDArray, x: NDArray, weights: NDArray | None, penalized_wiggle: bool
    ) -> bool:
        """Return whether ``R`` has full numerical rank, or raise if the curve is underdetermined.

        Requires at least ``k`` distinct values on positive-weight rows; when ``penalized_wiggle``
        is ``False``, the values alone must determine the curve. Raises ``ValueError`` naming the
        widest gap (a range of ``x`` that no row falls in) and the largest ``k`` (or ``m``) that
        fits when rows and penalty leave coefficients free.
        """
        # Scaling the cutoff by row count prevents margins with fewer than k distinct values from
        # passing in any row order, so ordinary full-rank margins skip counting distinct values.
        rounding = max(len(x), self.k) * np.finfo(np.float64).eps
        if penalized_wiggle and np.linalg.matrix_rank(R, rtol=rounding) == self.k:
            return True
        values = np.unique(x if weights is None else x[weights > 0.0])
        trial = copy.copy(self)

        def fits(k: int, m: int) -> bool:
            trial.k = k
            spline, _ = trial._initialize_marginal_spline(values, None)
            if not (penalized_wiggle or _values_fix_curve(values, spline)):
                return False
            rows = R if k == self.k else np.linalg.qr(spline._raw_basis_matrix(values), mode="r")
            return np.linalg.matrix_rank(rows) == k or (penalized_wiggle and _fixes_curve(rows, m))

        tries = [(k, self.m) for k in range(min(self.k, len(values)), max(4, self.m), -1)]
        if penalized_wiggle and len(values) >= self.k:
            tries = [(self.k, m) for m in range(self.m, 0, -1)]
        k, m = next((each for each in tries if fits(*each)), (None, None))
        if (k, m) == (self.k, self.m):
            return np.linalg.matrix_rank(R) == self.k
        held = f"{self.variable!r} has one distinct value on rows of positive weight"
        if len(values) > 1:
            widest = int(np.argmax(np.diff(values)))
            held = (
                f"{self.variable!r} has {len(values)} distinct values on rows of positive "
                f"weight, none between {values[widest]:g} and {values[widest + 1]:g}"
            )
        if not penalized_wiggle:
            held += (
                ", and with the wiggle smoothing parameter fixed at 0 nothing sets the curve "
                "over a gap"
            )
        asked, advice = f"k={self.k}", "No smaller k fits; use"
        if k == self.k:
            asked, advice = f"k={k} with m={self.m}", f"Use a smaller m, at most {m}, or"
        elif k is not None:
            advice = f"Use a smaller k, at most {k}, or"
        raise ValueError(
            f"FactorSmooth {self.name!r} cannot fit {asked}: {held}. {advice} a non-smooth term."
        )

    def _group_info(
        self,
        *,
        codes: NDArray,
        basis: sp.spmatrix | None = None,
        basis_unique: NDArray | None = None,
        bin_idx: NDArray | None = None,
    ) -> GroupInfo:
        n_levels = len(self._levels)
        coefficient_levels = n_levels if self.basis == "fs" else n_levels - 1
        return GroupInfo(
            columns=None,
            n_cols=coefficient_levels * self.k,
            penalized=True,
            lambda_policies=self._resolve_lambda_policies(),
            structured_kind="factor_smooth",
            factor_smooth_factor_basis=self.basis,
            factor_smooth_codes=codes,
            factor_smooth_basis=basis,
            factor_smooth_basis_unique=basis_unique,
            factor_smooth_bin_idx=bin_idx,
            factor_smooth_n_levels=n_levels,
            factor_smooth_block_size=self.k,
            factor_smooth_transform=self._natural_map,
            factor_smooth_levels=tuple(self._levels),
            repeated_penalty_components=self._base_penalty_components,
        )

    def _leave_curves(self, design: Any, short: NDArray[np.bool_]) -> Any:
        """Rebuild the ``sz`` curve matrix without ``short`` levels, or return ``None`` if fewer than two remain.

        Returns ``design`` unchanged when no level is short. Rows of dropped levels evaluate to
        zero in the curve basis so they are fitted by the population curve and a level offset.
        """
        from superglm.group_matrix import FactorSmoothGroupMatrix

        if np.count_nonzero(~short) < 2:
            short = np.ones_like(short)
        self._curveless = tuple(np.flatnonzero(short).tolist())
        if not self._curveless:
            return design
        if short.all():
            self._forget_levels()
            return None
        out = short[design.codes]
        if design.is_discrete:
            basis = np.vstack([design.B_unique, np.zeros(design.raw_width)])
            bins = np.where(out, len(design.B_unique), design.bin_idx)
        else:
            basis, bins = design.B, None
            basis.data[np.repeat(out, np.diff(basis.indptr))] = 0.0
        return FactorSmoothGroupMatrix(
            basis,
            np.where(out, 0, (np.cumsum(~short) - 1)[design.codes]),
            int(np.count_nonzero(~short)),
            natural_map=design.natural_map,
            levels=[self._levels[code] for code in self._curved],
            repeated_penalty_components=design.repeated_penalty_components,
            factor_basis="sz",
            lambda_policies=design.lambda_policies,
            bin_idx=bins,
        )

    def _level_info(self, codes: NDArray, weight: float, pulled: NDArray) -> GroupInfo:
        """Build the ``GroupInfo`` block for ``_level_columns`` with one indicator column per level.

        Applies a fixed ridge of ``weight`` to levels flagged in ``pulled``; emits a single zero
        placeholder column when no held levels are assigned to this term.
        """
        held = list(self._level_columns)
        width = max(len(held), 1)
        place = np.full(len(self._levels), width)
        place[held] = np.arange(len(held))
        ridge = np.diag(pulled[held].astype(np.float64)) if held else np.eye(1)
        return GroupInfo(
            columns=None,
            n_cols=width,
            row_support=(np.eye(width + 1)[:, :width], place[codes]),
            subgroup_name="level",
            penalty_matrix=ridge,
            penalty_components=[("ten_claims", ridge)],
            penalty_in_term_coordinates=True,
            lambda_policies={"ten_claims": LambdaPolicy.fixed(weight)},
        )

    def build(
        self,
        x: NDArray,
        group: NDArray,
        specs: dict[str, Any],
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo:
        """Build one exact compact factor-by-spline block."""
        del specs
        numeric = self._validate_numeric(x)
        # The supplied stream governs both effective-level occupancy and the
        # marginal geometry: physical rows under prior semantics, replicated
        # row mass under frequency semantics.
        codes = self._factorize_group(group, sample_weight)
        if len(numeric) != len(codes):
            raise ValueError("FactorSmooth variable and group lengths differ.")
        self._record_own_rows(numeric, codes, sample_weight)
        exact_basis = self._build_marginal(
            numeric,
            retain_basis=True,
            geometry_weight=sample_weight,
        )
        if exact_basis is None:  # pragma: no cover - required by retain_basis
            raise RuntimeError("FactorSmooth exact marginal basis was not retained.")
        return self._group_info(codes=codes, basis=exact_basis)

    def build_discrete(
        self,
        x: NDArray,
        group: NDArray,
        specs: dict[str, Any],
        n_bins: int,
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo:
        """Build compact support-space geometry with a fixed natural basis."""
        del specs
        from superglm._group_matrix._group_matrix_bins import discretize_positive_support
        from superglm.features._spline_runtime import bin_knots

        numeric = self._validate_numeric(x)
        # Same geometry rule as the exact path; only the final evaluated basis
        # is compressed onto the unweighted numeric support.
        codes = self._factorize_group(group, sample_weight)
        if len(numeric) != len(codes):
            raise ValueError("FactorSmooth variable and group lengths differ.")
        self._record_own_rows(numeric, codes, sample_weight)
        self._build_marginal(
            numeric,
            retain_basis=False,
            geometry_weight=sample_weight,
        )
        spline = self._spline
        if spline is None:  # pragma: no cover - populated by _build_marginal
            raise RuntimeError("FactorSmooth marginal spline was not initialized.")
        support, bin_idx = discretize_positive_support(
            numeric, n_bins, sample_weight, bin_knots(spline, numeric, sample_weight)
        )
        basis_unique = spline._raw_basis_matrix(support)
        return self._group_info(
            codes=codes,
            basis_unique=np.asarray(basis_unique, dtype=np.float64),
            bin_idx=np.asarray(bin_idx, dtype=np.intp),
        )

    def _validated_prediction_inputs(
        self,
        x: NDArray,
        group: NDArray,
    ) -> tuple[NDArray[np.float64], NDArray]:
        """Validate prediction shape and missingness without applying unseen policy."""
        numeric = self._validate_numeric(x)
        group_values = label_values(np.asarray(group).ravel(), self._levels)
        if len(numeric) != len(group_values):
            raise ValueError("FactorSmooth variable and group lengths differ.")
        if np.any(pd.isna(group_values)):
            raise ValueError("FactorSmooth group contains missing values (NaN or None).")
        return numeric, group_values

    def validate_population_prediction_values(
        self,
        x: NDArray,
        group: NDArray,
    ) -> None:
        """Validate rows for a population prediction that skips this deviation."""
        self._validated_prediction_inputs(x, group)

    def validate_prediction_values(
        self,
        x: NDArray,
        group: NDArray,
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Validate new rows and return the numeric marginal and fitted-level codes."""
        numeric, group_values = self._validated_prediction_inputs(x, group)
        codes = pd.Index(self._levels).get_indexer(group_values).astype(np.intp, copy=False)
        unseen_mask = codes < 0
        if self.unseen == "error" and np.any(unseen_mask):
            found = pd.unique(group_values[unseen_mask]).tolist()
            if unseen := [level for level in found if level not in self._levels_elsewhere]:
                raise ValueError(f"Encountered unseen FactorSmooth levels: {unseen}.")
        return numeric, codes

    def marginal_basis(self, x: NDArray) -> NDArray[np.float64]:
        """Evaluate the fitted natural marginal basis on requested numeric values."""
        numeric = self._validate_numeric(x)
        if self._spline is None or self._natural_map is None:
            raise RuntimeError("FactorSmooth has not been fitted.")
        raw = np.asarray(self._spline._raw_basis_matrix(numeric), dtype=np.float64)
        return np.asarray(raw @ self._natural_map, dtype=np.float64)

    def score(
        self,
        x: NDArray,
        group: NDArray,
        beta: NDArray,
    ) -> NDArray[np.float64]:
        """Score fitted level-specific deviations without expanding factor geometry."""
        numeric, codes = self.validate_prediction_values(x, group)
        basis = self.marginal_basis(self._on_own_rows(numeric, codes))
        blocks = self._level_blocks(beta)
        result = np.zeros(len(numeric), dtype=np.float64)
        known = codes >= 0
        result[known] = np.einsum(
            "ij,ij->i",
            basis[known],
            blocks[codes[known]],
            optimize=True,
        )
        return result

    @property
    def banded_levels(self) -> list:
        """Return the fitted levels tabulated as curves by ``diagnostics.discretize``."""
        return self._levels

    def level_log_deviations(self, x: NDArray, beta: NDArray) -> NDArray[np.float64]:
        """Return each fitted level's log deviation at ``x`` (one row per value, one column per level).

        Matches :meth:`score`: under ``basis="sz"`` without ``select=True``, each level's curve
        holds constant beyond its positive-weight training range.
        """
        blocks = self._level_blocks(beta)
        codes = np.arange(len(blocks))
        at = self._on_own_rows(np.repeat(x, len(codes)), np.tile(codes, len(x)))
        basis = self.marginal_basis(at).reshape(len(x), len(codes), -1)
        return np.einsum("ijk,jk->ij", basis, blocks)

    def banded_deviation(self, band: NDArray, group: NDArray, cells: NDArray) -> NDArray:
        """Return each row's banded log deviation from ``cells`` (bands by levels), or 0 for an unlisted level."""
        codes = pd.Index(self._levels).get_indexer(np.asarray(group).ravel())
        return np.where(codes < 0, 0.0, cells[band, codes])

    def _record_unidentified_levels(
        self,
        design,
        prior_weights: NDArray | None,
        response: NDArray | None = None,
        boundaries: tuple[str, ...] = (),
    ) -> tuple[int, ...]:
        """Record what the fit's data identify of each ``sz`` level; return the separated.

        A level whose positive-weight rows hold fewer distinct ``x`` values than the penalty's null
        space ``N_P`` is thin (``layout.sz_level_identification``); one whose unpenalized line
        separates the response at the family's ``boundaries`` is separated
        (``diagnostics.separation.separated_factor_smooth_spans``). Both stay out of the population
        curve (``_population_map``). Under the ``"null"`` penalty (``select=True``) every level is
        identified and only a weightless level is recorded, predicted at the population curve.
        """
        from superglm.diagnostics.separation import separated_factor_smooth_spans
        from superglm.solvers._structured.layout import (
            _sz_penalty_null_space,
            sz_level_identification,
        )

        self._forget_levels()
        if self.basis != "sz" or self._curveless:
            return ()
        if self._level_claims is not None and "right-censored" not in boundaries:
            self._population_null_space = _sz_penalty_null_space(design)
            return ()
        lines = dict(design.repeated_penalty_components).get("null")
        if lines is not None:
            weights = (
                np.ones(len(design.codes))
                if prior_weights is None
                else np.asarray(prior_weights, dtype=np.float64)
            )
            held = np.bincount(
                design.codes, weights=(weights > 0.0).astype(np.float64), minlength=design.n_levels
            )
            self._weightless_levels = tuple(int(level) for level in np.flatnonzero(held == 0.0))
            # kept for every term: a level its group holds needs it (``share_group_levels``)
            self._population_null_space = np.eye(self.k)[:, np.diag(lines) == 1.0]
            return ()
        rows = sz_level_identification(design, prior_weights)
        spans: dict[int, NDArray] = {}
        if response is not None and boundaries:
            spans = separated_factor_smooth_spans(
                design, rows.null_space, prior_weights, response, boundaries
            )
        separated = tuple(spans)
        self._unidentified_levels = rows.thin
        self._free_directions = rows.free
        self._weightless_levels = rows.weightless
        self._separated_levels = separated
        self._separated_directions = tuple(spans.values())
        self._population_null_space = rows.null_space
        return separated

    def _forget_levels(self) -> None:
        """Reset unidentified- and separated-level state to the all-identified default."""
        self._unidentified_levels = ()
        self._free_directions = ()
        self._weightless_levels = ()
        self._separated_levels = ()
        self._separated_directions = ()
        self._free_complement = "lowest_order"
        self._population_null_space = None
        self._group_left_out = self._group_held = ()
        self._folds_group = False

    @property
    def _curved(self) -> NDArray[np.intp]:
        """Sorted level codes that retain a curve of their own, in coefficient order."""
        return np.setdiff1d(np.arange(len(self._levels)), self._curveless)

    @property
    def _widths(self) -> tuple[int, int]:
        """Return ``(n_free_curves, n_level_columns)``, including the placeholder when no curves remain."""
        curves = max(len(self._levels) - len(self._curveless) - (self.basis == "sz"), 0)
        return curves, len(self._level_columns) or int(not curves)

    @property
    def _selects_lines(self) -> bool:
        """Whether the term penalizes its levels' lines (``select=True``; a model saved before has not)."""
        return self.basis == "sz" and bool(getattr(self, "select", False))

    @property
    def _unidentified_level_names(self) -> tuple:
        """The fitted ``sz`` levels the data identify only in part (``_record_unidentified_levels``).

        A weightless level is one, also beside selected lines (``select=True``),
        where it is not in ``_unidentified_levels``.
        """
        thin = tuple(getattr(self, "_unidentified_levels", ()))
        codes = thin + tuple(
            level for level in getattr(self, "_weightless_levels", ()) if level not in thin
        )
        return tuple(self._levels[code] for code in codes)

    @property
    def _has_population_offset(self) -> bool:
        """Whether some level stays out of the population curve, which then moves off the main effect.

        A weightless level beside selected lines also stays out: it is
        predicted at the population curve.  No level is unidentified there,
        so ``c`` is the polynomial part of the mean over all ``K`` levels,
        the weightless one included, which the sum-to-zero constraint makes
        zero: the population is the main effect (``"main"``).
        """
        return bool(self._left_out) or bool(self._levels_at_population())

    @property
    def _left_out(self) -> set[int]:
        """The levels the population mean leaves out: thin, separated, or so in another sz term on the group."""
        return {
            *getattr(self, "_unidentified_levels", ()),
            *getattr(self, "_separated_levels", ()),
            *getattr(self, "_group_left_out", ()),
        }

    @property
    def _folds_group_term(self) -> bool:
        """Whether the rule reads a redundant group term into each level's line (``_score_identified``).

        One sz term per group does (``share_group_levels``).  A 0.41
        convention: a model saved before records no such term and keeps the
        rule it was saved with, which does not read the group term.
        """
        return bool(getattr(self, "_folds_group", False))

    @property
    def _population_convention(self) -> str:
        """How the population curve is fixed (``_population_map``).

        ``"main"`` (no level left out), ``"mean"`` (the mean of the levels the data
        identify) or ``"canonical"`` (every level thin or separated). A term that
        selects its lines is ``"main"`` unless another sz term on its group leaves
        a level out (``share_group_levels``).
        """
        excluded = self._left_out
        if not excluded:
            return "main"
        if len(excluded) < len(self._levels):
            return "mean"
        if not self._spans_recorded and len(self._unidentified_levels) < len(self._levels):
            return "separated_mean"
        return "canonical"

    @property
    def _spans_recorded(self) -> bool:
        """Whether every separated level carries its span (a model saved before 0.41 does not).

        Such a model keeps the convention it was saved with: its separated
        levels predict at their fitted coefficients, and with no level
        identified its population is their mean (``"separated_mean"``).
        """
        spans = getattr(self, "_separated_directions", ())
        return len(spans) == len(getattr(self, "_separated_levels", ()))

    def _unidentified_directions(self) -> dict[int, NDArray]:
        """Each level left out of the population and the directions of its line the data leave free.

        A thin level's ``_free_directions``; a separated level's span of directions of
        recession (``_record_unidentified_levels``), which replaces a thin level's free
        directions when it is both.  A model saved before the spans were recorded
        (``_spans_recorded``) has none for its separated levels.
        """
        directions = dict(zip(self._unidentified_levels, self._free_directions, strict=True))
        if self._spans_recorded:
            spans = getattr(self, "_separated_directions", ())
            directions.update(zip(self._separated_levels, spans, strict=True))
        # a level the group holds at the population is free along all of N_P
        held = getattr(self, "_group_held", ())
        directions.update((level, np.asarray(self._population_null_space)) for level in held)
        return directions

    def _levels_at_population(self) -> tuple[int, ...]:
        """The levels predicted at the population value: without weight, or with every row separated.

        A separated level whose directions of recession span all of ``N_P``
        has every one of its rows at the response boundary in the limiting
        conditional model (``separated_factor_smooth_spans``), so that model
        holds none of its rows, as for a level without weight: its wiggle is
        the penalty's alone.
        """
        weightless = tuple(getattr(self, "_weightless_levels", ()))
        separated = tuple(getattr(self, "_separated_levels", ()))
        if separated and self._spans_recorded:
            nullity = np.asarray(self._population_null_space).shape[1]
            directions = self._unidentified_directions()
            whole = tuple(level for level in separated if directions[level].shape[1] == nullity)
            weightless += tuple(level for level in whole if level not in weightless)
        return weightless + tuple(
            level for level in getattr(self, "_group_held", ()) if level not in weightless
        )

    def _lowest_order_null_space(self, order: int) -> NDArray:
        """``(k, order)``: the coefficient sequences polynomial below degree ``order``, natural basis.

        The null space of an ``order``-th difference penalty, inside ``N_P`` for
        ``order <= m``: order 1 is the constant curve, order 2 adds the straight line
        in ``x``.  A nonzero element has at most ``order - 1`` zeros (Schoenberg's
        variation diminishing property), so it meets the directions a level's ``order``
        identified values leave free only at zero.
        """
        index = np.arange(self.k, dtype=np.float64) / (self.k - 1)
        raw = np.vander(index, order, increasing=True)
        return np.linalg.solve(np.asarray(self._natural_map, dtype=np.float64), raw)

    def _free_projectors(self) -> dict[int, NDArray]:
        """Each level left out of the population and its projector ``P_t`` onto its free directions.

        ``P_t`` projects onto the span of ``F_t = _unidentified_directions()[t]`` along
        the wiggle and the lowest-order part of ``N_P`` that the level's ``d = m - r``
        identified values fix (``_lowest_order_null_space``), so the level's polynomial
        deviation is the lowest-order curve through what its rows identify.  ``P_t r =
        r`` along the free directions and ``b(x)' P_t = 0`` at the level's own rows,
        which keeps ``predict`` on the fit at those rows.  A model saved before this
        rule keeps the orthogonal projector ``F_t F_t'`` (``_free_complement``).
        """
        directions = self._unidentified_directions()
        if not directions:
            return {}
        if getattr(self, "_free_complement", "orthogonal") != "lowest_order":
            return {level: np.asarray(f) @ np.asarray(f).T for level, f in directions.items()}
        null_space = np.asarray(self._population_null_space, dtype=np.float64)
        nullity = null_space.shape[1]
        projectors = {}
        for level, free in directions.items():
            free = np.asarray(free, dtype=np.float64)
            order = nullity - free.shape[1]
            low = null_space @ (null_space.T @ self._lowest_order_null_space(order))
            split = null_space.T @ np.column_stack([low, free])
            projectors[level] = free @ np.linalg.solve(split, null_space.T)[order:]
        return projectors

    def _population_map(self) -> tuple[NDArray, NDArray] | None:
        """``(levels, V)``: the population offset ``c = sum_i V_i beta_{levels_i}`` (natural basis).

        Thin and separated levels leave free parts that shift each level by ``-R / K`` and the main
        effect by ``+R / K`` without changing a fit, so the population curve ``main + b(x)' c`` uses
        the identified levels ``I``: ``c = P_N sum_{l in I} beta_l / |I|``, ``P_N = N_P N_P'`` (as
        mgcv drops unused levels and lme4 predicts an unseen one). With none identified,
        ``c = S / K``, ``S = -(I - M / K)^+ sum_t Pi_t beta_t``, ``M = sum_t Pi_t``, ``Pi_t`` the
        projector on ``_unidentified_directions()[t]``; unique when no ``N_P`` direction is free in
        every level. A model saved before spans were recorded keeps its separated levels' mean
        (``_spans_recorded``). ``V`` is one ``(k, k)`` matrix or one per level; ``None`` when no
        level is left out.
        """
        if not self._has_population_offset:
            return None
        n_levels = len(self._levels)
        null_space = np.asarray(self._population_null_space, dtype=np.float64)
        projector = null_space @ null_space.T
        thin = tuple(self._unidentified_levels)
        excluded = self._left_out
        identified = [level for level in range(n_levels) if level not in excluded]
        if not identified and not self._spans_recorded:
            identified = [level for level in range(n_levels) if level not in set(thin)]
        if identified:
            return np.asarray(identified, dtype=np.intp), projector / len(identified)
        unidentified = self._unidentified_directions()
        free = [np.asarray(f, dtype=np.float64) for f in unidentified.values()]
        if not free:  # every level left out by another term on the group, none free here
            return np.zeros(0, dtype=np.intp), np.zeros((0, *projector.shape))
        projectors = np.stack([f @ f.T for f in free])
        local = null_space.T @ (np.eye(len(projector)) - projectors.sum(axis=0) / n_levels)
        local = local @ null_space
        values, vectors = np.linalg.eigh(0.5 * (local + local.T))
        # ``I - M / K`` has its eigenvalues in [0, 1]: the eigensolver resolves
        # them to ``m eps`` (its backward error on a unit-norm matrix)
        keep = values > len(values) * np.finfo(np.float64).eps
        inverse = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
        lifted = -(null_space @ inverse @ null_space.T) / n_levels
        return np.asarray(tuple(unidentified), dtype=np.intp), lifted @ projectors

    def _population_offset(self, blocks: NDArray) -> NDArray[np.float64]:
        """The population curve's offset ``c`` (natural basis) from the level blocks (``_population_map``)."""
        mapping = self._population_map()
        if mapping is None:
            return np.zeros(blocks.shape[1])
        levels, V = mapping
        if V.ndim == 2:
            return V @ np.sum(blocks[levels], axis=0)
        return np.einsum("lij,lj->i", V, blocks[levels], optimize=True)

    def _population_contrast(self) -> NDArray[np.float64] | None:
        """``c`` as a map of the term's ``(K - 1) k`` free coefficients, ``(k, (K - 1) k)``.

        The free blocks are levels ``0 .. K - 2``; the last level is minus
        their sum (``expand_sum_to_zero_blocks``).  ``None`` when no level is
        left out of the population.
        """
        mapping = self._population_map()
        if mapping is None:
            return None
        levels, V = mapping
        n_levels, k = len(self._levels), self.k
        raw = np.zeros((n_levels, k, k))
        raw[levels] = V
        free = raw[:-1] - raw[-1][None, :, :]
        return np.ascontiguousarray(free.transpose(1, 0, 2).reshape(k, (n_levels - 1) * k))

    def _identified_blocks(
        self, blocks: NDArray
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(blocks', c)``: each level's coefficients as predicted, and the population offset.

        A thin level keeps what its rows identify and takes the population's part in the directions
        they leave free, ``beta_t - P_t (beta_t - c)`` (``P_t`` from ``_free_projectors``;
        ``b(x)' P_t = 0`` keeps its fit). A separated level does the same along its directions of
        recession, the rest of its line being what the limiting conditional model identifies
        (Correia, Guimaraes & Zylkin 2021, Proposition 3). A weightless or wholly separated level
        (``_levels_at_population``) is predicted at the population value; others keep theirs.
        """
        coefficients = np.array(blocks, dtype=np.float64, copy=True)
        offset = self._population_offset(coefficients)
        weightless = set(self._levels_at_population())
        for level, projector in self._free_projectors().items():
            if level in weightless:
                continue
            coefficients[level] -= projector @ (blocks[level] - offset)
        for level in weightless:
            coefficients[level] = offset
        return coefficients, offset

    def _score_identified(
        self,
        x: NDArray,
        group: NDArray,
        beta: NDArray,
        *,
        population: bool,
        level_constants: NDArray | None = None,
    ) -> tuple[NDArray[np.float64], tuple]:
        """Score the term as predicted when some level stays out of the population.

        Returns the contribution and the thin, separated or weightless levels among the rows. Each
        level takes its ``_identified_blocks`` coefficients; an unseen level, and every row under
        ``population``, takes the population offset ``b(x)' c``. ``level_constants`` is a redundant
        unpenalized term's per-level contribution (a SuperLSS predictor's ``Categorical``): the rule
        reads each line as ``beta_l + a_l 1`` and returns it less ``a_l``, so the two terms predict
        as this one would alone (under ``population`` a known level gives ``a_l`` back too). A term
        that does not fold its group's main term (``_folds_group_term``) ignores it.
        """
        if not self._folds_group_term:
            level_constants = None
        if population:
            numeric, group_values = self._validated_prediction_inputs(x, group)
            codes = np.full(len(numeric), -1, dtype=np.intp)
        else:
            numeric, codes = self.validate_prediction_values(x, group)
        held = self._on_own_rows(numeric, codes)
        basis = self.marginal_basis(held)
        raw = self._level_blocks(beta)
        if level_constants is None:
            blocks, offset = self._identified_blocks(raw)
        else:
            constants = np.asarray(level_constants, dtype=np.float64)
            mean = float(np.mean(constants))
            constant = self._lowest_order_null_space(1)[:, 0]
            # The rule folds the constants' deviations from their mean, so the lines it
            # reads still sum to zero across levels and trading the mean against the
            # intercept cannot move the population.  The mean is the group term's common
            # level, carried in the offset.
            folded, offset = self._identified_blocks(raw + np.outer(constants - mean, constant))
            offset = offset + mean * constant
            moved = np.asarray(
                sorted({*self._unidentified_directions(), *self._levels_at_population()}),
                dtype=np.intp,
            )
            blocks = np.array(raw, copy=True)
            blocks[moved] = folded[moved] - np.outer(constants[moved] - mean, constant)
        coefficients = blocks[np.maximum(codes, 0)]
        coefficients[codes < 0] = offset
        result = np.einsum("ij,ij->i", basis, coefficients, optimize=True)
        beyond = np.flatnonzero(held != numeric)
        result[beyond] += (self.marginal_basis(numeric[beyond]) - basis[beyond]) @ offset
        if population and level_constants is not None:
            known = pd.Index(self._levels).get_indexer(group_values)
            result[known >= 0] -= np.asarray(level_constants, dtype=np.float64)[known[known >= 0]]
        unidentified = (
            *self._unidentified_levels,
            *getattr(self, "_weightless_levels", ()),
            *getattr(self, "_separated_levels", ()),
            *getattr(self, "_group_held", ()),
        )
        thin = np.isin(codes, np.asarray(unidentified, dtype=np.intp))
        named = tuple(self._levels[code] for code in np.unique(codes[thin]))
        return result, named

    def _level_blocks(self, beta: NDArray) -> NDArray[np.float64]:
        """Return coefficients for every fitted level in marginal coordinates."""
        curves, columns = self._widths
        expected = curves * self.k + columns
        coefficients = np.asarray(beta, dtype=np.float64)
        if coefficients.shape != (expected,):
            raise ValueError(f"beta must have shape ({expected},).")
        free = coefficients[: curves * self.k].reshape(curves, self.k)
        if self.basis == "fs":
            return free
        if not self._curveless:
            return expand_sum_to_zero_blocks(free)
        blocks = np.zeros((len(self._levels), self.k))
        if curves:
            blocks[self._curved] = expand_sum_to_zero_blocks(free)
        held = list(self._level_columns)
        constant = self._lowest_order_null_space(1)[:, 0]
        blocks[held] = np.outer(coefficients[curves * self.k :][: len(held)], constant)
        return blocks

    def transform(
        self,
        x: NDArray,
        group: NDArray,
    ) -> NDArray[np.float64]:
        """Materialize a small prediction matrix for compatibility and references."""
        numeric, codes = self.validate_prediction_values(x, group)
        return self._level_rows(self.marginal_basis(self._on_own_rows(numeric, codes)), codes)

    def prediction_rows(self, x: NDArray, group: NDArray) -> NDArray[np.float64]:
        """Return the prediction design matrix matching ``_score_identified`` row for row.

        For levels excluded from the population curve, the projected part ``b(x)' P``
        reads the common curve while the remaining component reads the level's columns.
        """
        numeric, codes = self.validate_prediction_values(x, group)
        held = self._on_own_rows(numeric, codes)
        basis, common = self.marginal_basis(held), self._population_contrast()
        if common is None:
            return self._level_rows(basis, codes)
        whole = dict.fromkeys((-1, *self._levels_at_population()), np.eye(self.k))
        shared = np.zeros_like(basis)
        for level, projector in {**self._free_projectors(), **whole}.items():
            shared[codes == level] = basis[codes == level] @ projector
        rows, beyond = self._level_rows(basis - shared, codes), np.flatnonzero(held != numeric)
        shared[beyond] += self.marginal_basis(numeric[beyond]) - basis[beyond]
        at = np.flatnonzero(shared.any(axis=1))
        rows[at] += shared[at] @ common
        return rows

    def _level_rows(self, basis: NDArray, codes: NDArray) -> NDArray[np.float64]:
        """Place each row's ``basis`` into its level's columns (or ``-basis`` across all blocks for the last ``sz`` level).

        Rows of a curveless level assigned to this term place ``1.0`` in their level column.
        """
        curves, columns = self._widths
        result = np.zeros((len(basis), curves * self.k + columns), dtype=np.float64)
        place = pd.Index(self._curved).get_indexer(codes) if self._curveless else codes
        free_rows = np.flatnonzero((place >= 0) & (place < curves))
        if len(free_rows):
            at = place[free_rows, None] * self.k + np.arange(self.k)[None, :]
            result[free_rows[:, None], at] = basis[free_rows]
        if self.basis == "sz" and curves:
            final_rows = np.flatnonzero(place == curves)
            result[final_rows, : curves * self.k] = np.tile(-basis[final_rows], (1, curves))
        held = pd.Index(self._level_columns).get_indexer(codes)
        rows = np.flatnonzero(held >= 0)
        result[rows, curves * self.k + held[rows]] = 1.0
        return result

    def reconstruct(self, beta: NDArray) -> dict[str, Any]:
        """Return fitted natural-basis coefficients by level.

        When ``sz`` levels are excluded from the population curve (for example
        because they are thin, separated, or have zero weight), each level's
        coefficients are returned as its deviation from the identified
        population curve, and the result includes ``population_offset`` (which
        the reported main-effect curve adds as ``b(x)' c``).

        Under ``basis="sz"`` without ``select=True``, ``b(x) @ coef`` matches predictions inside
        each level's positive-weight training range only; beyond that range the deviation holds
        constant at the nearest endpoint (``_on_own_rows``), as ``factor_smooth()`` reports.
        """
        blocks = self._level_blocks(beta)
        extra: dict[str, Any] = {}
        if self.basis == "sz" and self._has_population_offset:
            identified, offset = self._identified_blocks(blocks)
            blocks = identified - offset[None, :]
            extra["population_offset"] = offset
        return {
            "variable": self.variable,
            "group": self.group,
            "basis": self.basis,
            "levels": self._levels.copy(),
            "coefficients": {
                level: block.copy() for level, block in zip(self._levels, blocks, strict=True)
            },
            **extra,
        }


def population_curve_terms(name: Any, interaction_specs: Any) -> list[tuple[Any, FactorSmooth]]:
    """``(interaction name, spec)`` of the ``sz`` terms that move feature ``name``'s population curve.

    An ``sz`` term on ``x`` needs the global Spline on ``x`` and, with levels
    left out of its population (``FactorSmooth._population_map``), its
    population curve is ``main(x) + b(x)' c``: the reported main-effect curve
    carries ``b(x)' c``.
    """
    return [
        (key, spec)
        for key, spec in (interaction_specs or {}).items()
        if isinstance(spec, FactorSmooth)
        and spec.basis == "sz"
        and spec.variable == name
        and spec._left_out
    ]


def population_curve_level_constants(
    terms: list[tuple[Any, FactorSmooth]], groups: Any, width: int
) -> sp.csr_matrix:
    """Disjoint level-constant directions in the free sz blocks, in fitted coordinates."""
    rows, columns, values = [], [], []
    count = 0
    for key, spec in terms:
        term_groups = [group for group in groups if group.feature_name == key]
        if not term_groups:
            continue
        term_cols = np.concatenate([np.arange(group.start, group.end) for group in term_groups])
        if len(term_cols) != (len(spec._levels) - 1) * spec.k:
            continue
        unit = spec._lowest_order_null_space(1)[:, 0]
        unit = unit / np.linalg.norm(unit)
        free = len(spec._levels) - 1
        rows.extend(term_cols)
        columns.extend(np.repeat(np.arange(count, count + free), spec.k))
        values.extend(np.tile(unit, free))
        count += free
    return sp.csr_matrix((values, (rows, columns)), shape=(width, count))


def share_group_levels(specs: Any) -> None:
    """Decide once, for the ``sz`` terms on each group, which levels they treat alike, and who folds.

    ``specs`` are one model's (or one SuperLSS predictor's) interaction specs in
    interaction order, each with its record (``FactorSmooth._record_unidentified_levels``).
    Every level's constant in each ``sz`` term on a group aliases its constant in
    every other and in a redundant main term, so what one term decides about a
    level binds all of them:

    - a level one term holds at the population (``_levels_at_population``) has no
      row in the limiting conditional model, so none of its coefficients is
      identified there (Correia, Guimaraes & Zylkin 2021, Proposition 3(b)): every
      term holds it (``_group_held``);
    - a level one term leaves out of its population mean (``_left_out``), or does
      not know, is left out by every term (``_group_left_out``);
    - one term per group, the first with a population offset, folds the redundant
      main term's values into its levels (``_folds_group_term``).

    Only terms with the 0.41 lowest-order projector (``_free_complement``) take
    part; any other is cleared.
    """
    terms = [spec for spec in specs if isinstance(spec, FactorSmooth) and spec.basis == "sz"]
    for spec in terms:
        spec._group_left_out = spec._group_held = ()
        spec._folds_group = False
    terms = [spec for spec in terms if getattr(spec, "_free_complement", "") == "lowest_order"]
    left_out: dict[Any, set] = {}
    held: dict[Any, set] = {}
    known: dict[Any, tuple[set, set]] = {}
    for spec in terms:
        left_out.setdefault(spec.group, set()).update(spec._levels[c] for c in spec._left_out)
        held.setdefault(spec.group, set()).update(
            spec._levels[c] for c in spec._levels_at_population()
        )
        labels = set(spec._levels)
        every, some = known.get(spec.group, (labels, set()))
        known[spec.group] = (every & labels, some | labels)
    for group, (every, some) in known.items():
        left_out[group] |= some - every
    for spec in terms:
        codes = spec._curved.tolist()
        spec._group_left_out = tuple(c for c in codes if spec._levels[c] in left_out[spec.group])
        spec._group_held = tuple(c for c in codes if spec._levels[c] in held[spec.group])
    folded: set = set()
    for spec in terms:
        if spec._has_population_offset and spec.group not in folded:
            spec._folds_group = True
            folded.add(spec.group)


def at_each_level(call: Any, levels: Any) -> list:
    """``call(labels)`` read at each level: its value, or ``None`` where the term refuses the level.

    The labels go in together first; if the term refuses any it is asked
    again one level at a time.  Internal scoring, not the caller's rows, so
    the term's unseen-level warnings are silenced.
    """
    labels = np.asarray(list(levels), dtype=object)
    with quiet_warnings():
        try:
            return list(call(labels))
        except ValueError:
            pass
        found: list = []
        for index in range(len(labels)):
            try:
                found.append(call(labels[index : index + 1])[0])
            except ValueError:
                found.append(None)
    return found


def group_term_level_values(score: Any, levels: Any) -> NDArray[np.float64]:
    """A redundant group term's value at each of an ``sz`` term's levels (``level_constants``).

    ``score(labels)`` scores the group term on rows of those labels.  A level
    the term does not know (a ``levels=`` level with no rows, say) takes the
    value an unseen row gets, which an ``unseen="error"`` policy does not
    give: 0, as under ``unseen="base"``.  Every path that reads the group
    term at an ``sz`` level, in a prediction or a report, reads it here.
    """
    found = at_each_level(
        lambda labels: np.asarray(score(labels), dtype=np.float64).ravel(), levels
    )
    return np.array([0.0 if value is None else value for value in found], dtype=np.float64)


def group_term_report_levels(spec: Any, levels: Any) -> list:
    """The label each of an ``sz`` term's levels carries in main term ``spec``'s reports, or ``None``.

    The term resolves a label as it does to score it: an
    ``OrderedCategorical`` puts the data's spelling into its declaration's
    (``0`` for declared ``"0"``), and a level the term does not know has no
    row in its tables.
    """
    from superglm.features.ordered_categorical import OrderedCategorical

    resolve = (
        spec._resolved_labels
        if isinstance(spec, OrderedCategorical)
        else spec._resolve_predict_labels
    )
    return at_each_level(resolve, levels)


def held_group_levels(name: Any, interaction_specs: Any) -> tuple[tuple, tuple] | None:
    """``(held, identified)``: main term ``name``'s levels an sz term on it folds, and those it averages.

    ``predict`` reads a redundant main term on an sz group into the folding
    term's level lines (``share_group_levels``, ``_score_identified``):
    beside the sz term scored without the fold, it predicts a held level
    (``_levels_at_population``) at the main term's mean over the levels the
    population averages (not ``_left_out``), and every other level at its own
    value, because a thin or partly separated level's projector leaves its
    constant to its rows (``_free_projectors``).  So every report of the main
    term reads its held levels at that mean, and every report of the sz term
    reads it unfolded.  ``None`` when no sz term folds ``name``, or none of its
    levels is held or identified (with none identified the population is a
    convention, ``_population_map``).
    """
    for spec in (interaction_specs or {}).values():
        if isinstance(spec, FactorSmooth) and spec.group == name and spec._folds_group_term:
            held = tuple(spec._levels[c] for c in spec._levels_at_population())
            left_out = spec._left_out
            identified = tuple(level for c, level in enumerate(spec._levels) if c not in left_out)
            return (held, identified) if held and identified else None
    return None


def with_held_group_levels(
    raw: dict[str, Any], name: Any, interaction_specs: Any, spec: Any, beta: NDArray
) -> dict[str, Any]:
    """A main term's reconstruction with its held levels at the identified mean (``held_group_levels``).

    Reads ``Categorical`` and ``OrderedCategorical`` level tables; their
    values are against the base level, which the mean carries unchanged.
    ``spec`` is the main term and ``beta`` its coefficients.  The mean is
    ``predict``'s: the term scored at the sz term's levels through
    ``group_term_level_values`` (a level it does not know takes its unseen
    value), less its value at the base level, and a held level is found in
    the table under the label the term resolves it to
    (``group_term_report_levels``).  A grouped term keeps its own values: its
    table has one row per group, where ``predict`` predicts each level.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.ordered_categorical import OrderedCategorical

    record = held_group_levels(name, interaction_specs)
    if (
        record is None
        or not isinstance(spec, Categorical | OrderedCategorical)
        or spec._grouping is not None
    ):
        return raw
    held, identified = record
    scores = group_term_level_values(
        lambda labels: spec.score(labels, beta), [*identified, spec._base_level]
    )
    mean = float(np.mean(scores[:-1]) - scores[-1])
    keys = group_term_report_levels(spec, held)
    shifted = dict(raw)
    for log_key, key in (
        ("log_relativities", "relativities"),
        ("level_log_relativities", "level_relativities"),
    ):
        table = raw.get(log_key)
        if not isinstance(table, dict):
            continue
        rows = [k for k in keys if k in table]
        if not rows:
            continue
        shifted[log_key] = {**table, **dict.fromkeys(rows, mean)}
        shifted[key] = {**raw[key], **dict.fromkeys(rows, float(np.exp(mean)))}
    return shifted


def _population_level(term: FactorSmooth, spec: Any) -> NDArray[np.float64]:
    """Return the length-``k`` weight vector ``q`` assigning ``q' c`` to the intercept.

    ``c`` is ``term``'s population-offset coefficient vector in its marginal basis
    (``_population_contrast``). Thin ``sz`` levels leave free whichever part of the
    penalty null space ``N_P`` the main effect ``spec`` can represent. On that
    representable subspace, ``q`` matches the constant projection beside ``spec``
    (least squares across the training range) so traded constants cancel; on the
    remainder, such as a slope across a flat stretch, it takes the training-row mean.
    """
    null = np.asarray(term._population_null_space)
    ends = cast(Any, term._spline).fitted_boundary
    places = [*ends, *getattr(spec, "_knots", ()), *(point.at for point in points_of(spec))]
    cuts = np.unique(np.clip(places, *ends))
    degrees = getattr(spec, "degrees", None) or (getattr(spec, "degree", 1),)
    n = 1 + max(*degrees, null.shape[1])
    x = (cuts[:-1, None] + np.outer(np.diff(cuts), (np.arange(n) + 0.5) / n)).ravel()
    main = np.column_stack([np.ones(len(x)), spec.transform(x)])
    lines = term.marginal_basis(x) @ null
    beside = np.linalg.lstsq(main, lines, rcond=None)[0]
    _, missed, turn = np.linalg.svd(lines - main @ beside, full_matrices=False)
    drawn = turn[missed <= 1e-8 * np.linalg.norm(lines)]
    mean = term._lowest_order_null_space(1)[:, 0]
    return mean + null @ (drawn.T @ (drawn @ (beside[0] - null.T @ mean)))


def population_curve_columns(
    name: Any,
    spec: Any,
    x: NDArray,
    interaction_specs: Any,
    blocks: Any,
    width: int,
    *,
    intercept: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return ``(rows, parts)`` giving the ``sz`` population offset added to main curve ``name``.

    At evaluation points ``x``, the reported main curve equals its own columns'
    curve plus ``rows @ (parts.T @ beta)``; returns ``None`` if no active ``sz``
    term shifts it (``population_curve_terms``). ``spec`` is the main term and
    ``blocks`` maps each interaction key to its slice within the ``width``
    coefficients. When ``intercept`` is true, ``rows`` subtracts
    ``_population_level`` from each term's ``b(x)`` so the intercept takes that
    constant; without an intercept, the constant stays in the curve.
    """
    terms = population_curve_terms(name, interaction_specs)
    if not terms or any(key not in blocks for key, _ in terms):
        return None
    rows, parts = [], []
    for key, term in terms:
        rows.append(term.marginal_basis(x) - (_population_level(term, spec) if intercept else 0.0))
        part = np.zeros((width, term.k))
        part[blocks[key]] = cast(NDArray, term._population_contrast()).T
        parts.append(part)
    return np.hstack(rows), np.hstack(parts)


def population_curve_contrasts(
    own: NDArray, columns: NDArray, added: NDArray, parts: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(scores, contrasts)`` such that the reported curve is ``scores @ (contrasts.T @ beta)``.

    ``own`` holds the main term's evaluation rows on coefficient indices ``columns``;
    ``added`` and ``parts`` come from ``population_curve_columns``. Projecting onto
    the singular directions cancels any constant or slope traded between the main
    effect and the ``sz`` levels inside ``contrasts`` before applying a covariance,
    avoiding rounding loss when a near-separated level inflates that direction's variance.
    """
    place = np.zeros((len(parts), len(columns)))
    place[columns, np.arange(len(columns))] = 1.0
    left, size, turn = np.linalg.svd(np.hstack([own, added]), full_matrices=False)
    return left * size, np.hstack([place, parts]) @ turn.T


def population_curve_shift(
    name: Any, spec: Any, x: NDArray, interaction_specs: Any, groups: Any, beta: NDArray
) -> NDArray[np.float64] | float:
    """Return what active ``sz`` terms add to main curve ``name`` at ``x``, or ``0.0`` if none."""
    blocks = {group.feature_name: group.sl for group in groups}
    columns = population_curve_columns(name, spec, x, interaction_specs, blocks, len(beta))
    return 0.0 if columns is None else columns[0] @ (columns[1].T @ beta)


def population_intercept(
    specs: Any, interaction_specs: Any, blocks: Any, width: int
) -> NDArray[np.float64]:
    """Return the contrast of ``beta`` added to the fitted intercept for reported ``sz`` curves.

    Aggregates ``_population_level`` across every main term in ``specs`` that has
    active ``sz`` population-curve interactions in ``blocks``, returning zeros if
    none applies.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.random_effect import RandomEffect

    contrast = np.zeros(width)
    for name, spec in specs.items():
        if isinstance(spec, Categorical | OrderedCategorical | RandomEffect):
            continue  # Discrete level terms have no curve for an ``sz`` smooth to shift.
        for key, term in population_curve_terms(name, interaction_specs):
            if key in blocks:
                population = cast(NDArray, term._population_contrast())
                contrast[blocks[key]] = _population_level(term, spec) @ population
    return contrast


def with_population_curve(
    raw: dict[str, Any], name: Any, interaction_specs: Any, groups: Any, beta: NDArray, spec: Any
) -> dict[str, Any]:
    """A main-effect curve shifted onto its ``sz`` terms' population curve.

    With ``sz`` levels left out of the population the curve the model
    predicts for the population is ``main(x) + b(x)' c``
    (``population_curve_shift``), so every report of the main effect's curve
    (relativities, reconstruct, term inference, bands) is that one; a curve
    no ``sz`` term moves is returned as it is.  A main term an ``sz`` term
    folds reports its held levels as ``predict`` predicts them
    (``with_held_group_levels``); ``spec`` is the main term and ``beta`` the
    full coefficient vector.
    """
    from superglm.features.interaction import slopes_at_averages

    own = np.concatenate([beta[g.sl] for g in groups if g.feature_name == name])
    raw = with_held_group_levels(raw, name, interaction_specs, spec, own)
    # Evaluate categorical levels at the training average of any per-level numeric slope.
    if added := slopes_at_averages(name, interaction_specs, groups, beta):
        log = {lv: at + added.get(lv, 0.0) for lv, at in raw["log_relativities"].items()}
        relativities = {lv: float(np.exp(at)) for lv, at in log.items()}
        return {**raw, "log_relativities": log, "relativities": relativities}
    if "x" not in raw or "log_relativity" not in raw:
        return raw
    if not population_curve_terms(name, interaction_specs):
        return raw
    shift = population_curve_shift(name, spec, raw["x"], interaction_specs, groups, beta)
    shifted = dict(raw)
    shifted["log_relativity"] = np.asarray(raw["log_relativity"], dtype=np.float64) + shift
    shifted["relativity"] = np.exp(shifted["log_relativity"])
    return shifted


__all__ = ["FactorSmooth"]
