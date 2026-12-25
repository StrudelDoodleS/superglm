"""Covariance accessors and penalty assembly for the penalised Hessian.

These depend only on numpy, scipy, group_matrix and types, so inference and
metrics can both import them. The accessors apply an inverse only through a
factorisation handed to them; coefficient covariance is published by
``model/state_ops.py`` and ``inference/metrics.py``, which call
``_active_penalty_matrix`` for the ``S`` half.
"""

from __future__ import annotations

import copy
from functools import cached_property

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from superglm.group_matrix import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from superglm.solvers._structured.balance_tree import ProfiledSumToZeroTreeFactor
from superglm.solvers._structured.block_leaves import (
    ProfiledFactorSmoothLeafFactor,
)
from superglm.solvers._structured.factors import _ProfiledInterceptFactor
from superglm.solvers._structured.nested import (
    ProfiledNestedSchurFactor,
)
from superglm.solvers.hessian_factor import (
    HessianFactor,
    _expanded_component_omega,
    _right_multiply_component_omega,
)
from superglm.types import GroupSlice


def _selector_indices(selector, size: int) -> tuple[NDArray[np.intp], bool]:
    """Normalize one NumPy-style selector to explicit integer indices."""
    if isinstance(selector, slice):
        return np.arange(size, dtype=np.intp)[selector], False
    values = np.asarray(selector)
    scalar = values.ndim == 0
    if values.dtype == bool:
        if values.ndim != 1 or values.shape[0] != size:
            raise IndexError(
                "boolean covariance index must be one-dimensional and match "
                f"the indexed dimension of {size}"
            )
        values = np.flatnonzero(values)
    else:
        values = values.astype(np.intp, copy=False).ravel()
    values = np.where(values < 0, values + size, values).astype(np.intp, copy=False)
    if np.any((values < 0) | (values >= size)):
        raise IndexError("covariance index is outside the matrix dimensions")
    return values, scalar


class _SelectedBlockAccess:
    """NumPy-style ``covariance[rows, columns]`` and ``np.asarray`` over ``selected_block``."""

    shape: tuple[int, ...]

    def selected_block(self, indices: NDArray) -> NDArray:
        raise NotImplementedError

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError("covariance access requires row and column selectors")
        rows, row_scalar = _selector_indices(key[0], self.shape[0])
        columns, column_scalar = _selector_indices(key[1], self.shape[1])
        selected = np.unique(np.concatenate((rows, columns)))
        block = self.selected_block(selected)
        positions = np.full(self.shape[0], -1, dtype=np.intp)
        positions[selected] = np.arange(len(selected))
        result = block[np.ix_(positions[rows], positions[columns])]
        if row_scalar and column_scalar:
            return float(result[0, 0])
        if row_scalar:
            return result[0]
        if column_scalar:
            return result[:, 0]
        return result

    def __array__(self, dtype=None, copy=None) -> NDArray:
        del copy
        values = self.selected_block(np.arange(self.shape[0], dtype=np.intp))
        return values.astype(dtype, copy=False) if dtype is not None else values


class BinaryScaledCovariance(_SelectedBlockAccess):
    """A covariance whose standard errors fit binary64 but entries may not.

    The fitted model's existing covariance view owns this pair for the same
    lifetime as its retained factor. ``base`` uses the solver unit. Consumers
    taking square roots read the pair before materializing physical entries.
    """

    def __init__(self, base, exponent: int):
        self.base = base
        self.exponent = exponent
        self.shape = base.shape

    def selected_block(self, indices):
        with np.errstate(over="ignore"):
            return np.ldexp(covariance_selected_block(self.base, indices), self.exponent)

    def selected_diagonal(self, indices):
        with np.errstate(over="ignore"):
            return np.ldexp(covariance_selected_diagonal(self.base, indices), self.exponent)


class StructuredSlopeCovarianceAccessor(_SelectedBlockAccess):
    """Selected access to a compact profiled slope covariance."""

    backend = "structured"

    def __init__(
        self,
        factor: HessianFactor | _SlopesOf,
        *,
        scale: float = 1.0,
    ):
        self.factor = factor
        self.scale = float(scale)
        self.shape = factor.shape
        self.ndim = 2

    def scaled(self, scale: float) -> StructuredSlopeCovarianceAccessor:
        return StructuredSlopeCovarianceAccessor(self.factor, scale=self.scale * float(scale))

    def selected_block(self, indices: NDArray) -> NDArray:
        selected = np.asarray(indices, dtype=np.intp)
        return self.scale * self.factor.selected_inverse_block(selected)

    def selected_diagonal(self, indices: NDArray) -> NDArray:
        selected = np.asarray(indices, dtype=np.intp)
        return self.scale * self.factor.selected_inverse_diagonal(selected)

    def solve(self, rhs: NDArray) -> NDArray:
        return self.scale * self.factor.solve(rhs)

    def trace(self) -> float:
        indices = np.arange(self.shape[0], dtype=np.intp)
        return float(np.sum(self.selected_diagonal(indices)))


def penalty_times(component, values: NDArray) -> NDArray:
    """Multiply ``values`` by a grouped penalty component's ``Omega`` without expanding across levels."""
    if component.penalty_kind == "identity":
        return values
    rows = values.reshape(len(values), -1).T
    product = _right_multiply_component_omega(rows, component, component.omega_ssp, len(values))
    return product.T.reshape(values.shape)


#: Byte budget for one dense solve block when evaluating ``sz`` row quadratic forms.
_SOLVED_BYTES = 1 << 20


class _WithGroupPart:
    """View of an augmented factor with inverse ``B`` evaluated as ``B + B M B``.

    ``M`` is the sum of ``weight * Omega`` over ``pieces``, where each piece
    pairs a penalty component (sliced in factor coordinates, intercept first)
    with its scalar weight.
    """

    def __init__(self, factor, pieces: list):
        self.factor, self.pieces, self.shape = factor, pieces, factor.shape
        self.max_structured_inverse_block = factor.max_structured_inverse_block

    def __getstate__(self) -> dict:
        # Factors from another state format rebuild on unpickling, so drop cached halves.
        return {name: value for name, value in self.__dict__.items() if name != "_halves"}

    @cached_property
    def _halves(self) -> tuple:
        """Cached penalty halves owned by this view; computed on first row query and omitted from pickles."""
        return self.factor.penalty_halves(self.pieces)

    def _times(self, solved: NDArray) -> NDArray:
        """Return ``M @ solved``."""
        product = np.zeros_like(solved)
        for component, weight in self.pieces:
            at = component.group_sl
            product[at] += weight * penalty_times(component, solved[at])
        return product

    def _block(self, contrasts: NDArray) -> NDArray:
        """Return ``contrasts.T @ B @ M @ B @ contrasts`` for dense ``(p, m)`` contrasts."""
        solved = self.factor.solve(contrasts)
        return solved.T @ self._times(solved)

    def _rows(self, rows) -> NDArray:
        """Return ``t' B M B t`` per sparse row, using structured halves when available or batched solves for ``sz``."""
        if hasattr(self.factor, "row_penalty_forms"):
            return self.factor.row_penalty_forms(rows, self._halves)
        forms, at_once = np.empty(rows.shape[0]), max(1, _SOLVED_BYTES // (8 * self.shape[0]))
        for start in range(0, len(forms), at_once):
            chunk = slice(start, start + at_once)
            solved = self.factor.solve(rows[chunk].toarray().T)
            forms[chunk] = np.sum(solved * self._times(solved), axis=0)
        return forms

    def solve(self, rhs: NDArray, **options) -> NDArray:
        solved = self.factor.solve(rhs, **options)
        return solved + self.factor.solve(self._times(solved), **options)

    def row_quadratic_forms(self, rows, *, data: bool = True) -> NDArray:
        return self.factor.row_quadratic_forms(rows, data=data) + self._rows(rows)

    def selected_inverse_block(self, indices: NDArray) -> NDArray:
        unit = np.zeros((self.shape[0], len(indices)))
        unit[indices, np.arange(len(indices))] = 1.0
        return self.factor.selected_inverse_block(indices) + self._block(unit)

    def selected_inverse_diagonal(self, indices: NDArray) -> NDArray:
        m = len(indices)
        unit = scipy.sparse.csr_array(
            (np.ones(m), (np.arange(m), indices)), shape=(m, self.shape[0])
        )
        return self.factor.selected_inverse_diagonal(indices) + self._rows(unit)

    def raw_level_inverse_block(self, level: int) -> NDArray:
        """Return one ``sz`` level's raw inverse block (the last level is minus the sum of the others)."""
        own = self.factor.structured_indices
        contrasts = np.zeros((self.shape[0], own.shape[1]))
        last = level == len(own)
        contrasts[own if last else own[level]] = (-1.0 if last else 1.0) * np.eye(own.shape[1])
        return self.factor.raw_level_inverse_block(level) + self._block(contrasts)


class _SlopesOf(_ProfiledInterceptFactor):
    """Slope-block view over ``augmented_factor`` matching a profiled factor's interface."""

    def __init__(self, profiled, augmented_factor):
        self.augmented_factor, self.shape = augmented_factor, profiled.shape
        self._solve_options = profiled._solve_options


class StructuredCovarianceAccessor(_SelectedBlockAccess):
    """Selected access to an augmented structured coefficient covariance.

    The retained factor lives in solver coordinates. ``intercept_shift`` maps
    its intercept into the canonical public coefficient state without
    materializing the full augmented inverse.
    """

    backend = "structured"

    def __init__(
        self,
        factor: (
            ProfiledFactorSmoothLeafFactor | ProfiledSumToZeroTreeFactor | ProfiledNestedSchurFactor
        ),
        *,
        intercept_shift: NDArray | None = None,
        scale: float = 1.0,
    ):
        self.factor = factor
        self.augmented_factor = factor.augmented_factor
        p = factor.shape[0]
        if intercept_shift is None:
            intercept_shift = np.zeros(p, dtype=np.float64)
        shift = np.array(intercept_shift, dtype=np.float64, copy=True)
        if shift.shape != (p,):
            raise ValueError(f"intercept_shift must have shape ({p},).")
        shift.setflags(write=False)
        self.intercept_shift = shift
        self.scale = float(scale)
        self.shape = (p + 1, p + 1)
        self.ndim = 2
        self.slopes = StructuredSlopeCovarianceAccessor(factor, scale=self.scale)

    def scaled(self, scale: float) -> StructuredCovarianceAccessor:
        scaled = copy.copy(self)
        scaled.scale, scaled.slopes = self.scale * float(scale), self.slopes.scaled(scale)
        return scaled

    def with_group_part(self, pieces: list) -> StructuredCovarianceAccessor:
        """Return a shallow view reading inverse ``B`` as ``B + B M B`` while leaving ``factor`` unchanged."""
        view = copy.copy(self)
        view.augmented_factor = _WithGroupPart(self.augmented_factor, pieces)
        slopes = _SlopesOf(self.factor, view.augmented_factor)
        view.slopes = StructuredSlopeCovarianceAccessor(slopes, scale=self.scale)
        return view

    def _solver_contrasts(self, public_indices: NDArray) -> NDArray:
        selected = np.asarray(public_indices, dtype=np.intp)
        if selected.ndim != 1 or np.any((selected < 0) | (selected >= self.shape[0])):
            raise IndexError("selected augmented covariance index is out of bounds")
        contrasts = np.zeros((self.shape[0], len(selected)), dtype=np.float64)
        for column, index in enumerate(selected):
            if index == 0:
                contrasts[0, column] = 1.0
                contrasts[1:, column] = self.intercept_shift
            else:
                contrasts[index, column] = 1.0
        return contrasts

    def _check_block_request(self, selected: NDArray) -> None:
        slope_indices = selected[selected > 0] - 1
        structured = np.intersect1d(
            slope_indices,
            np.asarray(self.factor.structured_indices, dtype=np.intp).ravel(),
            assume_unique=False,
        )
        limit = self.augmented_factor.max_structured_inverse_block
        if len(structured) > limit:
            raise RuntimeError(
                "Refusing to materialize a full dominant structured covariance "
                f"block with {len(structured)} coefficients; request its diagonal or "
                "a bounded selected block instead."
            )

    def selected_block(self, indices: NDArray) -> NDArray:
        selected = np.asarray(indices, dtype=np.intp)
        self._check_block_request(selected)
        if np.all(selected > 0):
            return self.slopes.selected_block(selected - 1)
        contrasts = self._solver_contrasts(selected)
        solved = self.augmented_factor.solve(contrasts)
        return self.scale * (contrasts.T @ solved)

    def selected_diagonal(self, indices: NDArray) -> NDArray:
        selected = np.asarray(indices, dtype=np.intp)
        if selected.ndim != 1 or np.any((selected < 0) | (selected >= self.shape[0])):
            raise IndexError("selected augmented covariance index is out of bounds")
        result = np.empty(len(selected), dtype=np.float64)
        intercept_mask = selected == 0
        if np.any(intercept_mask):
            result[intercept_mask] = self.intercept_variance()
        slope_mask = ~intercept_mask
        if np.any(slope_mask):
            result[slope_mask] = self.slope_selected_diagonal(selected[slope_mask] - 1)
        return result

    def slope_selected_diagonal(self, indices: NDArray) -> NDArray:
        return self.slopes.selected_diagonal(indices)

    def intercept_variance(self) -> float:
        contrast = np.concatenate(([1.0], self.intercept_shift))
        return float(self.scale * (contrast @ self.augmented_factor.solve(contrast)))

    def intercept_cross(self, slope_indices: NDArray) -> NDArray:
        selected = np.asarray(slope_indices, dtype=np.intp)
        if selected.ndim != 1:
            raise ValueError("slope_indices must be one-dimensional")
        contrast = np.concatenate(([1.0], self.intercept_shift))
        solved = self.augmented_factor.solve(contrast)
        return self.scale * solved[selected + 1]

    def solve(self, rhs: NDArray) -> NDArray:
        values = np.asarray(rhs, dtype=np.float64)
        vector_rhs = values.ndim == 1
        if vector_rhs:
            values = values[:, None]
        if values.ndim != 2 or values.shape[0] != self.shape[0]:
            raise ValueError(f"rhs must have shape ({self.shape[0]},) or ({self.shape[0]}, m).")
        solver_rhs = np.array(values, copy=True)
        solver_rhs[1:] += self.intercept_shift[:, None] * values[0]
        solver_solution = self.augmented_factor.solve(solver_rhs)
        public_solution = np.array(solver_solution, copy=True)
        public_solution[0] += self.intercept_shift @ solver_solution[1:]
        public_solution *= self.scale
        return public_solution[:, 0] if vector_rhs else public_solution

    def quadratic_form(self, contrast: NDArray) -> float:
        values = np.asarray(contrast, dtype=np.float64)
        if values.shape != (self.shape[0],):
            raise ValueError(f"contrast must have shape ({self.shape[0]},).")
        return float(values @ self.solve(values))

    def row_forms(self, rows) -> NDArray:
        """Return ``t' V t`` per row of sparse public-coordinate contrasts ``(m, p + 1)``.

        Accepts arbitrary contrasts (not only data rows) without forming any dense block
        of the level covariance.
        """
        if np.any(self.intercept_shift):
            shift = np.concatenate(([0.0], self.intercept_shift))[None, :]
            rows = rows + rows[:, [0]] @ scipy.sparse.csr_array(shift)
        return self.scale * self.augmented_factor.row_quadratic_forms(rows, data=False)


def covariance_selected_block(covariance, indices: NDArray) -> NDArray:
    """Return one principal block from a dense or compact covariance."""
    selected = np.asarray(indices, dtype=np.intp)
    if hasattr(covariance, "selected_block"):
        return np.asarray(covariance.selected_block(selected), dtype=np.float64)
    return np.asarray(covariance[np.ix_(selected, selected)], dtype=np.float64)


def covariance_selected_diagonal(covariance, indices: NDArray) -> NDArray:
    """Return selected diagonal entries from a dense or compact covariance."""
    selected = np.asarray(indices, dtype=np.intp)
    if hasattr(covariance, "selected_diagonal"):
        return np.asarray(covariance.selected_diagonal(selected), dtype=np.float64)
    return np.diag(np.asarray(covariance))[selected]


def augmented_group_indices(active_group) -> NDArray[np.intp]:
    """An active group's rows in an augmented covariance, whose row 0 is the intercept's."""
    return np.arange(1 + active_group.start, 1 + active_group.end, dtype=np.intp)


def augmented_group_block(covariance, active_group, own: NDArray | slice = slice(None)) -> NDArray:
    """Return an active group's block of an augmented covariance, or the sub-block for ``own`` columns."""
    return covariance_selected_block(covariance, augmented_group_indices(active_group)[own])


def augmented_group_diagonal(covariance, active_group) -> NDArray:
    """An active group's variances on an augmented covariance."""
    return covariance_selected_diagonal(covariance, augmented_group_indices(active_group))


def covariance_factor_smooth_raw_level_block(
    covariance,
    public_group_indices: NDArray,
    *,
    level: int,
    n_levels: int,
    block_size: int,
    term_name: str | None = None,
) -> NDArray:
    """Return one raw-level SZ covariance from public ``K - 1`` coordinates."""
    public = np.asarray(public_group_indices, dtype=np.intp)
    expected_width = (n_levels - 1) * block_size
    if public.shape != (expected_width,):
        raise ValueError(
            "public_group_indices must contain the complete "
            f"(K - 1)k SZ block ({expected_width} entries)."
        )
    if isinstance(level, bool) or not isinstance(level, (int, np.integer)):
        raise TypeError("level must be an integer index")
    level = int(level)
    if level < 0 or level >= n_levels:
        raise IndexError("raw level index is outside the fitted level range")

    if (
        isinstance(covariance, StructuredCovarianceAccessor)
        and isinstance(
            covariance.factor,
            ProfiledSumToZeroTreeFactor,
        )
        and (term_name is None or covariance.factor.dominant_group_name == term_name)
    ):
        return covariance.scale * covariance.augmented_factor.raw_level_inverse_block(level)

    if level < n_levels - 1:
        start = level * block_size
        return covariance_selected_block(
            covariance,
            public[start : start + block_size],
        )

    public_covariance = covariance_selected_block(covariance, public)
    final_contrast = np.tile(
        -np.eye(block_size, dtype=np.float64),
        (1, n_levels - 1),
    )
    result = final_contrast @ public_covariance @ final_contrast.T
    return 0.5 * (result + result.T)


def covariance_quadratic_form(covariance, contrast: NDArray) -> float:
    """Evaluate one dense or compact covariance quadratic form."""
    if isinstance(covariance, BinaryScaledCovariance):
        value = covariance_quadratic_form(covariance.base, contrast)
        with np.errstate(over="ignore"):
            return float(np.ldexp(value, covariance.exponent))
    values = np.asarray(contrast, dtype=np.float64)
    if hasattr(covariance, "quadratic_form"):
        return float(covariance.quadratic_form(values))
    return float(values @ covariance @ values)


def covariance_slope_view(covariance, *, scale: float = 1.0):
    """Return a phi-scaled slope covariance without forcing materialization."""
    if isinstance(covariance, BinaryScaledCovariance):
        return BinaryScaledCovariance(
            covariance_slope_view(covariance.base, scale=scale), covariance.exponent
        )
    if isinstance(covariance, StructuredCovarianceAccessor):
        return covariance.scaled(scale).slopes
    return float(scale) * np.asarray(covariance)[1:, 1:]


def covariance_wald_statistic(beta, covariance):
    """Form b' V^-1 b before an overflowing covariance is materialized."""
    if isinstance(covariance, BinaryScaledCovariance):
        beta = np.ldexp(beta, -(covariance.exponent // 2))
        covariance = covariance.base
    return float(beta @ np.linalg.solve(covariance, beta))


def covariance_contrast_se(covariance, contrast):
    """Standard error of a contrast, changing units after its square root."""
    exponent = 0
    if isinstance(covariance, BinaryScaledCovariance):
        covariance, exponent = covariance.base, covariance.exponent
    se = np.sqrt(max(covariance_quadratic_form(covariance, contrast), 0.0))
    return float(np.ldexp(se, exponent // 2)) if exponent else float(se)


def own_influence(covariance, data_factor, columns) -> NDArray:
    """Return the own influence block ``F_tt = (V R'R)_tt`` for slope ``columns``.

    ``covariance`` is the augmented inverse and ``data_factor`` is the centred data factor ``R``.
    Using ``2 * edf - edf1`` would include cross-term leakage into other penalised terms rather
    than ``tr(F_tt^2)`` alone.
    """
    return covariance[1:, 1:][columns] @ (data_factor.T @ data_factor[:, columns])


def _second_diff_penalty(p: int) -> NDArray:
    """Second-difference penalty matrix D2'D2 for p basis functions."""
    D2 = np.diff(np.eye(p), n=2, axis=0)
    return D2.T @ D2


def _active_penalty_components(
    group_matrices: list,
    groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    lambda2: float | dict[str, float],
    *,
    reml_penalties: list | None = None,
    factors: bool = False,
):
    """Yield ``(columns, lam, omega)`` for each nonzero term of ``S = sum_k lam_k S_k``.

    ``columns`` is the term's slice in compact active coordinates and
    ``omega`` its ``S_k`` there; ``None`` is the identity on the slice.
    """
    from superglm.reml.penalty_algebra import (
        _penalty_component_omega_ssp,
        group_penalty_matrix,
        resolve_component_lambda,
        resolve_group_lambda,
        stored_component_root,
    )
    from superglm.solvers.centered_system import penalty_factor

    def matrix_or_root(omega):
        return penalty_factor(omega) if factors else omega

    active_by_name = {group.name: group for group in active_groups}
    if reml_penalties is not None:
        represented_group_indices = {component.group_index for component in reml_penalties}
        for component in reml_penalties:
            active_group = active_by_name.get(component.group_name)
            if active_group is None:
                continue
            gm = group_matrices[component.group_index]
            lam = lambda2[component.name] if isinstance(lambda2, dict) else lambda2
            if lam == 0:
                continue
            if component.penalty_kind == "identity":
                yield active_group.sl, lam, None
                continue
            root = stored_component_root(component) if factors else None
            if root is not None:
                yield active_group.sl, lam, root
                continue
            if factors and component.penalty_kind == "dense" and component.omega_ssp is None:
                if component.omega_raw is None:
                    raise ValueError(f"Dense penalty component {component.name!r} has no matrix.")
                suffix = component.name.removeprefix(component.group_name).removeprefix(":")
                yield (
                    active_group.sl,
                    lam,
                    group_penalty_matrix(gm, component.omega_raw, suffix, factor=True),
                )
                continue
            omega = _penalty_component_omega_ssp(component, gm, stable_congruence=True)
            assert omega is not None  # identity components were handled above
            yield (
                active_group.sl,
                lam,
                matrix_or_root(_expanded_component_omega(component, omega, active_group.size)),
            )

        for group_index, group in enumerate(groups):
            if group_index in represented_group_indices:
                continue
            active_group = active_by_name.get(group.name)
            if active_group is None or group.scop_reparameterization is None or not group.penalized:
                continue
            lam = resolve_group_lambda(lambda2, group.name)
            if lam > 0:
                yield (
                    active_group.sl,
                    lam,
                    matrix_or_root(group.scop_reparameterization.penalty_matrix()),
                )
        return

    for gm, group in zip(group_matrices, groups, strict=True):
        active_group = active_by_name.get(group.name)
        if active_group is None or not group.penalized:
            continue
        if isinstance(
            gm,
            SparseSSPGroupMatrix
            | SplineCategoricalGroupMatrix
            | DiscretizedSplineCategoricalGroupMatrix
            | DiscretizedSSPGroupMatrix,
        ):
            omega_components = getattr(gm, "omega_components", None)
            if omega_components is not None:
                for suffix, omega_j in omega_components:
                    lam_j = resolve_component_lambda(lambda2, group.name, suffix)
                    if lam_j == 0:
                        continue
                    yield (
                        active_group.sl,
                        lam_j,
                        group_penalty_matrix(gm, omega_j, suffix, factor=factors),
                    )
                continue
            lam = resolve_group_lambda(lambda2, group.name)
            if lam == 0:
                continue
            omega = gm.omega
            if omega is None:
                omega = _second_diff_penalty(gm.R_inv.shape[0])
            yield active_group.sl, lam, group_penalty_matrix(gm, omega, factor=factors)
        elif group.scop_reparameterization is not None:
            lam = resolve_group_lambda(lambda2, group.name)
            if lam == 0:
                continue
            yield (
                active_group.sl,
                lam,
                matrix_or_root(group.scop_reparameterization.penalty_matrix()),
            )


def _active_penalty_matrix(
    group_matrices: list,
    groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    lambda2: float | dict[str, float],
    *,
    S_override: NDArray | None = None,
    reml_penalties: list | None = None,
) -> NDArray:
    """Build ``S`` directly in compact active coordinates."""
    p_active = sum(group.size for group in active_groups)
    if p_active == 0:
        return np.empty((0, 0), dtype=np.float64)

    if S_override is not None:
        active_names = {group.name for group in active_groups}
        selected_columns = np.asarray(
            [
                column
                for group in groups
                if group.name in active_names
                for column in range(group.start, group.end)
            ],
            dtype=np.intp,
        )
        return np.asarray(S_override[np.ix_(selected_columns, selected_columns)], dtype=np.float64)

    S = np.zeros((p_active, p_active), dtype=np.float64)
    for columns, lam, omega in _active_penalty_components(
        group_matrices, groups, active_groups, lambda2, reml_penalties=reml_penalties
    ):
        if omega is None:
            indices = np.arange(columns.start, columns.stop, dtype=np.intp)
            S[indices, indices] += lam
        else:
            S[columns, columns] += lam * omega
    return S


def _active_penalty_root(
    group_matrices: list,
    groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    lambda2: float | dict[str, float],
    *,
    reml_penalties: list | None = None,
) -> NDArray:
    """``P = [sqrt(lam_1) R_1; sqrt(lam_2) R_2; ...]``, ``P'P = S``, from each term's own root.

    ``R_k = penalty_factor(S_k)`` resolves each term at its own scale, and
    the identity's root is ``I`` on its slice.  The root of the summed ``S``
    cuts at ``n eps ||S||``, so a term below ``eps`` times another is lost
    even where it is the only curvature, as on a face the dominant term
    leaves free.  Stacking the scaled roots never forms the sum, the special
    case of Wood's (2011, JRSS-B 73(1), sec. 3.1 and app. B) similarity
    transform needed by a product ``PZ``: no truncation acts across terms.
    """
    p_active = sum(group.size for group in active_groups)
    rows = [np.empty((0, p_active), dtype=np.float64)]
    for columns, lam, root in _active_penalty_components(
        group_matrices, groups, active_groups, lambda2, reml_penalties=reml_penalties, factors=True
    ):
        if root is None:
            root = np.eye(columns.stop - columns.start)
        embedded = np.zeros((root.shape[0], p_active), dtype=np.float64)
        embedded[:, columns] = np.sqrt(lam) * root
        rows.append(embedded)
    return np.vstack(rows)


def declared_penalty_factor(
    group_matrices, groups, active_groups, lambda2, reml_penalties, override=None
):
    """Lazy factor for one fixed solver design and smoothing weights, when a term supplies roots.

    An externally supplied matrix (including extra selection curvature) takes precedence.
    The fit owns the factor and its comparison with that matrix until its basis or weights change.
    """
    from functools import cache

    if not any(getattr(gm, "term_roots", None) for gm in group_matrices):
        return None
    args = group_matrices, groups, active_groups, lambda2

    @cache
    def get():
        if override is not None and not np.array_equal(
            override, _active_penalty_matrix(*args, reml_penalties=reml_penalties)
        ):
            return None
        return _active_penalty_root(*args, reml_penalties=reml_penalties)

    return get
