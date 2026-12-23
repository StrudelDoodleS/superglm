"""Per-group matrix wrappers for sparse/dense BCD operations.

Five wrapper types with the same interface:
- DenseGroupMatrix: numeric features (single column) or dense fallback
- SparseGroupMatrix: categoricals, non-SSP splines
- SparseSSPGroupMatrix: SSP splines (factored: sparse B + dense R_inv)
- DiscretizedSSPGroupMatrix: discretized SSP splines (binned B_unique + index)
- DiscretizedSCOPGroupMatrix: discretized SCOP monotone splines (centered design at bin centers)

DesignMatrix holds the list and provides full-matrix matvec/rmatvec.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ._group_matrix import _group_matrix_algebra
from ._group_matrix._cross_matrix_execution import (
    CrossMatrixExecutionPlan as CrossMatrixExecutionPlan,
)
from ._group_matrix._group_matrix_core import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    FactorSmoothGroupMatrix,
    RandomEffectGroupMatrix,
    SparseGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from ._group_matrix._group_matrix_core import (
    penalty_coordinate_map as penalty_coordinate_map,
)
from ._group_matrix._group_matrix_discretized import (
    DiscretizedSCOPGroupMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from ._group_matrix._group_matrix_execution import MatrixExecutionPlan
from ._group_matrix._group_matrix_kernels import (
    _disc_disc_2d_hist as _kernel_disc_disc_2d_hist,
)
from ._group_matrix._group_matrix_kernels import _level_sums, _native
from ._group_matrix._row_products import row_products
from ._parallel import pooled_passes
from ._roundoff import gamma_up

DenseGroupMatrix.__module__ = __name__
SparseGroupMatrix.__module__ = __name__
CategoricalGroupMatrix.__module__ = __name__
RandomEffectGroupMatrix.__module__ = __name__
FactorSmoothGroupMatrix.__module__ = __name__
SparseSSPGroupMatrix.__module__ = __name__
SplineCategoricalGroupMatrix.__module__ = __name__
DiscretizedSSPGroupMatrix.__module__ = __name__
SupportCompressedSSPGroupMatrix.__module__ = __name__
DiscretizedSCOPGroupMatrix.__module__ = __name__
DiscretizedSplineCategoricalGroupMatrix.__module__ = __name__
SupportCompressedSplineCategoricalGroupMatrix.__module__ = __name__
DiscretizedTensorGroupMatrix.__module__ = __name__


GroupMatrix = (
    DenseGroupMatrix
    | SparseGroupMatrix
    | CategoricalGroupMatrix
    | RandomEffectGroupMatrix
    | FactorSmoothGroupMatrix
    | SparseSSPGroupMatrix
    | SplineCategoricalGroupMatrix
    | DiscretizedSSPGroupMatrix
    | DiscretizedSCOPGroupMatrix
    | DiscretizedSplineCategoricalGroupMatrix
    | DiscretizedTensorGroupMatrix
)

# The histogram cell caps live in _group_matrix_algebra, where they are read;
# they are not duplicated here, since patching a copy would do nothing.


def _disc_disc_2d_hist(
    bin_idx_i: NDArray, bin_idx_j: NDArray, W: NDArray, n_bins_i: int, n_bins_j: int
) -> NDArray:
    """Compatibility wrapper for the fused discretized 2D histogram kernel."""
    return cast(
        NDArray,
        _kernel_disc_disc_2d_hist(
            _native(bin_idx_i), _native(bin_idx_j), _native(W), n_bins_i, n_bins_j
        ),
    )


def _cross_gram(
    gm_i: GroupMatrix,
    gm_j: GroupMatrix,
    W: NDArray,
    profile: dict | None = None,
) -> NDArray:
    """Compatibility wrapper for the private cross-gram helper."""
    return _group_matrix_algebra._cross_gram(gm_i, gm_j, W, profile=profile)


class _LazyTabmatSplit:
    """Unpickle compatibility shell for pre-0.46 saved DesignMatrix pickles."""

    __slots__ = ("built", "group_matrices", "split")

    def __setstate__(self, _state: Any) -> None:
        pass


class _LazyRawSplineTabmatPlan:
    """Unpickle compatibility shell for pre-0.46 saved DesignMatrix pickles."""

    __slots__ = ("built", "group_matrices", "n", "plan")

    def __setstate__(self, _state: Any) -> None:
        pass


def _null_column_rounding(gm: GroupMatrix, W: NDArray | None) -> tuple[NDArray, NDArray] | None:
    """``(null, bound)``: a spline block's unpenalised columns ``B r_j`` and ``null_column_weighted_rounding``'s.

    In term coordinates (``term_roots``) column ``j`` is unpenalised when
    ``R_inv_local`` holds it on the axes every penalty root leaves at zero;
    only the rows identify it. A sparse block stores its data rows, a
    discretized one its bins, which carry their rows' summed weight. With
    ``W`` ``None``, the largest stored row's bound. ``None`` for any other block.
    """
    if not isinstance(gm, SparseSSPGroupMatrix | DiscretizedSSPGroupMatrix) or isinstance(
        gm, DiscretizedTensorGroupMatrix
    ):
        return None
    roots, local = gm.term_roots, gm.R_inv_local
    if not roots or local is None:
        return None
    reached = np.any(np.vstack(list(roots.values())) != 0.0, axis=0)
    null = ~np.any(local[reached] != 0.0, axis=0)
    if not np.any(null):
        return None
    # each coefficient's largest magnitude among itself and its two neighbours
    near = np.pad(np.abs(gm.R_inv[:, null]), ((1, 1), (0, 0)))
    reach = np.maximum(near[1:-1], np.maximum(near[:-2], near[2:]))
    if isinstance(gm, SparseSSPGroupMatrix):
        terms, weight = abs(gm.B) @ reach, W
    else:
        terms = np.abs(gm.B_unique) @ reach
        weight = None if W is None else np.bincount(gm.bin_idx, weights=W, minlength=gm.n_bins)
    if weight is None:
        size = np.max(terms, axis=0)
    else:
        kept = weight > 0  # a row of zero weight adds nothing, though its square overflows
        size = np.sqrt(weight[kept] @ np.square(terms[kept]))
    return null, gamma_up(4 * gm.R_inv.shape[0]) * size


class DesignMatrix:
    """Container for per-group matrices. Provides full-matrix operations."""

    def __init__(self, group_matrices: list[GroupMatrix], n: int, p: int):
        matrices = tuple(group_matrices)
        grouped_shape = (
            n if not matrices else matrices[0].shape[0],
            sum(matrix.shape[1] for matrix in matrices),
        )
        rows_match = all(matrix.shape[0] == n for matrix in matrices)
        if not rows_match or grouped_shape != (n, p):
            actual_rows: int | str = grouped_shape[0] if rows_match else "inconsistent"
            raise ValueError(
                f"declared design shape {(n, p)} does not match grouped shape "
                f"{(actual_rows, grouped_shape[1])}"
            )
        self.group_matrices = matrices
        self.n = n
        self.p = p
        self.shape = (n, p)
        self._execution_plan: MatrixExecutionPlan | None = None
        self._centered_pattern_plan = None
        self._centered_solver_supports = None
        self._structured_layout_cache: dict[object, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Serialize durable matrix state without rebuildable caches."""
        state = self.__dict__.copy()
        state["_execution_plan"] = None
        state["_structured_layout_cache"] = {}
        state["_centered_pattern_plan"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore current and legacy saved DesignMatrix pickles."""
        state = state.copy()
        for legacy_key in (
            "_tabmat_split",
            "_tabmat_built",
            "_tabmat_holder",
            "_raw_spline_tabmat_holder",
            "_tabmat_centering_candidate",
            "_tabmat_vector_candidate",
            "_mixed_centering_execution_plan",
            "_mixed_bin_space_centering_plan",
            "_mixed_bin_space_centering_plan_attempted",
            "_scalar_structured_layout_cache",
        ):
            state.pop(legacy_key, None)
        state["group_matrices"] = tuple(state["group_matrices"])
        state["_execution_plan"] = None
        state["_structured_layout_cache"] = {}
        # Rebuilt from the codes on first use, never read from a pickle: one
        # written before the pattern key was exact past 2**53 holds a wrong plan.
        state["_centered_pattern_plan"] = None
        state.setdefault("_centered_solver_supports", None)
        self.__dict__.update(state)

    @cached_property
    def null_column_rounding(self) -> NDArray | None:
        """``gamma_(4K) max_i |b_i| r+_j`` on each spline's unpenalised columns, 0 elsewhere; ``None`` if none.

        The largest stored row's rounding (``null_column_weighted_rounding``)
        per unit weight, so ``sqrt(sum W)`` times it bounds that rounding for
        any ``W >= 0``. A block's rows and maps are fixed at construction, so
        one evaluation serves every fit of this design.
        """
        return self._null_column_bound(None)

    def null_column_weighted_rounding(self, W: NDArray) -> NDArray:
        """``gamma_(4K) sqrt(sum_i W_i (|b_i| r+_j)^2)`` on the same columns: the rows ``W`` keeps.

        ``r+_j`` holds each coefficient's largest magnitude among itself and
        its two neighbours in ``r_j``. Row ``i`` of column ``B r_j`` rounds by
        ``gamma_K |b_i| |r_j|`` in the product with ``r_j`` and by about as
        much again in its basis values. A B-spline value adds nonnegative
        terms within the knots, so it rounds by ``u`` of itself (Cox's bound
        grows with the degree, below ``K``). A cardinal value just below knot
        ``k`` is ``1 - t`` after ``t`` rounds: it rounds by ``u`` of the row,
        not of itself, and meets ``r_j`` at ``k - 1``, which ``r+`` holds
        beside the row's entry of about one at ``k``; its cubic terms'
        rounding meets an unpenalised map, which is affine, as ``M r_j = 0``.
        The weighted centre rounds by at most the rows' weighted root mean
        square (Cauchy-Schwarz): ``gamma_(4K)`` in all (Higham 2002, 3.1). A
        row of zero weight adds nothing, however large. One pass. The stored
        map ``r_j`` is taken as given: its own distance from the declared
        polynomials is part of the design, a spline, not rounding.
        """
        bound = self._null_column_bound(np.asarray(W, dtype=np.float64))
        return np.zeros(self.p) if bound is None else bound

    def _null_column_bound(self, W: NDArray | None) -> NDArray | None:
        """``null_column_weighted_rounding(W)``, or with ``W`` ``None`` the per-unit-weight maximum."""
        bound, found = np.zeros(self.p), False
        starts = np.cumsum([0] + [gm.shape[1] for gm in self.group_matrices])[:-1]
        for gm, start in zip(self.group_matrices, starts, strict=True):
            part = _null_column_rounding(gm, W)
            if part is not None:
                bound[start + np.flatnonzero(part[0])] = part[1]
                found = True
        return bound if found else None

    @property
    def execution_plan(self) -> MatrixExecutionPlan:
        """Return the cached backend-neutral matrix execution plan."""
        plan = self._execution_plan
        if plan is None:
            plan = MatrixExecutionPlan(self.group_matrices, n=self.n)
            if plan.shape != self.shape:
                raise ValueError(
                    f"declared design shape {self.shape} does not match grouped shape {plan.shape}"
                )
            self._execution_plan = plan
        return plan

    def matvec(self, beta: NDArray) -> NDArray:
        """X @ beta, every group's rows summed in design order (``_row_products``)."""
        return row_products(self.group_matrices, self.n, beta)

    def rmatvec(self, w: NDArray) -> NDArray:
        """X.T @ w via per-group rmatvecs, a group to a thread on a long design."""
        result = np.zeros(self.p)
        stops = np.cumsum([gm.shape[1] for gm in self.group_matrices], dtype=np.intp)

        def fill(index: int) -> None:
            gm = self.group_matrices[index]
            result[stops[index] - gm.shape[1] : stops[index]] = gm.rmatvec(w)

        # Helpers wait for a named kernel, so it is named only where some group's product runs it.
        by_level = any(
            isinstance(gm, CategoricalGroupMatrix | DiscretizedSSPGroupMatrix)
            and not isinstance(gm, DiscretizedTensorGroupMatrix)
            for gm in self.group_matrices
        )
        kernels = (_level_sums,) if by_level else ()
        pooled_passes(fill, list(range(len(stops))), self.n, kernels=kernels)
        return result

    def toarray(self) -> NDArray:
        """Concatenate per-group arrays into full (n, p) dense matrix."""
        return np.hstack([gm.toarray() for gm in self.group_matrices])

    def row_subset(self, idx: NDArray) -> DesignMatrix:
        """Return a new DesignMatrix with only the rows at idx."""
        return DesignMatrix(
            [gm.row_subset(idx) for gm in self.group_matrices],
            len(idx),
            self.p,
        )
