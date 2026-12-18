"""Private core group-matrix class implementations."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Literal, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._roundoff import EPS, gamma
from superglm._row_arrays import row_array
from superglm.factor_smooth_geometry import (
    adjoint_sum_to_zero_blocks,
    expand_sum_to_zero_blocks,
)

from ._group_matrix_discretized import DiscretizedSSPGroupMatrix
from ._group_matrix_kernels import (
    _csr_row_chunk,
    _csr_weighted_gram,
    _exact_ssp_moments,
    _factor_smooth_csr_dense_cross,
    _factor_smooth_csr_matvec,
    _factor_smooth_csr_rmatvec,
    _factor_smooth_csr_sufficient_stats,
    _factor_smooth_support_cell_aggregates,
    _factor_smooth_support_dense_cell_aggregates,
    _factor_smooth_support_dense_cross,
    _factor_smooth_support_matvec,
    _factor_smooth_support_rmatvec,
    _level_sums,
    _native,
    _ssp_gram_needs_exact,
)
from ._row_lookup import build_row_lookup


def penalty_coordinate_map(gm) -> NDArray:
    """The map that carries ``gm.omega`` and its components to the group's solver coordinates.

    A term held in its own coordinates (the columns of ``gm.projection``) keeps
    its penalty there, beside ``R_inv_local``, so the structure the term was
    built with (exact zero rows on its penalty's null space) reaches the
    solver unrounded. Every other group states its penalty on the raw basis
    ``R_inv`` reads.
    """
    local = getattr(gm, "R_inv_local", None)
    return gm.R_inv if local is None else local


class DenseGroupMatrix:
    """Dense group matrix wrapper."""

    __slots__ = ("M", "shape")

    def __init__(self, M: NDArray):
        self.M = np.asarray(M)
        if self.M.ndim == 1:
            self.M = self.M[:, None]
        self.shape = self.M.shape

    def matvec(self, v: NDArray) -> NDArray:
        return self.M @ v

    def rmatvec(self, w: NDArray) -> NDArray:
        return self.M.T @ w

    def gram(self, W: NDArray) -> NDArray:
        Mw = self.M * np.sqrt(W)[:, None]
        return Mw.T @ Mw

    def toarray(self) -> NDArray:
        return self.M

    def row_subset(self, idx: NDArray) -> DenseGroupMatrix:
        return DenseGroupMatrix(self.M[idx])


class OrdinaryPanelGroupMatrix(DenseGroupMatrix):
    """One row block's dense, small categorical and intercept columns as one dense matrix.

    Built by the binned SuperLSS assembly for each row block, as a split
    matrix stacks its dense parts (tabmat's ``SplitMatrix``): its block with
    another panel or dense group is one weighted product, and its block with
    a binned, level or category group one pass that sums its rows by bin
    (``_cross_gram``). A plain dense group otherwise.
    """

    __slots__ = ("_column_upper_bound",)

    def __init__(self, M: NDArray, *, column_upper_bound: int | None = None):
        super().__init__(M)
        self._column_upper_bound = column_upper_bound


class SparseGroupMatrix:
    """Sparse CSR group matrix wrapper."""

    __slots__ = ("M", "shape")

    def __init__(self, M: sp.spmatrix):
        self.M = sp.csr_matrix(M)
        self.shape = self.M.shape

    def matvec(self, v: NDArray) -> NDArray:
        return np.asarray(self.M @ v).ravel()

    def rmatvec(self, w: NDArray) -> NDArray:
        return np.asarray(self.M.T @ w).ravel()

    def gram(self, W: NDArray) -> NDArray:
        sqrtW = np.sqrt(W)
        Mw = self.M.multiply(sqrtW[:, None])
        return np.asarray((Mw.T @ Mw).todense())

    def toarray(self) -> NDArray:
        return self.M.toarray()

    def row_subset(self, idx: NDArray) -> SparseGroupMatrix:
        return SparseGroupMatrix(self.M[idx])


def _bincount_levels(codes: NDArray, weights: NDArray, length: int) -> NDArray:
    """``np.bincount(codes, weights, minlength=length)`` without holding the GIL.

    Gram blocks run on worker threads (``_block_queue``); ``_level_sums`` adds the
    same rows in the same order, so the sums are bitwise ``np.bincount``'s.  Any
    input it does not take (a code outside ``[0, length)``, a length mismatch,
    non-integer codes) goes to ``np.bincount`` itself.
    """
    codes = np.asarray(codes)
    weights = np.asarray(weights, dtype=np.float64)
    if codes.dtype == np.intp and codes.ndim == 1 and weights.ndim == 1:
        sums, ok = _level_sums(_native(codes), _native(weights), int(length))
        if ok:
            return sums
    return np.bincount(codes, weights=weights, minlength=length)


class CategoricalGroupMatrix:
    """One-hot categorical stored as integer codes — no scipy overhead.

    For a categorical with K non-base levels and n observations, stores
    codes (n,) with values in {0, ..., K} where K is the "sink" bin for
    the base level (absorbed into intercept).  All operations use a full
    bincount of K+1 bins and discard the last bin — no boolean masking.
    """

    __slots__ = ("codes", "n_levels", "shape")

    def __init__(self, codes: NDArray, n_levels: int):
        # Remap -1 (base level) → n_levels so bincount/indexing is mask-free
        c = row_array(len(codes), dtype=np.intp)
        c[:] = codes
        c[c == -1] = n_levels
        self.codes = c
        self.n_levels = n_levels
        self.shape = (len(codes), n_levels)

    def matvec(self, v: NDArray) -> NDArray:
        """X @ v: scatter v[codes] to observations, base level → 0."""
        # Pad v with 0 for the sink bin, then pure fancy-index
        v_ext = np.empty(self.n_levels + 1)
        v_ext[: self.n_levels] = v
        v_ext[self.n_levels] = 0.0
        return v_ext[self.codes]

    def rmatvec(self, w: NDArray) -> NDArray:
        """X.T @ w: aggregate w by level via bincount, discard sink bin."""
        return _bincount_levels(self.codes, w, self.n_levels + 1)[: self.n_levels]

    def gram(self, W: NDArray) -> NDArray:
        """X.T @ diag(W) @ X: diagonal for one-hot encoding."""
        diag = _bincount_levels(self.codes, W, self.n_levels + 1)[: self.n_levels]
        return np.diag(diag)

    def toarray(self) -> NDArray:
        """Materialize to dense (n, K) one-hot matrix."""
        out: NDArray = np.zeros(self.shape, dtype=np.float64)
        mask = self.codes < self.n_levels
        out[np.where(mask)[0], self.codes[mask]] = 1.0
        return out

    def row_subset(self, idx: NDArray) -> CategoricalGroupMatrix:
        # The constructor accepts sink codes and owns a fresh array, even for slices.
        return CategoricalGroupMatrix(self.codes[idx], self.n_levels)


class RandomEffectGroupMatrix(CategoricalGroupMatrix):
    """All-level categorical matrix used by structured random effects.

    ``nested_in`` names the feature this effect was declared nested in
    (``RandomEffect(nested_in=)``, validated on the training rows), or is
    ``None``; a matrix pickled before the declaration existed reads ``None``
    through ``declared_parent``.
    """

    __slots__ = ("lambda_policies", "nested_in")

    def __init__(
        self,
        codes: NDArray,
        n_levels: int,
        *,
        lambda_policies=None,
        nested_in: Hashable | None = None,
    ):
        c = np.asarray(codes, dtype=np.intp)
        if n_levels < 1:
            raise ValueError(f"n_levels must be positive, got {n_levels}")
        if np.any((c < 0) | (c >= n_levels)):
            raise ValueError("RandomEffect codes must be between 0 and n_levels - 1.")
        super().__init__(c, n_levels)
        self.lambda_policies = lambda_policies
        self.nested_in = nested_in

    @property
    def declared_parent(self) -> Hashable | None:
        """The declared parent feature's name, ``None`` when undeclared."""
        return getattr(self, "nested_in", None)

    def row_subset(self, idx: NDArray) -> RandomEffectGroupMatrix:
        return RandomEffectGroupMatrix(
            self.codes[idx],
            self.n_levels,
            lambda_policies=self.lambda_policies,
            nested_in=self.declared_parent,
        )


# The exact types whose rows are the one-hot rows of their codes (the sink code
# ``n_levels`` an empty row).  Routes that read ``codes`` admit these types only,
# never a subclass, whose algebra may differ.
ONE_HOT_CODE_TYPES = (CategoricalGroupMatrix, RandomEffectGroupMatrix)


class FactorSmoothGroupMatrix:
    """Compact all-level factor-by-spline matrix.

    FS coefficients have one natural-basis block per level. SZ coefficients
    have ``K-1`` free blocks and reconstruct the final raw level by contrast.
    The observation-level interaction matrix is never retained: exact matrices
    store one shared CSR marginal basis, while discrete matrices store one
    support basis and an observation-to-bin index.
    """

    __slots__ = (
        "B",
        "B_unique",
        "_data",
        "_indices",
        "_indptr",
        "bin_idx",
        "codes",
        "n_levels",
        "coefficient_levels",
        "block_size",
        "raw_width",
        "natural_map",
        "levels",
        "shape",
        "is_discrete",
        "repeated_penalty_components",
        "lambda_policies",
        "omega",
        "omega_components",
        "component_types",
        "structural_ranks",
        "projection",
        "structured_kind",
        "factor_basis",
        "_structured_feasibility_key",
        "_structured_feasibility_level",
    )

    def __init__(
        self,
        basis: sp.spmatrix | NDArray,
        codes: NDArray,
        n_levels: int,
        *,
        natural_map: NDArray,
        levels: tuple[object, ...] | list[object],
        repeated_penalty_components: tuple[tuple[str, NDArray], ...],
        factor_basis: Literal["fs", "sz"] = "fs",
        lambda_policies=None,
        bin_idx: NDArray | None = None,
    ):
        if n_levels < 1:
            raise ValueError(f"n_levels must be positive, got {n_levels}")
        if factor_basis not in ("fs", "sz"):
            raise ValueError(f"factor_basis must be 'fs' or 'sz', got {factor_basis!r}")
        if factor_basis == "sz" and n_levels < 2:
            raise ValueError("factor_basis='sz' requires at least two levels")
        level_codes = np.asarray(codes, dtype=np.intp)
        if level_codes.ndim != 1:
            raise ValueError("FactorSmooth codes must be one-dimensional.")
        if np.any((level_codes < 0) | (level_codes >= n_levels)):
            raise ValueError("FactorSmooth codes must be between 0 and n_levels - 1.")

        transform = np.asarray(natural_map, dtype=np.float64)
        if transform.ndim != 2:
            raise ValueError("natural_map must be a two-dimensional matrix")
        raw_width, block_size = transform.shape
        if raw_width < 1 or block_size < 1:
            raise ValueError("natural_map dimensions must be positive")
        fitted_levels = tuple(levels)
        if len(fitted_levels) != n_levels:
            raise ValueError("levels length must equal n_levels")

        self.codes = level_codes
        self.n_levels = int(n_levels)
        self.factor_basis = factor_basis
        self.coefficient_levels = self.n_levels if factor_basis == "fs" else self.n_levels - 1
        self.block_size = int(block_size)
        self.raw_width = int(raw_width)
        self.natural_map = transform
        self.levels = fitted_levels
        self.repeated_penalty_components = repeated_penalty_components
        self.lambda_policies = lambda_policies
        self.omega = None
        self.omega_components = None
        self.component_types = None
        self.structural_ranks = None
        self.projection = None
        self.structured_kind = "factor_smooth"
        self._structured_feasibility_key = None
        self._structured_feasibility_level = None

        if bin_idx is None:
            exact_basis = sp.csr_matrix(basis, dtype=np.float64)
            if exact_basis.shape != (len(level_codes), raw_width):
                raise ValueError(
                    "exact FactorSmooth basis shape must match row count and natural_map"
                )
            self.B = exact_basis
            self.B_unique = None
            self._data = exact_basis.data.astype(np.float64, copy=False)
            self._indices = exact_basis.indices
            self._indptr = exact_basis.indptr
            self.bin_idx = None
            n_rows = exact_basis.shape[0]
            self.is_discrete = False
        else:
            support_basis = np.asarray(basis, dtype=np.float64)
            support_index = np.asarray(bin_idx, dtype=np.intp)
            if support_basis.ndim != 2 or support_basis.shape[1] != raw_width:
                raise ValueError("discrete FactorSmooth support basis has the wrong width")
            if support_index.shape != level_codes.shape:
                raise ValueError("FactorSmooth bin_idx must match the code row count")
            if np.any((support_index < 0) | (support_index >= support_basis.shape[0])):
                raise ValueError("FactorSmooth bin_idx contains an out-of-range support row")
            self.B = None
            self.B_unique = np.ascontiguousarray(support_basis)
            self._data = None
            self._indices = None
            self._indptr = None
            self.bin_idx = support_index
            n_rows = len(level_codes)
            self.is_discrete = True

        for suffix, component in repeated_penalty_components:
            block = np.asarray(component)
            if block.shape != (block_size, block_size):
                raise ValueError(
                    f"repeated penalty component {suffix!r} has shape {block.shape}, "
                    f"expected {(block_size, block_size)}"
                )
        self.shape = (n_rows, self.coefficient_levels * self.block_size)

    def _discrete_support(self) -> tuple[NDArray, NDArray] | None:
        """Return discrete basis/index support, or ``None`` for exact geometry."""
        if not self.is_discrete:
            return None
        basis = self.B_unique
        support_index = self.bin_idx
        if basis is None or support_index is None:  # pragma: no cover - constructor invariant
            raise RuntimeError("discrete FactorSmooth support is unavailable")
        return basis, support_index

    def matvec(self, v: NDArray) -> NDArray:
        """Apply the implicit level-major design to a coefficient vector."""
        coefficients = np.asarray(v, dtype=np.float64)
        if coefficients.shape != (self.shape[1],):
            raise ValueError(f"coefficient vector must have shape {(self.shape[1],)}")
        natural_coefficients = coefficients.reshape(self.coefficient_levels, self.block_size)
        if self.factor_basis == "sz":
            natural_coefficients = expand_sum_to_zero_blocks(natural_coefficients)
        raw_coefficients = natural_coefficients @ self.natural_map.T
        if self.is_discrete:
            return _factor_smooth_support_matvec(
                self.B_unique,
                self.bin_idx,
                self.codes,
                raw_coefficients,
            )
        return _factor_smooth_csr_matvec(
            self._data,
            self._indices,
            self._indptr,
            self.codes,
            raw_coefficients,
        )

    def rmatvec(self, w: NDArray) -> NDArray:
        """Aggregate observations into implicit level-major coordinates."""
        values = np.asarray(w, dtype=np.float64)
        if values.shape != (self.shape[0],):
            raise ValueError(f"observation vector must have shape {(self.shape[0],)}")
        if self.is_discrete:
            raw = _factor_smooth_support_rmatvec(
                self.B_unique,
                self.bin_idx,
                self.codes,
                values,
                self.n_levels,
            )
        else:
            raw = _factor_smooth_csr_rmatvec(
                self._data,
                self._indices,
                self._indptr,
                self.codes,
                values,
                self.n_levels,
                self.raw_width,
            )
        natural = np.asarray(raw @ self.natural_map, dtype=np.float64)
        if self.factor_basis == "sz":
            natural = adjoint_sum_to_zero_blocks(natural)
        return natural.ravel()

    def factor_smooth_sufficient_stats(
        self,
        W: NDArray,
        rhs: NDArray,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return per-level natural-basis Gram, ``X'W``, and ``X'rhs``."""
        weights = np.asarray(W, dtype=np.float64)
        rhs_values = np.asarray(rhs, dtype=np.float64)
        expected = (self.shape[0],)
        if weights.shape != expected or rhs_values.shape != expected:
            raise ValueError("weights and rhs must match the FactorSmooth row count")
        if self.is_discrete:
            _cell_weights, local_gram, xtw_nat, rhs_nat = self.factor_smooth_discrete_cell_moments(
                weights, rhs_values
            )
            return local_gram, xtw_nat, rhs_nat
        raw_gram, raw_xtw, raw_rhs = _factor_smooth_csr_sufficient_stats(
            self._data,
            self._indices,
            self._indptr,
            self.codes,
            weights,
            rhs_values,
            self.n_levels,
            self.raw_width,
        )
        local_gram = np.einsum(
            "ai,kab,bj->kij",
            self.natural_map,
            raw_gram,
            self.natural_map,
            optimize=True,
        )
        # The raw kernels update symmetric entries identically, but BLAS contraction
        # through the natural map can leave round-off at opposite triangle entries, enough
        # to trip exact structured factor validation.
        local_gram = 0.5 * (local_gram + local_gram.transpose(0, 2, 1))
        return (
            local_gram,
            raw_xtw @ self.natural_map,
            raw_rhs @ self.natural_map,
        )

    def factor_smooth_discrete_cell_moments(
        self,
        W: NDArray,
        rhs: NDArray,
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Return compact cells and natural-basis moments for a discrete block."""
        weights = np.asarray(W, dtype=np.float64)
        rhs_values = np.asarray(rhs, dtype=np.float64)
        expected = (self.shape[0],)
        if weights.shape != expected or rhs_values.shape != expected:
            raise ValueError("weights and rhs must match the FactorSmooth row count")
        support = self._discrete_support()
        if support is None:
            raise ValueError("cell moments require a discrete FactorSmooth matrix")
        basis, support_index = support

        cell_weights, cell_rhs = _factor_smooth_support_cell_aggregates(
            support_index,
            self.codes,
            weights,
            rhs_values,
            self.n_levels,
            basis.shape[0],
        )
        effective_basis = np.ascontiguousarray(
            basis @ self.natural_map,
            dtype=np.float64,
        )
        weighted_basis = cell_weights[:, :, None] * effective_basis[None, :, :]
        local_gram = effective_basis.T[None, :, :] @ weighted_basis
        local_gram = 0.5 * (local_gram + local_gram.transpose(0, 2, 1))
        return (
            np.ascontiguousarray(cell_weights),
            np.ascontiguousarray(local_gram),
            np.ascontiguousarray(cell_weights @ effective_basis),
            np.ascontiguousarray(cell_rhs @ effective_basis),
        )

    def gram(self, W: NDArray) -> NDArray:
        """Materialize the block-diagonal Gram for small dense-reference fits."""
        zeros = np.zeros(self.shape[0], dtype=np.float64)
        local_gram, _xtw, _rhs = self.factor_smooth_sufficient_stats(W, zeros)
        return self._public_gram(local_gram)

    def _public_gram(self, local_gram: NDArray) -> NDArray[np.float64]:
        """Convert raw independent level Grams to public FS/SZ coordinates."""
        result = np.zeros((self.shape[1], self.shape[1]), dtype=np.float64)
        if self.factor_basis == "fs":
            for level, block in enumerate(local_gram):
                start = level * self.block_size
                result[start : start + self.block_size, start : start + self.block_size] = block
            return result

        last = local_gram[-1]
        for left in range(self.coefficient_levels):
            left_sl = slice(left * self.block_size, (left + 1) * self.block_size)
            result[left_sl, left_sl] += local_gram[left]
            for right in range(self.coefficient_levels):
                right_sl = slice(right * self.block_size, (right + 1) * self.block_size)
                result[left_sl, right_sl] += last
        return result

    def factor_smooth_dense_cross_gram(
        self,
        W: NDArray,
        dense_small: NDArray,
    ) -> NDArray:
        """Return ``(K, k, q)`` cross blocks against one narrow dense matrix."""
        weights = np.asarray(W, dtype=np.float64)
        small = np.asarray(dense_small, dtype=np.float64)
        if weights.shape != (self.shape[0],):
            raise ValueError("weights must match the FactorSmooth row count")
        if small.ndim != 2 or small.shape[0] != self.shape[0]:
            raise ValueError("dense_small must be a row-aligned two-dimensional matrix")
        if self.is_discrete:
            raw = _factor_smooth_support_dense_cross(
                self.B_unique,
                self.bin_idx,
                self.codes,
                weights,
                small,
                self.n_levels,
            )
        else:
            raw = _factor_smooth_csr_dense_cross(
                self._data,
                self._indices,
                self._indptr,
                self.codes,
                weights,
                small,
                self.n_levels,
                self.raw_width,
            )
        return np.einsum(
            "ai,kaq->kiq",
            self.natural_map,
            raw,
            optimize=True,
        )

    def factor_smooth_discrete_dense_cell_cross_gram(
        self,
        W: NDArray,
        dense_small: NDArray,
    ) -> NDArray:
        """Return raw level crosses after one dense-small cell aggregation."""
        weights = np.asarray(W, dtype=np.float64)
        small = np.asarray(dense_small, dtype=np.float64)
        if weights.shape != (self.shape[0],):
            raise ValueError("weights must match the FactorSmooth row count")
        if small.ndim != 2 or small.shape[0] != self.shape[0]:
            raise ValueError("dense_small must be a row-aligned two-dimensional matrix")
        support = self._discrete_support()
        if support is None:
            raise ValueError("dense cell crosses require a discrete FactorSmooth matrix")
        basis, support_index = support

        dense_cells = _factor_smooth_support_dense_cell_aggregates(
            support_index,
            self.codes,
            weights,
            small,
            self.n_levels,
            basis.shape[0],
        )
        raw_cross = basis.T[None, :, :] @ dense_cells
        return np.ascontiguousarray(
            self.natural_map.T[None, :, :] @ raw_cross,
            dtype=np.float64,
        )

    def factor_smooth_discrete_shared_bin_cross_gram(
        self,
        cell_weights: NDArray,
        other: object,
    ) -> NDArray | None:
        """Return raw level crosses for an SSP sharing the exact support map."""
        support = self._discrete_support()
        if (
            support is None
            or not isinstance(other, DiscretizedSSPGroupMatrix)
            or type(other) is not DiscretizedSSPGroupMatrix
        ):
            return None
        basis, support_index = support
        if support_index.shape != other.bin_idx.shape or not np.array_equal(
            support_index,
            other.bin_idx,
        ):
            return None

        cells = np.asarray(cell_weights, dtype=np.float64)
        expected_cells = (self.n_levels, basis.shape[0])
        if cells.shape != expected_cells:
            raise ValueError(f"cell_weights must have shape {expected_cells}")
        other_basis = np.asarray(other.B_unique, dtype=np.float64)
        other_transform = np.asarray(other.R_inv, dtype=np.float64)
        if (
            other_basis.ndim != 2
            or other_transform.ndim != 2
            or other_basis.shape[0] != basis.shape[0]
            or other_basis.shape[1] != other_transform.shape[0]
        ):
            return None

        other_support = np.ascontiguousarray(
            other_basis @ other_transform,
            dtype=np.float64,
        )
        weighted_other = cells[:, :, None] * other_support[None, :, :]
        raw_cross = basis.T[None, :, :] @ weighted_other
        return np.ascontiguousarray(
            self.natural_map.T[None, :, :] @ raw_cross,
            dtype=np.float64,
        )

    def gram_rmatvec(
        self,
        W: NDArray,
        Wz: NDArray,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Fuse the dense-reference Gram and two transpose products."""
        local_gram, local_xtw, local_rhs = self.factor_smooth_sufficient_stats(W, Wz)
        if self.factor_basis == "sz":
            local_xtw = adjoint_sum_to_zero_blocks(local_xtw)
            local_rhs = adjoint_sum_to_zero_blocks(local_rhs)
        return self._public_gram(local_gram), local_xtw.ravel(), local_rhs.ravel()

    def toarray(self) -> NDArray:
        """Materialize the implicit matrix as an explicit small-model oracle."""
        if self.is_discrete:
            natural_basis = self.B_unique[self.bin_idx] @ self.natural_map
        else:
            natural_basis = np.asarray(self.B @ self.natural_map)
        result = np.zeros(self.shape, dtype=np.float64)
        blocks = result.reshape(self.shape[0], self.coefficient_levels, self.block_size)
        free_rows = np.flatnonzero(self.codes < self.coefficient_levels)
        blocks[free_rows, self.codes[free_rows]] = natural_basis[free_rows]
        if self.factor_basis == "sz":
            final_rows = np.flatnonzero(self.codes == self.n_levels - 1)
            blocks[final_rows] = -natural_basis[final_rows, None, :]
        return result

    def row_subset(self, idx: NDArray) -> FactorSmoothGroupMatrix:
        """Subset observations while retaining the global fitted level layout."""
        row_index = np.asarray(idx, dtype=np.intp)
        if self.is_discrete:
            return FactorSmoothGroupMatrix(
                self.B_unique,
                self.codes[row_index],
                self.n_levels,
                natural_map=self.natural_map,
                levels=self.levels,
                repeated_penalty_components=self.repeated_penalty_components,
                factor_basis=self.factor_basis,
                lambda_policies=self.lambda_policies,
                bin_idx=self.bin_idx[row_index],
            )
        return FactorSmoothGroupMatrix(
            self.B[row_index],
            self.codes[row_index],
            self.n_levels,
            natural_map=self.natural_map,
            levels=self.levels,
            repeated_penalty_components=self.repeated_penalty_components,
            factor_basis=self.factor_basis,
            lambda_policies=self.lambda_policies,
        )


class SparseSSPGroupMatrix:
    """Factored SSP group matrix: stores sparse B + dense R_inv separately.

    Effective matrix is B @ R_inv, but we never form it explicitly.
    B owns the float64 values; every operation reads its current buffers.
    """

    __slots__ = (
        "B",
        "_p_b",
        "R_inv",
        "reparametrize",
        "shape",
        "omega",
        "projection",
        "R_inv_local",
        "term_roots",
        "omega_components",
        "component_types",
        "structural_ranks",
        "lambda_policies",
    )

    def __init__(self, B_csr: sp.spmatrix, R_inv: NDArray):
        self.B = sp.csr_matrix(B_csr)
        self.B.data = self.B.data.astype(np.float64)
        self._p_b = self.B.shape[1]
        self.R_inv = np.asarray(R_inv)
        self.reparametrize = True
        self.shape = (self.B.shape[0], self.R_inv.shape[1])
        self.omega = None  # the penalty, in the coordinates penalty_coordinate_map(self) maps
        self.projection = None  # (K, n_sub) projection matrix, set externally
        self.R_inv_local = None  # (n_sub, p) term-to-solver map, when omega is in term coordinates
        self.term_roots = None  # component square roots in those same coordinates
        self.omega_components = None  # list[(suffix, omega)] for multi-penalty, set externally
        self.component_types = None  # dict[suffix, type] for multi-penalty, set externally
        self.structural_ranks = None
        self.lambda_policies = None  # dict[suffix, LambdaPolicy] for multi-penalty, set externally

    @property
    def _data(self) -> NDArray:
        return self.B.data

    @_data.setter
    def _data(self, value: NDArray) -> None:
        self.B.data = value

    @property
    def _indices(self) -> NDArray:
        return self.B.indices

    @_indices.setter
    def _indices(self, value: NDArray) -> None:
        self.B.indices = value

    @property
    def _indptr(self) -> NDArray:
        return self.B.indptr

    @_indptr.setter
    def _indptr(self, value: NDArray) -> None:
        self.B.indptr = value

    def matvec(self, v: NDArray) -> NDArray:
        # B @ (R_inv @ v): tiny dense first, then sparse matvec
        return np.asarray(self.B @ (self.R_inv @ v)).ravel()

    def rmatvec(self, w: NDArray) -> NDArray:
        # R_inv.T @ (B.T @ w): sparse rmatvec, then tiny dense
        return self.R_inv.T @ np.asarray(self.B.T @ w).ravel()

    def gram(self, W: NDArray) -> NDArray:
        return self._gram_with_projection(W)[0]

    def _gram_with_projection(self, W: NDArray, *, _csr_gram=None) -> tuple[NDArray, bool]:
        """Return the Gram and whether cross products need projected rows.

        ``_csr_gram`` stands in for ``_csr_weighted_gram`` with its values: a
        batched assembly's shared pass over several weight vectors.
        """
        if _csr_gram is None:
            # The kernel's one signature takes read-only C weights; a batched
            # stand-in matches its channel by identity, so it gets ``W`` itself.
            def csr_gram(data, indices, indptr, W, p, absolute_weights):
                return _csr_weighted_gram(data, indices, indptr, _native(W), p, absolute_weights)

        else:
            csr_gram = _csr_gram
        if _ssp_gram_needs_exact(self._data, self.R_inv, W):
            raw_basis = sp.csr_matrix(
                (self._data, self._indices, self._indptr),
                shape=(self.shape[0], self._p_b),
                copy=False,
            )
            return _exact_ssp_moments(raw_basis, self.R_inv, W)[0], False
        raw_gram = None
        cells = self.shape[0] * self._p_b
        if (
            cells
            and self._data.size >= _DENSE_LEVEL_SATURATION * cells
            and isinstance(W, np.ndarray)
            and W.shape == (self.shape[0],)
            and W.dtype == self._data.dtype == self.R_inv.dtype == np.dtype(np.float64)
        ):
            # A fresh view checks the current indices instead of trusting B's cached
            # canonical-format flag after an in-place mutation; the sparse-object constructor
            # retains int64 indices where reconstructing from arrays can narrow and copy.
            raw_basis = sp.csr_matrix(
                self.B,
                shape=(self.shape[0], self._p_b),
                copy=False,
            )
            if raw_basis.has_canonical_format:
                raw_gram = _saturated_ssp_gram(raw_basis, W)
        if raw_gram is None:
            raw_gram = csr_gram(self._data, self._indices, self._indptr, W, self._p_b, False)
        else:
            # Match the CSR kernel's upper-triangle orientation and exact
            # raw symmetry; copying adds no rounding to the weighted dots.
            lower = np.tril_indices(self._p_b, -1)
            raw_gram[lower] = raw_gram.T[lower]
        gram = self.R_inv.T @ raw_gram @ self.R_inv
        if W.dtype == self.R_inv.dtype == np.dtype(np.float64) and _ssp_projection_cancels(
            raw_gram, self.R_inv, gram
        ):
            if W.min(initial=0) < 0 < W.max(initial=0):
                # A signed moment can vanish without basis cancellation; its absolute error scale
                # is X'|W|X, not |diag(X'WX)|.  Only flagged mixed-sign calls need this pass; take
                # abs per row rather than allocating another W vector.
                energy_raw = csr_gram(self._data, self._indices, self._indptr, W, self._p_b, True)
                energy = self.R_inv.T @ energy_raw @ self.R_inv
                if not _ssp_projection_cancels(energy_raw, self.R_inv, energy):
                    return gram, False
            return _solver_space_gram(self.B, self.R_inv, W), True
        return gram, False

    def toarray(self) -> NDArray:
        return np.asarray(self.B @ self.R_inv)

    def row_subset(self, idx: NDArray) -> SparseSSPGroupMatrix:
        sub = SparseSSPGroupMatrix(self.B[idx], self.R_inv)
        sub.reparametrize = getattr(self, "reparametrize", True)
        sub.omega = self.omega
        sub.projection = self.projection
        sub.R_inv_local = getattr(self, "R_inv_local", None)
        sub.term_roots = getattr(self, "term_roots", None)
        sub.omega_components = self.omega_components
        sub.component_types = self.component_types
        sub.structural_ranks = getattr(self, "structural_ranks", None)
        return sub


# A CSR block stores 12 bytes per entry (float64 + int32 index) against 8 dense,
# so CSR stops paying on memory alone above 2/3 density, and `_csr_weighted_gram`
# (a scalar loop over nonzero PAIRS) loses to BLAS well below the flop-count
# crossover.  The threshold is 0.9: an interaction marginal on a `cr` parent has a
# globally supported basis at density 1.000, and at 0.9 both memory and flops
# improve strictly, so an ordinary sparse block cannot get worse.
_DENSE_LEVEL_SATURATION = 0.9

# Bound observation-dependent scratch, independently of the p-by-p products.
_MAX_SSP_GRAM_WORKSPACE_BYTES = 64 << 20
_SSP_PRODUCT_ROWS = 4096


def _ssp_projection_cancels(raw: NDArray, transform: NDArray, gram: NDArray) -> bool:
    """Screen cancellation in the two raw-moment projection products.

    With unit roundoff u, diagonal c of R' G R carries at most gamma_(2*m_c)
    (|R|' |G| |R|)_cc, where m_c counts the nonzeros of column c of R (a zero entry
    makes an exact zero product and adding zero is exact; Higham 2002, section 3.1;
    Graillat, Jezequel, Mary and Molina, SIAM J. Sci. Comput. 46(1), 2024).  Charging
    all R.shape[0] rows would make an identity R screen as cancelling.  If even a
    diagonal exceeds a dimension/epsilon resolution budget, form projected rows
    instead.  This is an arithmetic dispatch screen, not a rank certificate.
    """
    absolute = np.abs(transform)
    envelope = np.sum((absolute.T @ np.abs(raw)) * absolute.T, axis=1)
    rounding = gamma(2 * np.count_nonzero(transform, axis=0))
    return bool(np.any(rounding * envelope > max(100, gram.shape[0]) * EPS * np.abs(np.diag(gram))))


def _solver_space_gram(basis: sp.csr_matrix, transform: NDArray, weights: NDArray) -> NDArray:
    """Accumulate projected CSR rows with bounded observation scratch."""
    width = transform.shape[1]
    pointer_bytes = basis.indptr.dtype.itemsize
    # Two solver panels while weighting, or one panel and two pointer arrays
    # while constructing the CSR view. Entry buffers are genuine views.
    bytes_per_row = 16 * width + 2 * pointer_bytes
    # The broadcast multiply can also use NumPy's fixed-size iterator buffer.
    available = _MAX_SSP_GRAM_WORKSPACE_BYTES - 8 * np.getbufsize() - 2 * pointer_bytes
    block_rows = max(1, available // bytes_per_row)
    gram = np.zeros((width, width))
    for start in range(0, basis.shape[0], block_rows):
        stop = min(basis.shape[0], start + block_rows)
        support = _csr_row_chunk(basis, start, stop) @ transform
        gram += (support * weights[start:stop, None]).T @ support
        del support
    lower = np.tril_indices(width, -1)
    gram[lower] = gram.T[lower]
    return gram


def _saturated_ssp_gram(basis: sp.csr_matrix, weights: NDArray) -> NDArray | None:
    """Use live canonical CSR in bounded dense weighted products."""
    rows, width = basis.shape
    budget = _MAX_SSP_GRAM_WORKSPACE_BYTES
    pointer_bytes = basis.indptr.dtype.itemsize
    index_bytes = basis.indices.dtype.itemsize
    # Account conservatively for pointer arithmetic, gathered endpoints and
    # boolean comparisons. Fullness certification must not allocate N arrays.
    check_rows = min(8192, budget // (4 * pointer_bytes + 2 * index_bytes + 2))
    if check_rows < 1:
        return None
    dense_view = basis.data.size == rows * width and basis.data.flags.c_contiguous
    if dense_view:
        for start in range(0, rows, check_rows):
            pointers = basis.indptr[start : min(rows, start + check_rows) + 1]
            if not (
                np.all(np.diff(pointers) == width)
                and np.all(basis.indices[pointers[:-1]] == 0)
                and np.all(basis.indices[pointers[1:] - 1] == width - 1)
            ):
                dense_view = False
                break
    bytes_per_row = width * basis.data.dtype.itemsize
    if not dense_view:
        # A copied CSR slice and its dense rendering; the weighted rows are sub-block scratch.
        # Charge both index dtypes, including the extra terminal row pointer.
        bytes_per_row = width * (2 * basis.data.dtype.itemsize + index_bytes) + pointer_bytes
    block_rows = (budget - pointer_bytes) // bytes_per_row
    if block_rows < 1:
        return None
    raw_gram = None
    for start in range(0, rows, block_rows):
        stop = min(rows, start + block_rows)
        if dense_view:
            dense = basis.data[start * width : stop * width].reshape(stop - start, width)
        elif start == 0 and stop == rows:
            dense = _dense_if_saturated(basis)
            if dense is None:
                return None
        else:
            dense = basis[start:stop].toarray()
        block_gram = _weighted_dense_gram(dense, weights[start:stop])
        del dense  # Release copied rows before rendering the next block.
        if raw_gram is None:
            raw_gram = block_gram
        else:
            raw_gram += block_gram
    return raw_gram


def _weighted_dense_gram(dense: NDArray, weights: NDArray) -> NDArray:
    """``dense' diag(weights) dense``, weighting ``_SSP_PRODUCT_ROWS`` rows at a time.

    The weighted rows are scratch of one sub-block, so a block of rows holds its
    dense rows (a view or one copy) and never a second copy beside them.
    """
    rows = dense[:_SSP_PRODUCT_ROWS]
    gram = (rows * weights[:_SSP_PRODUCT_ROWS, None]).T @ rows
    for start in range(_SSP_PRODUCT_ROWS, dense.shape[0], _SSP_PRODUCT_ROWS):
        rows = dense[start : start + _SSP_PRODUCT_ROWS]
        gram += (rows * weights[start : start + _SSP_PRODUCT_ROWS, None]).T @ rows
    return gram


def _dense_if_saturated(block) -> NDArray | None:
    """Return a dense copy when the block is too full to be worth storing sparse."""
    rows, cols = block.shape
    cells = rows * cols
    if cells == 0 or block.nnz < _DENSE_LEVEL_SATURATION * cells:
        return None
    return np.asarray(block.toarray(), dtype=np.float64)


class SplineCategoricalGroupMatrix:
    """One spline-by-category level with a CSR basis on its active rows.

    Fitted blocks adopt the gathered basis through `_from_level_rows`.
    Direct construction and older saved blocks can also carry the full
    basis as the source for row extraction.
    """

    __slots__ = (
        "B",
        "B_level",
        "_data",
        "_indices",
        "_indptr",
        "_dense_level",
        "_p_b",
        "R_inv",
        "row_idx",
        "_sorted_rows",
        "_row_lookup_certificate",
        "n_rows",
        "shape",
        "omega",
        "projection",
        "R_inv_local",
        "term_roots",
        "omega_components",
        "component_types",
        "structural_ranks",
        "lambda_policies",
        "spline_cat_level",
        "spline_cat_feature",
        "_level_support",
    )

    def __init__(self, B_csr: sp.spmatrix, R_inv: NDArray, mask_or_idx: NDArray):
        self.B: sp.csr_matrix | None = sp.csr_matrix(B_csr)
        n_rows = self.B.shape[0]
        arr = np.asarray(mask_or_idx)
        if arr.dtype == bool:
            if arr.shape != (n_rows,):
                raise ValueError("mask length must match spline basis row count")
            row_idx = np.flatnonzero(arr)
        else:
            row_idx = arr.astype(np.intp, copy=False)
            if row_idx.ndim != 1:
                raise ValueError("row index array must be one-dimensional")
            if row_idx.size and (int(row_idx.min()) < 0 or int(row_idx.max()) >= n_rows):
                raise ValueError("row index array contains rows outside the spline basis")

        self._init_level_rows(self.B[row_idx], R_inv, row_idx, n_rows)

    @classmethod
    def _from_level_rows(
        cls, basis: sp.csr_matrix, R_inv: NDArray, row_idx: NDArray, n_rows: int
    ) -> SplineCategoricalGroupMatrix:
        """Adopt CSR rows aligned with sorted, unique design-row indices."""
        group = cls.__new__(cls)
        group.B = None
        group._init_level_rows(basis, R_inv, row_idx, n_rows)
        return group

    def _init_level_rows(
        self, basis: sp.csr_matrix, R_inv: NDArray, row_idx: NDArray, n_rows: int
    ) -> None:
        self.n_rows = n_rows
        # Subset lookups are reusable only while the category indices are
        # immutable; do not freeze or retain the caller's mutable array.
        self.row_idx = np.array(row_idx, dtype=np.intp, copy=True)
        self.row_idx.flags.writeable = False
        self._sorted_rows = None
        self._row_lookup_certificate = None
        self.B_level = basis
        self._data = self.B_level.data.astype(np.float64, copy=self.B is not None)
        self._indices = self.B_level.indices
        self._indptr = self.B_level.indptr
        self._p_b = self.B_level.shape[1]
        # Deferred: a block that never grams (one replaced by its support-compressed
        # variant) must not pay for a dense copy.  ``False`` means undecided, ``None``
        # means decided to stay sparse.
        self._dense_level = False
        self.R_inv = np.asarray(R_inv)
        self.shape = (self.n_rows, self.R_inv.shape[1])
        self.omega = None
        self.projection = None
        self.R_inv_local = None
        self.term_roots = None
        self.omega_components = None
        self.component_types = None
        self.structural_ranks = None
        self.lambda_policies = None
        self.spline_cat_level = None
        self.spline_cat_feature = None
        self._level_support = None

    def __getstate__(self):
        dict_state, slot_state = cast(
            tuple[dict[str, object] | None, dict[str, object]], object.__getstate__(self)
        )
        slot_state.pop("_sorted_rows", None)
        slot_state.pop("_row_lookup_certificate", None)
        slot_state.pop("_level_support", None)
        return dict_state, slot_state

    def __setstate__(self, state):
        # Accept learned matrices predating the lookup cache, and restore the
        # index ownership contract lost when NumPy arrays pass through pickle.
        dict_state, slot_state = state
        if dict_state is not None:
            self.__dict__.update(dict_state)
        for name, value in slot_state.items():
            setattr(self, name, value)
        self.row_idx = np.array(self.row_idx, dtype=np.intp, copy=True)
        self.row_idx.flags.writeable = False
        self._sorted_rows = None
        self._row_lookup_certificate = None
        self._level_support = None
        if "_dense_level" not in slot_state:
            # Saved before the deferred dense copy (0.18): undecided, as built.
            self._dense_level = False
        if "R_inv_local" not in slot_state:
            self.R_inv_local = None
        if "term_roots" not in slot_state:
            self.term_roots = None

    def matvec(self, v: NDArray) -> NDArray:
        out = np.zeros(self.shape[0], dtype=np.float64)
        if self.row_idx.size == 0:
            return out
        raw_beta = self.R_inv @ v
        out[self.row_idx] = np.asarray(self.B_level @ raw_beta).ravel()
        return out

    def rmatvec(self, w: NDArray) -> NDArray:
        return self.R_inv.T @ np.asarray(self.B_level.T @ w[self.row_idx]).ravel()

    def gram(self, W: NDArray) -> NDArray:
        return self.R_inv.T @ self._raw_gram(W[self.row_idx]) @ self.R_inv

    def _raw_gram(self, W_sub: NDArray) -> NDArray:
        """``B_level.T @ diag(W) @ B_level``, by whichever route the basis earns.

        A saturated basis pays twice for CSR: 12 bytes per stored entry against
        8, and a scalar numba accumulation where BLAS would run a blocked
        kernel.  ``_dense_if_saturated`` decides once, at construction.
        """
        if self._dense_level is False:
            self._dense_level = _dense_if_saturated(self.B_level)
        if self._dense_level is not None:
            return (self._dense_level * W_sub[:, None]).T @ self._dense_level
        # absolute_weights passed, not defaulted: an omitted argument is its
        # own Numba signature, compiled beside the algebra path's bool one.
        return _csr_weighted_gram(
            self._data,
            self._indices,
            self._indptr,
            _native(W_sub),
            self._p_b,
            False,
        )

    def gram_rmatvec(self, W: NDArray, Wz: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        W_sub = W[self.row_idx]
        Wz_sub = Wz[self.row_idx]
        gram = self.R_inv.T @ self._raw_gram(W_sub) @ self.R_inv
        xtw = self.R_inv.T @ np.asarray(self.B_level.T @ W_sub).ravel()
        xtwz = self.R_inv.T @ np.asarray(self.B_level.T @ Wz_sub).ravel()
        return gram, xtw, xtwz

    def toarray(self) -> NDArray:
        out = np.zeros(self.shape, dtype=np.float64)
        if self.row_idx.size:
            out[self.row_idx] = np.asarray(self.B_level @ self.R_inv)
        return out

    def row_subset(self, idx: NDArray) -> SplineCategoricalGroupMatrix:
        idx_arr = np.asarray(idx)
        if idx_arr.dtype == bool:
            idx_arr = np.flatnonzero(idx_arr)
        else:
            idx_arr = idx_arr.astype(np.intp, copy=False)
        if self.B is None:
            idx_arr = np.atleast_1d(idx_arr)
            if idx_arr.ndim != 1:
                raise IndexError("row indices must be one-dimensional")
            if idx_arr.min(initial=0) < -self.n_rows or idx_arr.max(initial=-1) >= self.n_rows:
                raise IndexError("row index out of range")
        if self.row_idx.size and idx_arr.size:
            if self._sorted_rows is None:
                self._sorted_rows, _, self._row_lookup_certificate = build_row_lookup(
                    self.row_idx, with_order=False
                )
            pos = np.searchsorted(self._sorted_rows, idx_arr)
            in_bounds = pos < self._sorted_rows.size
            matched = np.zeros(idx_arr.size, dtype=bool)
            matched[in_bounds] = self._sorted_rows[pos[in_bounds]] == idx_arr[in_bounds]
            sub_row_idx = np.flatnonzero(matched)
        else:
            sub_row_idx = np.empty(0, dtype=np.intp)
        if self.B is None:
            # Compact blocks store their CSR in the same order as the sorted
            # lookup. Repeated inputs select the same CSR row at new positions.
            level_idx = pos[sub_row_idx] if sub_row_idx.size else sub_row_idx
            sub = self._from_level_rows(
                self.B_level[level_idx], self.R_inv, sub_row_idx, idx_arr.size
            )
        else:
            sub = SplineCategoricalGroupMatrix(self.B[idx_arr], self.R_inv, sub_row_idx)
        sub.omega = self.omega
        sub.projection = self.projection
        sub.R_inv_local = getattr(self, "R_inv_local", None)
        sub.term_roots = getattr(self, "term_roots", None)
        sub.omega_components = self.omega_components
        sub.component_types = self.component_types
        sub.structural_ranks = getattr(self, "structural_ranks", None)
        sub.lambda_policies = self.lambda_policies
        sub.spline_cat_level = self.spline_cat_level
        sub.spline_cat_feature = self.spline_cat_feature
        return sub
