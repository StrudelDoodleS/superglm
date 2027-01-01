"""Products of a factor smooth from a single projected spline marginal.

For row i, only level codes[i] receives the k values of (B @ natural_map)[i].
Sum in those coordinates, then apply the level contrast on each factor axis.
Applying the natural map after summation can lose a whole column to cancellation.
The n by k marginal belongs to one assembly or derivative call. Its products
depend on the current weights and are never retained here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeGuard

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ._group_matrix_core import FactorSmoothGroupMatrix, SparseSSPGroupMatrix
from ._group_matrix_kernels import (
    _factor_smooth_support_dense_cross,
    _level_weighted_bincount_2d,
    _native,
)

# NEON: ceiling in bytes on one projection, a float64 row of k spline columns per observation, held while one
# system or one derivative is formed. 512 MiB is 6.7 million rows of ten columns. At 64 MiB a book of 900,000
# rows lost the fast route and took 869 s instead of 24 s.
_MAX_PROJECTION_BYTES = 512 << 20


def sparse_rows_fit(group: object) -> TypeGuard[SparseSSPGroupMatrix]:
    """Whether a sparse spline can supply its projected observation rows."""
    if type(group) is not SparseSSPGroupMatrix:
        return False
    n, width = group.shape
    return (
        type(group.B) is sp.csr_matrix
        and type(group.R_inv) is np.ndarray
        and group.B.dtype == group.R_inv.dtype == np.float64
        and 8 * n * width <= _MAX_PROJECTION_BYTES
    )


def factor_rows_fit(group: object) -> TypeGuard[FactorSmoothGroupMatrix]:
    """Check storage and peak projection size before allocating any rows."""
    if type(group) is not FactorSmoothGroupMatrix:
        return False
    n = group.shape[0]
    basis = group.B_unique if group.is_discrete else group._data
    if (
        type(basis) is not np.ndarray
        or type(group.natural_map) is not np.ndarray
        or basis.dtype != np.float64
        or group.natural_map.dtype != np.float64
        or group.natural_map.shape != (group.raw_width, group.block_size)
        or group.codes.shape != (n,)
    ):
        return False
    if group.is_discrete:
        # The projected support and the gather from it coexist.
        return (
            group.bin_idx is not None
            and group.bin_idx.shape == (n,)
            and 8 * (n + len(basis)) * group.block_size <= _MAX_PROJECTION_BYTES
        )
    # matvec reads the saved CSR buffers. A replaced buffer would make
    # matrix multiplication and matvec describe different designs.
    return (
        type(group.B) is sp.csr_matrix
        and group.B.data is group._data
        and group.B.indices is group._indices
        and group.B.indptr is group._indptr
        and 8 * n * group.block_size <= _MAX_PROJECTION_BYTES
    )


def bin_cells(group: FactorSmoothGroupMatrix, n_bins: int) -> int:
    """Count the level sums and, for SZ, the free blocks allocated beside them."""
    width = group.n_levels * group.block_size
    if group.factor_basis == "sz":
        width += group.shape[1]
    return int(n_bins) * width


@dataclass(frozen=True, slots=True, eq=False)
class FactorRows:
    """A factor smooth with one natural-basis row per observation, shared across levels."""

    group: FactorSmoothGroupMatrix
    marginal: NDArray

    @classmethod
    def project(cls, group: FactorSmoothGroupMatrix) -> FactorRows:
        """Project a group already admitted by ``factor_rows_fit``."""
        support = group._discrete_support()
        if support is not None:
            basis, bins = support
            return cls(group, (basis @ group.natural_map)[bins])
        assert group.B is not None
        return cls(group, group.B @ group.natural_map)

    @property
    def nbytes(self) -> int:
        """Bytes retained by the projection."""
        return self.marginal.nbytes

    def rmatvec(self, weights: NDArray) -> NDArray:
        """Return X' weights in level-major coefficient order."""
        return self._sums(self.group.codes, weights, 1).ravel()

    def by_bin(self, bins: NDArray, weights: NDArray, n_bins: int) -> NDArray:
        """Sum weighted columns by partner bin, ignoring a categorical's sink bin."""
        joint = np.multiply(bins, self.group.n_levels, dtype=np.intp)
        joint += self.group.codes
        return self._sums(joint, weights, n_bins)

    def _sums(self, codes: NDArray, weights: NDArray, n_bins: int) -> NDArray:
        """Reduce by (bin, level) and apply the level contrast inside each bin."""
        group = self.group
        sums = _level_weighted_bincount_2d(
            _native(codes), _native(weights), _native(self.marginal), n_bins * group.n_levels
        )
        blocks = sums.reshape(n_bins, group.n_levels, group.block_size)
        return group._public_blocks(blocks, axis=1).reshape(n_bins, group.shape[1])

    def _cross(self, weights: NDArray, partner: NDArray, codes: NDArray, levels: int) -> NDArray:
        """Accumulate one small outer product per row into its level or level pair."""
        return _factor_smooth_support_dense_cross(
            self.marginal, None, codes, weights, partner, levels
        )

    def gram(self, weights: NDArray) -> NDArray:
        """Return X' diag(weights) X from the independent level Grams."""
        group = self.group
        blocks = self._cross(weights, self.marginal, group.codes, group.n_levels)
        return group._public_gram(0.5 * (blocks + blocks.transpose(0, 2, 1)))

    def cross_dense(self, weights: NDArray, partner: NDArray) -> NDArray:
        """Cross with a narrow matrix already in solver coordinates."""
        group = self.group
        blocks = self._cross(weights, partner, group.codes, group.n_levels)
        return group._public_blocks(blocks).reshape(group.shape[1], partner.shape[1])

    def cross_factor(self, weights: NDArray, other: FactorRows) -> NDArray:
        """Cross two marginals, applying each factor's contrast to its own level axis."""
        left, right = self.group, other.group
        pairs = left.codes * right.n_levels + right.codes
        blocks = self._cross(weights, other.marginal, pairs, left.n_levels * right.n_levels)
        # Keep each small outer product together while contrasting its two level axes.
        blocks = blocks.reshape(left.n_levels, right.n_levels, -1)
        blocks = left._public_blocks(blocks)
        blocks = right._public_blocks(blocks, axis=1)
        # Coefficients are ordered (left level, left spline, right level, right spline).
        blocks = blocks.reshape(
            left.coefficient_levels, right.coefficient_levels, left.block_size, right.block_size
        )
        return blocks.transpose(0, 2, 1, 3).reshape(left.shape[1], right.shape[1])
