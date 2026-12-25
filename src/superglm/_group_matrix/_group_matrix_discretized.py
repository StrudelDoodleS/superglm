"""Private discretized group-matrix class implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from ._group_matrix_kernels import (
    _bincount_levels,
    _cell_csr,
    _cell_csr_matches,
    _disc_disc_2d_hist,
    _exact_ssp_moments,
    _float64_operand_exponent_bounds,
    _fused_2d_bincount_2,
    _fused_bincount_2,
    _indexed_row_dot,
    _native,
    _scan_form,
    _ssp_gram_needs_exact,
    _tensor_operand_in_reassociation_range,
)
from ._row_lookup import build_row_lookup

if TYPE_CHECKING:
    from ..types import TensorRawChannels


def _range_shift(weights: NDArray) -> int | None:
    """``k`` with every nonzero of ``2**k * weights`` in ``[2**-128, 2**128]``, or ``None``.

    That range is what the exact-moment gate (``_ssp_gram_needs_exact``)
    admits; a finite float64 vector spanning at most 255 binades gets there by
    a power of two.
    """
    weights = np.asarray(weights)
    # The type, not dtype equality: longdouble compares equal to float64 where
    # it is binary64 (macOS ARM64, Windows) and must keep the exact route.
    if weights.dtype.type is not np.float64 or weights.ndim != 1:
        return None
    low, high = _float64_operand_exponent_bounds(_scan_form(weights.reshape(-1, 1)))
    if high - low > 255:
        return None
    return -((low + high) // 2)


def _shifted_moments(compute, factors: tuple, weights: tuple, owners: tuple) -> tuple | None:
    """The ordinary route's moments of out-of-range weights, at a power-of-two shift.

    Each moment is linear in one weight vector (``owners[i]`` indexes it),
    so the ordinary route runs on ``w' = 2**k w`` and returns ``2**-k`` times
    its result. Inside the gate's range nothing underflows, so bin sums of
    ``n`` rows and a length-``m`` contraction give the route's usual bound
    ``|M^ - M(w)| <= gamma_{n+m} |S|'(|S| o |w|_b)`` (Higham 2002, eq. 3.5);
    both power-of-two shifts are exact, the back-shift checked to round-trip.
    ``None`` when the factors fail the gate or the weights' span cannot be
    placed; the caller then keeps the exact route.
    """
    # Uncertified factors only: a support the execution plan certified
    # arrives as ``factors=()``, admitted by the plan's own dtype test.
    if any(np.asarray(factor).dtype.type is not np.float64 for factor in factors):
        return None
    # The shift places every weight inside the gate, so only the factors can fail it.
    if factors and _ssp_gram_needs_exact(*factors):
        return None
    shifts: list[int] = []
    for vector in weights:
        shift = _range_shift(vector)
        if shift is None:
            return None
        shifts.append(shift)
    shifted = tuple(np.ldexp(vector, shift) for vector, shift in zip(weights, shifts, strict=True))
    moments = compute(*shifted)
    back = []
    with np.errstate(over="ignore", under="ignore"):
        for moment, owner in zip(moments, owners, strict=True):
            restored = np.ldexp(moment, -shifts[owner])
            if not np.array_equal(np.ldexp(restored, shifts[owner]), moment):
                return None
            back.append(restored)
    return tuple(back)


class DiscretizedSSPGroupMatrix:
    """Discretized SSP group matrix: stores dense B_unique + bin index.

    The (n_bins, K) basis at bin centres plus an (n,) row-to-bin index.
    Operations aggregate weights by bin first.
    """

    __slots__ = (
        "B_unique",
        "R_inv",
        "reparametrize",
        "bin_idx",
        "n_bins",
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

    def __init__(self, B_unique: NDArray, R_inv: NDArray, bin_idx: NDArray):
        self.B_unique = np.asarray(B_unique)  # (n_bins, K)
        self.R_inv = np.asarray(R_inv)  # (K, p_g)
        self.reparametrize = True
        self.bin_idx = np.asarray(bin_idx, dtype=np.intp)  # (n,)
        self.n_bins = self.B_unique.shape[0]
        self.shape = (len(bin_idx), self.R_inv.shape[1])
        self.omega = None  # the penalty, in the coordinates penalty_coordinate_map(self) maps
        self.projection = None  # (K, n_sub) projection matrix, set externally
        self.R_inv_local = None  # (n_sub, p) term-to-solver map, when omega is in term coordinates
        self.term_roots = None  # component square roots in those same coordinates
        self.omega_components = None  # list[(suffix, omega)] for multi-penalty, set externally
        self.component_types = None  # dict[suffix, type] for multi-penalty, set externally
        self.structural_ranks = None
        self.lambda_policies = None  # dict[suffix, LambdaPolicy] for multi-penalty, set externally

    def matvec_levels(self, v: NDArray) -> tuple[NDArray, NDArray] | None:
        """``(levels, codes)`` with ``X @ v == levels[codes]``: the basis times ``v`` at each bin."""
        return self.B_unique @ (self.R_inv @ v), self.bin_idx

    def matvec(self, v: NDArray) -> NDArray:
        levels, codes = cast(tuple, self.matvec_levels(v))
        return levels[codes]

    def rmatvec(self, w: NDArray) -> NDArray:
        # Aggregate w by bin, then dense rmatvec
        w_agg = _bincount_levels(self.bin_idx, w, self.n_bins)
        return self.R_inv.T @ (self.B_unique.T @ w_agg)

    def gram(
        self,
        W: NDArray,
        *,
        _support: NDArray | None = None,
        _support_factors_in_range: bool = False,
    ) -> NDArray:
        # Project before accumulation: raw moments can cancel after R_inv. Only
        # the execution layer's same-call float64 check may certify factors.
        factors = () if _support_factors_in_range else (self.B_unique, self.R_inv)
        if _ssp_gram_needs_exact(*factors, W):
            # Weights alone out of range take the ordinary route at a
            # power-of-two shift (``_shifted_moments``).
            shifted = _shifted_moments(
                lambda w: (
                    self.gram(
                        w,
                        _support=_support,
                        _support_factors_in_range=_support_factors_in_range,
                    ),
                ),
                factors,
                (W,),
                (0,),
            )
            if shifted is not None:
                return shifted[0]
            return _exact_ssp_moments(self.B_unique, self.R_inv, W, bin_indices=self.bin_idx)[0]
        W_agg = np.bincount(self.bin_idx, weights=W, minlength=self.n_bins)
        if self.B_unique.dtype != np.float64 or self.R_inv.dtype != np.float64:
            # Weighting promotes integer/float32 inputs before projection in
            # the established association. Do not multiply their factors first.
            raw = self.B_unique.T @ (self.B_unique * W_agg[:, None])
            return self.R_inv.T @ raw @ self.R_inv
        support = self.B_unique @ self.R_inv if _support is None else _support
        return support.T @ (support * W_agg[:, None])

    def gram_rmatvec(
        self,
        W: NDArray,
        Wz: NDArray,
        *,
        _support: NDArray | None = None,
        _support_factors_in_range: bool = False,
        _bin_sums: NDArray | None = None,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Compute gram(W), rmatvec(W), rmatvec(Wz) with shared bincount.

        Returns (gram, XtW, XtWz). Only the execution layer may certify the
        factors; weights and RHS keep their own checks. A batched caller whose
        ``Wz`` is ``W`` passes W's bin sums as ``_bin_sums``.
        """
        factors = () if _support_factors_in_range else (self.B_unique, self.R_inv)
        if _ssp_gram_needs_exact(*factors, W, Wz):
            shifted = _shifted_moments(
                lambda w, wz: self.gram_rmatvec(
                    w,
                    wz,
                    _support=_support,
                    _support_factors_in_range=_support_factors_in_range,
                ),
                factors,
                (W, Wz),
                (0, 0, 1),
            )
            if shifted is not None:
                return shifted[0], shifted[1], shifted[2]
            gram, xtw, xtwz = _exact_ssp_moments(
                self.B_unique, self.R_inv, W, Wz, bin_indices=self.bin_idx
            )
            return gram, cast(NDArray, xtw), cast(NDArray, xtwz)
        if _bin_sums is None:
            W_agg, Wz_agg = _fused_bincount_2(
                _native(self.bin_idx), _native(W), _native(Wz), self.n_bins
            )
        else:
            W_agg = Wz_agg = _bin_sums
        if self.B_unique.dtype != np.float64 or self.R_inv.dtype != np.float64:
            raw = self.B_unique.T @ (self.B_unique * W_agg[:, None])
            return (
                self.R_inv.T @ raw @ self.R_inv,
                self.R_inv.T @ (self.B_unique.T @ W_agg),
                self.R_inv.T @ (self.B_unique.T @ Wz_agg),
            )
        support = self.B_unique @ self.R_inv if _support is None else _support
        gram = support.T @ (support * W_agg[:, None])
        return gram, support.T @ W_agg, support.T @ Wz_agg

    def toarray(self) -> NDArray:
        return (self.B_unique @ self.R_inv)[self.bin_idx]

    def row_subset(self, idx: NDArray) -> DiscretizedSSPGroupMatrix:
        # type(self): subsetting must not downcast a lossless-support subclass.
        sub = type(self)(self.B_unique, self.R_inv, self.bin_idx[idx])
        sub.reparametrize = getattr(self, "reparametrize", True)
        sub.omega = self.omega
        sub.projection = self.projection
        sub.R_inv_local = getattr(self, "R_inv_local", None)
        sub.term_roots = getattr(self, "term_roots", None)
        sub.omega_components = self.omega_components
        sub.component_types = self.component_types
        sub.structural_ranks = getattr(self, "structural_ranks", None)
        return sub


class DiscretizedSCOPGroupMatrix:
    """Discretized SCOP group matrix: bin-level centered SCOP design.

    Kept so a model the retired SCOP engine fitted (0.41.0 or earlier) loads;
    nothing builds one now. Stores the centred SCOP design at bin centres
    ``(n_bins, q_eff)``, already in solver space (no ``R_inv``), plus the
    ``(n,)`` row-to-bin index.
    """

    __slots__ = (
        "B_scop_unique",
        "bin_idx",
        "n_bins",
        "shape",
    )

    def __init__(self, B_scop_unique: NDArray, bin_idx: NDArray):
        self.B_scop_unique = np.asarray(B_scop_unique)  # (n_bins, q_eff)
        self.bin_idx = np.asarray(bin_idx, dtype=np.intp)  # (n,)
        self.n_bins = self.B_scop_unique.shape[0]
        self.shape = (len(bin_idx), self.B_scop_unique.shape[1])

    def matvec(self, v: NDArray) -> NDArray:
        vals = self.B_scop_unique @ v  # (n_bins,)
        return vals[self.bin_idx]

    def rmatvec(self, w: NDArray) -> NDArray:
        w_agg = np.bincount(self.bin_idx, weights=w, minlength=self.n_bins)
        return self.B_scop_unique.T @ w_agg

    def gram(self, W: NDArray) -> NDArray:
        W_agg = np.bincount(self.bin_idx, weights=W, minlength=self.n_bins)
        return self.B_scop_unique.T @ (self.B_scop_unique * W_agg[:, None])

    def gram_rmatvec(self, W: NDArray, Wz: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        W_agg, Wz_agg = _fused_bincount_2(
            _native(self.bin_idx), _native(W), _native(Wz), self.n_bins
        )
        BtW_agg = self.B_scop_unique.T @ W_agg
        BtWz_agg = self.B_scop_unique.T @ Wz_agg
        BtWB = self.B_scop_unique.T @ (self.B_scop_unique * W_agg[:, None])
        return BtWB, BtW_agg, BtWz_agg

    def toarray(self) -> NDArray:
        return self.B_scop_unique[self.bin_idx]

    def row_subset(self, idx: NDArray) -> DiscretizedSCOPGroupMatrix:
        return DiscretizedSCOPGroupMatrix(self.B_scop_unique, self.bin_idx[idx])


class DiscretizedSplineCategoricalGroupMatrix:
    """One spline-by-category level using compressed spline support.

    The effective full matrix is zero outside ``row_idx`` and equals
    ``B_unique[bin_idx_level] @ R_inv`` on rows in the category level.  This
    keeps fit algebra on the spline support grid instead of the observation
    row subset used by :class:`SplineCategoricalGroupMatrix`.
    """

    __slots__ = (
        "B_unique",
        "R_inv",
        "bin_idx_level",
        "row_idx",
        "_row_order",
        "_sorted_rows",
        "_row_lookup_certificate",
        "n_bins",
        "n_rows",
        "shape",
        "_p_b",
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
        "_bin_code_source",
    )

    def __init__(
        self,
        B_unique: NDArray,
        R_inv: NDArray,
        bin_idx: NDArray,
        row_idx: NDArray,
        *,
        n_rows: int | None = None,
        bin_idx_is_level: bool = False,
    ):
        self.B_unique = np.asarray(B_unique, dtype=np.float64)
        self.R_inv = np.asarray(R_inv, dtype=np.float64)
        # Own the category indices so a caller cannot invalidate the cached
        # row lookup by mutating the constructor argument.
        self.row_idx = np.array(row_idx, dtype=np.intp, copy=True)
        self.row_idx.flags.writeable = False
        self._row_order = None
        self._sorted_rows = None
        self._row_lookup_certificate = None
        bin_idx_arr = np.asarray(bin_idx, dtype=np.intp)
        self.bin_idx_level = (
            bin_idx_arr if bin_idx_is_level else bin_idx_arr[self.row_idx]
        ).astype(np.intp, copy=False)
        self.n_bins = self.B_unique.shape[0]
        if n_rows is not None:
            self.n_rows = int(n_rows)
        elif bin_idx_is_level:
            self.n_rows = int(self.row_idx.max()) + 1 if self.row_idx.size else 0
        else:
            self.n_rows = len(bin_idx_arr)
        self.shape = (self.n_rows, self.R_inv.shape[1])
        self._p_b = self.B_unique.shape[1]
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
        self._bin_code_source = None

    def __getstate__(self):
        dict_state, slot_state = cast(
            tuple[dict[str, object] | None, dict[str, object]], object.__getstate__(self)
        )
        slot_state.pop("_row_order", None)
        slot_state.pop("_sorted_rows", None)
        slot_state.pop("_row_lookup_certificate", None)
        slot_state.pop("_level_support", None)
        slot_state.pop("_bin_code_source", None)
        return dict_state, slot_state

    def __setstate__(self, state):
        # The lookup is rebuilt lazily; NumPy pickle does not keep readonly flags.
        dict_state, slot_state = state
        if dict_state is not None:
            self.__dict__.update(dict_state)
        for name, value in slot_state.items():
            setattr(self, name, value)
        self.row_idx = np.array(self.row_idx, dtype=np.intp, copy=True)
        self.row_idx.flags.writeable = False
        self._row_order = None
        self._sorted_rows = None
        self._row_lookup_certificate = None
        self._level_support = None
        self._bin_code_source = None
        if "R_inv_local" not in slot_state:
            self.R_inv_local = None
        if "term_roots" not in slot_state:
            self.term_roots = None

    def matvec(self, v: NDArray) -> NDArray:
        out = np.zeros(self.n_rows, dtype=np.float64)
        if self.row_idx.size:
            vals = self.B_unique @ (self.R_inv @ v)
            out[self.row_idx] = vals[self.bin_idx_level]
        return out

    def rmatvec(self, w: NDArray) -> NDArray:
        if self.row_idx.size:
            w_agg = np.bincount(
                self.bin_idx_level,
                weights=w[self.row_idx],
                minlength=self.n_bins,
            )
        else:
            w_agg = np.zeros(self.n_bins, dtype=np.float64)
        return self.R_inv.T @ (self.B_unique.T @ w_agg)

    def gram(self, W: NDArray) -> NDArray:
        if self.row_idx.size:
            W_agg = np.bincount(
                self.bin_idx_level,
                weights=W[self.row_idx],
                minlength=self.n_bins,
            )
        else:
            W_agg = np.zeros(self.n_bins, dtype=np.float64)
        BtWB = self.B_unique.T @ (self.B_unique * W_agg[:, None])
        return self.R_inv.T @ BtWB @ self.R_inv

    def gram_rmatvec(self, W: NDArray, Wz: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        if self.row_idx.size:
            W_agg, Wz_agg = _fused_bincount_2(
                _native(self.bin_idx_level),
                _native(W[self.row_idx]),
                _native(Wz[self.row_idx]),
                self.n_bins,
            )
        else:
            W_agg = np.zeros(self.n_bins, dtype=np.float64)
            Wz_agg = np.zeros(self.n_bins, dtype=np.float64)
        BtW_agg = self.B_unique.T @ W_agg
        BtWz_agg = self.B_unique.T @ Wz_agg
        BtWB = self.B_unique.T @ (self.B_unique * W_agg[:, None])
        gram = self.R_inv.T @ BtWB @ self.R_inv
        xtw = self.R_inv.T @ BtW_agg
        xtwz = self.R_inv.T @ BtWz_agg
        return gram, xtw, xtwz

    def toarray(self) -> NDArray:
        out = np.zeros(self.shape, dtype=np.float64)
        if self.row_idx.size:
            out[self.row_idx] = (self.B_unique @ self.R_inv)[self.bin_idx_level]
        return out

    def row_subset(self, idx: NDArray) -> DiscretizedSplineCategoricalGroupMatrix:
        idx_raw = np.asarray(idx)
        if np.issubdtype(idx_raw.dtype, np.bool_):
            idx_arr = np.flatnonzero(idx_raw).astype(np.intp, copy=False)
        else:
            idx_arr = idx_raw.astype(np.intp, copy=False)
        if self.row_idx.size and idx_arr.size:
            # Chunked fits revisit this parent many times. Sort once, retaining
            # the original level order used by bin_idx_level and its algebra.
            if self._sorted_rows is None:
                self._sorted_rows, self._row_order, self._row_lookup_certificate = build_row_lookup(
                    self.row_idx, with_order=True
                )
            pos = np.searchsorted(self._sorted_rows, idx_arr)
            in_bounds = pos < self._sorted_rows.size
            matched = np.zeros(idx_arr.size, dtype=bool)
            matched[in_bounds] = self._sorted_rows[pos[in_bounds]] == idx_arr[in_bounds]
            pos_sub = np.flatnonzero(matched).astype(np.intp, copy=False)
            pos_self = cast(NDArray[np.intp], self._row_order)[pos[matched]]
            bin_idx_level = self.bin_idx_level[pos_self]
        else:
            pos_sub = np.empty(0, dtype=np.intp)
            bin_idx_level = np.empty(0, dtype=np.intp)
        # type(self): subsetting must not downcast a lossless-support subclass.
        sub = type(self)(
            self.B_unique,
            self.R_inv,
            bin_idx_level,
            pos_sub,
            n_rows=len(idx_arr),
            bin_idx_is_level=True,
        )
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


class DiscretizedTensorGroupMatrix(DiscretizedSSPGroupMatrix):
    """Discretized tensor interaction with factored Kronecker structure.

    Also stores the marginal bases (B1_unique, B2_unique) and bin indices
    (idx1, idx2), so Gram, matvec and rmatvec use the product structure;
    ``self.B_unique`` keeps the joint basis for paths that do not.

    ``raw_channels`` is the margins' raw B-spline band (``TensorRawChannels``)
    when narrower than the centred joint row, else ``None``; it survives
    subsets and rebuilds only while the marginal tables are unchanged.
    """

    __slots__ = (
        "B1_unique_t",
        "B2_unique_t",
        "idx1",
        "idx2",
        "n_bins1",
        "n_bins2",
        "tensor_id",
        "raw_channels",
        "_raw_channel_state",
        "_own_margin_cache",
        "_cell_csr",
        "_margin_codes",
    )

    def __init__(
        self,
        B1_unique: NDArray,
        B2_unique: NDArray,
        idx1: NDArray,
        idx2: NDArray,
        B_joint: NDArray,
        R_inv: NDArray,
        pair_idx: NDArray,
        tensor_id: int,
        raw_channels: TensorRawChannels | None = None,
    ):
        super().__init__(B_joint, R_inv, pair_idx)
        self.B1_unique_t = np.asarray(B1_unique)
        self.B2_unique_t = np.asarray(B2_unique)
        self.idx1 = np.asarray(idx1, dtype=np.intp)
        self.idx2 = np.asarray(idx2, dtype=np.intp)
        self.n_bins1 = self.B1_unique_t.shape[0]
        self.n_bins2 = self.B2_unique_t.shape[0]
        self.tensor_id = tensor_id
        self.raw_channels = raw_channels
        self._raw_channel_state = (
            None
            if raw_channels is None
            else (raw_channels, self.B1_unique_t.copy(), self.B2_unique_t.copy())
        )
        self._own_margin_cache: dict[tuple[int, int, int], int | None] = {}
        self._cell_csr: tuple[NDArray, NDArray] | None = None
        self._margin_codes = None

    def __getstate__(self):
        # The cell-CSR is eight bytes a row of derivable state: rebuilt on use.
        dict_state, slot_state = cast(
            tuple[dict[str, object] | None, dict[str, object]], object.__getstate__(self)
        )
        slot_state.pop("_cell_csr", None)
        slot_state.pop("_margin_codes", None)
        return dict_state, slot_state

    def __setstate__(self, state):
        # Defaults for pickles without these slots: the dense stage runs, and a
        # saved band is never certified against newly snapshotted tables.
        dict_state, slot_state = state
        if dict_state is not None:
            self.__dict__.update(dict_state)
        self.raw_channels = None
        self._raw_channel_state = None
        self._cell_csr = None
        self._margin_codes = None
        for name, value in slot_state.items():
            setattr(self, name, value)

    def _current_raw_channels(self) -> TensorRawChannels | None:
        """Drop a band whose construction-time marginal tables have changed."""
        band, state = self.raw_channels, self._raw_channel_state
        if band is not None and (
            state is None
            or band is not state[0]
            or any(
                current.dtype != saved.dtype or not np.array_equal(current, saved)
                for current, saved in zip((self.B1_unique_t, self.B2_unique_t), state[1:])
            )
        ):
            self.raw_channels = None
            self._raw_channel_state = None
        return self.raw_channels

    def cell_csr(self) -> tuple[NDArray, NDArray]:
        """The rows sorted by grid cell, ``(ptr, order)`` as ``_cell_csr`` returns them.

        The public indices may be mutated through shared arrays, so the cache
        is checked by one allocation-free scan before reuse.
        """
        if self._cell_csr is not None and not _cell_csr_matches(
            *self._cell_csr, self.idx1, self.idx2, self.n_bins1, self.n_bins2
        ):
            self._cell_csr = None
        if self._cell_csr is None:
            self._cell_csr = _cell_csr(self.idx1, self.idx2, self.n_bins1, self.n_bins2)
        return self._cell_csr

    def _factored_gram_raw(self, w_grid: NDArray) -> NDArray:
        """Compute the raw tensor Gram, ordered by j1 * K2 + j2.

        Contracts the marginal row outer products, usually by two GEMMs.
        """
        B1, B2 = self.B1_unique_t, self.B2_unique_t
        K1, K2 = B1.shape[1], B2.shape[1]
        n1, n2 = B1.shape[0], B2.shape[0]
        # Reassociate through B2's outer table only when it costs no more
        # workspace than the weighted contraction (a wide second margin).
        left_cells = n2 * K1 * K1
        right_cells = n1 * K2 * K2
        outer_cells = n2 * K2 * K2
        old_cells = n1 * n2 * K2 + right_cells
        B1_outer = (B1[:, :, None] * B1[:, None, :]).reshape(n1, K1 * K1)
        # Forming B2's outer product before weighting changes integer/float32
        # promotion, so only float64 operands reassociate.
        float64_inputs = B1.dtype == B2.dtype == w_grid.dtype == np.float64
        # Five factors make each raw Gram term: nonzeros within 2**(+/-128)
        # cannot overflow even through two 2**63-term sums (640 + 126 < 1024).
        # Operands outside that range keep the weighting-first order.
        reassociate = (
            float64_inputs
            and outer_cells + min(left_cells, right_cells) <= old_cells
            and _tensor_operand_in_reassociation_range(_scan_form(B1))
            and _tensor_operand_in_reassociation_range(_scan_form(B2))
            and _tensor_operand_in_reassociation_range(_scan_form(w_grid))
        )
        if reassociate:
            # Marginal tables can be mutable aliases: recompute, never cache.
            B2_outer = (B2[:, :, None] * B2[:, None, :]).reshape(n2, K2 * K2)
            if right_cells <= left_cells:
                G_K1K1_K2K2 = B1_outer.T @ (w_grid @ B2_outer)
            else:
                G_K1K1_K2K2 = (B1_outer.T @ w_grid) @ B2_outer
        else:
            WB2 = w_grid[:, :, None] * B2[None, :, :]
            C = WB2.transpose(0, 2, 1) @ B2[None, :, :]
            G_K1K1_K2K2 = B1_outer.T @ C.reshape(n1, K2 * K2)
        return G_K1K1_K2K2.reshape(K1, K1, K2, K2).transpose(0, 2, 1, 3).reshape(K1 * K2, K1 * K2)

    def gram(self, W: NDArray, *, _support: NDArray | None = None) -> NDArray:
        w_grid = _disc_disc_2d_hist(
            _native(self.idx1), _native(self.idx2), _native(W), self.n_bins1, self.n_bins2
        )
        G_raw = self._factored_gram_raw(w_grid)
        return self.R_inv.T @ G_raw @ self.R_inv

    def gram_rmatvec_from_grids(
        self, w_grid: NDArray, wz_grid: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Factored gram + rmatvec from precomputed tensor weight grids."""
        B1, B2 = self.B1_unique_t, self.B2_unique_t
        G_raw = self._factored_gram_raw(w_grid)
        gram = self.R_inv.T @ G_raw @ self.R_inv
        xtw = self.R_inv.T @ (B1.T @ w_grid @ B2).ravel()
        xtwz = self.R_inv.T @ (B1.T @ wz_grid @ B2).ravel()
        return gram, xtw, xtwz

    def gram_rmatvec(
        self, W: NDArray, Wz: NDArray, *, _support: NDArray | None = None
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Factored gram + rmatvec with shared 2D bincount."""
        w_grid, wz_grid = _fused_2d_bincount_2(
            self.idx1, self.idx2, W, Wz, self.n_bins1, self.n_bins2
        )
        return self.gram_rmatvec_from_grids(w_grid, wz_grid)

    def matvec_levels(self, v: NDArray) -> tuple[NDArray, NDArray] | None:
        """``(levels, codes)`` on the observed bin pairs, or ``None`` where factoring costs less."""
        # Small observed support: evaluate on the unique pairs and scatter,
        # instead of an (n, K2) temporary on the factored path.
        n_obs, p_g = self.shape
        direct_pair_cost = self.B_unique.shape[0] * p_g
        factored_obs_cost = self.B1_unique_t.shape[0] * p_g + n_obs * self.B2_unique_t.shape[1]
        return super().matvec_levels(v) if direct_pair_cost <= factored_obs_cost else None

    def matvec(self, v: NDArray) -> NDArray:
        table = self.matvec_levels(v)
        if table is not None:
            return table[0][table[1]]
        B1, B2 = self.B1_unique_t, self.B2_unique_t
        K1, K2 = B1.shape[1], B2.shape[1]
        u = (self.R_inv @ v).reshape(K1, K2)
        B1u = B1 @ u  # (n_bins1, K2)
        # The fused kernel sums sequentially, so its range differs from NumPy's
        # pairwise sum; extreme operands keep NumPy's.
        if (
            B1u.dtype == B2.dtype == np.float64
            and _tensor_operand_in_reassociation_range(_scan_form(B1u))
            and _tensor_operand_in_reassociation_range(_scan_form(B2))
        ):
            return _indexed_row_dot(B1u, B2, self.idx1, self.idx2)
        return np.sum(B1u[self.idx1] * B2[self.idx2], axis=1)

    def rmatvec(self, w: NDArray) -> NDArray:
        B1, B2 = self.B1_unique_t, self.B2_unique_t
        w_grid = _disc_disc_2d_hist(
            _native(self.idx1), _native(self.idx2), _native(w), self.n_bins1, self.n_bins2
        )
        return self.R_inv.T @ (B1.T @ w_grid @ B2).ravel()

    def row_subset(self, idx: NDArray) -> DiscretizedTensorGroupMatrix:
        sub = DiscretizedTensorGroupMatrix(
            self.B1_unique_t,
            self.B2_unique_t,
            self.idx1[idx],
            self.idx2[idx],
            self.B_unique,  # B_joint stays the same (covers all pairs)
            self.R_inv,
            self.bin_idx[idx],
            tensor_id=self.tensor_id,
            raw_channels=self._current_raw_channels(),
        )
        sub.reparametrize = getattr(self, "reparametrize", True)
        sub.omega = self.omega
        sub.projection = self.projection
        sub.R_inv_local = getattr(self, "R_inv_local", None)
        sub.omega_components = self.omega_components
        sub.component_types = self.component_types
        sub.structural_ranks = getattr(self, "structural_ranks", None)
        return sub


class SupportCompressedSplineCategoricalGroupMatrix(DiscretizedSplineCategoricalGroupMatrix):
    """Exact ``spline_cat`` basis stored one row per distinct row.

    Numerically identical to :class:`SplineCategoricalGroupMatrix`; only the
    storage differs. Distinct from its binned parent because it is lossless:
    ``bin_idx_level`` indexes exact distinct rows, not bins. The levels share
    one ``(n_support, p_b)`` support, each with its own row index into it.
    """

    __slots__ = ()

    @property
    def is_lossless_support(self) -> bool:
        return True


class SupportCompressedSSPGroupMatrix(DiscretizedSSPGroupMatrix):
    """Exact SSP basis stored one row per distinct row.

    Numerically identical to :class:`SparseSSPGroupMatrix`; only the storage
    differs. Distinct from its binned parent because it is lossless:
    ``bin_idx`` indexes exact distinct rows, not bins.
    """

    __slots__ = ()

    @property
    def is_lossless_support(self) -> bool:
        return True

    def distinct_rows(self, live: NDArray[np.bool_], *by: NDArray) -> tuple[NDArray, NDArray]:
        """Return active distinct design rows and per-distinct-row sums of each ``by`` array over ``live``."""
        n, at = len(self.B_unique), self.bin_idx[live]
        has = np.bincount(at, minlength=n) > 0
        sums = [np.bincount(at, weights=each[live], minlength=n)[has] for each in by]
        return self.B_unique[has] @ self.R_inv, np.array(sums)
