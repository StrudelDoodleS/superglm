"""Column-local centring: repair a rejected raw-moment build at its failing columns only."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ._factor_smooth_products import FactorRows, factor_rows_fit, sparse_rows_fit
from ._group_matrix_centered import (
    RawMomentRejection,
    _compact_support,
    _compact_support_rows,
    _raw_centering_admitted,
    _reads_as_float64,
)
from ._group_matrix_core import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    FactorSmoothGroupMatrix,
    SparseGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from ._group_matrix_discretized import (
    DiscretizedSCOPGroupMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
)
from ._group_matrix_kernels import _fused_bincount_2, _native

if TYPE_CHECKING:
    from ..group_matrix import GroupMatrix

# Support rows anchored at a time: bounds the (rows, raw width) transient.
_SUPPORT_CHUNK_BYTES = 8 << 20
# Ceiling on the centred support columns the repair holds at once over every
# failing column, and on the weighted rows of the failing columns it forms at
# once (at least one).  A categorical or SCOP support's value copy and the own
# block's mass-weighted temporary take the transient to about four times it,
# beside the kept projections (``_MAX_KEPT_PROJECTION_BYTES``) and one more
# projected support (``ColumnRepair._product``).
_MAX_CENTRED_COLUMN_BYTES = 64 << 20
# Only projections made by the repair count towards its retention budget.
# The rejected raw build already owns any projections it lends to the repair.
_MAX_KEPT_PROJECTION_BYTES = _MAX_CENTRED_COLUMN_BYTES


class RecentredColumns(NamedTuple):
    """One group's recentred columns: their design indices, centred support and row codes.

    Row ``r`` of column ``columns[i]`` is ``values[codes[r], i]``, centred
    about the column's ``mean_x`` entry.  Owner: the build that recentred
    them; it lives as long as that build's system is assembled.
    """

    columns: NDArray
    values: NDArray
    codes: NDArray


def recentred_products(
    recentred: tuple[RecentredColumns, ...], weighted: NDArray
) -> Iterator[tuple[NDArray, NDArray]]:
    """``(columns, sum_r weighted_r c_j(r))`` for each group of recentred columns.

    ``weighted`` summed by the group's support codes, then against its centred
    support: the repair's own product with a failing partner of another
    group, so a recentred column's raw values, whose ``kappa`` the repair
    removed, never meet ``weighted``.  ``n + n_s`` roundings a term beyond
    those that formed ``c_j`` and ``weighted``, ``n_s`` the support rows.
    """
    for group in recentred:
        summed = np.bincount(group.codes, weights=weighted, minlength=group.values.shape[0])
        yield group.columns, summed @ group.values


class _Reader(Enum):
    """How to multiply a group's admitted columns without projecting a rounded sum."""

    DIRECT = auto()  # rmatvec already multiplies the column values
    BY_BIN = auto()  # aggregate weights, then multiply the projected support
    BY_ROW = auto()  # one projected spline row per observation


def _admitted_readers(group_matrices, supports) -> list[_Reader] | None:
    """Choose a product for every group without allocating any projections."""
    direct = (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        DiscretizedSCOPGroupMatrix,
        SparseGroupMatrix,
    )
    binned = (DiscretizedSSPGroupMatrix, DiscretizedSplineCategoricalGroupMatrix)
    # Beside a wide interaction it pays to project a narrow sparse spline
    # to avoid expanding the whole interaction in every row chunk.
    mixed = any(type(gm) is FactorSmoothGroupMatrix for gm in group_matrices)
    readers = []
    for gm in group_matrices:
        if isinstance(gm, direct):
            readers.append(_Reader.DIRECT)
        elif isinstance(gm, binned):
            carried = supports is not None and gm in supports
            if not carried and not (gm.B_unique.dtype == gm.R_inv.dtype == np.float64):
                return None
            readers.append(_Reader.BY_BIN)
        elif factor_rows_fit(gm) or (mixed and sparse_rows_fit(gm)):
            readers.append(_Reader.BY_ROW)
        elif (
            mixed
            and type(gm) is SplineCategoricalGroupMatrix
            and gm.B_level.dtype == gm.R_inv.dtype == np.float64
            and 8 * len(gm.row_idx) * gm.shape[1] <= _MAX_KEPT_PROJECTION_BYTES
        ):
            readers.append(_Reader.BY_ROW)
        else:
            return None
    return readers


def _project(gm) -> NDArray | FactorRows:
    """Project the spline before summing, so cancellation acts on individual rows."""
    if type(gm) is FactorSmoothGroupMatrix:
        return FactorRows.project(gm)
    if type(gm) is SparseSSPGroupMatrix:
        return gm.B @ gm.R_inv
    if type(gm) is SplineCategoricalGroupMatrix:
        return gm.B_level @ gm.R_inv
    return gm.B_unique @ gm.R_inv


@dataclass(slots=True)
class ColumnRepair:
    """Columns centred once for one system or one set of signed derivative directions.

    The moment assembly lends any projections it has already made. This
    repair owns only the extra projections it retains across chunks and
    directions. Neither owner survives a change of basis or row selection.
    """

    group_matrices: Sequence[GroupMatrix]
    readers: list[_Reader]
    kept: NDArray
    recentred: tuple[RecentredColumns, ...]
    _retained: dict[GroupMatrix, NDArray | FactorRows] = field(default_factory=dict, init=False)
    _retained_bytes: int = field(default=0, init=False)

    def _projection(self, gm, borrowed: Mapping) -> NDArray | FactorRows:
        """Borrow an existing projection or build one, keeping it only if it fits."""
        if gm in borrowed:
            return borrowed[gm]
        if gm in self._retained:
            return self._retained[gm]
        support = _project(gm)
        if self._retained_bytes + support.nbytes <= _MAX_KEPT_PROJECTION_BYTES:
            self._retained[gm] = support
            self._retained_bytes += support.nbytes
        return support

    def _product(self, gm, reader: _Reader, weighted: NDArray, borrowed: Mapping) -> NDArray:
        """Multiply a chunk of weighted rows by one group in its solver coordinates."""
        if reader is _Reader.DIRECT:
            return np.stack([gm.rmatvec(row) for row in weighted])

        support = self._projection(gm, borrowed)
        if isinstance(support, FactorRows):
            return np.stack([support.rmatvec(row) for row in weighted])
        if reader is _Reader.BY_ROW:
            if type(gm) is SplineCategoricalGroupMatrix:
                weighted = weighted[:, gm.row_idx]
            return weighted @ support

        level = isinstance(gm, DiscretizedSplineCategoricalGroupMatrix)
        codes = gm.bin_idx_level if level else gm.bin_idx
        summed = np.stack(
            [
                np.bincount(
                    codes, weights=row[gm.row_idx] if level else row, minlength=len(support)
                )
                for row in weighted
            ]
        )
        return summed @ support

    def products(self, weighted: NDArray, borrowed: Mapping) -> NDArray:
        """Return weighted @ X for the subsequent selection of admitted columns."""
        return np.concatenate(
            [
                self._product(gm, reader, weighted, borrowed)
                for gm, reader in zip(self.group_matrices, self.readers, strict=True)
            ],
            axis=1,
        )


class _AnchoredColumns(NamedTuple):
    """The rejected columns on their own support, with their two-part centre and row sums."""

    values: NDArray
    codes: NDArray
    centre: tuple[NDArray, NDArray]
    mass: NDArray
    response: NDArray


def _observation_columns(gm, local: NDArray) -> NDArray:
    """Read only the failing columns, including the reference level of an SZ contrast."""
    values = np.empty((gm.shape[0], len(local)), dtype=np.float64)
    unit = np.zeros(gm.shape[1], dtype=np.float64)
    for i, column in enumerate(local):
        unit[column] = 1.0
        values[:, i] = gm.matvec(unit)
        unit[column] = 0.0
    return values


def _selected_support(
    gm, local: NDArray, rows: int
) -> tuple[NDArray, NDArray, NDArray | None] | None:
    """Select the failing columns without expanding a categorical's full identity matrix."""
    if isinstance(gm, CategoricalGroupMatrix):
        values = np.zeros((rows, len(local)), dtype=np.float64)
        values[local, np.arange(len(local))] = 1.0
        return values, gm.codes, None

    support = _compact_support(gm)
    if support is None:
        return None
    values, codes, transform = support
    operands = (values,) if transform is None else (values, transform)
    if any(not _reads_as_float64(array.dtype) for array in operands):
        return None
    if transform is None:
        return values[:, local], codes, None
    return values, codes, np.asarray(transform[:, local], dtype=np.float64)


def _anchor_centred_columns(
    gm, local: NDArray, W: NDArray, weighted_z: NDArray, sum_w: float
) -> _AnchoredColumns | None:
    """Centre the selected columns about their heaviest row, then their weighted mean.

    Keep the projected anchor and shift apart to preserve the low part of
    the centre. Work in chunks of float64 rows to avoid copying a tensor
    grid at once or subtracting in an integer dtype.
    """
    rows = _compact_support_rows(gm)
    if rows is None:
        rows = len(W)
        values = _observation_columns(gm, local)
        codes, transform = np.arange(rows), None
        mass, response = W, weighted_z
    else:
        selected = _selected_support(gm, local, rows)
        if selected is None:
            return None
        values, codes, transform = selected
        mass, response = _fused_bincount_2(_native(codes), _native(W), _native(weighted_z), rows)
    anchor = np.asarray(values[int(np.argmax(mass))], dtype=np.float64)
    step = max(1, _SUPPORT_CHUNK_BYTES // (8 * max(values.shape[1], 1)))
    shift = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, rows, step):
        block = np.asarray(values[start : start + step], dtype=np.float64)
        shift += mass[start : start + step] @ (block - anchor)
    shift /= sum_w
    centred = np.empty((rows, len(local)), dtype=np.float64)
    for start in range(0, rows, step):
        block = (np.asarray(values[start : start + step], dtype=np.float64) - anchor) - shift
        centred[start : start + step] = block if transform is None else block @ transform
    parts = (anchor, shift) if transform is None else (anchor @ transform, shift @ transform)
    return _AnchoredColumns(centred, codes, parts, mass, response)


def column_local_centering(
    *,
    dm,
    W: NDArray,
    rejected: RawMomentRejection,
    sum_w: float,
) -> tuple[NDArray, NDArray, NDArray, tuple[RecentredColumns, ...]] | None:
    """``(mean_x, data_gram, rhs, recentred)`` from rejected raw moments, recentring only the failing columns.

    The raw-moment certificate (``_raw_centering_admitted``) is per column:
    subtracting raw moments keeps column ``j`` in the rounding envelope of a Gram
    when ``kappa_j^2 = 1 + m_j^2 / s_j^2 <= 2``, ``m_j`` its weighted mean and
    ``s_j`` its centred RMS (Chan, Golub & LeVeque 1983, eqs. 3.2-3.3).  A 0/1
    indicator whose level carries a weight share ``p > 1/2`` fails it, ``kappa^2 =
    1 / (1 - p)``.  Each failing column alone is recentred inside its own group: its
    compact support is anchored at the group's heaviest support row and centred
    about its weighted mean before any product (``_anchor_centred_columns``),
    giving centred rows ``c_j``, and its row of the Gram is

    - against an admitted column ``k``: ``W c_j`` against ``k``'s values ``x_k``
      themselves (an SSP support projected before any product,
      ``_admitted_readers``), less ``k``'s raw mean times ``e_j = sum W c_j``;
    - against a failing column of its own group: ``sum_b mass_b c_j c_k`` over
      support rows; of another group: ``W c_j`` summed by that group's codes
      against its centred support.

    Entries between two admitted columns, their means and right-hand sides are
    bitwise the raw rung's.  The cost is one gather and one transpose product of
    the design per failing column, ``O(n G)`` for ``G`` groups, against the chunked
    pass's ``O(n p^2)``. A factor smooth or sparse spline in a mixed design
    uses one support row per observation for its rejected columns and
    projects only its marginal for the others. ``recentred`` holds each group's
    recentred columns and centred support (``RecentredColumns``). Callers meet
    them with other rows through ``recentred_products``. Returns ``None`` when
    a failing column has no eligible support, when the centred supports
    exceed ``_MAX_CENTRED_COLUMN_BYTES``, when a group's admitted columns cannot be
    read as their own values, or when an entry between admitted columns is not
    finite.

    **Error.**  Each recentred entry is a sum over rows of ``W_r c_j(r) y_k(r)``
    with ``y_k`` the partner's centred (or admitted-minus-raw-mean) values, evaluated
    with at most ``K = n + n_g + n_h + q_g + q_h + 5`` roundings a term, so it lies
    within ``gamma_K sum_r W_r A_j(r) (A_k(r) + |m^_k|)`` of the exact sum over the
    computed centre (Higham 2002, sec. 3.1), ``A`` the absolute product of the
    factors each kernel multiplies.  By Cauchy-Schwarz ``sum W A_j A_k <= S a_j a_k``
    (``S = sum W``, ``a`` the weighted RMS of ``A``), and an admitted column has
    ``a_k = kappa_k s_k <= sqrt(2) s_k`` and ``|m^_k| <= s_k``, so a recentred entry
    lies within ``(1 + sqrt(2)) gamma_K S a_j s_k``.  That holds where ``x_k`` is
    the projection the raw Gram reads (an exact ``DiscretizedSSPGroupMatrix`` or
    ``SupportCompressedSSPGroupMatrix``).  A tensor and a spline-by-category level
    apply ``R_inv`` after contracting ``B_unique``, so the projection's ``q_h``
    roundings add ``gamma_(q_h) sum_r W_r |c_j(r)| (|B_unique| |T_k|)(code_r)``.
    Raw subtraction between two admitted columns lies within ``(3 + 2 sqrt(2))
    gamma_K S s_k s_l``.

    **Centre.**  The returned centre ``mu~_j = fl(v_h T_j) + fl(shift T_j)`` is the
    counterpart of ``c_j``: the projected support ``fl(v_b T_j)`` lies within
    ``gamma_q |v_b| |T_j| + gamma_(q+1) (|v_h| + |shift|) |T_j| + gamma_(q+2)
    (|v_b - v_h| + |shift|) |T_j|`` of ``mu~_j + c_j(b)``.  Projecting ``fl(v_h +
    shift)`` instead would erase ``shift`` where ``|shift| < u |v_h|``.  ``mu~_j``
    differs from the exact weighted mean by a constant ``d_j``, which enters an
    entry only at second order in ``u``.
    """
    weighted_z = rejected.weighted_z
    if (
        weighted_z is None
        or rejected.xtw is None
        or rejected.raw_gram is None
        or rejected.raw_rhs is None
    ):
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sum_weighted_z = rejected.sum_weighted_z
        if sum_weighted_z is None:
            sum_weighted_z = float(np.sum(weighted_z, dtype=np.float64))
        # The raw rung's subtraction, operation for operation.
        mean_x = rejected.xtw / sum_w
        gram = rejected.raw_gram - np.outer(rejected.xtw, mean_x)
        gram = 0.5 * (gram + gram.T)
        scale = np.sqrt(np.diag(gram) / sum_w)
        rhs = rejected.raw_rhs - mean_x * sum_weighted_z
    admitted = _raw_centering_admitted(mean_x, scale)
    kept = np.flatnonzero(admitted)
    if (
        admitted.all()
        or not np.isfinite(sum_weighted_z)
        or not np.all(np.isfinite(gram[np.ix_(kept, kept)]))
        or not np.all(np.isfinite(rhs[kept]))
    ):
        return None
    selected = _recentre_columns(dm, admitted, W, weighted_z, sum_w, rejected.supports)
    if selected is None:
        return None
    centred, readers = selected
    recentred = tuple(RecentredColumns(cols, data.values, data.codes) for cols, data in centred)
    masses = [data.mass for _, data in centred]
    repair = ColumnRepair(dm.group_matrices, readers, kept, recentred)
    recentred_gram_rows(repair, W, gram, mean_x, masses=masses, supports=rejected.supports)
    for columns, data in centred:
        anchor, shift = data.centre
        rhs[columns] = data.values.T @ data.response
        mean_x[columns] = anchor + shift
    if not (np.all(np.isfinite(gram)) and np.all(np.isfinite(rhs)) and np.all(np.isfinite(mean_x))):
        return None
    return mean_x, gram, rhs, recentred


def _recentre_columns(
    dm, admitted: NDArray, W: NDArray, weighted_z: NDArray, sum_w: float, supports
) -> tuple[list[tuple[NDArray, _AnchoredColumns]], list[_Reader]] | None:
    """Preflight the whole repair before centring the rejected columns in each group."""
    widths = [gm.shape[1] for gm in dm.group_matrices]
    starts = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(widths, dtype=np.intp)])
    failing = np.flatnonzero(~admitted)
    owners = np.searchsorted(starts, failing, side="right") - 1
    by_group = {int(g): failing[owners == g] for g in np.unique(owners)}
    readers = _admitted_readers(dm.group_matrices, supports)
    if readers is None:
        return None
    held = 0
    for g, columns in by_group.items():
        rows = _compact_support_rows(dm.group_matrices[g])
        if rows is None:
            if readers[g] is not _Reader.BY_ROW:
                return None
            rows = dm.n
        held += 8 * rows * len(columns)
    if held > _MAX_CENTRED_COLUMN_BYTES:
        return None
    centred = []
    for g, columns in by_group.items():
        anchored = _anchor_centred_columns(
            dm.group_matrices[g], columns - starts[g], W, weighted_z, sum_w
        )
        if anchored is None:
            return None
        centred.append((columns, anchored))
    return centred, readers


def recentred_gram_rows(
    repair: ColumnRepair,
    weights: NDArray,
    gram: NDArray,
    mean_x: NDArray,
    *,
    masses: list[NDArray] | None = None,
    supports: Mapping | None = None,
) -> None:
    """Write ``gram``'s rows and columns at the recentred columns, from their centred supports.

    A recentred column ``j`` (centred rows ``c_j``) against an admitted column
    ``k`` gives ``sum w c_j x_k - mean_x[k] sum w c_j``. Two recentred
    columns meet through their centred supports. Within a group this
    needs only the masses at its support rows, formed here if omitted.
    Weights may have either sign. The moment assembly lends the repair
    its projections in ``supports``.
    """
    kept, recentred = repair.kept, repair.recentred
    if not recentred:
        return
    if masses is None:
        masses = [
            np.bincount(group.codes, weights=weights, minlength=group.values.shape[0])
            for group in recentred
        ]
    if supports is None:
        supports = {}
    first = [mass @ group.values for group, mass in zip(recentred, masses, strict=True)]
    pending = [(g, i) for g, group in enumerate(recentred) for i in range(len(group.columns))]
    step = max(1, _MAX_CENTRED_COLUMN_BYTES // (8 * len(weights)))
    for start in range(0, len(pending), step):
        chunk = pending[start : start + step]
        weighted = np.stack(
            [weights * recentred[g].values[:, i][recentred[g].codes] for g, i in chunk]
        )
        products = repair.products(weighted, supports)
        for row, (g, i) in enumerate(chunk):
            column = recentred[g].columns[i]
            cross = products[row, kept] - mean_x[kept] * first[g][i]
            gram[column, kept] = cross
            gram[kept, column] = cross
            for partner, block in recentred_products(recentred[g + 1 :], weighted[row]):
                gram[column, partner] = block
                gram[partner, column] = block
    del weighted, products  # release the last chunk before forming the own blocks
    for group, mass in zip(recentred, masses, strict=True):
        own = group.values.T @ (mass[:, None] * group.values)
        gram[np.ix_(group.columns, group.columns)] = 0.5 * (own + own.T)


def recentred_about(
    dm, admitted: NDArray, W: NDArray, sum_w: float, centre: NDArray
) -> ColumnRepair | None:
    """Prepare the rejected columns for signed products about a fixed ``centre``.

    The repair of ``column_local_centering`` for a caller that holds its centre
    already (the weighted mean at the weights ``W``, sum ``sum_w``) and forms
    products with other weights from it (``recentred_gram_rows``): each failing
    column is anchored and centred inside its group about ``W``, then moved to
    ``centre`` by ``c_j + ((a_j - centre_j) + s_j)``.  ``a_j - centre_j`` is exact
    within a factor two (Sterbenz), as for a rejected column whose spread is below
    its mean, so the move adds one rounding of ``c_j``'s own size; adding the
    rounded ``mu~_j`` instead would carry ``u |mu~_j|`` into every row.  ``None``
    where the repair declines.
    """
    repair = _recentre_columns(dm, admitted, W, np.zeros_like(W), sum_w, None)
    if repair is None:
        return None
    centred, readers = repair
    recentred = []
    for columns, data in centred:
        anchor, shift = data.centre
        values = data.values + ((anchor - centre[columns]) + shift)
        recentred.append(RecentredColumns(columns, values, data.codes))
    return ColumnRepair(dm.group_matrices, readers, np.flatnonzero(admitted), tuple(recentred))
