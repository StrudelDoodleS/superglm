"""The border factorization of a nested chain.

``NestedSchurFactor`` (and the ``fs``/``sz`` factors) hand this module the
intercept-profiled border Schur complement ``Q = Q_d + S``: ``Q_d`` its data
part, ``S`` the border penalty and ``U`` a running bound with
``|dQ_ij| <= sqrt(U_i U_j)``. Five steps, one path:

1. **Structural deflation, by term type.** ``BorderGenerators`` holds the
   exact data-null basis ``N`` the specification determines (complete one-hot
   blocks summing to the eliminated intercept; nested border blocks), reduced
   to ``N[references] = I`` so ``B = [N, E_M]`` is unimodular. The data part
   is zero along ``N``, the penalty parts come from ``S`` directly, and ``N``
   is eliminated first: ``Q''' = Q_d[M, M] + S[M, M] - a_MN a_NN^-1 a_NM``.
2. **Pivoted Cholesky** (LAPACK ``dpstrf``) of the Jacobi-scaled
   ``Q_s = D_s Q''' D_s`` with tolerance ``tau = c_R(n) + u_s``:
   ``u_s = sum_j U_j / Q_jj`` bounds ``||dQ_s||_2`` (Perron-Frobenius) and
   ``c_R(n) = gamma_{n+1} (1 - gamma_{n+1})^-1 tr(A) + n M eta`` is Rump's
   constant (Rump 2006, BIT 46, Theorem 2.3 and bound I of section 3), with
   ``M = 3 (2 n + max a_ii)`` and ``eta = 2^-1074``. A column whose pivot is
   within its own ``U_j`` is an exact null.
3. **Verification** of the retained block (Rump 2006, Corollaries 2.4, 2.7):
   the Cholesky of ``Q_s[P_r, P_r] - (c_R(r) + tau) I``, diagonal rounded
   down (Lemma 2.5), must complete, proving ``r`` eigenvalues above ``tau``
   for every matrix in the ``u_s`` ball (interlacing); otherwise ``r -= 1``.
   It runs first on the whole block, and ``dpstrf`` only when that fails.
4. **The truncated subspace** ``Z`` gives Ritz values ``Theta`` and residual
   ``R``. With certified gap ``delta = tau - max Theta > ||R||_2``,
   Davis-Kahan and Mathias's quadratic residual bound (Mathias 1998, SIMAX
   19; Zhu and Knyazev 2016, arXiv 1601.06146, Corollary 5.4) bound the
   trailing cluster by ``max Theta + ||R||^2 / (delta cos theta_max) + u_s``;
   ``inf`` without a certified gap.
5. **Disclosure.** Every truncated direction is reported with the columns it
   touches and its penalty curvature ``z'Sz``; with Fisher rows a curvature
   above its rounding marks it weakly identified rather than aliased. A
   direction whose curvature is at most ``certification_band`` times ``tau``
   and certified nonzero, above the eigensolver's resolution plus ``u_s``,
   kept or truncated, is read on demand (``BorderFactor.near_cut_spectrum``),
   and the nested, fs and sz factors name its columns as they name a weak
   truncated direction's. The nested and sz factors name a coefficient when
   the direction carries at least half its variance (``variance_shares``,
   ``named_by_share``); the nested factor reads a cluster of directions it
   cannot resolve apart as one; the fs factor names the columns a direction
   touches.

The generalized inverse is the Moore-Penrose inverse of the Rayleigh-Ritz
compression ``A = P Q_s P``, ``P = I - ZZ'`` (Parlett, *The Symmetric
Eigenvalue Problem*, 1998, ch. 11): ``A^+ = P (A + ZZ')^-1 P`` when ``A`` is
positive definite off ``span(Z)`` (the Cholesky of ``A + ZZ'`` checks it), so
the inverse is PSD whatever the truncated curvature. The log-determinant is
the unscaled ``log det a_NN + log pdet(Q''')``.

Every rank decision, bound and ``log pdet`` is formed at construction. The
explicit inverses (``inverse``, ``inverse_data``, ``inverse_kept``) and
``logdet_bound`` are formed on first read; ``apply_data`` solves through the
Cholesky factor (backward stable; Higham 2002, ch. 10), since most factors are
only solved with. Cache owner and lifetime: the factor; invalidation: none.
No rank decision or bound reads a lazily formed quantity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._blas_threads import narrow_kernel_blas_threads
from superglm._roundoff import EPS as _EPS
from superglm._roundoff import SMALLEST_SUBNORMAL as _UNDERFLOW_UNIT
from superglm._roundoff import UNIT_ROUNDOFF as _UNIT_ROUNDOFF
from superglm._roundoff import gamma as _gamma
from superglm.solvers.rank import SHARED_RANK_POLICY, _eigensolver_relative_bar

# directions over the rest columns ``(m, d)`` and each entry's resolution ``(m, d)``
_Directions = tuple[NDArray, NDArray]
# each coefficient's variance in units of its ``scale`` squared, and that ``scale`` ``(q,)``
_Variance = tuple[NDArray, NDArray]

# LAPACK's double-precision Cholesky, pivoted Cholesky and Cholesky inverse
dpotrf, dpstrf, dpotri = scipy.linalg.get_lapack_funcs(
    ("potrf", "pstrf", "potri"), dtype=np.float64
)

# Rump (2006) works in the unit roundoff u and the underflow unit eta, the
# smallest positive binary64 number (section 1).
# Lemma 2.5 of Rump (2006): fl(d - phi |d|) <= a - b for d = fl(a - b).
_PHI = _UNIT_ROUNDOFF * (1.0 + 2.0 * _UNIT_ROUNDOFF)


@dataclass(frozen=True, eq=False)
class BorderGenerators:
    """Exact null generators of the border's data part (step 1 of the module docstring).

    ``matrix`` ``(q, g)`` holds small integers: every column is an integer
    combination of the specification's data-null vectors (the block sums of
    complete one-hot border blocks and the parent-minus-children vectors of
    nested border blocks), reduced so that ``matrix[references] = I``.
    ``references`` ``(g,)`` holds each generator's reference column, the
    most prior-exposed column available when it was chosen.  ``labels``
    names each generator for disclosure.  Built once per layout and prior
    weights by ``nested.NestedStructuredLayout.prior_statistics``.
    """

    matrix: NDArray
    references: NDArray
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        references = np.array(self.references, dtype=np.intp, copy=True)
        if matrix.ndim != 2 or references.shape != (matrix.shape[1],):
            raise ValueError("Border generators need a (q, g) matrix and g references.")
        if matrix.shape[1] and not np.array_equal(matrix[references], np.eye(matrix.shape[1])):
            raise ValueError("Border generators must be reduced to the identity on references.")
        matrix.setflags(write=False)
        references.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "references", references)
        object.__setattr__(self, "labels", tuple(self.labels))

    @property
    def count(self) -> int:
        return int(self.matrix.shape[1])

    def shifted(self, offset: int) -> BorderGenerators:
        """The same generators with ``offset`` leading zero rows (for example an intercept column)."""
        matrix = np.vstack((np.zeros((offset, self.count)), self.matrix))
        return BorderGenerators(matrix, self.references + offset, self.labels)

    def dropped(self, leading: int) -> BorderGenerators:
        """The same generators without ``leading`` rows, which must be zero."""
        if np.any(self.matrix[:leading]) or np.any(self.references < leading):
            raise ValueError("Only exactly zero leading generator rows can be dropped.")
        return BorderGenerators(self.matrix[leading:], self.references - leading, self.labels)


def reduce_generators(
    candidates: NDArray, exposure: NDArray, labels: tuple[str, ...]
) -> BorderGenerators:
    """Select independent generators from integer candidates and reduce them to ``N[refs] = I``.

    Gauss-Jordan elimination with unit pivots in a fixed order: each
    candidate, in column order, is reduced against the generators already
    chosen; a candidate that reduces to zero depends on them and is dropped;
    otherwise its reference is the column of largest ``exposure`` among its
    entries of magnitude one (lowest column on ties), and every earlier
    generator is cleared on it.  All arithmetic is on small integers, exact
    in float64.  Deterministic: a function of the candidates and exposures.
    """
    columns: list[NDArray] = []
    references: list[int] = []
    kept: list[str] = []
    for index in range(candidates.shape[1]):
        vector = np.array(candidates[:, index], dtype=np.float64)
        for column, reference in zip(columns, references, strict=True):
            if vector[reference] != 0.0:
                vector -= vector[reference] * column
        units = np.flatnonzero(np.abs(vector) == 1.0)
        if not units.size:
            if np.any(vector):
                raise ValueError("A border generator reduced to a non-unit integer vector.")
            continue
        reference = int(units[np.argmax(exposure[units])])
        vector = vector / vector[reference]
        for position, column in enumerate(columns):
            if column[reference] != 0.0:
                columns[position] = column - column[reference] * vector
        columns.append(vector)
        references.append(reference)
        kept.append(labels[index] if index < len(labels) else f"generator {index}")
    width = candidates.shape[0]
    matrix = np.column_stack(columns) if columns else np.zeros((width, 0))
    return BorderGenerators(matrix, np.array(references, dtype=np.intp), tuple(kept))


def rump_constant(size: int, trace: float, largest_diagonal: float) -> float:
    """Rump (2006) bound I: ``||Delta(A)||_2`` for an ``size``-square symmetric ``A``.

    ``gamma_{n+1} (1 - gamma_{n+1})^-1 tr(A) + n M eta`` with ``M = 3 (2 n +
    max a_ii)``, rounded upwards by a relative ``4 u`` so that the
    floating-point evaluation of this expression cannot undercut it.
    """
    if size <= 0:
        return 0.0
    gamma = (size + 1) * _UNIT_ROUNDOFF / (1.0 - (size + 1) * _UNIT_ROUNDOFF)
    if not gamma < 1.0:
        raise ValueError("Rump's constant needs gamma_{n+1} < 1.")
    bound = (
        gamma / (1.0 - gamma) * float(trace)
        + size * 3.0 * (2.0 * size + float(largest_diagonal)) * _UNDERFLOW_UNIT
    )
    return bound * (1.0 + 4.0 * _UNIT_ROUNDOFF)


def _symmetrized(values: NDArray) -> NDArray:
    """Return ``0.5 * (values + values.T)`` with a single allocation."""
    result = values + values.T
    result *= 0.5
    return result


def _shifted_down(block: NDArray, shift: float) -> NDArray:
    """Return symmetric ``block`` with every diagonal entry at most ``a_ii - shift``.

    Rump (2006), Lemma 2.5 and (2.11): ``fl(d - phi |d|)`` with ``d =
    fl(a_ii - shift)`` and ``phi = u (1 + 2 u)``. The copy is column-major so
    LAPACK can factor it in place.
    """
    shifted = np.array(block.T, dtype=np.float64, order="F")
    diagonal = np.diag(shifted) - shift
    np.fill_diagonal(shifted, diagonal - _PHI * np.abs(diagonal))
    return shifted


def verified_positive_definite(block: NDArray, shift: float) -> bool:
    """Whether the floating-point Cholesky of ``block - (c_R + shift) I`` runs to completion.

    By Rump (2006), Corollary 2.4 with Theorem 2.3's constant ``c_R``, success
    proves ``lambda_min(block) > shift``.
    """
    size = block.shape[0]
    if size == 0:
        return True
    diagonal = np.diag(block)
    if np.any(diagonal <= 0.0):
        return False
    constant = rump_constant(size, float(np.sum(diagonal)), float(np.max(diagonal)))
    _, info = dpotrf(_shifted_down(block, constant + shift), lower=1, clean=0, overwrite_a=1)
    return info == 0


@dataclass(frozen=True, eq=False)
class BorderCertificate:
    """What the border factorization certified, for disclosure.

    ``width`` columns entered the scaled matrix after deflation (``deflated``
    generators removed, ``exact_null`` columns zero by their own bound);
    ``tau = c_R(width) + u_s`` stopped ``dpstrf``; the verified retained rank
    is ``rank`` after ``decrements`` failed verifications.
    ``trailing_bound`` bounds every scaled eigenvalue of the truncated cluster
    (``nan`` when nothing was truncated by ``dpstrf``, ``inf`` when the gap
    was not certified).  ``logdet_bound`` is the first-order bound ``tau
    tr(Q_s,ret^-1)`` on the border part of ``log|H|``.  ``directions`` holds,
    per truncated direction, the rest columns it touches;
    ``penalty_curvature`` its ``z'Sz`` and ``weak`` whether that exceeds its
    rounding, which certifies the direction is not an exact null of ``H``.
    """

    width: int
    deflated: int
    exact_null: int
    tau: float
    u_s: float
    rank: int
    decrements: int
    trailing_bound: float
    _logdet_bound_source: _BorderInverse | float  # the bound, or the inverse that forms it
    directions: tuple[NDArray, ...]
    penalty_curvature: NDArray
    weak: NDArray

    @cached_property
    def logdet_bound(self) -> float:
        """``tau tr(Q_s,ret^-1)``, the first-order bound on the border part of ``log|H|``."""
        source = self._logdet_bound_source
        if isinstance(source, _BorderInverse):
            return source.logdet_bound()
        return float(source)

    def curvature_floor(self, norm: float) -> float:
        """``tau + 2 width eps norm``: a computed scaled eigenvalue below minus it is negative curvature.

        ``tau`` is what the certificate cannot tell from zero; a
        backward-stable symmetric eigensolver moves each eigenvalue by at most
        ``p(n) eps ||Q_s||_2`` (*LAPACK Users' Guide*, 3rd ed., section 4.7),
        taken as ``2 n eps`` times ``norm``, the computed ``||Q_s||_2``.
        """
        return float(self.tau + 2.0 * self.width * _EPS * float(norm))


def _projected_off(matrix: NDArray, basis: NDArray | None) -> NDArray:
    """``P matrix P`` with ``P = I - B B'`` for a symmetric ``matrix`` and orthonormal ``B``.

    The congruence keeps a positive semidefinite ``matrix`` semidefinite to
    the rounding of the products, and leaves ``B'`` of the result at the
    rounding of one projection whatever the conditioning of ``matrix``.
    ``O(width^2 t)`` for ``t`` columns; ``matrix`` itself when ``B`` is empty.
    """
    if basis is None or not basis.shape[1]:
        return matrix
    right = matrix @ basis
    projected = matrix - basis @ right.T - right @ basis.T + basis @ (basis.T @ right) @ basis.T
    return 0.5 * (projected + projected.T)


class _BorderInverse:
    """The inverses of one factored border, each formed on first read (module docstring).

    ``kind`` is ``"full"`` (``factor`` the Cholesky factor of the scaled
    ``Q_s[P, P]``, ``pivot`` ``P``) or ``"deflated"`` (``factor`` that of
    ``A + ZZ'``, ``A = P Q_s P`` the compression of the module docstring,
    ``null_scaled`` ``Z``, ``truncated`` its columns that are not exact
    nulls); ``scale`` is ``D_s``; ``deflation``
    ``(N, references)`` with ``M``, ``G`` and ``a_lower`` the structural
    elimination of step 1, or ``None``.  Every lazy body runs under the same
    one-thread BLAS cap as the construction (``narrow_kernel_blas_threads``),
    so two OpenBLAS pools never contend.
    """

    def __init__(
        self,
        *,
        kind,
        factor,
        pivot,
        null_scaled,
        scale,
        deflation,
        M,
        G,
        a_lower,
        m,
        tau,
        live,
        truncated=None,
    ):
        self.kind, self.factor, self.pivot, self.null_scaled = kind, factor, pivot, null_scaled
        self.scale, self.deflation, self.M, self.G = scale, deflation, M, G
        self.a_lower, self.m, self.tau, self.live = a_lower, m, tau, live
        # the truncated (not exact-null) columns of ``null_scaled``: every
        # result is projected off them (``_projected_off``)
        self.truncated = truncated

    @cached_property
    def inverse_scaled(self) -> NDArray:
        """``Q_s^+`` on the retained subspace (``P (A + ZZ')^-1 P`` when truncated)."""
        width = len(self.scale)
        with narrow_kernel_blas_threads(self.m):
            if self.kind == "full":
                # the (pivoted) factor itself inverts Q_s[P, P] (LAPACK dpotri,
                # which forms the lower triangle of L^-T L^-1)
                lower, info = dpotri(self.factor, lower=1)
                if info != 0:  # pragma: no cover - a completed Cholesky is nonsingular
                    raise np.linalg.LinAlgError("The border inverse failed.")
                permuted = np.tril(lower)
                permuted += np.tril(lower, -1).T
                if np.array_equal(self.pivot, np.arange(width)):
                    return permuted
                inverse_scaled = np.empty((width, width))
                inverse_scaled[np.ix_(self.pivot, self.pivot)] = permuted
                return inverse_scaled
            inverse_scaled = scipy.linalg.cho_solve(
                (self.factor, True), np.eye(width), check_finite=False
            )
            inverse_scaled = (
                0.5 * (inverse_scaled + inverse_scaled.T) - self.null_scaled @ self.null_scaled.T
            )
            return _projected_off(inverse_scaled, getattr(self, "truncated", None))

    @cached_property
    def inverse_kept(self) -> NDArray:
        """``D_s Q_s^+ D_s``, the retained inverse in the deflated coordinates."""
        return self.scale[:, None] * self.inverse_scaled * self.scale[None, :]

    def apply_kept(self, values: NDArray) -> NDArray:
        """``inverse_kept @ values`` through the factor, never forming the inverse."""
        scale = self.scale
        z = scale[:, None] * values if values.ndim == 2 else scale * values
        with narrow_kernel_blas_threads(self.m):
            if self.kind == "full":
                x = np.empty_like(z)
                x[self.pivot] = scipy.linalg.cho_solve(
                    (self.factor, True), z[self.pivot], check_finite=False
                )
            else:
                Z = self.null_scaled
                x = scipy.linalg.cho_solve((self.factor, True), z, check_finite=False)
                x = x - Z @ (Z.T @ z)
                truncated = getattr(self, "truncated", None)
                if truncated is not None and truncated.shape[1]:
                    x = x - truncated @ (truncated.T @ x)
        return scale[:, None] * x if x.ndim == 2 else scale * x

    def logdet_bound(self) -> float:
        return float(self.tau * np.sum(np.diag(self.inverse_scaled)[self.live]))

    @cached_property
    def inverse_data(self) -> NDArray:
        """The data-side inverse, ``inverse`` less ``N a_NN^-1 N'`` (``BorderFactor``)."""
        if self.deflation is None:
            return self.inverse_kept
        N, _ = self.deflation
        count, width, M = N.shape[1], len(self.M), self.M
        with narrow_kernel_blas_threads(self.m):
            inverse_kept, G = self.inverse_kept, self.G
            GQ = G.T @ inverse_kept  # (count, width)
            # K^g = L1^-T diag(a_NN^-1, Q'''^g) L1^-1 = a_NN^-1 on the N block
            # plus the rest, then Q^g = B K^g B' with B = [N, E_M], the N part
            # through small products; the data side takes K_NN = GQ G.
            right = np.zeros((count + width, self.m))  # K^g B'
            right[:count] = (GQ @ G) @ N.T
            right[:count][:, M] -= GQ
            right[count:] = -GQ.T @ N.T
            right[count:][:, M] += inverse_kept
            product = N @ right[:count]
            product[M] += right[count:]
            return 0.5 * (product + product.T)

    @cached_property
    def inverse(self) -> NDArray:
        """The generalized inverse: the data side plus the structural part ``N a_NN^-1 N'``."""
        if self.deflation is None:
            return self.inverse_data
        N, _ = self.deflation
        count = N.shape[1]
        with narrow_kernel_blas_threads(self.m):
            # the assembly is affine in K_NN through N K_NN N' alone: the full
            # inverse adds the structural part N a_NN^-1 N' to the data side
            a_inverse = scipy.linalg.cho_solve(
                (self.a_lower, True), np.eye(count), check_finite=False
            )
            structural = N @ (0.5 * (a_inverse + a_inverse.T)) @ N.T
            return self.inverse_data + 0.5 * (structural + structural.T)


@dataclass(frozen=True, eq=False)
class _DataSide:
    """The factored data-side inverse: ``x_M = inverse_kept y_M``, ``x_N = -G' x_M``, ``x = N x_N + E_M x_M``."""

    M: NDArray
    N: NDArray | None
    G: NDArray | None
    source: _BorderInverse | None

    @property
    def inverse_kept(self) -> NDArray:
        return np.zeros((0, 0)) if self.source is None else self.source.inverse_kept


@dataclass(frozen=True, eq=False)
class BorderFactor:
    """The factored intercept-profiled border Schur complement ``Q`` (rest coordinates).

    ``inverse`` is the generalized inverse described in the module docstring
    and ``logdet`` the unscaled Moore-Penrose ``log pdet(Q)``.
    ``inverse_data`` is ``inverse`` less ``N a_NN^-1 N'``: equal to it on every
    vector orthogonal to the structural nulls (``N'y = 0``, including weighted
    data sums and rows whose border levels all carry prior weight) and free of
    the ``1 / a_NN`` entries that cancel on them. Normal-equation solves,
    data-operator products and grouped-design row forms (``row_forms.py``) read
    ``inverse_data``; penalty traces and variances read ``inverse``.
    ``null`` ``(m, k)`` holds unscaled null vectors ``V`` and ``null_left`` the
    matching ``W`` with ``Q^+ Q = I - V W'``.  ``scaled_matrix`` is the Jacobi-scaled
    deflated matrix (exact-null rows and columns zero) whose eigenvalues the
    observed-geometry build checks; ``condition`` is the retained squared
    pivot ratio of ``dpstrf`` (``inf`` when anything was truncated).
    ``inverse`` and ``inverse_data`` are formed on first read, and
    ``apply_data`` solves through the factor (module docstring).
    """

    source: _BorderInverse | None
    logdet: float
    null: NDArray
    null_left: NDArray
    scaled_matrix: NDArray
    condition: float
    certificate: BorderCertificate
    data_side: _DataSide | None = None
    # rest columns null by their own bound (the diagonal test), scale 1 in
    # every scaled null basis, as in the rank decision
    exact_null_columns: NDArray = field(default_factory=lambda: np.zeros(0, dtype=np.intp))

    @cached_property
    def inverse(self) -> NDArray:
        return np.zeros((0, 0)) if self.source is None else self.source.inverse

    @cached_property
    def inverse_data(self) -> NDArray:
        return np.zeros((0, 0)) if self.source is None else self.source.inverse_data

    @property
    def deflated(self) -> bool:
        """Whether step 1 deflated a structural generator (``inverse_data`` differs from ``inverse``)."""
        return self.source is not None and self.source.deflation is not None

    def apply_data(self, values: NDArray) -> NDArray:
        """``inverse_data @ values`` for data-derived ``values`` ``(m,)`` or ``(m, r)``, factored.

        ``B' y = [N'y; y_M]`` with ``N'y = 0`` exactly for data: ``x_M =
        inverse_kept y_M``, ``x_N = -G' x_M``, with ``inverse_kept y_M`` a
        solve through the Cholesky factor (module docstring).  The explicit
        ``inverse_data`` would instead cancel ``N'y`` inside the product
        through entries as large as the weakest retained curvature allows.
        """
        side = self.data_side
        if side is None or side.source is None:
            return np.zeros_like(values)
        x_M = side.source.apply_kept(values[side.M])
        if side.N is None or side.G is None:
            return x_M
        result = side.N @ (-(side.G.T @ x_M))
        result[side.M] += x_M
        return result

    def quadratic_data(self, rows: NDArray) -> NDArray:
        """Return ``y_M' inverse_kept y_M`` per row of ``rows`` ``(r, m)``.

        Equals ``y' inverse_data y`` and ``y' inverse y`` on rows with
        ``N'y = 0`` (data rows whose border levels all carry prior weight).
        """
        side = self.data_side
        if side is None or side.N is None:
            return np.sum((rows @ self.inverse_data) * rows, axis=1)
        block = rows[:, side.M]
        return np.sum((block @ side.inverse_kept) * block, axis=1)

    def quadratic(self, rows: NDArray) -> NDArray:
        """Return ``y' inverse y`` per row of arbitrary border contrasts ``rows`` ``(r, m)``.

        Evaluates the completed square ``u' a_NN^-1 u + z' inverse_kept z`` with ``u = N' y``
        and ``z = y_M - G u`` so the two non-negative terms do not cancel; ``quadratic_data``
        drops the ``u`` term, which vanishes only on data rows.
        """
        side = self.data_side
        if side is None or side.N is None or side.G is None:
            return self.quadratic_data(rows)
        assert (
            side.source is not None
        )  # Populated whenever side.G is present (non-reference border column).
        u = rows @ side.N
        z = rows[:, side.M] - u @ side.G.T
        w = scipy.linalg.solve_triangular(side.source.a_lower, u.T, lower=True, check_finite=False)
        return np.sum((z @ side.inverse_kept) * z, axis=1) + np.sum(w * w, axis=0)

    def near_cut_spectrum(self) -> tuple[NDArray, NDArray, NDArray]:
        """``(values, vectors, near)``: the eigenpairs of ``scaled_matrix``, ascending.

        ``near`` marks the eigenvalues at most ``certification_band`` times ``tau`` that are
        certified nonzero: above the eigensolver's resolution of the matrix
        (``rank._eigensolver_relative_bar``) plus ``u_s``, the bound on the formed matrix's
        own rounding (``||dQ_s||_2 <= u_s``), which together bound the computed eigenvalue
        of an exact null (Weyl). A kept one has a finite estimate carrying little
        information; a truncated one is a near copy, not an exact one, which a dense fit
        keeps. Both are disclosed beside the weak truncated directions. Below that bound the
        formed border matrix alone cannot tell a near copy from an exact one; the factor's
        null basis carries both to the prediction check and to ``reml_finalize._near_copies``,
        which evaluates dropped directions on the weighted rows to separate and disclose near
        copies. One symmetric eigendecomposition per call, kept nowhere: the published fit's
        disclosure reads it once, and no rank decision reads it.
        """
        source = self.source
        if source is None:
            return np.zeros(0), np.zeros((0, 0)), np.zeros(0, dtype=bool)
        with narrow_kernel_blas_threads(source.m):
            values, vectors = np.linalg.eigh(self.scaled_matrix)
        certificate = self.certificate
        band = SHARED_RANK_POLICY.certification_band * certificate.tau
        resolved = _eigensolver_relative_bar(len(values)) * float(np.max(np.abs(values)))
        near = (values > resolved + certificate.u_s) & (values <= band)
        return values, vectors, near

    @property
    def near_cut_directions(self) -> NDArray:
        """``(m, j)``: the directions in the window about the cut (``near_cut_spectrum``).

        Unscaled and lifted through the elimination of ``N`` as step 5 lifts the null
        vectors.
        """
        _values, vectors, near = self.near_cut_spectrum()
        if not np.any(near):
            return np.zeros((self.null.shape[0], 0))
        source = self.source
        unscaled = source.scale[:, None] * vectors[:, near]
        if source.deflation is None:
            return unscaled
        lifted = source.deflation[0] @ (-(source.G.T @ unscaled))
        lifted[source.M] += unscaled
        return lifted

    @property
    def near_cut_columns(self) -> tuple[int, ...]:
        """The rest columns ``near_cut_directions`` touch, by step 5's rule for a null direction."""
        size = np.abs(self.near_cut_directions)
        touched = size > np.sqrt(_EPS) * np.max(size, axis=0, initial=0.0)
        return tuple(int(column) for column in np.flatnonzero(np.any(touched, axis=1)))

    # -- naming by variance share (module docstring, step 5) ----------------------
    def weak_named_columns(self) -> tuple[int, ...]:
        """The rest columns the weak truncated directions name (``variance_shares``, ``named_by_share``).

        Each direction is read at the cut: its curvature is at most the cut, and the
        data place it no higher, so no truncated direction is resolved from another and
        the weak ones are one cluster, known to ``null_sine``; an exact null is known
        exactly, alone. Exact aliases name nothing. Forms ``inverse`` and one
        eigendecomposition of the live ``Q_s``, only when a truncated direction is weak.
        """
        weak = np.flatnonzero(self.certificate.weak)
        if not len(weak):
            return ()
        exact = self.certificate.exact_null
        clusters = [weak[i : i + 1] for i in np.flatnonzero(weak < exact)]
        sines = [0.0] * len(clusters)
        if np.any(weak >= exact):
            clusters.append(weak[weak >= exact])
            sines.append(self.null_sine())
        source = self.source
        assert source is not None  # a weak direction is a column of its null basis
        scaled = source.null_scaled
        cut = np.full(scaled.shape[1], self.certificate.tau)
        resolved = self.resolved(scaled, clusters, sines)
        whole = self.resolved(scaled, clusters, [math.inf] * len(clusters))
        return self._named_columns(resolved, whole, cut, clusters)

    def near_cut_named_columns(self) -> tuple[int, ...]:
        """The rest columns the directions in the window about the cut name (``near_cut_reading``)."""
        reading = self.near_cut_reading()
        if reading is None:
            return ()
        return self._named_columns(*reading)

    def _named_columns(
        self, resolved: _Directions, whole: _Directions, curvature: NDArray, clusters
    ) -> tuple[int, ...]:
        """The rest columns ``named_by_share`` names for each of ``clusters`` (``variance_shares``).

        ``resolved`` and ``whole`` are ``(directions, noise)`` pairs over the rest
        columns; each column's variance is ``whole_variance`` of ``inverse``.
        """
        variance = whole_variance(
            np.diag(self.inverse), self.null_directions(math.inf)[0], self.certificate.tau
        )
        shares = variance_shares(*resolved, curvature, variance, clusters)
        computed = variance_shares(*whole, curvature, variance, clusters)
        named: set[int] = set()
        for index in range(len(clusters)):
            (side,) = named_by_share((shares[:, index],), (computed[:, index],))
            named.update(int(column) for column in np.flatnonzero(side))
        return tuple(sorted(named))

    def near_cut_reading(
        self, lift=None
    ) -> tuple[_Directions, _Directions, NDArray, list[NDArray]] | None:
        """``(resolved, whole, curvature, clusters)`` of the directions in the window about the cut.

        ``near_cut_spectrum``'s window, each direction at its own eigenvalue
        (``curvature``). The band splits at each gap across which ``cluster_sine``'s
        bound, with the band's residual, resolves the directions on either side (``sqrt(2)
        sin < 1``, as ``resolved``); each run between such gaps is a cluster, whose span
        is resolved by its separation from the eigenvalues beside it and whose basis is
        not. ``resolved`` and ``whole`` are ``resolved``'s pairs at those resolutions and
        unresolved. ``None`` with no such direction.
        """
        values, vectors, near = self.near_cut_spectrum()
        place = np.flatnonzero(near)
        if not len(place):
            return None
        Qs, u_s = self.scaled_matrix, self.certificate.u_s
        band, curvature = vectors[:, place], values[place]
        residual = float(np.linalg.norm(Qs @ band - band * curvature[None, :], 2))
        gaps = np.diff(curvature) - u_s
        clusters = np.split(
            np.arange(len(place)), np.flatnonzero(math.sqrt(2.0) * (residual + u_s) < gaps) + 1
        )
        sines = []
        for members in clusters:
            low, high = place[members[0]], place[members[-1]]
            below = float(values[low - 1]) if low else -math.inf
            above = float(values[high + 1]) if high + 1 < len(values) else math.inf
            sines.append(self.cluster_sine(Qs, band[:, members], below, above))
        return (
            self.resolved(band, clusters, sines, lift),
            self.resolved(band, clusters, [math.inf] * len(clusters), lift),
            curvature,
            clusters,
        )

    def cluster_sine(self, Qs: NDArray, basis: NDArray, below: float, above: float) -> float:
        """Davis-Kahan's bound on the angle of the computed cluster ``basis`` of ``Q_s``.

        With ``||dQ_s||_2 <= u_s`` the residual-form theorem (Davis & Kahan 1970;
        Stewart & Sun 1990, Theorem V.3.6) gives ``sin <= (||R|| + u_s) / delta``,
        ``delta`` the cluster's separation from the nearest eigenvalues outside it,
        ``below`` and ``above``, less ``u_s`` (Weyl); ``inf`` without a separation.
        """
        u_s = self.certificate.u_s
        product = Qs @ basis
        rayleigh = basis.T @ product
        rayleigh = 0.5 * (rayleigh + rayleigh.T)
        residual = float(np.linalg.norm(product - basis @ rayleigh, 2))
        ritz = np.linalg.eigvalsh(rayleigh)
        separation = min(float(ritz[0]) - u_s - below, above - u_s - float(ritz[-1]))
        return (residual + u_s) / separation if separation > 0.0 else math.inf

    def null_sine(self) -> float:
        """The resolution ``sin`` of the truncated basis ``Z`` (``cluster_sine``).

        ``Z`` of the scaled matrix ``Q_s`` is resolved by its separation from the
        retained spectrum; exact nulls alone are known exactly (``0``).
        """
        source = self.source
        if source is None:
            return 0.0
        scaled = source.null_scaled
        exact = self.certificate.exact_null
        live = np.asarray(source.live, dtype=np.intp)
        trailing = scaled.shape[1] - exact
        if not trailing:
            return 0.0
        Qs = self.scaled_matrix[np.ix_(live, live)]
        spectrum = np.linalg.eigvalsh(0.5 * (Qs + Qs.T))
        # (no retained spectrum: nothing is resolved, and every entry counts, as a rank decision)
        above = float(spectrum[trailing]) if trailing < len(live) else -math.inf
        basis = scaled[np.ix_(live, np.arange(exact, exact + trailing))]
        return self.cluster_sine(Qs, basis, -math.inf, above)

    def null_directions(self, sine: float, lift=None) -> _Directions:
        """The null directions ``(m, k)``, lifted by ``lift``, each truncated one known to ``sine`` (``resolved``).

        Exact nulls are unit columns, known exactly.
        """
        if self.source is None:
            lifted = _lifted(self.null, lift)
            return lifted, np.zeros_like(lifted)
        scaled = self.source.null_scaled
        truncated = range(self.certificate.exact_null, scaled.shape[1])
        clusters = [np.array([column]) for column in truncated]
        return self.resolved(scaled, clusters, [sine] * len(clusters), lift)

    def resolved(self, scaled: NDArray, clusters, sines, lift=None) -> _Directions:
        """Scaled deflated directions over the rest columns, lifted by ``lift``, and each entry's resolution.

        ``E`` maps scaled deflated coordinates to the rest columns (``lift`` maps those
        on, linearly; the identity when ``None``). Each of ``clusters`` (columns of
        ``scaled``) is known to its ``sines`` entry up to a rotation within it, so each of
        its rows to ``sqrt(2) sin`` and each rest column to ``sqrt(2) sin ||E_j||`` (Yu,
        Wang & Samworth 2015, Theorem 2): rows within it are zeroed, and a cluster with no
        resolution below one is returned whole. Columns in no cluster are exact.
        """
        source = self.source
        assert source is not None  # a factor with a null basis has a source
        width = len(source.scale)
        E = np.zeros((self.null.shape[0], width))
        E[source.M, np.arange(width)] = source.scale
        if source.deflation is not None:
            N, _references = source.deflation
            E += N @ (-(source.G.T * source.scale[None, :]))
        E_x = _lifted(E, lift)
        scaled = np.array(scaled, dtype=np.float64, copy=True)
        noise = np.zeros((E_x.shape[0], scaled.shape[1]))
        size = np.linalg.norm(E_x, axis=1)
        for members, sine in zip(clusters, sines, strict=True):
            resolution = math.sqrt(2.0) * sine
            if not resolution < 1.0:
                continue
            block = scaled[:, members]
            block[_row_norms(block) <= resolution] = 0.0
            scaled[:, members] = block
            noise[:, members] = (resolution * size)[:, None]
        return E_x @ scaled, noise


def _lifted(values: NDArray, lift) -> NDArray:
    """``lift(values)``, or a copy of ``values`` when ``lift`` is ``None``."""
    return np.array(values, dtype=np.float64, copy=True) if lift is None else lift(values)


def whole_variance(retained: NDArray, null: NDArray, tau: float) -> _Variance:
    """``(variance, scale)``: each coefficient's variance over the whole spectrum, in units of ``scale^2``.

    The variance is ``retained + sum_k null_k^2 / tau``: ``retained`` is the factor's
    ``diag(H^-1)``, which sums every retained direction; the truncated directions
    ``null`` are in no inverse, and each joins at the cut ``tau``, which its curvature
    is at most; at a zero cut that variance is infinite. ``scale`` is each
    coefficient's largest entry (``null``'s, or the root of ``retained``), so no term
    in its units overflows or underflows, whatever the column's own units.
    """
    root = np.sqrt(np.maximum(retained, 0.0))
    scale = np.maximum(root, np.max(np.abs(null), axis=1, initial=0.0))
    scale = np.where(scale > 0.0, scale, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (root / scale) ** 2 + np.sum((null / scale[:, None]) ** 2, axis=1) / tau, scale


def variance_shares(
    directions: NDArray, noise: NDArray, curvature: NDArray, variance: _Variance, clusters=None
) -> NDArray:
    """Each cluster's share of each coefficient's variance ``(q, c)``; each direction alone without ``clusters``.

    Belsley, Kuh & Welsch's (1980, ch. 3) variance-decomposition proportion: a
    direction of curvature ``lambda`` and entry ``v_j`` adds ``v_j^2 / lambda`` to
    coefficient ``j``'s variance; a cluster (directions whose span is resolved, not its
    basis) adds its directions' sum, the proportion of an eigenspace, whatever basis it
    is given in. Its share is that over the whole ``variance`` (``whole_variance``), in
    that coefficient's units, which no column's units move. A row of the cluster within
    its ``noise`` takes no share; a kept row on a direction whose variance is infinite
    carries all of an infinite variance, share 1.
    """
    total, scale = variance
    unit, bound = directions / scale[:, None], noise / scale[:, None]
    if clusters is None:
        clusters = [np.array([index]) for index in range(directions.shape[1])]
    shares = np.zeros((directions.shape[0], len(clusters)))
    for position, members in enumerate(clusters):
        block = unit[:, members]
        kept = _row_norms(block) > bound[:, members[0]]
        with np.errstate(divide="ignore", invalid="ignore"):
            carried = np.where(kept, np.sum(block**2 / curvature[members], axis=1), 0.0)
            share = carried / total
        shares[:, position] = np.where(np.isnan(share) & (carried > 0.0), 1.0, np.nan_to_num(share))
    return shares


def named_by_share(resolved: Sequence[NDArray], whole: Sequence[NDArray]) -> list[NDArray]:
    """The coefficients one direction names, as masks over each of its share arrays.

    A direction names a coefficient when it carries at least half its variance,
    the convention Belsley, Kuh & Welsch (1980) give for a coefficient involved in
    a near-dependency, and at least its largest share: read on its ``resolved``
    entries, or on its computed ones (``whole``) when the resolution leaves none,
    so every direction names its strongest coefficient.
    """
    if not max(float(np.max(share, initial=0.0)) for share in resolved) > 0.0:
        resolved = whole
    bar = min(0.5, max(float(np.max(share, initial=0.0)) for share in resolved))
    if not bar > 0.0:
        return [np.zeros(share.shape, dtype=bool) for share in resolved]
    return [share >= bar for share in resolved]


def _row_norms(matrix: NDArray) -> NDArray:
    """Each row's 2-norm, scaled by its largest entry so it neither overflows nor underflows."""
    if matrix.size == 0:
        return np.zeros(matrix.shape[0])
    largest = np.max(np.abs(matrix), axis=1)
    safe = np.where(largest > 0.0, largest, 1.0)
    return largest * np.sqrt(np.sum((matrix / safe[:, None]) ** 2, axis=1))


def _paired_majorant(e: NDArray, g: NDArray, diagonal: NDArray) -> NDArray:
    """``t e_i^2 + g_i^2 / t`` with ``t`` minimising its Jacobi-scaled sum, range-safe.

    Majorises ``|e_i g_j| + |g_i e_j| <= sqrt(b_i b_j)`` for every ``t > 0``
    (Cauchy-Schwarz).  With ``e = e_max e^`` and ``g = g_max g^`` the minimiser
    is ``t = (g_max / e_max) rho``, ``rho = sqrt(sum g^^2 / d / sum e^^2 / d)``,
    so ``b_i = e_max g_max (rho e^_i^2 + g^_i^2 / rho)``: no square of ``e``
    or ``g`` and no quotient of their sums is formed.  Zero where every
    product ``e_i g_j`` is.
    """
    e_max = float(np.max(e, initial=0.0))
    g_max = float(np.max(g, initial=0.0))
    if not (e_max > 0.0 and g_max > 0.0):
        return np.zeros_like(e)
    e_hat, g_hat = e / e_max, g / g_max
    resolved = diagonal > 0.0
    rho = 1.0
    if np.any(resolved):
        scale = diagonal[resolved] / float(np.max(diagonal[resolved]))
        spread = float(np.sum(e_hat[resolved] ** 2 / scale))
        reach = float(np.sum(g_hat[resolved] ** 2 / scale))
        if spread > 0.0 and reach > 0.0 and np.isfinite(spread) and np.isfinite(reach):
            rho = math.sqrt(reach / spread)
    return e_max * g_max * (rho * e_hat**2 + g_hat**2 / rho)


def _deflate(Q_d, S, U, generators):
    """Step 1: the kept generators, the deflated matrix ``Q'''``, its bound and the elimination."""
    m = Q_d.shape[0]
    if generators is None or not generators.count:
        return None, np.arange(m), Q_d + S, np.array(U, dtype=np.float64), S, 0.0, None, None
    N, references = generators.matrix, generators.references
    SN = S @ N
    a_NN = N.T @ SN
    # A generator with no penalty curvature (a user-fixed zero penalty on its
    # block) is itself an exact null; it is not deflated, and the pivoted
    # factorization below truncates it with the other aliases.
    penalized = np.diag(a_NN) > 0.0
    if not np.all(penalized):
        N, references, SN = N[:, penalized], references[penalized], SN[:, penalized]
        a_NN = a_NN[np.ix_(penalized, penalized)]
    if not N.shape[1]:
        return None, np.arange(m), Q_d + S, np.array(U, dtype=np.float64), S, 0.0, None, None
    a_NN = 0.5 * (a_NN + a_NN.T)
    # The generators' penalty products round: |d a_MN| <= gamma_m |S||N| and
    # |d a_NN| <= gamma_(2m) |N|'|S||N| (Higham 2002, section 3.5), and the
    # elimination multiplies that by G = a_MN a_NN^-1. Unresolved when
    # ||a_NN^-1|| ||E_NN|| reaches 1/2: those generators stay with dpstrf.
    absolute_N = np.abs(N)
    S_N = np.abs(S) @ absolute_N
    E_MN = _gamma(m) * S_N
    E_NN = _gamma(2 * m) * (absolute_N.T @ S_N)
    a_values = np.linalg.eigvalsh(a_NN)
    E_norm = float(np.linalg.norm(E_NN, 2))
    ratio = E_norm / float(a_values[0]) if a_values[0] > 0.0 else float("inf")
    if not ratio < 0.5:
        return None, np.arange(m), Q_d + S, np.array(U, dtype=np.float64), S, 0.0, None, None
    keep = np.ones(m, dtype=bool)
    keep[references] = False
    M = np.flatnonzero(keep)
    lower = scipy.linalg.cholesky(a_NN, lower=True, check_finite=False)
    a_MN = SN[M]
    Y = scipy.linalg.solve_triangular(lower, a_MN.T, lower=True, check_finite=False)
    correction = Y.T @ Y
    S_M = S[np.ix_(M, M)]
    S_M -= correction
    S_M = _symmetrized(S_M)
    Q = Q_d[np.ix_(M, M)]
    Q += S_M
    count = N.shape[1]
    # the elimination's own rounding, componentwise on the diagonal
    bound = U[M] + (count + 3) * _EPS * (np.abs(np.diag(S)[M]) + np.diag(correction))
    logdet_N = float(2.0 * np.sum(np.log(np.diag(lower))))
    # G = a_MN a_NN^-1, the elimination multiplier of L1 = [[I, 0], [G, I]]
    G = scipy.linalg.solve_triangular(lower, Y, lower=True, trans="T", check_finite=False).T
    # First order: S_M moves by d a_MN G' + G d a_NM - G d a_NN G'. By
    # Cauchy-Schwarz, |e_i g_j| + |g_i e_j| <= sqrt(b_i b_j) with
    # b = t e^2 + g^2 / t, and |g_i' d a_NN g_j| <= ||E_NN|| g_i g_j, so the
    # bound keeps |dQ_ij| <= sqrt(b_i b_j). Norms and t are range-safe.
    e = _row_norms(E_MN[M])
    g = _row_norms(G)
    bound = bound + _paired_majorant(e, g, np.diag(Q)) + (E_norm / (1.0 - ratio)) * g * g
    return (N, references), M, Q, bound, S_M, logdet_N, G, lower


def factor_border(
    Q_d: NDArray,
    S: NDArray,
    U: NDArray,
    generators: BorderGenerators | None,
    *,
    term_name: str,
    term_kind: str = "Nested chain",
) -> BorderFactor:
    """Steps 1-5 of the module docstring on the rest-coordinate ``Q = Q_d + S``.

    ``term_kind`` and ``term_name`` name the term in refusal messages
    (``"FactorSmooth term"`` for the fs and sz factors).
    Refusals (``np.linalg.LinAlgError``): a pivot below minus its own bound
    (material negative curvature), a truncated cluster with a Ritz value below
    minus the uncertainty, or a retained block that is not positive definite
    after deflating the truncated directions, which the verification makes
    unreachable except by a bug.
    """
    m = Q_d.shape[0]
    if m == 0:
        empty = np.zeros((0, 0))
        certificate = BorderCertificate(
            0, 0, 0, 0.0, 0.0, 0, 0, float("nan"), 0.0, (), np.zeros(0), np.zeros(0, dtype=bool)
        )
        return BorderFactor(None, 0.0, empty, empty, empty, 1.0, certificate, None)
    deflation, M, Q, bound, S_M, logdet_N, G, a_lower = _deflate(Q_d, S, U, generators)
    width = len(M)
    diagonal = np.diag(Q).copy()
    if np.any(diagonal < -bound):
        worst = int(np.argmin(diagonal + bound))
        raise np.linalg.LinAlgError(
            f"{term_kind} {term_name!r} has materially negative Schur curvature "
            f"{diagonal[worst]:.6g} on its border (the intercept and the other terms' "
            f"columns), below minus its bound {bound[worst]:.3g}, so the Hessian is "
            "indefinite there."
        )
    exact_null = diagonal <= bound
    live = np.flatnonzero(~exact_null)
    scale = np.ones(width)
    scale[live] = 1.0 / np.sqrt(diagonal[live])
    Q_scaled = scale[:, None] * Q
    Q_scaled *= scale[None, :]
    Q_scaled[exact_null, :] = 0.0
    Q_scaled[:, exact_null] = 0.0
    Q_scaled = _symmetrized(Q_scaled)
    live_matrix = Q_scaled if len(live) == width else Q_scaled[np.ix_(live, live)]
    n_live = len(live)
    u_s = float(np.sum(bound[live] / diagonal[live]))
    live_diagonal = np.diag(live_matrix)
    tau = (
        rump_constant(n_live, float(np.sum(live_diagonal)), float(np.max(live_diagonal))) + u_s
        if n_live
        else u_s
    )

    # Step 2: complete pivoting with the stopping tolerance tau.
    rank, decrements, trailing_bound = 0, 0, float("nan")
    factor = np.zeros((0, 0))
    pivot = np.zeros(0, dtype=np.intp)
    if n_live and verified_positive_definite(live_matrix, tau):
        # Step 3 on the whole live block certifies lambda_min(Q_s) > tau:
        # nothing is truncated, and the unpivoted Cholesky factors Q_s.
        factor, info = dpotrf(np.array(live_matrix.T, order="F"), lower=1, clean=1, overwrite_a=1)
        if info != 0:  # pragma: no cover - the shifted factorization completed
            raise np.linalg.LinAlgError(
                f"{term_kind} {term_name!r} verified border block failed its Cholesky."
            )
        rank, pivot = n_live, np.arange(n_live)
    elif n_live:
        packed, piv, rank, info = dpstrf(live_matrix, tol=tau, lower=1)
        if info < 0:  # pragma: no cover - argument error
            raise ValueError(f"dpstrf rejected its argument {-info}.")
        factor = np.tril(packed)
        pivot = np.asarray(piv, dtype=np.intp) - 1
        # Step 3: Rump verification of the retained principal block.
        while rank > 0 and not verified_positive_definite(
            live_matrix[np.ix_(pivot[:rank], pivot[:rank])], tau
        ):
            rank -= 1
            decrements += 1

    # Step 4: the truncated subspace in the live scaled coordinates.
    trailing = n_live - rank
    null_live = np.zeros((n_live, 0))
    if trailing:
        L11 = factor[:rank, :rank]
        L21 = factor[rank:, :rank]
        basis = np.zeros((n_live, trailing))
        if rank:
            basis[pivot[:rank]] = -scipy.linalg.solve_triangular(
                L11, L21.T, lower=True, trans="T", check_finite=False
            )
        basis[pivot[rank:], np.arange(trailing)] = 1.0
        null_live = np.linalg.qr(basis)[0]
        product = live_matrix @ null_live
        rayleigh = null_live.T @ product
        rayleigh = 0.5 * (rayleigh + rayleigh.T)
        ritz = np.linalg.eigvalsh(rayleigh)
        residual = float(np.linalg.norm(product - null_live @ rayleigh, 2))
        # a Ritz value of a PSD matrix below minus the uncertainty and the
        # evaluation's rounding is material negative curvature
        # (``BorderCertificate.curvature_floor`` with ||Q_s||_2 <= n_live)
        floor = tau + 2.0 * n_live * n_live * _EPS
        if ritz[0] < -floor:
            raise np.linalg.LinAlgError(
                f"{term_kind} {term_name!r} has materially negative Schur curvature "
                f"{ritz[0]:.3g} on its truncated border subspace."
            )
        gap = tau - float(ritz[-1])
        if gap > residual:
            sine = residual / gap
            trailing_bound = (
                float(ritz[-1]) + residual * residual / (gap * np.sqrt(1.0 - sine * sine)) + u_s
            )
        else:
            trailing_bound = float("inf")

    # The orthonormal scaled null basis on the deflated coordinates: exact
    # nulls by their own bound, then the truncated subspace.
    exact_columns = np.flatnonzero(exact_null)
    k = len(exact_columns) + trailing
    null_scaled = np.zeros((width, k))
    null_scaled[exact_columns, np.arange(len(exact_columns))] = 1.0
    null_scaled[np.ix_(live, np.arange(len(exact_columns), k))] = null_live

    if width == 0:
        kind, solver_factor, logdet_scaled, condition = "empty", None, 0.0, 1.0
    elif k == 0:
        # Full rank: the (pivoted) factor inverts Q_s[P, P] (``_BorderInverse``).
        kind, solver_factor = "full", factor
        logdet_scaled = float(2.0 * np.sum(np.log(np.diag(factor))))
        squares = np.diag(factor) ** 2
        condition = float(squares.max() / squares.min())
    else:
        # The truncated operator P Q_s P = Q_s - (Z Theta Z' + Z R' + R Z'),
        # whose null space is exactly span(Z); (Q_s + ZZ')^-1 - ZZ' can be
        # indefinite. Exact nulls have zero rows and need no projection.
        operator = Q_scaled
        if trailing:
            coupling = np.zeros((width, trailing))
            coupling[live] = product  # Q_s Z_t: rows off ``live`` are zero
            Z_t = null_scaled[:, len(exact_columns) :]
            operator = Q_scaled - Z_t @ coupling.T - coupling @ Z_t.T + Z_t @ rayleigh @ Z_t.T
            operator = 0.5 * (operator + operator.T)
        deflated = operator + null_scaled @ null_scaled.T
        try:
            cholesky = scipy.linalg.cholesky(deflated, lower=True, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError(
                f"{term_kind} {term_name!r} retained Schur block is not positive definite "
                f"after deflating its {k} null directions: {error}"
            ) from error
        kind, solver_factor = "deflated", cholesky
        logdet_scaled = float(2.0 * np.sum(np.log(np.diag(cholesky))))
        condition = float("inf")
    logdet_M = logdet_scaled + float(np.sum(np.log(diagonal[live])))
    if k:
        # Jacobi's complementary minor: pdet(Q) = pdet(Q_s) prod Q_jj det(Z' D_s^2 Z).
        logdet_M += float(np.linalg.slogdet(null_scaled.T @ (scale[:, None] ** 2 * null_scaled))[1])
    source = (
        None
        if kind == "empty"
        else _BorderInverse(
            kind=kind,
            factor=solver_factor,
            pivot=pivot,
            null_scaled=null_scaled,
            scale=scale,
            deflation=deflation,
            M=M,
            G=G,
            a_lower=a_lower,
            m=m,
            tau=float(tau),
            live=live,
            truncated=null_scaled[:, len(exact_columns) :],
        )
    )
    logdet_bound: _BorderInverse | float = source if (n_live and source is not None) else 0.0
    unscaled_null = scale[:, None] * null_scaled
    left_null = null_scaled / scale[:, None]

    # Map back through the elimination of N and the unimodular basis B.
    if deflation is None:
        null, null_left = unscaled_null, left_null
        logdet = logdet_M
    else:
        N, references = deflation
        N_M = N[M]
        # V = B L1^-T [0; D Z] and W = B^-T L1 [0; D^-1 Z]
        top = -G.T @ unscaled_null
        null = N @ top
        null[M] += unscaled_null
        null_left = np.zeros((m, k))
        null_left[M] = left_null
        null_left[references] = -N_M.T @ left_null
        logdet = logdet_N + logdet_M
        if k:
            # ``Q = C^-T diag(a_NN, Q''') C^-1`` with ``C = B L1^-T`` unimodular, so
            # by the pseudo-determinant of a congruence ``pdet(Q) =
            # pdet(diag(a_NN, Q''')) det(V'V) / det(Z'Z)``, ``V = C [0; Z]``;
            # one when the nulls vanish on the deflated block.
            logdet += float(
                np.linalg.slogdet(null.T @ null)[1]
                - np.linalg.slogdet(unscaled_null.T @ unscaled_null)[1]
            )

    # Step 5: disclosure of every null direction, exact nulls by their own
    # bound first, then the truncated subspace.
    directions: list[NDArray] = []
    curvature = np.zeros(k)
    weak = np.zeros(k, dtype=bool)
    if k:
        # A direction touches the columns where it is above the resolution of
        # its own computation (sqrt(eps) of its largest entry); its penalty
        # curvature on those columns, positive beyond the rounding of the
        # quadratic form, certifies a direction that is not an exact null of H.
        scaled = np.abs(null_scaled)
        touched = scaled > np.sqrt(_EPS) * np.max(scaled, axis=0, initial=0.0)
        vectors = np.where(touched, unscaled_null, 0.0)
        curvature = np.einsum("ij,ij->j", vectors, S_M @ vectors)
        magnitude = np.einsum("ij,ij->j", np.abs(vectors), np.abs(S_M) @ np.abs(vectors))
        weak = curvature > (width + 2) * _EPS * magnitude
        for column in range(k):
            size = np.abs(null[:, column])
            directions.append(np.flatnonzero(size > np.sqrt(_EPS) * float(np.max(size))))
    certificate = BorderCertificate(
        width=width,
        deflated=0 if deflation is None else int(deflation[0].shape[1]),
        exact_null=len(exact_columns),
        tau=float(tau),
        u_s=u_s,
        rank=int(rank),
        decrements=int(decrements),
        trailing_bound=float(trailing_bound),
        _logdet_bound_source=logdet_bound,
        directions=tuple(directions),
        penalty_curvature=curvature,
        weak=weak,
    )
    return BorderFactor(
        exact_null_columns=M[exact_columns],
        data_side=_DataSide(
            M=M,
            N=None if deflation is None else deflation[0],
            G=G,
            source=source,
        ),
        source=source,
        logdet=float(logdet),
        null=null,
        null_left=null_left,
        scaled_matrix=Q_scaled,
        condition=condition,
        certificate=certificate,
    )
