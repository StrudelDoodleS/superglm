"""Laplace smoothing-criterion adjustment where data curve against a limited parameter's smoothing penalty.

Entry points: :func:`counter_curvature` solves the penalty–curvature pencil at one fit and
returns ``None`` when no direction curves against its penalty, using :func:`curves_everywhere`
(a single Cholesky factor) as a fast screen; :func:`of_a_search` caches the latest search fit's
result per thread; :class:`CounterCurvature` supplies the criterion shift, gradient trace and
row-leverage corrections, Hessian term, and reported-EDF adjustment.

Not here: a parameter carrying a random effect of ``_MOST_LEVELS`` or more levels keeps the
unmodified logarithm so arrow-structured fits avoid forming dense blocks over the levels.

Method: along each penalised direction of a parameter with a boundary limit, eliminating all
other coordinates leaves ``0.5 * log(1 + x)`` in the LAML objective, where ``x = d / s`` is the
ratio of data curvature to penalty curvature. Standard Laplace theory takes positive semidefinite
data curvature (Wood, Pya and Säfken 2016, *JASA* 111, sec. 3.1.2; Wood and Fasiolo 2017,
*Biometrics* 73, Theorem 1). For a size-like parameter whose log-likelihood behaves as
``a exp(-t) - b exp(-2t)`` towards its boundary limit, the log-likelihood curves upwards past its
inflection point so ``x < 0``; as ``x -> -1`` the penalised coefficient mode vanishes and
``0.5 * log(1 + x) -> -inf`` even though the underlying marginal integral stays finite.
Published guidance substitutes the expected or nearest positive semidefinite Hessian (Wood and
Fasiolo 2017, sec. 3; Hartmann and Vanhatalo 2017, arXiv:1712.07437, sec. 4.2 and 5.2), which
introduces a jump or a kink inside the smoothing search. Where ``x < 0`` on a limited parameter,
this module instead replaces ``log(1 + x)`` by ``phi(x) = x + x**2``: it matches the value and
first derivative of ``log(1 + x)`` at ``x = 0`` (leaving fits without counter-curvature
unchanged), attains its minimum ``-1/4`` at ``x = -1/2``, and rises back to ``0`` at ``x = -1``
while the mode response ``1 / (1 + x)`` steepens the climb away from the fold. This choice is
our own (not a published criterion), supported by exact one-dimensional marginal integrals
scattering about ``phi(x)``.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import get_lapack_funcs

from superglm._group_matrix._group_matrix_core import RandomEffectGroupMatrix
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.solver import DenseSolverResult
from superglm.distributional.smoothing.held import determinant_inverse
from superglm.distributional.solver.chunks import LARGE_EFFECT_LEVELS
from superglm.reml.efs_update import EFSComponentState
from superglm.solvers._structured.arrow import (
    Arrow,
    ArrowProduct,
    ArrowSum,
    Matrix,
    block_at,
    is_positive_definite,
    kept,
    levels_of,
    with_block,
)

# Parameters carrying a random effect of at least this many levels keep the logarithm:
# arrow-structured fits avoid dense level matrices, and dense fits must match them.
_MOST_LEVELS = LARGE_EFFECT_LEVELS
# Counter-curvature threshold on ``-x`` below which ``phi(x) - log(1 + x)`` (~``1.5 * x**2``)
# sits within float64 rounding and the direction is left unmodified.
_FLAT = 1e-8
# Per-thread single-entry cache ``(weakref(fit), layout, result)`` shared by objective and gradient.
_LAST = threading.local()
(_POTRF,) = get_lapack_funcs(("potrf",), dtype=np.float64)


def _slope(s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``d/ds [phi(x) - log(1 + x)]`` at ``s = 1 / (1 + x)``, zero for ``s <= 1``."""
    t = 1.0 / np.maximum(s, 1.0)
    return t + t**2 - 2.0 * t**3


def _divided(s: NDArray[np.float64], bent: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``(_slope(s) - _slope(bent)) / (s - bent)`` for ``bent > 1``, or ``_slope'(bent)`` at equality.

    Factors out ``(s - bent)`` analytically; for ``s < 1``, where ``_slope(s) == 0``, scales the
    divided difference at ``1`` by ``(bent - 1) / (bent - s)``.
    """
    u, v, low = 1.0 / np.maximum(s, 1.0), 1.0 / bent, np.minimum(s, 1.0)
    return (2.0 * (u * u + u * v + v * v) - 1.0 - u - v) * u * v * (bent - 1.0) / (bent - low)


def _at(matrix: Matrix, columns: NDArray[np.intp]) -> NDArray[np.float64]:
    dense = isinstance(matrix, np.ndarray)
    return matrix[block_at(columns)] if dense else matrix[columns, columns]


@dataclass(frozen=True, eq=False)
class CounterCurvature:
    """Generalised eigenproblem ``S w = s H w`` on limited-parameter penalised ``columns``.

    Here ``S`` is the smoothing penalty restricted to ``columns``, ``H`` is the terminal penalised
    curvature, and ``s = 1 / (1 + x)``. ``shares`` holds positive eigenvalues in ascending order
    with matching ``H``-orthonormal columns ``w`` (``w' H w = 1``) in ``directions``; ``bent`` and
    ``bent_shares`` slice the counter-curved directions with ``s > 1`` (``x < 0``).
    """

    shares: NDArray[np.float64]
    directions: NDArray[np.float64]
    columns: NDArray[np.intp]

    @property
    def bent_shares(self) -> NDArray[np.float64]:
        return self.shares[self.shares > 1.0]

    @property
    def bent(self) -> NDArray[np.float64]:
        return self.directions[:, self.shares > 1.0]

    @property
    def value(self) -> float:
        """Return the criterion adjustment ``0.5 * sum(phi(x) - log(1 + x))`` over bent directions."""
        x = 1.0 / self.bent_shares - 1.0
        return 0.5 * float(np.sum(x + x**2 - np.log1p(x)))

    @property
    def taken(self) -> NDArray[np.float64]:
        """Return the weight ``s * psi'(s)`` subtracted per ``w w'`` from ``H^-1`` in ``tr(H^-1 dH)``."""
        return self.bent_shares * _slope(self.bent_shares)

    def trace_gain(self, component: EFSComponentState) -> float:
        """Return the adjustment to ``tr(H^-1 Omega_k)`` in the LAML gradient for ``component``."""
        block = component.coefficient_slice
        forms = np.sum(self.bent[block] * component.apply(self.bent[block]), axis=0)
        return float((self._own(component) * _slope(self.bent_shares) - self.taken) @ forms)

    def hessian_gain(
        self,
        inverse: Matrix,
        images: Sequence[NDArray[np.float64]],
        components: Sequence[EFSComponentState],
    ) -> NDArray[np.float64]:
        """Return the direct addition to the LAML Hessian beyond second-derivative traces.

        ``images`` supplies ``H_k w`` for the bent directions ``w``, where ``H_k = dH / drho_k``.
        Second derivatives of the generalised eigenvalues (de Leeuw 2025, arXiv:2508.09355,
        eq. 22) combine into divided differences of ``_slope``, remaining finite when shares coincide.
        """
        at, bent = self.shares[:, None], self.bent_shares
        ratio, mean, level = (
            _divided(at, bent),
            0.5 * (at + bent),
            0.5 * (_slope(at) + _slope(bent)),
        )
        # Each pair of a bent direction and another stands for two.
        twice = np.where(at > 1.0, 1.0, 2.0)
        beside = 2.0 * bent * _slope(bent)
        moved, pulled, wide, solved = [], [], [], []
        for image, component in zip(images, components, strict=True):
            block, weight = component.coefficient_slice, component.lambda_value
            pull = self.directions[block].T @ component.apply(self.bent[block])
            moved.append((self.directions.T @ image).ravel())
            pulled.append((self._own(component) * weight * pull).ravel())
            wide.append((image * beside).ravel())
            solved.append((inverse @ image).ravel())
        moves, pulls = np.array(moved), np.array(pulled)
        across = (pulls * (twice * (ratio * mean + level)).ravel()) @ moves.T
        square = twice * (0.5 * ratio * (at**2 + bent**2) + 2.0 * level * mean) - beside
        gain = (pulls * (twice * ratio).ravel()) @ pulls.T - across - across.T
        gain += (moves * square.ravel()) @ moves.T + np.array(wide) @ np.array(solved).T
        return 0.5 * gain

    def flattened(self, influence: Matrix, inverse: Matrix, penalty: Matrix) -> Matrix:
        """Return ``influence`` with data curvature zeroed along bent directions.

        Each bent direction carries ``1 - s < 0`` EDF in ``H^-1 D`` and ``0`` after this
        semidefinite adjustment (Wood and Fasiolo 2017, sec. 3); published covariance is unchanged.
        """
        pull = np.zeros_like(self.bent)
        pull[self.columns] = _at(penalty, self.columns) @ self.bent[self.columns] / self.bent_shares
        span = slice(int(self.columns[0]), int(self.columns[-1]) + 1)
        pull = pull[span] * np.sqrt(self.bent_shares - 1.0)
        gain = pull @ pull.T
        if not isinstance(influence, ArrowProduct):
            return influence + inverse[:, span] @ np.pad(
                gain, ((0, 0), (span.start, len(self.bent) - span.stop))
            )
        added = ArrowSum(len(self.bent), levels_of(penalty))
        added.add(span, span, gain)
        return replace(influence, matrix=influence.matrix + added.arrow())

    def _own(self, component: EFSComponentState) -> bool:
        """Return whether ``component``'s penalty acts on any index in ``self.columns``."""
        return bool(np.isin(np.r_[component.coefficient_slice], self.columns).any())


def curves_everywhere(fit: DenseSolverResult, curvature: Matrix) -> bool:
    """Return whether ``curvature`` is positive definite on the span retained by ``fit``'s terminal rank.

    Tests positive definiteness with one Cholesky factor in the terminal rank's equilibrated
    coordinates (using the reduced curvature on an exact face). Discarded and aliased directions
    lie outside the retained span, and rescaling a column scales its equilibration with it; any
    non-finite scaled entry returns ``False``.
    """
    face = fit.coefficient_face
    rank: Any = kept(fit, "terminal_rank" if face is None else "terminal_reduced_rank")
    if rank is None or rank.rank == 0:
        return rank is not None
    if face is not None:
        curvature = face.reduce_matrix(curvature)
    if isinstance(curvature, Arrow):  # An arrow retains every column except zero border columns.
        with np.errstate(over="ignore", invalid="ignore"):
            return is_positive_definite(rank.equilibrated(curvature))
    scale = np.asarray(rank.column_scale, dtype=np.float64)
    active = scale > 0.0
    scale = scale[active]
    matrix = curvature if active.all() else curvature[np.ix_(active, active)]
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = matrix / scale[:, None]
        matrix /= scale
    discarded = int(scale.size) - int(rank.rank)
    if discarded > 0:
        # The discarded directions in equilibrated coordinates; the aliased columns'
        # structural directions are zero on the active rows.
        null = rank.null_basis()[active] * scale[:, None]
        retained = np.linalg.svd(null, full_matrices=True)[0][:, discarded:]
        matrix = retained.T @ matrix @ retained
    if not np.all(np.isfinite(matrix)):
        return False
    # Symmetric transpose is Fortran-contiguous so LAPACK factors it in place.
    return _POTRF(matrix.T, lower=1, overwrite_a=1, clean=0)[1] == 0


def of_a_search(
    layout: StackedLayout, fit: DenseSolverResult, inverse: Matrix | None = None
) -> CounterCurvature | None:
    """Return :func:`counter_curvature` for a search fit, caching the latest result per thread.

    Owned by thread-local ``_LAST`` so the objective and gradient passes evaluate the pencil once
    per fit. Invalidated when the thread queries a different ``fit`` or ``layout`` identity, or
    when ``fit`` is garbage-collected (weak reference). ``inverse`` must be ``None`` or
    ``determinant_inverse(layout, fit)``.
    """
    last = getattr(_LAST, "asked", None)
    if last is None or last[0]() is not fit or last[1] is not layout:
        gone = weakref.ref(fit, lambda _, kept=vars(_LAST): kept.pop("asked", None))
        _LAST.asked = last = (gone, layout, counter_curvature(layout, fit, inverse))
    return last[2]


def counter_curvature(
    layout: StackedLayout, fit: DenseSolverResult, inverse: Matrix | None = None
) -> CounterCurvature | None:
    """Return counter-curved directions of ``fit`` on limited parameters, or ``None`` if absent.

    Applies to penalised columns of predictors holding a limit coefficient
    (``StackedLayout.held_limits``), excluding predictors with a random effect of ``_MOST_LEVELS``
    or more levels. ``inverse`` is the penalised-curvature inverse; ``None`` forms
    ``determinant_inverse(layout, fit)``.
    """
    limited = np.zeros(layout.n_coefficients, dtype=bool)
    for state in layout.predictors:
        own = range(layout.n_coefficients)[state.coefficient_slice]
        large = any(
            type(matrix) is RandomEffectGroupMatrix and matrix.shape[1] >= _MOST_LEVELS
            for matrix in state.design.group_matrices
        )
        limited[own] = not large and any(at in own for at in layout.held_limits)
    if not np.any(limited):
        return None
    penalty = kept(fit, "penalty")
    columns = np.flatnonzero(limited & (penalty.diagonal() > 0.0))
    if not len(columns):
        return None
    block = _at(penalty, columns)
    # Every x > -_FLAT iff H - (1 - _FLAT) * S is positive definite on the retained span
    # (Haynsworth 1968, Linear Algebra Appl. 1(1), 73-81), checked by one Cholesky factor.
    beside = with_block(kept(fit, "terminal_penalized_curvature"), columns, (_FLAT - 1.0) * block)
    if curves_everywhere(fit, beside):
        return None
    values, vectors = np.linalg.eigh(block)
    seen = values > len(values) * np.finfo(np.float64).eps * values[-1]
    root = np.zeros((layout.n_coefficients, int(np.count_nonzero(seen))))
    root[columns] = vectors[:, seen] * np.sqrt(values[seen])
    image = (determinant_inverse(layout, fit) if inverse is None else inverse) @ root
    shares, turned = np.linalg.eigh(root.T @ image)
    if not shares[-1] > 1.0:
        return None
    seen = shares > np.finfo(np.float64).eps
    return CounterCurvature(shares[seen], image @ turned[:, seen] / np.sqrt(shares[seen]), columns)
