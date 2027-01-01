"""Eliminated levels of the widest factor or random effect for a ``Mode``.

``Levels`` stores each eliminated level's curvature, smoothing penalty, core cross-products and
centring map. ``wide_terms`` selects candidate terms to eliminate, ``term_taken_out`` extracts one
term from a ``DesignMatrix``, ``repeated`` detects collinearity in the reduced system, and
``eigh``, ``times`` and ``over`` provide small-block linear algebra helpers.

Not here: the fitted mode (``reml.cluster_mode``), measured coefficient directions
(``reml.cluster_directions``), cluster sums and jackknife covariances (``reml.cluster_noise``),
and multi-predictor pseudo-rows (``reml.stacked_rows``).

Method: each observation carries at most one level, so the levels' block of ``A = H + S`` is
diagonal (or block-diagonal with one small block per level across link predictors), both on all
rows and after leaving any cluster out. Eliminating it is a Schur complement ("absorption" in
Henderson's mixed-model equations and panel regression) costing one small solve per level. The
levels must be eliminated afresh without each left-out cluster: partialling a factor out of the
full sample once is valid only when each level lies inside one cluster (MacKinnon, Nielsen and
Webb, 2024, arXiv:2406.08880, section 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import cast

import numpy as np
from numpy.typing import NDArray

from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix, RandomEffectGroupMatrix

# Minimum fitted level columns for a factor (or a SuperLSS random effect) to be solved out.
# Whole-fit CPU time beside two curves relative to carrying all levels: 0.9 to 1.3 at 3 to 25
# levels, 0.95 to 1.04 at 50, 0.6 to 1.0 at 100 and a tenth at 500 (3,000 to 40,000 rows, 150 to
# 2,000 clusters).
_WIDE = 50
# Minimum share of standalone information a remaining direction must keep after eliminating levels.
# Across 79 random models this dropped to rounding (1e-15) for nested factors and stayed >= 2e-3
# otherwise.
_REPEATED = 1e-8


@dataclass(frozen=True)
class Levels:
    """Levels of the widest factor or random effect, held apart from the core columns in a ``Mode``.

    A term carried by ``size`` link predictors has ``size`` coefficients per level, one slice in
    ``at`` per predictor in ``(intercept, slopes)`` coordinates. ``code`` maps each row to its
    level index ``0 .. count - 1``, or to ``count`` when at no level (such as a factor's base
    level). When no term is solved out, ``at`` is ``(slice(0, 0),)`` (``count == 0``) and every
    row has code ``0``.

    Per level, ``information`` holds the ``(size, size)`` curvature block ``H_kk``, ``penalty``
    holds the ``size`` diagonal smoothing penalties (``0`` for a factor), and ``met`` holds the
    ``(size, len(o))`` curvature-weighted row sums ``H_ko`` over the core columns ``o``.
    ``centring`` has shape ``(count * size, len(o))`` and maps uncentred level columns into centred
    coordinates by subtracting each level's mean times the intercept it is centred on. ``lever``
    gives each row's per-predictor level entries when they differ from ``1`` (as in
    ``StackedRows``). ``effect`` is ``True`` when every solved-out block is a random effect, whose
    smoothing penalty still holds a level when a single cluster carries all of its rows.
    """

    at: tuple[slice, ...]
    code: NDArray[np.intp]
    information: NDArray[np.float64]
    penalty: NDArray[np.float64]
    met: NDArray[np.float64]
    centring: NDArray[np.float64]
    lever: NDArray[np.float64] | None = None
    effect: bool = False

    @property
    def count(self) -> int:
        return self.at[0].stop - self.at[0].start

    @property
    def size(self) -> int:
        return len(self.at)

    @cached_property
    def columns(self) -> NDArray[np.intp]:
        """Indices of solved-out level columns in ``(intercept, slopes)``, level by level."""
        return np.stack([np.arange(at.start, at.stop) for at in self.at], axis=1).ravel()

    @cached_property
    def half(self) -> NDArray[np.float64]:
        """Per-level factor ``R`` with ``R R' = (H_kk + S_kk)^+``, plus a trailing zero block.

        Computed via equilibrated eigendecomposition, dropping directions at or below ``1e-12``.
        The trailing zero block serves rows at no level.
        """
        own = np.arange(self.size)
        whole = np.concatenate([self.information, np.zeros((1, self.size, self.size))])
        whole[:-1, own, own] += self.penalty
        scale = np.sqrt(np.maximum(whole[:, own, own], 0.0))
        scale = over(np.ones(scale.shape), scale)[:, :, None]
        values, axes = eigh(scale * whole * scale.transpose(0, 2, 1))
        return scale * axes / np.sqrt(np.where(values > 1e-12, values, np.inf))[:, None]

    def times(self, values: NDArray, at: NDArray[np.intp]) -> NDArray[np.float64]:
        """Multiply row ``values`` at row indices ``at`` by each row's level-column entries."""
        each = values[..., None]
        return each if self.lever is None else each * self.lever[at]


def eigh(blocks: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``numpy.linalg.eigh(blocks)``, bypassing LAPACK for 1x1 blocks."""
    if blocks.shape[-1] == 1:
        return blocks[..., 0], np.ones(blocks.shape)
    values, axes = np.linalg.eigh(blocks)
    return np.asarray(values, dtype=np.float64), np.asarray(axes, dtype=np.float64)


def times(blocks: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``blocks @ values``, using elementwise multiplication for 1x1 blocks."""
    return blocks * values if blocks.shape[-1] == 1 else blocks @ values


def wide_terms(design: DesignMatrix, any_effect: bool = True) -> list[int]:
    """Return candidate term indices in ``design`` to solve out, in trial order.

    Lists the widest eligible term first, followed by the widest eligible random effect as a
    fallback if a factor is rejected by ``repeated``. Factors require at least ``_WIDE`` columns,
    while random effects qualify at any width when ``any_effect=True`` and at least ``_WIDE``
    otherwise.
    """
    width = [matrix.shape[1] for matrix in design.group_matrices]
    kinds: list[type] = [type(matrix) for matrix in design.group_matrices]
    factors = [i for i, kind in enumerate(kinds) if kind is CategoricalGroupMatrix]
    effects = [i for i, kind in enumerate(kinds) if kind is RandomEffectGroupMatrix]
    if not any_effect:
        effects = [i for i in effects if width[i] >= _WIDE]
    wide = [i for i in factors if width[i] >= _WIDE] + effects
    each = [max(some, key=width.__getitem__) for some in (wide, effects) if some]
    return list(dict.fromkeys(each))


def term_taken_out(design: DesignMatrix, i: int) -> tuple[slice, NDArray[np.intp], DesignMatrix]:
    """Return ``(slope_slice, level_codes, remaining_design)`` after removing term ``i``."""
    matrices = list(design.group_matrices)
    first = sum(matrix.shape[1] for matrix in matrices[:i])
    taken = cast(CategoricalGroupMatrix, matrices.pop(i))
    left = DesignMatrix(matrices, design.n, design.p - taken.shape[1])
    return slice(first, first + taken.shape[1]), taken.codes, left


def repeated(whole: NDArray[np.float64], alone: NDArray[np.float64]) -> bool:
    """Return whether remaining columns are collinear with the eliminated levels or with each other.

    ``whole`` is the reduced matrix on the remaining columns and ``alone`` is their standalone
    diagonal before elimination. Collinear columns have non-unique coefficients, so the caller
    falls back to carrying all columns to preserve the solver's reported coordinates.
    """
    seen = alone > 0.0
    size = np.sqrt(alone[seen])
    values = np.linalg.eigvalsh(whole[np.ix_(seen, seen)] / size / size[:, None])
    return bool(values[0] < _REPEATED)


def over(top: NDArray[np.float64], bottom: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return elementwise ``top / bottom``, substituting ``0`` where ``bottom <= 0``."""
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0.0)
