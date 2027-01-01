"""NEON: The levels of the widest factor or random effect, which a ``Mode`` solves out.

``Levels`` holds what each level's own column brings; ``wide_terms`` names the terms wide enough,
``term_taken_out`` takes one out of a design and ``repeated`` says where that must not be done.

Not here: the mode of the other columns (``reml.cluster_mode``) and the sums over clusters
(``reml.cluster_noise``).

Method: a row has at most one level, so the block of ``A = H + S`` over the levels is diagonal, for
every cluster left out too: eliminating it is a Schur complement that costs a division a level
("absorption" in Henderson's mixed-model equations and in panel regression). The levels must be
solved out again without each cluster: taking a factor out of the rows once, over all of them, is
right only for a factor whose levels each lie in one cluster (MacKinnon, Nielsen and Webb, arXiv
2406.08880, section 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import cast

import numpy as np
from numpy.typing import NDArray

from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix, RandomEffectGroupMatrix

# NEON: least levels of a factor that are solved out. Processor time of whole fits beside two curves,
# over the time with every level carried: 0.9 to 1.3 with 3 to 25 levels, 0.95 to 1.04 with 50, 0.6 to
# 1.0 with 100 and a tenth with 500 (3,000 to 40,000 rows, 150 to 2,000 clusters).
_WIDE = 50
# NEON: least share of its own information a direction of the other columns must keep beside the levels.
# In 79 random models it was rounding (1e-15) where a factor lay in another and 2e-3 or more elsewhere.
_REPEATED = 1e-8


@dataclass(frozen=True)
class Levels:
    """Levels of the widest factor or random effect, held apart from the other columns in a ``Mode``.

    ``at`` gives their slice in ``(intercept, slopes)`` and ``code`` maps each row to its level, or to
    ``count`` where it is at none (a factor's base level). Per level, ``information`` is the
    curvature sum ``h_k``, ``penalty`` is the diagonal smoothing penalty (0 for a factor), and
    ``met`` is ``H_ko``, the curvature-weighted sum of its rows over the other columns. When no
    term is solved out, ``at`` is empty and every row has code ``0`` (one past the last level).

    NEON: A factor in ``size`` link predictors has as many coefficients a level, a slice of ``at``
    each: ``information`` holds a square block a level, ``penalty`` and ``met`` a row a coefficient.
    ``centring`` (level's coefficient, other column) turns the levels into centred ones, as readers
    ask for them: a level's column less its mean times the intercept it is centred on. ``lever`` is
    a row's entry in each of its level's columns where that is not 1 (``StackedRows``). ``effect``
    says that the levels are a random effect's: where one cluster has all of a level's rows, its
    penalty still holds it.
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
        """NEON: Every level's coefficients in ``(intercept, slopes)``, level by level."""
        return np.stack([np.arange(at.start, at.stop) for at in self.at], axis=1).ravel()

    @cached_property
    def half(self) -> NDArray[np.float64]:
        """NEON: Per level, ``R`` with ``R R'`` the inverse of ``h_k + penalty_k``, 0 where the
        level has neither; a trailing 0 for rows at no level."""
        own = np.arange(self.size)
        whole = np.concatenate([self.information, np.zeros((1, self.size, self.size))])
        whole[:-1, own, own] += self.penalty
        scale = np.sqrt(np.maximum(whole[:, own, own], 0.0))
        scale = over(np.ones(scale.shape), scale)[:, :, None]
        values, axes = eigh(scale * whole * scale.transpose(0, 2, 1))
        return scale * axes / np.sqrt(np.where(values > 1e-12, values, np.inf))[:, None]

    def times(self, values: NDArray, at: NDArray[np.intp]) -> NDArray[np.float64]:
        """NEON: Return ``values`` of the rows ``at``, each times its entries in its level's columns."""
        each = values[..., None]
        return each if self.lever is None else each * self.lever[at]


def eigh(blocks: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """NEON: ``numpy.linalg.eigh`` of small blocks; one by one numbers need no decomposition."""
    if blocks.shape[-1] == 1:
        return blocks[..., 0], np.ones(blocks.shape)
    values, axes = np.linalg.eigh(blocks)
    return np.asarray(values, dtype=np.float64), np.asarray(axes, dtype=np.float64)


def times(blocks: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
    """NEON: Return ``blocks @ values`` of small blocks; one by one numbers just multiply, three
    times as fast."""
    return blocks * values if blocks.shape[-1] == 1 else blocks @ values


def wide_terms(design: DesignMatrix, any_effect: bool = True) -> list[int]:
    """NEON: Return the places in ``design`` of the terms whose levels may be solved out, in the
    order to try them: the widest, then the widest random effect, whose penalty keeps it apart from
    any column that repeats it (``repeated``). ``any_effect`` takes a random effect of any width."""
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
    """NEON: Return term ``i``'s columns among the slopes, its rows' level codes and the rest."""
    matrices = list(design.group_matrices)
    first = sum(matrix.shape[1] for matrix in matrices[:i])
    taken = cast(CategoricalGroupMatrix, matrices.pop(i))
    left = DesignMatrix(matrices, design.n, design.p - taken.shape[1])
    return slice(first, first + taken.shape[1]), taken.codes, left


def repeated(whole: NDArray[np.float64], alone: NDArray[np.float64]) -> bool:
    """NEON: Return whether columns repeat the levels solved out, or each other.

    ``whole`` is the system left without the levels and ``alone`` the columns' own diagonal before.
    Coefficients of such columns have no single value, and which one a fit reports must not hang on
    how its noise is summed: the caller keeps the way it had.
    """
    seen = alone > 0.0
    size = np.sqrt(alone[seen])
    values = np.linalg.eigvalsh(whole[np.ix_(seen, seen)] / size / size[:, None])
    return bool(values[0] < _REPEATED)


def over(top: NDArray[np.float64], bottom: NDArray[np.float64]) -> NDArray[np.float64]:
    """NEON: Return ``top / bottom``, 0 where ``bottom`` is not positive."""
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0.0)
