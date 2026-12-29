"""Certified coefficient subspaces for smoothing parameters at infinity.

This module is internal.  It turns a set of disjoint penalty components into
the exact coefficient face on which every selected quadratic penalty is zero.
The solver continues to evaluate predictors in the ordinary stacked layout;
only coefficient updates are represented in the face's reduced coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm.distributional.layout import StackedLayout
from superglm.reml.penalty_algebra import penalty_component_dense_matrix
from superglm.solvers._structured.arrow import (
    Arrow,
    ArrowBasis,
    ArrowInverse,
    ArrowRank,
    ArrowSum,
    Matrix,
    _Kept,
    add_block,
    in_full,
    is_finite,
    kept,
    levels_of,
    reads_in_full,
    same_matrix,
)
from superglm.solvers.rank import RankDecomposition
from superglm.types import PenaltyComponent


class PenaltyFaceError(ValueError):
    """Raised when a requested infinity face cannot be certified."""


def _readonly(values: NDArray) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _readonly_typed(values: NDArray, *, dtype: np.dtype | type) -> NDArray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _spectral_norm(values: NDArray) -> float:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.size == 0:
        return 0.0
    return float(np.linalg.norm(matrix, ord=2))


def _component_slice(component: PenaltyComponent, width: int) -> slice:
    block = component.group_sl
    if (
        block.step not in (None, 1)
        or not isinstance(block.start, int)
        or not isinstance(block.stop, int)
        or block.start < 0
        or block.stop <= block.start
        or block.stop > width
    ):
        raise PenaltyFaceError(
            f"penalty component {component.name!r} has an invalid solver-space slice"
        )
    return block


def _declared_rank(component: PenaltyComponent, block_width: int) -> int:
    try:
        numeric = float(component.rank)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PenaltyFaceError(
            f"penalty component {component.name!r} has no finite structural rank"
        ) from exc
    rounded = int(round(numeric)) if np.isfinite(numeric) else -1
    if numeric != float(rounded) or rounded < 0 or rounded > block_width:
        raise PenaltyFaceError(
            f"penalty component {component.name!r} has no finite integer structural rank"
        )
    return rounded


def _expanded_components(
    layout: StackedLayout,
    component_names: tuple[str, ...],
    levels: tuple[slice, ...] = (),
) -> tuple[Matrix, int]:
    """The normalized constraint of every component and its rank: an arrow's of ``levels``, if any."""
    width = layout.n_coefficients
    available = {component.name: component for component in layout.penalties}
    missing = [name for name in component_names if name not in available]
    if missing:
        raise PenaltyFaceError(f"unknown penalty face components: {missing}")

    occupied = np.zeros(width, dtype=bool)
    constraint: NDArray | ArrowSum = (
        ArrowSum(width, levels) if levels else np.zeros((width, width), dtype=np.float64)
    )
    expected_rank = 0
    eps = np.finfo(np.float64).eps
    for name in component_names:
        component = available[name]
        block = _component_slice(component, width)
        for other in layout.penalties:
            if other.name == component.name:
                continue
            other_block = _component_slice(other, width)
            if max(block.start, other_block.start) < min(block.stop, other_block.stop):
                raise PenaltyFaceError(
                    f"penalty component {component.name!r} belongs to a shared or "
                    "overlapping coefficient block"
                )
        if np.any(occupied[block]):
            raise PenaltyFaceError(
                "penalty face components overlap in coefficient space; "
                "shared and multi-penalty blocks are not supported"
            )
        occupied[block] = True
        if block in levels:  # the identity, as ``StackedLayout.penalty_matrix`` takes it
            add_block(constraint, block, block, np.ones(block.stop - block.start))
            expected_rank += block.stop - block.start
            continue
        try:
            expanded = np.asarray(
                penalty_component_dense_matrix(component),
                dtype=np.float64,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise PenaltyFaceError(
                f"penalty component {component.name!r} cannot be expanded in solver space"
            ) from exc
        block_width = block.stop - block.start
        if expanded.shape != (block_width, block_width) or not np.all(np.isfinite(expanded)):
            raise PenaltyFaceError(
                f"penalty component {component.name!r} has invalid solver-space geometry"
            )
        entry_scale = float(np.max(np.abs(expanded), initial=0.0))
        if entry_scale == 0.0:
            normalized = np.array(expanded, copy=True)
        else:
            normalized = expanded / entry_scale
            spectral_scale = float(np.linalg.norm(normalized, ord=2))
            if spectral_scale == 0.0 or not np.isfinite(spectral_scale):
                raise PenaltyFaceError(
                    f"penalty component {component.name!r} has invalid solver-space geometry"
                )
            normalized /= spectral_scale
        symmetry_error = float(np.linalg.norm(normalized - normalized.T, ord=2))
        symmetry_bound = 32.0 * max(block_width, 1) * eps
        if symmetry_error > symmetry_bound:
            raise PenaltyFaceError(
                f"penalty component {component.name!r} is not numerically symmetric"
            )
        normalized = 0.5 * normalized + 0.5 * normalized.T
        # Only the null space of each disjoint component defines the face.
        # Normalize blocks independently so arbitrary positive penalty units do
        # not enter the later global rank certificate.
        expected_rank += _declared_rank(component, block_width)
        add_block(constraint, block, block, normalized)

    if isinstance(constraint, ArrowSum):
        return constraint.arrow(), expected_rank
    return _readonly(constraint), expected_rank


def _certified_bounds(
    constraint: NDArray, basis: NDArray, constraint_basis: NDArray
) -> tuple[float, float, float]:
    """Refuse bases that are not ``constraint``'s null space and range; the bounds they meet."""
    if not (
        np.all(np.isfinite(constraint))
        and np.all(np.isfinite(basis))
        and np.all(np.isfinite(constraint_basis))
    ):
        raise PenaltyFaceError("penalty face geometry must be finite")
    width = len(constraint)
    scale = _spectral_norm(constraint)
    if scale == 0.0 and constraint_basis.shape[1]:
        raise PenaltyFaceError("penalty face constraint has zero numerical scale")
    eps = np.finfo(np.float64).eps
    rank_resolution = 64.0 * max(width, 1) * eps * scale
    null_residual_bound = rank_resolution
    orthogonality_bound = 64.0 * max(width, basis.shape[1], 1) * eps
    if _spectral_norm(constraint - constraint.T) > rank_resolution:
        raise PenaltyFaceError("penalty face constraint must be numerically symmetric")
    if _spectral_norm(constraint @ basis) > null_residual_bound:
        raise PenaltyFaceError("penalty face null basis failed its residual certificate")
    complete_basis = np.column_stack((basis, constraint_basis))
    orthogonality_error = _spectral_norm(complete_basis.T @ complete_basis - np.eye(width))
    if orthogonality_error > orthogonality_bound:
        raise PenaltyFaceError("penalty face null basis failed orthogonality certification")
    return rank_resolution, null_residual_bound, orthogonality_bound


class _FaceRank(RankDecomposition, _Kept):
    """A rank decomposition on a face in full layout coordinates, lifting its bases lazily."""

    face: PenaltyFace
    reduced: RankDecomposition

    @classmethod
    def of(cls, face: PenaltyFace, reduced: RankDecomposition) -> _FaceRank:
        facts = face._lifted_facts(reduced)
        rank = cls(**facts)
        vars(rank).update(face=face, reduced=reduced)
        return rank

    def null_basis(self) -> NDArray:
        dropped = kept(self.face, "null_basis") @ self.reduced.null_basis()
        return np.column_stack((self.face.constraint_basis, dropped))

    def estimability_only(self) -> _FaceRank:
        return _FaceRank.of(self.face, self.reduced.estimability_only())

    def _form(self) -> RankDecomposition:
        return self.face._lifted(in_full(self.reduced))


@reads_in_full("constraint_matrix", "null_basis", "constraint_basis")
@dataclass(frozen=True)
class PenaltyFace:
    """Immutable certified null space of disjoint penalty components.

    In a search that keeps its matrices as arrows (``solver.chunks.large_effect``) so does it:
    an effect's levels are all free of it or all held at zero, and its bases are those of the
    border (:class:`ArrowBasis`). Each reads in full.
    """

    # A face of another kind (``results.shape.ShapeFace``) may name no penalty component.
    unnamed_ok: ClassVar[bool] = False
    component_names: tuple[str, ...]
    coefficient_names: tuple[str, ...]
    constraint_matrix: NDArray[np.float64]
    null_basis: NDArray[np.float64]
    constraint_basis: NDArray[np.float64]
    constraint_rank: int
    rank_resolution: float = field(init=False)
    null_residual_bound: float = field(init=False)
    orthogonality_bound: float = field(init=False)

    def __post_init__(self) -> None:
        component_names = tuple(self.component_names)
        coefficient_names = tuple(self.coefficient_names)
        held = ("constraint_matrix", "null_basis", "constraint_basis")
        constraint, basis, constraint_basis = (kept(self, name) for name in held)
        if isinstance(basis, ArrowBasis):
            dense = constraint.A, basis.border, constraint_basis.border
        else:
            dense = constraint, basis, constraint_basis = tuple(
                map(_readonly, (constraint, basis, constraint_basis))
            )
        width = len(coefficient_names)
        if (not component_names and not self.unnamed_ok) or len(set(component_names)) != len(
            component_names
        ):
            raise PenaltyFaceError("a penalty face requires unique component names")
        if constraint.shape != (width, width):
            raise PenaltyFaceError("penalty face constraint shape does not match its layout")
        if self.constraint_rank < 1 or self.constraint_rank > width:
            raise PenaltyFaceError("penalty face must impose at least one resolved constraint")
        if basis.shape != (width, width - self.constraint_rank):
            raise PenaltyFaceError("penalty face null basis has the wrong certified dimension")
        if constraint_basis.shape != (width, self.constraint_rank):
            raise PenaltyFaceError("penalty face constraint basis has the wrong dimension")
        rank_resolution, null_residual_bound, orthogonality_bound = _certified_bounds(*dense)
        object.__setattr__(self, "component_names", component_names)
        object.__setattr__(self, "coefficient_names", coefficient_names)
        object.__setattr__(self, "constraint_matrix", constraint)
        object.__setattr__(self, "null_basis", basis)
        object.__setattr__(self, "constraint_basis", constraint_basis)
        object.__setattr__(self, "rank_resolution", rank_resolution)
        object.__setattr__(self, "null_residual_bound", null_residual_bound)
        object.__setattr__(self, "orthogonality_bound", orthogonality_bound)

    @property
    def width(self) -> int:
        return len(self.coefficient_names)

    @property
    def reduced_width(self) -> int:
        return kept(self, "null_basis").shape[1]

    @property
    def projector(self) -> NDArray[np.float64]:
        return _readonly(self.null_basis @ self.null_basis.T)

    def project(self, coefficients: NDArray) -> NDArray[np.float64]:
        values = np.asarray(coefficients, dtype=np.float64)
        if values.shape != (self.width,) or not np.all(np.isfinite(values)):
            raise ValueError("coefficients do not match the penalty face")
        basis = kept(self, "null_basis")
        return _readonly(basis @ (basis.T @ values))

    def reduce_vector(self, values: NDArray) -> NDArray[np.float64]:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.width,) or not np.all(np.isfinite(vector)):
            raise ValueError("vector does not match the penalty face")
        return _readonly(kept(self, "null_basis").T @ vector)

    def reduce_magnitudes(self, values: NDArray) -> NDArray[np.float64]:
        """``|N|' values``: how far entries within ``values`` move the reduced ones."""
        return abs(kept(self, "null_basis")).T @ values

    def lift_vector(self, values: NDArray) -> NDArray[np.float64]:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.reduced_width,) or not np.all(np.isfinite(vector)):
            raise ValueError("reduced vector does not match the penalty face")
        return _readonly(kept(self, "null_basis") @ vector)

    def reduce_matrix(self, values: Matrix) -> Matrix:
        basis = kept(self, "null_basis")
        blocks = isinstance(basis, ArrowBasis) and isinstance(values, Arrow)
        matrix = values if blocks else np.asarray(values, dtype=np.float64)
        if matrix.shape != (self.width, self.width) or not is_finite(matrix):
            raise ValueError("matrix does not match the penalty face")
        if blocks:
            return basis.congruence(matrix)
        reduced = self.null_basis.T @ matrix @ self.null_basis
        return _readonly(0.5 * (reduced + reduced.T))

    def lift_inverse(self, reduced: Matrix) -> Matrix:
        """``N G N'`` for the inverse ``G`` of a curvature reduced to the face."""
        basis = kept(self, "null_basis")
        if isinstance(basis, ArrowBasis) and isinstance(reduced, ArrowInverse) == bool(
            basis.effects
        ):
            return basis.lifted(reduced)
        basis = self.null_basis
        inverse = basis @ reduced @ basis.T
        return 0.5 * (inverse + inverse.T)

    def normals(self, transform) -> Matrix:
        """An orthonormal basis of its constraints in the coordinates ``transform`` maps scores to."""
        basis = kept(self, "constraint_basis")
        if isinstance(basis, ArrowBasis):
            return basis.images(transform)
        return np.linalg.qr(transform(basis))[0]

    def validate_layout(self, layout: StackedLayout) -> None:
        if not isinstance(layout, StackedLayout):
            raise TypeError("layout must be a StackedLayout")
        if tuple(layout.coefficient_names) != self.coefficient_names:
            raise PenaltyFaceError("penalty face belongs to a different coefficient layout")
        held = kept(self, "constraint_matrix")
        constraint, expected_rank = _expanded_components(
            layout, self.component_names, levels_of(held)
        )
        # An identical matrix has zero error, inside any bound, so no norm is taken.
        if expected_rank == self.constraint_rank and same_matrix(constraint, held):
            return
        constraint = np.asarray(constraint)
        matrix_scale = max(
            float(np.linalg.norm(constraint, ord=2)),
            float(np.linalg.norm(self.constraint_matrix, ord=2)),
            np.finfo(np.float64).tiny,
        )
        matrix_error = float(np.linalg.norm(constraint - self.constraint_matrix, ord=2))
        matrix_bound = 1024.0 * max(self.width, 1) * np.finfo(np.float64).eps * matrix_scale
        if expected_rank != self.constraint_rank or matrix_error > matrix_bound:
            raise PenaltyFaceError("penalty face geometry does not match the coefficient layout")

    def lift_rank_decomposition(
        self,
        reduced: RankDecomposition,
    ) -> RankDecomposition:
        """Lift a reduced curvature decomposition without re-decomposing Q H Qᵀ.

        A rank decomposition decided from arrow blocks is lifted lazily when read in full.
        """
        if not isinstance(reduced, RankDecomposition):
            raise TypeError("reduced must be a RankDecomposition")
        if reduced.width != self.reduced_width:
            raise ValueError("reduced decomposition does not match the penalty face")
        basis = kept(self, "null_basis")
        if (
            isinstance(basis, ArrowBasis)
            and (reduced.rank == reduced.width or isinstance(reduced, ArrowRank))
            and isinstance(reduced, ArrowRank) == bool(basis.effects)
            and not reduced.row_decided
        ):
            return _FaceRank.of(self, reduced)
        return self._lifted(reduced)

    def _lifted_facts(self, reduced: RankDecomposition) -> dict[str, Any]:
        """What a lifted decomposition says besides its bases."""
        return {
            "policy_version": reduced.policy_version,
            "method": "gram_eigh",
            "column_scale": _readonly(np.ones(self.width, dtype=np.float64)),
            "active_columns": _readonly_typed(np.arange(self.width, dtype=np.intp), dtype=np.intp),
            "rank": reduced.rank,
            "pre_truncation_condition": reduced.pre_truncation_condition,
            "cutoff": reduced.cutoff,
            "rank_truncated": reduced.rank < self.width,
            "used_svd_fallback": reduced.used_svd_fallback,
            "resolution_limited": reduced.resolution_limited,
            "log_pdet": reduced.log_pdet,
            "structural_aliases": _readonly_typed(np.zeros(self.width, dtype=bool), dtype=bool),
        }

    def _lifted(self, reduced: RankDecomposition) -> RankDecomposition:
        rank = reduced.rank
        if reduced.cholesky_factor is not None:
            inverse_transpose = scipy.linalg.solve_triangular(
                reduced.cholesky_factor.T,
                np.eye(rank),
                lower=False,
                check_finite=False,
            )
            reduced_inverse_factor = np.zeros((self.reduced_width, rank), dtype=np.float64)
            scale = reduced.column_scale[reduced.active_columns]
            reduced_inverse_factor[reduced.active_columns, :] = inverse_transpose / scale[:, None]
        elif rank:
            if reduced.solution_basis is None or reduced.retained_values is None:
                raise PenaltyFaceError("reduced decomposition has no retained inverse factor")
            retained = np.asarray(reduced.retained_values, dtype=np.float64)
            if retained.shape != (rank,) or np.any(retained <= 0.0):
                raise PenaltyFaceError("reduced decomposition has invalid retained curvature")
            reduced_inverse_factor = reduced.solution_basis / np.sqrt(retained)
        else:
            reduced_inverse_factor = np.zeros((self.reduced_width, 0), dtype=np.float64)
        solution_basis = self.null_basis @ reduced_inverse_factor
        retained_values = np.ones(rank, dtype=np.float64)

        if reduced.estimable_functional_basis is not None:
            reduced_estimable = np.asarray(
                reduced.estimable_functional_basis,
                dtype=np.float64,
            )
            if reduced_estimable.shape != (self.reduced_width, rank) or not np.all(
                np.isfinite(reduced_estimable)
            ):
                raise PenaltyFaceError(
                    "reduced decomposition has invalid estimable-functional metadata"
                )
        elif reduced.method == "cholesky":
            active = np.asarray(reduced.active_columns, dtype=np.intp)
            if (
                active.shape != (rank,)
                or np.any(active < 0)
                or np.any(active >= self.reduced_width)
            ):
                raise PenaltyFaceError("reduced Cholesky decomposition has invalid active columns")
            reduced_estimable = np.zeros(
                (self.reduced_width, rank),
                dtype=np.float64,
            )
            reduced_estimable[active, np.arange(rank)] = 1.0
        elif rank == 0:
            reduced_estimable = np.zeros((self.reduced_width, 0), dtype=np.float64)
        else:
            raise PenaltyFaceError(
                "rank-deficient reduced decomposition has no estimable-functional basis"
            )
        estimable_basis = self.null_basis @ reduced_estimable

        reduced_null = reduced.null_basis()
        lifted_reduced_null = self.null_basis @ reduced_null
        full_null = np.column_stack((self.constraint_basis, lifted_reduced_null))
        return RankDecomposition(
            **self._lifted_facts(reduced),
            solution_basis=_readonly(solution_basis),
            parameter_null_basis=_readonly(full_null),
            estimable_functional_basis=_readonly(estimable_basis),
            retained_values=_readonly(retained_values),
        )


def _null_space_and_range(
    constraint: NDArray[np.float64], expected_rank: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orthonormal bases of the null space and range of ``constraint``, its rank resolved."""
    width = len(constraint)
    if expected_rank == 0:
        return np.eye(width), np.zeros((width, 0))
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(constraint)
    except np.linalg.LinAlgError as exc:
        raise PenaltyFaceError("penalty face rank eigendecomposition failed") from exc
    scale = float(np.max(np.abs(eigenvalues), initial=0.0))
    if scale == 0.0:
        raise PenaltyFaceError("selected penalty components have zero numerical scale")
    eps = np.finfo(np.float64).eps
    rank_resolution = 64.0 * max(width, 1) * eps * scale
    if float(eigenvalues[0]) < -rank_resolution:
        raise PenaltyFaceError("selected penalty constraint is materially indefinite")
    first_retained = width - expected_rank
    if first_retained < 0:
        raise PenaltyFaceError("declared penalty rank exceeds the coefficient width")
    discarded_max = float(np.max(np.abs(eigenvalues[:first_retained]), initial=0.0))
    retained_min = float(eigenvalues[first_retained]) if expected_rank else float("inf")
    if discarded_max > rank_resolution or retained_min <= 8.0 * rank_resolution:
        raise PenaltyFaceError(
            "penalty face rank cannot be resolved from its declared structural rank"
        )

    basis = np.asarray(eigenvectors[:, :first_retained], dtype=np.float64)
    orthogonality_bound = 64.0 * max(width, first_retained, 1) * eps
    orthogonality_error = float(np.linalg.norm(basis.T @ basis - np.eye(first_retained), ord=2))
    if orthogonality_error > orthogonality_bound:
        raise PenaltyFaceError("penalty face null basis failed orthogonality certification")
    null_residual_bound = 64.0 * max(width, 1) * eps * scale
    null_residual = float(np.linalg.norm(constraint @ basis, ord=2))
    if null_residual > null_residual_bound:
        raise PenaltyFaceError("penalty face null basis failed its residual certificate")
    return basis, eigenvectors[:, first_retained:]


def build_penalty_face(
    layout: StackedLayout,
    component_names: tuple[str, ...] | list[str],
    levels: tuple[slice, ...] = (),
) -> PenaltyFace:
    """Build the certified global null basis for disjoint penalty components.

    ``levels`` are those of the random effects whose fits keep an arrow
    (``solver.chunks.large_effect``), and so will the face.
    """
    if not isinstance(layout, StackedLayout):
        raise TypeError("layout must be a StackedLayout")
    try:
        names = tuple(component_names)
    except TypeError as exc:
        raise TypeError("component_names must be an iterable of names") from exc
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise PenaltyFaceError("a penalty face requires at least one component name")
    if len(set(names)) != len(names):
        raise PenaltyFaceError("penalty face component names must be unique")

    constraint, expected_rank = _expanded_components(layout, names, levels)
    if expected_rank < 1:
        raise PenaltyFaceError("selected penalty components impose no resolved constraint")
    if isinstance(constraint, Arrow):
        effects, count, _ = constraint.d.shape
        held = tuple(a for a in range(effects) if np.any(constraint.d[a]))
        free = tuple(a for a in range(effects) if a not in held)
        bases: tuple[Any, ...] = _null_space_and_range(
            constraint.A, expected_rank - len(held) * count
        )
        if free and not bases[0].shape[1]:  # no border is left to tie the levels to
            return build_penalty_face(layout, names)
        bases = tuple(
            ArrowBasis(
                _readonly(border), constraint.small_indices, constraint.structured_indices, of
            )
            for border, of in zip(bases, (free, held), strict=True)
        )
    else:
        bases = _null_space_and_range(constraint, expected_rank)

    return PenaltyFace(
        component_names=names,
        coefficient_names=tuple(layout.coefficient_names),
        constraint_matrix=constraint,
        null_basis=bases[0],
        constraint_basis=bases[1],
        constraint_rank=expected_rank,
    )


__all__ = ["PenaltyFace", "PenaltyFaceError", "build_penalty_face"]
