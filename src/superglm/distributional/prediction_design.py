"""Immutable fitted prediction designs."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import compress
from types import MappingProxyType
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional.layout import StackedLayout
from superglm.distributional.predictor import CompiledPredictor, designs_of
from superglm.features.categorical import (
    _UNSEEN_ROUTING_QUIET,
    Categorical,
    unseen_routing_quiet,
)
from superglm.features.factor_smooth import FactorSmooth, group_term_level_values
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericInteraction,
    PolynomialInteraction,
    SplineNumeric,
    TensorInteraction,
)
from superglm.features.missing import naming_blanks, reads_average, takes_blanks
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    resolve_interaction_parent_of,
)
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial
from superglm.features.random_effect import RandomEffect
from superglm.features.spline import (
    BSplineSmooth,
    CardinalCRSpline,
    CubicRegressionSpline,
    NaturalSpline,
    PSpline,
)
from superglm.types import GroupSlice


def _readonly_matrix(values: NDArray, *, name: str) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite matrix")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class JointPredictionDesign:
    """One owned local coefficient design per ordered family parameter."""

    parameter_names: tuple[str, ...]
    local: Mapping[str, NDArray[np.float64]]

    def __post_init__(self) -> None:
        if not isinstance(self.parameter_names, tuple) or not self.parameter_names:
            raise ValueError("parameter_names must be a non-empty tuple")
        if len(set(self.parameter_names)) != len(self.parameter_names):
            raise ValueError("parameter_names must be unique")
        if not isinstance(self.local, Mapping):
            raise TypeError("local prediction designs must be a mapping")
        if tuple(self.local) != self.parameter_names:
            raise ValueError("prediction designs must follow parameter order")
        owned = {
            name: _readonly_matrix(self.local[name], name=name) for name in self.parameter_names
        }
        row_counts = {matrix.shape[0] for matrix in owned.values()}
        if len(row_counts) != 1:
            raise ValueError("prediction designs must share a row count")
        object.__setattr__(self, "local", MappingProxyType(owned))


def _run(columns: NDArray[np.intp]) -> slice | NDArray[np.intp]:
    """``columns`` as a slice where they are a run, which takes a view of an array."""
    if len(columns) and columns[-1] - columns[0] + 1 == len(columns):
        return slice(int(columns[0]), int(columns[-1]) + 1)
    return columns


@dataclass(frozen=True)
class DesignRows:
    """Rows of one predictor's design, ``width`` columns wide, of which a large term's are codes.

    ``dense`` holds the columns ``columns``. A term whose columns are its levels has a one in each
    row at its level and zeros beside it, so ``levels`` holds that column's place for each row,
    ``-1`` where it has none, and one such array a term. ``np.asarray`` forms the whole matrix.
    ``signs`` gives the entry sign (``1.0`` or ``-1.0`` for differences) for each array in
    ``levels``, defaulting to all ``1.0`` when empty.
    """

    dense: NDArray[np.float64]
    columns: NDArray[np.intp]
    levels: tuple[NDArray[np.intp], ...]
    width: int
    signs: tuple[float, ...] = ()

    # An array's own operators leave these rows to theirs, which never form the matrix.
    __array_ufunc__ = None

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.dense), self.width

    @property
    def coded(self) -> tuple[tuple[NDArray[np.intp], float], ...]:
        """Return ``(level_indices, sign)`` pairs for every coded term."""
        return tuple(zip(self.levels, self.signs or (1.0,) * len(self.levels), strict=True))

    def __array__(self, dtype=None, copy=None) -> NDArray:
        matrix = np.zeros(self.shape, dtype=np.float64 if dtype is None else dtype)
        matrix[:, self.columns] = self.dense
        for level, sign in self.coded:
            present = np.flatnonzero(level >= 0)
            matrix[present, level[present]] = sign
        return matrix

    def tocsr(self) -> sp.csr_array:
        """Convert these design rows into a CSR sparse matrix."""
        dense = sp.csr_array(self.dense)
        rows = sp.csr_array(
            (dense.data, self.columns[dense.indices], dense.indptr), shape=self.shape
        )
        for level, sign in self.coded:
            present = np.flatnonzero(level >= 0)
            entries = (np.full(len(present), sign), (present, level[present]))
            rows = rows + sp.csr_array(entries, shape=self.shape)
        return rows

    def __getitem__(self, rows: slice | NDArray[np.bool_]) -> DesignRows:
        return replace(self, dense=self.dense[rows], levels=tuple(c[rows] for c in self.levels))

    def __matmul__(self, values: NDArray) -> NDArray[np.float64]:
        product = self.dense @ values[_run(self.columns)]
        for level, sign in self.coded:
            add = np.add if sign > 0 else np.subtract
            present = np.flatnonzero(level >= 0)
            if len(present) == len(level):
                add(product, values[level], out=product)
            else:
                product[present] = add(product[present], values[level[present]])
        return product

    def predictors(self, draws: NDArray) -> NDArray[np.float64]:
        """Each row's predictor at each draw of the coefficients, a draw to a row of both."""
        product = draws[:, _run(self.columns)] @ self.dense.T
        for level, sign in self.coded:
            add = np.add if sign > 0 else np.subtract
            present = np.flatnonzero(level >= 0)
            if len(present) == len(level):
                add(product, draws[:, level], out=product)
            else:
                product[:, present] = add(product[:, present], draws[:, level[present]])
        return product

    def squares(self) -> DesignRows:
        """The squares of the entries."""
        return replace(self, dense=self.dense * self.dense, signs=())

    def nonzero(self) -> NDArray[np.bool_]:
        """Return a boolean mask of rows containing at least one non-zero entry."""
        if self.columns.size and np.all(
            self.dense[:, 0]
        ):  # Fast path when an intercept column is present.
            return np.ones(len(self.dense), dtype=np.bool_)
        found = np.any(self.dense, axis=1)
        for level in self.levels:
            found |= level >= 0
        return found

    def minus(self, other: DesignRows) -> DesignRows:
        """Return row-wise differences ``self - other`` (broadcasting a single-row ``other``).

        Matching coded levels on both sides are cancelled first so identical rows leave
        zero without numerical cancellation.
        """
        own, its = [], []
        for level, taken in zip(self.levels, other.levels, strict=True):
            shared = level == taken
            own.append(np.where(shared, -1, level))
            its.append(np.where(shared, -1, taken))
        return replace(
            self,
            dense=self.dense - other.dense,
            levels=(*own, *its),
            signs=(1.0,) * len(own) + (-1.0,) * len(its),
        )

    def only(self, own: NDArray[np.bool_]) -> DesignRows:
        """Keep only columns marked ``True`` in ``own`` ``(width,)``, zeroing all others."""
        marked, taken = np.append(own, False), own[self.columns]  # the last is no level's
        coded = [(np.where(marked[level], level, -1), sign) for level, sign in self.coded]
        coded = [(level, sign) for level, sign in coded if np.any(level >= 0)]
        return DesignRows(
            self.dense[:, taken],
            self.columns[taken],
            tuple(level for level, _ in coded),
            self.width,
            tuple(sign for _, sign in coded),
        )

    def plus(self, columns: NDArray[np.intp], values: NDArray) -> DesignRows:
        """Return a copy with ``values`` added into dense ``columns`` (disjoint from coded levels)."""
        held = np.union1d(self.columns, columns)
        dense = np.zeros((len(self.dense), len(held)))
        dense[:, np.searchsorted(held, self.columns)] = self.dense
        dense[:, np.searchsorted(held, columns)] += values
        return replace(self, dense=dense, columns=held)

    def part(self, *blocks: slice) -> DesignRows:
        """The columns of ``blocks``, side by side."""
        place = np.full(self.width + 1, -1, dtype=np.intp)
        taken = np.concatenate([np.arange(block.start, block.stop) for block in blocks])
        place[taken] = np.arange(len(taken))
        own = place[self.columns] >= 0
        coded = [(place[level], sign) for level, sign in self.coded]
        coded = [(level, sign) for level, sign in coded if np.any(level >= 0)]
        return DesignRows(
            self.dense[:, own],
            place[self.columns[own]],
            tuple(level for level, _ in coded),
            len(taken),
            tuple(sign for _, sign in coded),
        )

    def less(self, row: NDArray) -> DesignRows:
        """These rows less ``row``, a row of the matrix."""
        if not np.any(row):
            return self
        return DesignRows(np.asarray(self) - row, np.arange(self.width), (), self.width)

    def quadratic_forms(self, matrix: NDArray) -> NDArray[np.float64]:
        """``x' M x`` of each row ``x``, ``M`` symmetric and read only where ``x`` is not zero."""
        dense, columns, run = self.dense, self.columns, _run(self.columns)
        coded = self.coded
        forms = np.einsum("ij,ij->i", dense @ matrix[run][:, run], dense)
        for at, (level, sign) in enumerate(coded):
            present = np.flatnonzero(level >= 0)
            own = level[present]
            forms[present] += matrix[own, own]
            forms[present] += (2.0 * sign) * np.einsum(
                "ij,ij->i", matrix[np.ix_(own, columns)], dense[present]
            )
            for other, its in coded[:at]:
                both = np.flatnonzero((level >= 0) & (other >= 0))
                forms[both] += (2.0 * sign * its) * matrix[level[both], other[both]]
        return forms


def scaled_roots(design: NDArray, block: NDArray) -> NDArray:
    """``sqrt(x' V x)`` of each row, each row first scaled by the power of two of its largest entry.

    A column with no covariance (a dropped coefficient) is not in the form, so it sets no scale.
    """
    active = block.any(axis=0)
    design, block = design[:, active], block[np.ix_(active, active)]
    exponent = np.frexp(np.abs(design).max(axis=1, initial=0.0))[1]
    scaled = np.ldexp(design, -exponent[:, None])
    variance = np.einsum("ij,ij->i", scaled @ block, scaled)
    return np.ldexp(np.sqrt(np.maximum(variance, 0.0)), exponent)


def _term_indices(groups: tuple[GroupSlice, ...], feature_name: str) -> NDArray[np.intp]:
    pieces = [
        np.arange(group.start, group.end, dtype=np.intp)
        for group in groups
        if group.feature_name == feature_name
    ]
    if not pieces:
        raise RuntimeError(f"compiled predictor has no fitted group for {feature_name!r}")
    return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


def _as_contribution(
    values: Any, *, n_observations: int, term_name: str, finite: bool = True
) -> NDArray:
    """One value per row, finite unless ``finite`` is false (a link with a declared domain)."""
    contribution = np.asarray(values, dtype=np.float64).ravel()
    if contribution.shape != (n_observations,) or (
        finite and not np.all(np.isfinite(contribution))
    ):
        raise ValueError(f"prediction contribution for {term_name!r} is invalid")
    return contribution


def _score_feature(spec: Any, values: NDArray, coefficients: NDArray) -> NDArray:
    if hasattr(spec, "score"):
        return np.asarray(spec.score(values, coefficients), dtype=np.float64)
    transformed = spec.transform(values)
    return np.asarray(transformed @ coefficients, dtype=np.float64)


def warn_population_levels(named: Sequence[str]) -> None:
    """SuperGLM's prediction warning (``model.base``) for SuperLSS, once per call, on the caller's line.

    Suppressed inside ``unseen_routing_quiet`` when the caller emits its own consolidated notice.
    """
    if not named or _UNSEEN_ROUTING_QUIET.get():
        return
    from superglm._warn import warn_caller
    from superglm.features.factor_smooth import SZ_POPULATION_PREDICTION

    warn_caller(SZ_POPULATION_PREDICTION + "; ".join(named) + ".")


def _folds_group_term(predictor: CompiledPredictor, interaction: Any) -> bool:
    """Whether an sz term reads its group's main term in this predictor into its levels."""
    return bool(getattr(interaction, "_folds_group_term", False)) and (
        interaction.group in predictor.compiled.feature_order
    )


def group_level_values(
    predictor: CompiledPredictor, interaction: Any, coefficients: NDArray
) -> NDArray | None:
    """A term on an sz term's group in the same predictor: its value at each of the term's levels.

    SuperLSS accepts such a term as redundant; where it leaves its per-level values unpenalized they alias the sz term's level
    constants, so the sz rule reads them as part of each level's line
    (``FactorSmooth._score_identified``).  ``coefficients`` are that term's;
    ``None`` without such a term, and for every sz term on the group but the
    one that folds it (``share_group_levels``): the group term's values are
    folded once.  A level the group term does not know takes its unseen
    value (``group_term_level_values``).
    """
    if not _folds_group_term(predictor, interaction):
        return None
    spec = predictor.compiled.specs[interaction.group]
    return group_term_level_values(
        lambda labels: _score_feature(spec, labels, coefficients), interaction._levels
    )


def interaction_parent_columns(
    predictor: CompiledPredictor, interaction: Any, left: NDArray, right: NDArray
) -> tuple[NDArray, NDArray]:
    """An interaction's parent columns as its fit read them (``resolve_interaction_parent_of``).

    An ``OrderedCategorical`` parent enters on its level scores; every other
    column as the frame carries it.
    """
    specs = predictor.compiled.specs
    left_name, right_name = interaction.parent_names
    return (
        resolve_interaction_parent_of(interaction, specs.get(left_name), left)[1],
        resolve_interaction_parent_of(interaction, specs.get(right_name), right)[1],
    )


def _score_interaction(
    spec: Any,
    left: NDArray,
    right: NDArray,
    coefficients: NDArray,
    *,
    named: list | None = None,
    level_constants: NDArray | None = None,
) -> NDArray:
    """One interaction term's contribution; ``named`` collects the levels it predicts at the population.

    ``level_constants``: a redundant group term's value at each of an sz
    term's levels (``group_level_values``).
    """
    if getattr(spec, "_has_population_offset", False):
        # An sz term with a level left out of its population (#432, #457):
        # scored as SuperGLM predicts it.
        values, levels = spec._score_identified(
            left, right, coefficients, population=False, level_constants=level_constants
        )
        if named is not None:
            named.extend(levels)
        return np.asarray(values, dtype=np.float64)
    if hasattr(spec, "score"):
        return np.asarray(spec.score(left, right, coefficients), dtype=np.float64)
    transformed = spec.transform(left, right)
    return np.asarray(transformed @ coefficients, dtype=np.float64)


def _feature_design(
    spec: Any,
    values: NDArray,
    *,
    width: int,
    n_observations: int,
    term_name: str,
) -> NDArray[np.float64]:
    identity = np.eye(width, dtype=np.float64)
    return np.column_stack(
        tuple(
            _as_contribution(
                _score_feature(spec, values, identity[:, index]),
                n_observations=n_observations,
                term_name=term_name,
            )
            for index in range(width)
        )
    )


def _group_term_constants(
    predictors: Sequence[CompiledPredictor],
) -> dict[tuple[str, str], list[NDArray[np.float64]]]:
    """Each folding sz term's ``group_level_values`` per coefficient of its group's term.

    They depend on the terms and their levels, not on the rows, so they are read once per call
    on the caller's thread, never on a pool's helper. Keyed by ``(predictor, term)``.
    """
    found: dict[tuple[str, str], list[NDArray[np.float64]]] = {}
    for predictor in predictors:
        for name in predictor.compiled.interaction_order:
            interaction = predictor.compiled.interaction_specs[name]
            if _folds_group_term(predictor, interaction):
                indices = _term_indices(predictor.compiled.groups, interaction.group)
                identity = np.eye(len(indices), dtype=np.float64)
                found[(predictor.name, name)] = [
                    group_level_values(predictor, interaction, identity[:, column])
                    for column in range(len(indices))
                ]
    return found


def _add_group_term_columns(
    matrix: NDArray[np.float64],
    predictor: CompiledPredictor,
    interaction: Any,
    constants: Sequence[NDArray[np.float64]],
    left: NDArray,
    right: NDArray,
    *,
    width: int,
    place: NDArray[np.intp],
) -> None:
    """Add an sz term's dependence on a redundant group term's coefficients to that term's columns.

    The rule reads the group term's per-level values into each level's line
    (``constants``, ``_group_term_constants``), so the sz contribution is linear in the group
    term's coefficients too: one column of it per coefficient, at zero sz
    coefficients, added onto the group term's own design. ``place`` is each term column's in
    ``matrix``.
    """
    group_indices = place[_term_indices(predictor.compiled.groups, interaction.group)]
    zeros = np.zeros(width, dtype=np.float64)
    for index, values in zip(group_indices, constants, strict=True):
        matrix[:, index] += _score_interaction(
            interaction, left, right, zeros, level_constants=values
        )


def _assign_term(
    matrix: NDArray[np.float64],
    assigned: NDArray[np.bool_],
    indices: NDArray[np.intp],
    values: NDArray[np.float64],
    *,
    term_name: str,
) -> None:
    if values.shape != (len(matrix), len(indices)):
        raise ValueError(f"prediction design for {term_name!r} has an invalid shape")
    if np.any(assigned[indices]):
        duplicates = indices[assigned[indices]].tolist()
        raise RuntimeError(
            f"prediction plan assigned local coefficient columns more than once: {duplicates}"
        )
    if np.all(np.diff(indices) == 1):
        matrix[:, indices[0] : indices[-1] + 1] = values
    else:
        matrix[:, indices] = values
    assigned[indices] = True


def _required_columns(predictors: Sequence[CompiledPredictor]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            name
            for predictor in predictors
            for name in (
                *predictor.compiled.feature_order,
                *(
                    parent
                    for interaction_name in predictor.compiled.interaction_order
                    for parent in predictor.compiled.interaction_specs[
                        interaction_name
                    ].parent_names
                ),
            )
        )
    )


#: Rows of design built at a time when a frame is streamed: 8192 rows of 204 columns are 13 MB.
DESIGN_BLOCK_ROWS = 8192

#: Rows from which a block that is not pooled holds BLAS at one thread. From there its ``x V``
#: product is large enough for BLAS to start its threads and too small to gain from them; below it
#: BLAS runs the product on one thread anyway, and a quote does not pay for the scope.
BLAS_ONE_THREAD_ROWS = 64

#: Levels from which a term's columns are read by each row's level: a product with a thousand draws
#: takes a narrower term's in full as quickly.
CODED_LEVELS = 64

#: Terms whose ``score`` is ``transform(...) @ beta`` row for row, so one ``transform`` gives every
#: design column at once. Any other term (a custom spec) is read column by column through ``score``,
#: which is exact for any term linear in its coefficients.
_TRANSFORM_TERMS = (
    PSpline,
    BSplineSmooth,
    NaturalSpline,
    CubicRegressionSpline,
    CardinalCRSpline,
    Categorical,
    RandomEffect,
    Numeric,
    Polynomial,
    Piecewise,
    OrderedCategorical,
)


#: Terms whose rows depend on their own covariate values alone: a row range of such a term is scored
#: apart from the rest, on any thread, and raises or warns of nothing a whole-frame call would not.
#: Label terms (a ``Categorical``, a random effect, an ordered or factor-smooth term) are not
#: among them: they check levels against the fitted universe and warn once for the frame.
ROW_INDEPENDENT_TERMS = (
    PSpline,
    BSplineSmooth,
    NaturalSpline,
    CubicRegressionSpline,
    CardinalCRSpline,
    Numeric,
    Polynomial,
    Piecewise,
    TensorInteraction,
    SplineNumeric,
    NumericInteraction,
    PolynomialInteraction,
)


def check_numbers(
    frame: EagerFrame, predictors: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]]
) -> None:
    """Raise ``ValueError`` if any column read as numeric by a built-in term has non-finite values.

    Uses ``SuperGLM``'s column validator (``validate_x_columns``) so the error
    names the offending column before a spline or curve could clamp an infinite
    value to its boundary. ``predictors`` yields ``(features, interactions)``
    pairs; label-based terms and user-defined term classes validate their own
    columns. ``NaN`` passes when the column's first reader opts in; any other
    reader that does not opts out when scored.
    """
    terms: dict[str, Any] = {}
    for features, interactions in predictors:
        read = [(name, s) for name, s in features.items() if type(s) in ROW_INDEPENDENT_TERMS]
        read += [
            (spec.variable, spec)
            for spec in interactions.values()
            if type(spec) is FactorSmooth
            and not isinstance(features.get(spec.variable), OrderedCategorical)
        ]
        for name, spec in read:
            terms.setdefault(name, spec)
    for name, spec in terms.items():
        if name in frame._finite_columns:
            continue
        values = frame.column_array(name)
        if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            # Lazy import so scoring numeric-dtype finite rows does not import ``superglm.model``.
            from superglm.model.input_validation import validate_x_columns

            validate_x_columns(frame, [name], terms={name: spec}, numbers=True)
        frame._finite_columns.add(name)


def require_columns(frame: EagerFrame, predictors: Sequence[CompiledPredictor]) -> tuple[str, ...]:
    """Return required column names after checking that none is missing and numeric columns are finite."""
    names = _required_columns(predictors)
    frame.require_columns(names)
    with naming_blanks(frame, designs_of(predictors)):
        check_numbers(frame, ((p.compiled.specs, p.compiled.interaction_specs) for p in predictors))
    return names


def _label_column(spec: Any, column: NDArray) -> NDArray[np.intp]:
    """The design column of each row's level (``-1`` for none), after the spec's own checks."""
    if type(spec) is Categorical:
        resolved = spec._resolve_predict_labels(column)
        codes = spec._predict_codes(resolved)
        positions = {level: position for position, level in enumerate(spec._non_base)}
        lookup = np.fromiter(
            (positions.get(level, -1) for level in (*spec._levels, None)),
            dtype=np.intp,
            count=len(spec._levels) + 1,
        )
        return lookup[np.where(codes >= 0, codes, len(spec._levels))]
    return spec._prediction_codes(column)


def label_columns(
    frame: EagerFrame, predictors: Sequence[CompiledPredictor], *, quiet: bool = False
) -> dict[tuple[str, str], NDArray[np.intp]]:
    """Each ``Categorical`` and ``RandomEffect`` term's level column per row, coded once for the frame.

    Comparing and looking up object labels holds the GIL, and a block that did it for every
    term, ``c1`` once for each predictor that carries it, kept the pool's threads in single
    file. The column is read through the spec's own checks, so it raises and warns as a
    whole-frame ``score`` does (``quiet`` drops the unseen-level warning, for a caller whose
    whole-frame prediction gives it); the rows of a block are then a slice of it. Keyed by
    ``(predictor, term)``; a grouped categorical term is coded by its groups and includes
    its grouping map in the cache key. The frame keeps what it coded: a second call over it, the
    standard errors after the point predictions, reads the columns back, and a quiet entry
    never stands in for a call that is to warn. The key holds each level's type beside its value:
    ``False == 0``, yet pandas matches a bool only against bool levels, so equal universes of
    different types code a column differently. The key also records whether the
    term opts in to blanks so a non-opting term still refuses them.
    """
    found: dict[tuple[str, str], NDArray[np.intp]] = {}
    memo = frame._label_columns
    for predictor in predictors:
        for name in predictor.compiled.feature_order:
            spec = predictor.compiled.specs[name]
            if type(spec) is Categorical and not reads_average(spec):
                grouping = spec._grouping
                key: tuple = (
                    name,
                    "label",
                    spec.unseen,
                    tuple(spec._levels),
                    tuple(map(type, spec._levels)),
                    tuple(spec._non_base),
                    takes_blanks(spec),
                    None if grouping is None else tuple(grouping.original_to_group.items()),
                )
            elif type(spec) is RandomEffect:
                key = (
                    name,
                    "random effect",
                    spec.unseen,
                    tuple(spec._levels),
                    tuple(map(type, spec._levels)),
                )
            else:
                continue
            entry = memo.get(key)
            if entry is None or (entry[1] and not quiet):
                with unseen_routing_quiet() if quiet else nullcontext():
                    memo[key] = (_label_column(spec, frame.column_array(name)), quiet)
            found[(predictor.name, name)] = memo[key][0]
    return found


def _term_rows(values: Any, *, n_observations: int, width: int, term_name: str) -> NDArray:
    block = values.toarray() if sp.issparse(values) else np.asarray(values, dtype=np.float64)
    if block.shape != (n_observations, width):
        raise ValueError(f"prediction design for {term_name!r} has an invalid shape")
    if not np.all(np.isfinite(block)):
        raise ValueError(f"prediction contribution for {term_name!r} is invalid")
    return block


def _feature_rows(spec: Any, values: NDArray, *, width: int, term_name: str) -> NDArray:
    if type(spec) in _TRANSFORM_TERMS:
        return _term_rows(
            spec.transform(values), n_observations=len(values), width=width, term_name=term_name
        )
    return _feature_design(
        spec, values, width=width, n_observations=len(values), term_name=term_name
    )


def _coded_terms(
    predictor: CompiledPredictor,
    labels: Mapping[tuple[str, str], NDArray],
    folded: Mapping[tuple[str, str], Sequence[NDArray[np.float64]]],
) -> list[Any]:
    """The terms a ``DesignRows`` reads by each row's level: those of ``CODED_LEVELS`` or more.

    Excludes group terms folded into an ``sz`` smooth; categorical interactions are coded by cell.
    """
    taken = {
        predictor.compiled.interaction_specs[name].group
        for parameter, name in folded
        if parameter == predictor.name
    }
    compiled = predictor.compiled
    coded = [
        name
        for name in compiled.feature_order
        if (predictor.name, name) in labels and name not in taken
    ]
    coded += [
        name
        for name in compiled.interaction_order
        if isinstance(compiled.interaction_specs[name], CategoricalInteraction)
    ]
    return [name for name in coded if len(_term_indices(compiled.groups, name)) >= CODED_LEVELS]


def _interaction_rows(
    predictor: CompiledPredictor, name: str, left: NDArray, right: NDArray
) -> NDArray:
    """Return interaction ``name``'s design block for parent arrays ``left`` and ``right``.

    Columns span all groups of the interaction side by side. ``left`` and ``right``
    must already be converted via ``interaction_parent_columns``; wrong shapes or
    non-finite values raise ``ValueError``.
    """
    interaction = predictor.compiled.interaction_specs[name]
    curves = isinstance(interaction, FactorSmooth)
    read = interaction.prediction_rows if curves else interaction.transform
    width = len(_term_indices(predictor.compiled.groups, name))
    return _term_rows(read(left, right), n_observations=len(left), width=width, term_name=name)


def _predictor_rows(
    predictor: CompiledPredictor,
    state: Any,
    columns: Mapping[Any, NDArray],
    labels: Mapping[tuple[str, str], NDArray],
    folded: Mapping[tuple[str, str], Sequence[NDArray[np.float64]]],
    rows: slice,
) -> DesignRows:
    """One predictor's local design for the frame rows ``rows``.

    ``columns`` holds each covariate's column by its name, whatever the name is, and ``labels``
    the level columns of ``label_columns`` by ``(predictor, term)``: two mappings, because a
    tuple-valued column name could equal a ``(predictor, term)`` key. ``folded`` is
    ``_group_term_constants``: a term it adds to has columns that are not its levels alone."""
    n_rows = rows.stop - rows.start
    width = state.coefficient_slice.stop - state.coefficient_slice.start
    intercept_width = int(state.intercept_index is not None)
    if predictor.intercept != bool(intercept_width):
        raise ValueError("compiled predictor and layout intercept state disagree")
    coded = _coded_terms(predictor, labels, folded)
    dense = np.ones(width, dtype=np.bool_)
    for name in coded:
        dense[_term_indices(predictor.compiled.groups, name) + intercept_width] = False
    # ``matrix`` holds the dense columns alone: ``place`` is where it holds a term's own.
    place = (np.cumsum(dense) - 1)[intercept_width:]
    matrix = np.zeros((n_rows, np.count_nonzero(dense)), dtype=np.float64)
    assigned = np.zeros(matrix.shape[1], dtype=np.bool_)
    if intercept_width:
        matrix[:, 0] = 1.0
        assigned[0] = True

    levels = []
    for name in predictor.compiled.feature_order:
        slope_indices = _term_indices(predictor.compiled.groups, name)
        hot = labels.get((predictor.name, name))
        if hot is not None:
            hot = hot[rows]
            if name in coded:
                own = np.append(slope_indices + intercept_width, -1)  # the last is no level's
                levels.append(own[hot])
                continue
            values = np.zeros((n_rows, len(slope_indices)), dtype=np.float64)
            present = np.flatnonzero(hot >= 0)
            values[present, hot[present]] = 1.0
        else:
            values = _feature_rows(
                predictor.compiled.specs[name],
                columns[name][rows],
                width=len(slope_indices),
                term_name=name,
            )
        _assign_term(matrix, assigned, place[slope_indices], values, term_name=name)

    for name in predictor.compiled.interaction_order:
        interaction = predictor.compiled.interaction_specs[name]
        slope_indices = _term_indices(predictor.compiled.groups, name)
        left_name, right_name = interaction.parent_names
        left, right = interaction_parent_columns(
            predictor, interaction, columns[left_name][rows], columns[right_name][rows]
        )
        if name in coded:
            own = np.append(slope_indices + intercept_width, -1)  # the last is no cell's
            levels.append(own[interaction.prediction_cells(left, right)])
            continue
        values = _interaction_rows(predictor, name, left, right)
        _assign_term(matrix, assigned, place[slope_indices], values, term_name=name)
        constants = folded.get((predictor.name, name))
        if constants is not None:
            _add_group_term_columns(
                matrix,
                predictor,
                interaction,
                constants,
                left,
                right,
                width=len(slope_indices),
                place=place,
            )

    if not np.all(assigned):
        missing = np.flatnonzero(dense)[~assigned].tolist()
        raise RuntimeError(f"prediction plan did not assign local coefficient columns {missing}")
    return DesignRows(matrix, np.flatnonzero(dense), tuple(levels), width)


def _validated_predictors(
    compiled_predictors: Sequence[CompiledPredictor], layout: StackedLayout
) -> tuple[CompiledPredictor, ...]:
    if not isinstance(layout, StackedLayout):
        raise TypeError("layout must be a StackedLayout")
    predictors = tuple(compiled_predictors)
    if not predictors or not all(
        isinstance(predictor, CompiledPredictor) for predictor in predictors
    ):
        raise TypeError("compiled_predictors must contain CompiledPredictor values")
    predictor_names = tuple(predictor.name for predictor in predictors)
    layout_names = tuple(state.name for state in layout.predictors)
    if predictor_names != layout_names:
        raise ValueError("compiled predictors must follow layout parameter order")
    for parameter_index, predictor in enumerate(predictors):
        if predictor.parameter_index != parameter_index:
            raise ValueError("compiled predictors must follow family parameter order")
    return predictors


@dataclass(frozen=True)
class DesignReader:
    """Reusable slice reader for one frame's local predictor designs (columns and labels extracted once)."""

    predictors: tuple[Any, ...]
    states: tuple[Any, ...]
    columns: Mapping[Any, NDArray]
    labels: Mapping[tuple[str, str], NDArray]
    folded: Mapping[tuple[str, str], Sequence[NDArray[np.float64]]]
    frame: EagerFrame  # Retained only to report blank column names on validation errors.
    n_rows: int

    def __call__(self, rows: slice) -> dict[str, DesignRows]:
        with naming_blanks(self.frame, designs_of(self.predictors)):
            return {
                state.name: _predictor_rows(
                    predictor, state, self.columns, self.labels, self.folded, rows
                )
                for predictor, state in zip(self.predictors, self.states, strict=True)
            }

    def of(self, names: Collection[str]) -> DesignReader:
        """Return a reader restricted to the predictors in ``names``."""
        own = [state.name in names for state in self.states]
        return replace(
            self,
            predictors=tuple(compress(self.predictors, own)),
            states=tuple(compress(self.states, own)),
        )

    @property
    def widest(self) -> int:
        """The widest dense part: its terms' columns that are not read by their levels."""
        return max(
            (
                state.coefficient_slice.stop
                - state.coefficient_slice.start
                - sum(
                    len(_term_indices(predictor.compiled.groups, name))
                    for name in _coded_terms(predictor, self.labels, self.folded)
                )
                for predictor, state in zip(self.predictors, self.states, strict=True)
            ),
            default=0,
        )


def read_design(
    X: FrameLike | EagerFrame, predictors: Sequence[Any], states: Sequence[Any]
) -> DesignReader:
    """Build a ``DesignReader`` for ``X`` without emitting unseen-level warnings.

    Reads ``name``, ``compiled``, and ``intercept`` from each predictor, and ``name``,
    ``coefficient_slice``, and ``intercept_index`` from each state.
    """
    frame = as_eager_frame(X)
    names = require_columns(frame, predictors)
    with naming_blanks(frame, designs_of(predictors)):
        labels = label_columns(frame, predictors, quiet=True)
    return DesignReader(
        predictors=tuple(predictors),
        states=tuple(states),
        columns={name: frame.column_array(name) for name in names},
        labels=labels,
        folded=_group_term_constants(predictors),
        frame=frame,
        n_rows=len(frame),
    )


@dataclass(frozen=True)
class InteractionReader:
    """Slice reader for ``map_blocks`` building only the interactions in ``names`` for one predictor.

    Calling the reader with a row slice returns ``{group_name: array}`` for every group
    belonging to those interactions (a multi-group interaction such as a curve by level
    contributes one entry per group). Intercepts, main effects, offsets and other
    interactions are not built.
    """

    frame: EagerFrame
    predictor: CompiledPredictor
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in require_columns(self.frame, (self.predictor,)):
            # Extract and cache columns once on the calling thread so worker threads only slice.
            self.frame.column_array(name)

    def __call__(self, rows: slice) -> dict[str, NDArray]:
        found, compiled = {}, self.predictor.compiled
        with naming_blanks(self.frame, designs_of((self.predictor,))):
            for name in self.names:
                interaction = compiled.interaction_specs[name]
                parents = (self.frame.column_array(p)[rows] for p in interaction.parent_names)
                sides = interaction_parent_columns(self.predictor, interaction, *parents)
                values = _interaction_rows(self.predictor, name, *sides)
                first = _term_indices(compiled.groups, name)[0]
                for group in compiled.groups:
                    if group.feature_name == name:
                        found[group.name] = values[:, group.start - first : group.end - first]
        return found

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    @property
    def widest(self) -> int:
        groups = self.predictor.compiled.groups
        return sum(len(_term_indices(groups, name)) for name in self.names)


def map_design_blocks(
    X: FrameLike | EagerFrame,
    compiled_predictors: Sequence[CompiledPredictor],
    layout: StackedLayout,
    fn: Any,
    **blocks: Any,
) -> list:
    """Run ``map_blocks`` over a fitted ``SuperLSS``'s local designs for ``X``."""
    predictors = _validated_predictors(compiled_predictors, layout)
    return map_blocks(read_design(X, predictors, layout.predictors), fn, **blocks)


def map_blocks(
    read: DesignReader | InteractionReader,
    fn: Callable[[slice, Any], Any],
    *,
    start: int = 0,
    stop: int | None = None,
    block_rows: int | None = None,
    blas_one_thread: bool = False,
) -> list:
    """Apply ``fn(rows, block)`` over row blocks of ``read`` in row order and return the list of results.

    ``block`` depends on the reader: a ``DesignReader`` yields ``{predictor: DesignRows}``
    while an ``InteractionReader`` yields ``{group: array}``.

    The blocks do not depend on the worker count, so the list is the same at any ``n_jobs``.
    More than one block runs on ``superglm``'s own pool (``_parallel.pooled_for``, BLAS held at
    one thread, the calling thread working beside its helpers); one block, which is every
    quote-sized frame, runs inline and starts nothing. A frame holds one block's design, and
    what ``fn`` makes of it, per worker, the workers capped by ``max_memory``, never a matrix
    with a row per observation. ``fn`` reads its block and returns what it keeps. A block does
    not give the unseen-level warning, because it counts only its own rows (the caller's
    whole-frame prediction says it once); that is a context variable set here, so concurrent
    calls share no warning state. ``blas_one_thread`` holds BLAS at one thread for a single
    block of ``BLAS_ONE_THREAD_ROWS`` rows or more: for a caller whose ``fn`` takes products
    too small for the threads BLAS starts, as the standard errors' ``x V``.
    """
    first, last = int(start), read.n_rows if stop is None else int(stop)
    if not 0 <= first <= last <= read.n_rows:
        raise ValueError("start and stop must select rows of X")
    step = DESIGN_BLOCK_ROWS if block_rows is None else int(block_rows)
    if step < 1:
        raise ValueError("block_rows must be a positive number of rows")
    spans = [slice(lo, min(lo + step, last)) for lo in range(first, last, step)]

    def run(rows: slice) -> Any:
        return fn(rows, read(rows))

    with unseen_routing_quiet():
        if len(spans) <= 1:
            from superglm._blas_threads import pooled_blas_threads

            hold = blas_one_thread and last - first >= BLAS_ONE_THREAD_ROWS
            with pooled_blas_threads() if hold else nullcontext():
                return [run(rows) for rows in spans]
        from superglm._parallel import pooled_for

        # a block's design, its product with a covariance block and a copy, 8 bytes each
        return pooled_for(run, spans, step * read.widest * 8 * 3)


def build_predictor_design(
    X: FrameLike | EagerFrame, predictor: CompiledPredictor, state: Any
) -> DesignRows:
    """One predictor's local design, reading each column only as its own terms read it.

    A column one parameter reads as a number and another as levels is read here only as
    ``predictor`` reads it, so sweeping it through one term never hands the other a value.
    """
    frame = as_eager_frame(X)
    predictors = (predictor,)
    names = require_columns(frame, predictors)
    if not len(frame):
        width = state.coefficient_slice.stop - state.coefficient_slice.start
        return DesignRows(np.zeros((0, width)), np.arange(width), (), width)
    columns: dict[Any, NDArray] = {name: frame.column_array(name) for name in names}
    return _predictor_rows(
        predictor,
        state,
        columns,
        label_columns(frame, predictors),
        _group_term_constants(predictors),
        slice(0, len(frame)),
    )


def build_feature_rows(
    predictor: CompiledPredictor, state: Any, name: str, values: NDArray
) -> NDArray[np.float64]:
    """``predictor``'s local design at ``values`` of main effect ``name``'s column, zero elsewhere.

    A main effect ``predictor`` does not read with levels reads its own column alone, so
    its columns here are the ones :func:`build_predictor_design` gives at those values.
    """
    width = state.coefficient_slice.stop - state.coefficient_slice.start
    matrix = np.zeros((len(values), width), dtype=np.float64)
    indices = _term_indices(predictor.compiled.groups, name) + int(
        state.intercept_index is not None
    )
    matrix[:, indices] = _feature_rows(
        predictor.compiled.specs[name], values, width=len(indices), term_name=name
    )
    return matrix


def build_joint_prediction_design(
    X: FrameLike | EagerFrame,
    compiled_predictors: Sequence[CompiledPredictor],
    layout: StackedLayout,
) -> JointPredictionDesign:
    """Reconstruct local fitted coefficient designs without mutating term state.

    The whole frame as one matrix per predictor; ``map_design_blocks`` streams large frames.
    """
    predictors = _validated_predictors(compiled_predictors, layout)
    frame = as_eager_frame(X)
    names = require_columns(frame, predictors)
    columns: dict[Any, NDArray] = {name: frame.column_array(name) for name in names}
    labels = label_columns(frame, predictors)
    folded = _group_term_constants(predictors)
    rows = slice(0, len(frame))
    local = {
        state.name: np.asarray(_predictor_rows(predictor, state, columns, labels, folded, rows))
        if len(frame)
        else np.zeros((0, state.coefficient_slice.stop - state.coefficient_slice.start))
        for predictor, state in zip(predictors, layout.predictors, strict=True)
    }
    return JointPredictionDesign(
        parameter_names=tuple(state.name for state in layout.predictors), local=local
    )
