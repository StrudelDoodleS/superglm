"""Internal predictor configuration and family-ordered compilation."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm._predictor_compiler import CompiledPredictorDesign, compile_predictor_design
from superglm._row_arrays import row_array
from superglm._warn import FeatureBuildError
from superglm.diagnostics.separation import LevelClaims
from superglm.distributional.family import ParameterSpec
from superglm.distributional.offsets import normalize_offset, shape_fit_offsets, sum_offset_sources
from superglm.distributional.weights import ResolvedLikelihoodWeights
from superglm.features._spline_config import clear_shape_rules, set_shape_rules
from superglm.features.constraint import ConstraintRules, RuledTerm, rules_of
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.missing import BLOCK, number_readers, numbers_of
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.piecewise import Piecewise
from superglm.features.random_effect import validate_declared_nesting
from superglm.features.spline import _SplineBase
from superglm.group_matrix import (
    CrossMatrixExecutionPlan,
    DenseGroupMatrix,
    DesignMatrix,
    DiscretizedSSPGroupMatrix,
    SparseSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm.links import Link, _is_shifted_log_link, is_multiplicative, resolve_link
from superglm.offset_input import predictor_offset_features
from superglm.reml.penalty_algebra import build_penalty_components
from superglm.terms import check_column_label, check_column_texts
from superglm.types import FeatureSpec, PenaltyComponent


class ShapeConstraintIgnoredWarning(UserWarning):
    """A feature asked for a fit-time shape constraint the fit cannot apply.

    SuperLSS warns when a term states no constraint rows for the rule, when a
    cap or a step limit sits on a link that does not multiply, or when the rule
    cannot be applied as written; ``SuperGLM.fit_path`` warns because it takes
    no constraint rows. Each fits the term unconstrained, for the rules it
    cannot apply, and says so.
    """


def _constrained_features(predictor: Predictor) -> list[tuple[str, str, str]]:
    """``(feature, rules, mode)`` for every feature spec carrying shape rules, as written."""
    found: list[tuple[str, str, str]] = []
    for name, spec in predictor.features.items():
        rules = rules_of(spec)
        if rules:
            found.append((name, rules.describe(), rules.rules[0].mode))
    return found


def _without_rules(predictor: Predictor, drop: Callable[[str, str], bool]) -> Predictor:
    """``predictor`` with the shape rules of every feature ``drop(name, mode)`` picks removed.

    Rules come off copies of the features, as if built without ``constraint``. A flat
    stretch is absorbed into the basis at every spline build, so a feature must be built
    without its rules to be fitted without them.
    """
    modes = {name: mode for name, _, mode in _constrained_features(predictor)}
    if not any(drop(name, mode) for name, mode in modes.items()):
        return predictor
    features = {}
    for name, spec in predictor.features.items():
        if name in modes and drop(name, modes[name]):
            spec = copy.deepcopy(spec)
            if isinstance(spec, OrderedCategorical):
                bases = (spec._spline_obj, spec._spline)
            else:
                bases = (spec,)
            for basis in bases:
                if isinstance(basis, _SplineBase):
                    clear_shape_rules(basis)
                elif isinstance(basis, RuledTerm):
                    basis._constraint_rules = ConstraintRules(())
        features[name] = spec
    return replace(predictor, features=features)


# Rules that bound a printed relativity: the multiplier a term gives only on a link whose inverse
# is ``c + exp(eta)``.
_RELATIVITY_RULES = ("cap", "max_step", "anchor")


def _relativity_rules_on_log_links_only(
    predictor: Predictor, parameter: ParameterSpec | None, must_hold: bool = False
) -> Predictor:
    """``predictor`` without the caps and step limits it cannot hold on its link, said once each.

    On another link a term adds to the parameter instead of multiplying it, so a cap's bounds
    would bind a sum read as if it were a product; the feature keeps its other rules. With
    ``must_hold`` it is refused. So is an anchor always, whose value is what the fit is for.
    """
    if parameter is None or _is_shifted_log_link(resolve_predictor_link(parameter, predictor)):
        return predictor
    for name, ispec in predictor.interaction_specs.items():
        if any(rule.kind in _RELATIVITY_RULES for rule in rules_of(ispec)):
            raise ValueError(
                f"Interaction {name!r}: {rules_of(ispec).describe()} bounds a relativity, which "
                f"needs a log link. Drop the rule, or give {predictor.name} a log link"
            )
    features = {}
    for name, spec in predictor.features.items():
        rules = rules_of(spec)
        dropped = tuple(r for r in rules if r.mode == "fit" and r.kind in _RELATIVITY_RULES)
        anchored = any(r.kind == "anchor" for r in dropped)
        if rules.against or (dropped and must_hold) or anchored:
            target = "anchor" if anchored else "cap"
            raise ValueError(
                f"Feature {name!r}: {rules.describe()} bounds a relativity, which needs a log "
                f"link. Drop the {target}, or give {predictor.name} a log link"
            )
        if dropped:
            kept = ConstraintRules(tuple(r for r in rules if r not in dropped))
            # A term's rules reach together, so the dropped rule's interactions lose it too.
            if not rules.reaches_interactions:
                left = "the term keeps its other rules"
            elif kept.rules:
                left = (
                    "it is held neither on the term nor on its interactions, and the term's "
                    "other rules still reach them"
                )
            else:
                left = (
                    "it is held neither on the term nor on its interactions, which are fitted "
                    "as if it were not written"
                )
            warnings.warn(
                f"SuperLSS ignores {ConstraintRules(dropped).describe()} on "
                f"{predictor.name}:{name}: a cap or a step limit bounds a relativity, which a term "
                f"on this link adds to rather than multiplies; {left}",
                ShapeConstraintIgnoredWarning,
                stacklevel=4,
            )
            spec = copy.deepcopy(spec)
            bases = (
                (spec._spline_obj, spec._spline)
                if isinstance(spec, OrderedCategorical)
                else (spec,)
            )
            for basis in bases:
                if isinstance(basis, _SplineBase):
                    set_shape_rules(basis, kept if kept.rules else None)
                elif isinstance(basis, RuledTerm):
                    basis._constraint_rules = kept
        features[name] = spec
    return replace(predictor, features=features)


def _without_postfit_rules(predictor: Predictor) -> Predictor:
    """``predictor`` without its ``Constraint.postfit`` rules, which repair the fit afterwards.

    ``Constraint.fit`` rules stay: the compiled design carries their rows
    (``GroupSlice.constraints``, ``solver/shape.py``). The templates keep the post-fit
    rules, which ``shape_repair.postfit_terms`` reads.
    """
    return _without_rules(predictor, lambda _, mode: mode != "fit")


def _warn_unapplied_fit_rules(
    predictor: Predictor, compiled: CompiledPredictorDesign, *, stacklevel: int
) -> None:
    """Warn for each ``Constraint.fit`` feature whose basis stated no row and held no rule itself.

    A rule reaches the fit as rows on its group (``GroupSlice.constraints``), or, for a
    flat stretch, inside the basis. A feature with neither is fitted unconstrained.
    """
    with_rows = {
        group.feature_name
        for group in compiled.groups
        if group.constraints is not None or group.monotone_engine == "qp"
    }
    for feature, rules, mode in _constrained_features(predictor):
        spec_rules = rules_of(predictor.features[feature])
        if mode != "fit" or feature in with_rows:
            continue
        if all(rule.kind == "flat" for rule in spec_rules):
            continue
        warnings.warn(
            f"SuperLSS ignores shape constraints: {predictor.name}:{feature} asked for "
            f"{rules} (fit), but this kind of term states no rows for it, so the smooth is "
            "fitted unconstrained",
            ShapeConstraintIgnoredWarning,
            stacklevel=stacklevel,
        )


@dataclass(frozen=True)
class Predictor:
    """Immutable configuration for one distribution parameter's linear predictor.

    Normally built via family helpers (such as ``family.location(...)``) or
    :func:`~superglm.bind_predictor`. Feature specifications are deep-copied
    before fitting so caller-owned specs are not mutated.

    ``offset`` normalises to a tuple of column names and read-only row arrays
    (indexed Series retain their labels), applied as fixed link-scale additions
    with coefficient one.
    """

    name: str
    features: Mapping[str, FeatureSpec]
    link: str | Link | None = None
    intercept: bool = True
    interactions: tuple[tuple[str, str], ...] = ()
    interaction_specs: Mapping[str, Any] = field(default_factory=dict)
    interaction_order: tuple[str, ...] = ()
    offset: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("predictor name must be a non-empty string")
        if not isinstance(self.features, Mapping):
            raise TypeError("features must be a mapping")
        sources = normalize_offset(self.offset)
        owned_features = predictor_offset_features(
            self.name, dict(self.features), sources, self.interactions, self.interaction_specs
        )
        for name, feature in owned_features.items():
            # Any column label SuperGLM's features= takes; results name the
            # term by its text, as in "location:0#wiggle".
            check_column_label(name)
            if not isinstance(feature, FeatureSpec):
                raise TypeError(f"feature {name!r} does not implement FeatureSpec")

        check_column_texts(owned_features)

        interactions: list[tuple[str, str]] = []
        for pair in self.interactions:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(
                    "each interaction must be a two-name tuple; pass an interaction "
                    "specification in interaction_specs=, as in {'x:z': TensorInteraction('x', 'z')}"
                )
            left, right = pair
            check_column_label(left)
            check_column_label(right)
            missing = [name for name in pair if name not in owned_features]
            if missing:
                raise ValueError(f"interaction references unknown features: {missing}")
            interactions.append((left, right))

        if not isinstance(self.interaction_specs, Mapping):
            raise TypeError("interaction_specs must be a mapping")
        owned_interaction_specs = dict(self.interaction_specs)
        for interaction_name, interaction in owned_interaction_specs.items():
            if not isinstance(interaction_name, str) or not interaction_name:
                raise ValueError("interaction spec names must be non-empty strings")
            parents = getattr(interaction, "parent_names", None)
            if not isinstance(parents, tuple) or len(parents) != 2:
                raise TypeError("interaction specs must expose two parent_names")
            for parent in parents:
                check_column_label(parent)
            if isinstance(interaction, FactorSmooth):
                # It reads its variable and group columns itself, as in
                # SuperGLM, so neither needs a feature. An sz term still needs a
                # term on its variable, which carries the population curve.
                if interaction.basis == "sz" and interaction.variable not in owned_features:
                    raise ValueError(
                        f"FactorSmooth {interaction.name!r} with basis='sz' needs a term on "
                        f"{interaction.variable!r} for the population curve its deviations "
                        f"sum around; add s({interaction.variable!r})"
                    )
                continue
            missing = [parent for parent in parents if parent not in owned_features]
            if missing:
                raise ValueError(f"interaction spec references unknown features: {missing}")
        interaction_order = (
            tuple(owned_interaction_specs)
            if not self.interaction_order
            else tuple(self.interaction_order)
        )
        if len(set(interaction_order)) != len(interaction_order) or set(interaction_order) != set(
            owned_interaction_specs
        ):
            raise ValueError(
                "interaction_order must name every configured interaction exactly once"
            )

        if self.link is not None and not isinstance(self.link, str | Link):
            raise TypeError("link must be a link name, Link, or None")
        if not isinstance(self.intercept, bool):
            raise TypeError("intercept must be bool")

        object.__setattr__(self, "features", MappingProxyType(owned_features))
        object.__setattr__(self, "interactions", tuple(interactions))
        object.__setattr__(
            self,
            "interaction_specs",
            MappingProxyType(owned_interaction_specs),
        )
        object.__setattr__(self, "interaction_order", interaction_order)
        object.__setattr__(self, "offset", sources)

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        object.__setattr__(self, "offset", normalize_offset(state.get("offset")))


@dataclass(frozen=True)
class PredictorExecutionPlan:
    """Grouped coefficient-space products for one predictor design.

    The intercept is implicit: no observation-by-coefficient augmented matrix
    is constructed. Slope products remain delegated to the design's cached
    matrix execution plan and rectangular cross-plan.
    """

    design: DesignMatrix
    intercept: bool

    def __post_init__(self) -> None:
        if not isinstance(self.design, DesignMatrix):
            raise TypeError("design must be a DesignMatrix")
        if not isinstance(self.intercept, bool):
            raise TypeError("intercept must be bool")

    @property
    def width(self) -> int:
        return self.design.p + int(self.intercept)

    def _validated_vector(self, values: NDArray, *, label: str) -> NDArray[np.float64]:
        try:
            vector = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a finite vector matching the design rows") from exc
        if vector.shape != (self.design.n,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{label} must be a finite vector matching the design rows")
        return vector

    def score(self, values: NDArray) -> NDArray[np.float64]:
        """Return the implicit-intercept transpose product for one score channel."""
        vector = self._validated_vector(values, label="score channel")
        result = np.empty(self.width, dtype=np.float64)
        slope_start = int(self.intercept)
        if self.intercept:
            result[0] = np.sum(vector, dtype=np.float64)
        if self.design.p:
            result[slope_start:] = self.design.rmatvec(vector)
        return result

    def diagonal_moment(
        self,
        weights: NDArray,
        *,
        _factors=None,
    ) -> NDArray[np.float64]:
        """Return one symmetric ``X.T @ diag(weights) @ X`` predictor block.

        ``_factors`` are the assembly's shared products (``MatrixExecutionPlan.moments``).
        """
        moments = self.design.execution_plan.moments(
            weights,
            include_xtw=self.intercept,
            signed=True,
            _factors=_factors,
            row_visits=True,
        )
        return self._diagonal_block(weights, moments.gram, moments.xtw)

    def diagonal_tasks(self, weights: NDArray, *, channel: int):
        """``(tasks, finish)``: :meth:`diagonal_moment`'s block tasks, then ``finish()`` its block.

        ``weights`` must be a finite row vector. The tasks run on the caller's
        queue, whose cache keys pass tables by ``(channel, left, right)``.
        """
        gram, xtw, tasks = self.design.execution_plan.signed_moment_tasks(
            weights, include_xtw=self.intercept, channel=channel
        )
        return tasks, lambda: self._diagonal_block(weights, gram, xtw)

    def _diagonal_block(self, weights, gram, xtw) -> NDArray[np.float64]:
        slope_start = int(self.intercept)
        result = np.zeros((self.width, self.width), dtype=np.float64)
        if self.intercept:
            weight_values = self._validated_vector(weights, label="curvature channel")
            result[0, 0] = np.sum(weight_values, dtype=np.float64)
            assert xtw is not None
            result[0, 1:] = xtw
            result[1:, 0] = xtw
        result[slope_start:, slope_start:] = gram

        # Copy one triangle so symmetry is bit-for-bit exact without a second
        # matrix-product evaluation or a global post-hoc average.
        upper = np.triu(result)
        return upper + np.triu(result, k=1).T

    def cross_moment(
        self,
        right: PredictorExecutionPlan,
        weights: NDArray,
        *,
        _factors=None,
    ) -> NDArray[np.float64]:
        """Return one rectangular cross-predictor weighted moment."""
        if not isinstance(right, PredictorExecutionPlan):
            raise TypeError("right must be a PredictorExecutionPlan")
        cross_plan = CrossMatrixExecutionPlan(
            self.design.execution_plan,
            right.design.execution_plan,
        )
        slopes = cross_plan.cross_moment(weights, signed=True, _factors=_factors)
        return self._cross_block(right, weights, slopes)

    def cross_tasks(self, right: PredictorExecutionPlan, weights: NDArray, *, channel: int):
        """``(tasks, finish)``: :meth:`cross_moment`'s pair tasks, then ``finish()`` its block.

        ``weights`` must be a finite row vector, as for :meth:`diagonal_tasks`.
        """
        cross_plan = CrossMatrixExecutionPlan(
            self.design.execution_plan,
            right.design.execution_plan,
        )
        slopes = np.zeros(cross_plan.shape, dtype=np.float64)
        tasks = cross_plan.cross_tasks(weights, slopes, channel=channel)
        return tasks, lambda: self._cross_block(right, weights, slopes)

    def _cross_block(self, right, weights, slopes) -> NDArray[np.float64]:
        weight_values = np.asarray(weights, dtype=np.float64)
        result = np.zeros((self.width, right.width), dtype=np.float64)
        left_start = int(self.intercept)
        right_start = int(right.intercept)
        result[left_start:, right_start:] = slopes
        if self.intercept:
            if right.design.p:
                result[0, right_start:] = right.design.rmatvec(weight_values)
            if right.intercept:
                result[0, 0] = np.sum(weight_values, dtype=np.float64)
        if right.intercept and self.design.p:
            result[left_start:, 0] = self.design.rmatvec(weight_values)
        return result


def rows_left_out(compiled: Sequence[CompiledPredictor]) -> NDArray[np.intp]:
    """The rows any predictor's scan leaves out of the fit, by their place among those scanned."""
    found = [rows for predictor in compiled for rows in predictor.compiled.left_out]
    return np.unique(np.concatenate([np.empty(0, dtype=np.intp), *found]))


@dataclass(frozen=True)
class CompiledPredictor:
    """One locally indexed compiled predictor before global layout embedding."""

    name: str
    parameter_index: int
    link: Link
    compiled: CompiledPredictorDesign
    intercept: bool
    offset: NDArray[np.float64]
    penalties: tuple[PenaltyComponent, ...]


def terms_of(compiled: Sequence[CompiledPredictor]) -> dict[str, tuple[int, Any, Any]]:
    """Every main effect, named ``"parameter:column"``: its predictor, its column and its spec."""
    return {
        f"{built.name}:{column}": (i, column, spec)
        for i, built in enumerate(compiled)
        for column, spec in built.compiled.specs.items()
    }


def designs_of(compiled: Sequence[Any]) -> list[tuple[Any, ...]]:
    """Return ``(specs, interaction_specs[, parameter_name])`` tuples for blank checks.

    Each ``CompiledPredictor`` in ``SuperLSS`` appends its parameter name;
    a single ``SuperGLM`` predictor has no parameter name and yields a 2-tuple.
    """
    return [
        (p.compiled.specs, p.compiled.interaction_specs.values())
        + ((p.name,) if isinstance(p, CompiledPredictor) else ())
        for p in compiled
    ]


def on_fitted_axis(compiled: Sequence[Any], column: Any, values: Any) -> NDArray[np.float64]:
    """Return ``values`` as float64, reading dates on the axis of the first numeric term in ``compiled`` on ``column``."""
    readers = (spec for name, spec in number_readers(designs_of(compiled)) if name == column)
    return numbers_of(next(readers, None), values)


@dataclass(frozen=True)
class _ParameterLinkDefaults:
    default_link: str | Link


def _centering_target(spec: Any) -> Any:
    """Return the spec whose ``transform`` evaluates the basis being centered.

    The predict-time constant is read off the spec being evaluated: the
    feature spec for a numeric-axis ``Spline``, the inner spline for a hosted
    basis (``OrderedCategorical(basis=Spline(...))``), which the wrapper
    delegates every numeric path to.
    """
    return spec._basis_spline if hasattr(type(spec), "_basis_spline") else spec


def _record_selected_sz_levels(compiled: CompiledPredictorDesign, weights: NDArray) -> None:
    """Record each ``select=True`` sz term's weightless levels, matching SuperGLM's fit.

    A level without weight has no data term beside its penalized line, so it
    is predicted at the population curve (``FactorSmooth._record_unidentified_levels``,
    read at prediction by ``prediction_design._score_interaction``).  Terms
    with unpenalized lines keep their SuperLSS prediction.
    """
    from superglm.group_matrix import FactorSmoothGroupMatrix

    matrices = compiled.design.group_matrices
    for group, matrix in zip(compiled.groups, matrices, strict=True):
        spec = compiled.interaction_specs.get(group.feature_name)
        if (
            isinstance(spec, FactorSmooth)
            and spec._selects_lines
            and isinstance(matrix, FactorSmoothGroupMatrix)
        ):
            spec._record_unidentified_levels(matrix, weights)


def _off_the_curve(basis: NDArray) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return row indices whose raw spline basis does not sum to 1 and their curve shares.

    Ordered free levels have row sum 0; blank rows averaged across smooth and free
    levels carry the smooth levels' share.
    """
    share = basis.sum(axis=1)
    off = np.flatnonzero(np.abs(share - 1.0) > 1e-9)
    return off, share[off, None]


def _center_selected_smooths(
    compiled: CompiledPredictorDesign,
    geometry_weight: NDArray,
    *,
    intercept: bool,
) -> CompiledPredictorDesign:
    """Center selected smooths while preserving dense or compressed storage.

    Centres over rows on the curve; off-curve rows subtract only their share of the
    centre (``_off_the_curve``).
    """
    if not intercept:
        return compiled
    matrices = list(compiled.design.group_matrices)
    changed = False
    for feature_name in compiled.feature_order:
        spec = compiled.specs[feature_name]
        if not bool(getattr(spec, "select", False)):
            continue
        target = _centering_target(spec)
        group_indices = [
            index
            for index, group in enumerate(compiled.groups)
            if group.feature_name == feature_name
            and group.subgroup_type not in ("points", "special", BLOCK)
        ]
        if len(group_indices) != 1:
            raise ValueError("a centered select smooth must compile to exactly one group")
        group_index = group_indices[0]
        matrix = matrices[group_index]
        centered: SparseSSPGroupMatrix | DiscretizedSSPGroupMatrix
        source: SparseSSPGroupMatrix | DiscretizedSSPGroupMatrix
        if isinstance(matrix, SparseSSPGroupMatrix):
            source = matrix
            basis = matrix.B.toarray()
            off, share = _off_the_curve(basis)
            on_curve = np.array(geometry_weight)
            on_curve[off] = 0.0
            basis_mean = np.average(basis, axis=0, weights=on_curve)
            rows = basis - basis_mean
            rows[off] = basis[off] - share * basis_mean
            centered = SparseSSPGroupMatrix(sp.csr_matrix(rows), matrix.R_inv)
        elif type(matrix) in (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix):
            # Both storages are one row per distinct design row plus an index;
            # rebuild through ``type(matrix)`` so a lossless support block is not
            # downcast to the binned parent.
            compressed = cast(DiscretizedSSPGroupMatrix, matrix)
            source = compressed
            support_weight = np.bincount(
                compressed.bin_idx,
                weights=geometry_weight,
                minlength=compressed.n_bins,
            )
            off, share = _off_the_curve(compressed.B_unique)
            support_weight[off] = 0.0
            basis_mean = (support_weight @ compressed.B_unique) / np.sum(
                support_weight,
                dtype=np.float64,
            )
            rows = compressed.B_unique - basis_mean
            rows[off] = compressed.B_unique[off] - share * basis_mean
            centered = type(compressed)(rows, compressed.R_inv, compressed.bin_idx)
        else:
            raise TypeError("distributional select centering requires an SSP spline group")
        centered.omega = source.omega
        centered.projection = source.projection
        centered.R_inv_local = getattr(source, "R_inv_local", None)
        centered.term_roots = getattr(source, "term_roots", None)
        centered.reparametrize = getattr(source, "reparametrize", True)
        centered.omega_components = source.omega_components
        centered.component_types = source.component_types
        centered.structural_ranks = getattr(source, "structural_ranks", None)
        centered.lambda_policies = source.lambda_policies
        matrices[group_index] = centered
        setattr(target, "_distributional_basis_mean", np.asarray(basis_mean, dtype=np.float64))
        changed = True
    if not changed:
        return compiled
    return replace(
        compiled,
        design=DesignMatrix(matrices, compiled.design.n, compiled.design.p),
    )


def _center_points(compiled: CompiledPredictorDesign, geometry_weight: NDArray) -> None:
    """Center the jumps and kinks of splines as the splines are, so curves print as fitted."""
    for group, matrix in zip(compiled.groups, compiled.design.group_matrices, strict=True):
        if group.subgroup_type == "points":
            block = cast(DenseGroupMatrix, matrix)
            means = np.average(block.M, axis=0, weights=geometry_weight)
            compiled.specs[group.feature_name]._point_means = means
            block.M = block.M - means


def _validate_predictor_order(
    parameters: Sequence[ParameterSpec], predictors: Sequence[Predictor]
) -> None:
    expected = tuple(parameter.name for parameter in parameters)
    actual = tuple(predictor.name for predictor in predictors)
    duplicates = sorted({name for name in actual if actual.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate predictor name: {', '.join(duplicates)}")

    unknown = tuple(name for name in actual if name not in expected)
    if unknown:
        raise ValueError(f"unknown predictor name: {', '.join(unknown)}")
    missing = tuple(name for name in expected if name not in actual)
    if missing:
        raise ValueError(f"missing predictor name: {', '.join(missing)}")
    if actual != expected:
        raise ValueError(f"predictor order must match family order {expected}; got {actual}")


def _validate_resolved_weights(
    resolved: ResolvedLikelihoodWeights,
    n_observations: int,
) -> ResolvedLikelihoodWeights:
    if not isinstance(resolved, ResolvedLikelihoodWeights):
        raise TypeError("weights must be ResolvedLikelihoodWeights")
    if len(resolved.values) != n_observations:
        raise ValueError(
            "resolved likelihood weights must match the retained predictor rows; "
            f"expected {n_observations}, got {len(resolved.values)}"
        )
    return resolved


def _resolve_offsets(
    offsets: Mapping[str, NDArray] | None,
    predictor_names: tuple[str, ...],
    n_observations: int,
) -> dict[str, NDArray[np.float64]]:
    supplied: Mapping[str, NDArray] = {} if offsets is None else offsets
    if not isinstance(supplied, Mapping):
        raise TypeError("offsets must be a predictor-keyed mapping")
    unknown = tuple(name for name in supplied if name not in predictor_names)
    if unknown:
        raise ValueError(f"unknown offset predictor name: {', '.join(unknown)}")

    resolved: dict[str, NDArray[np.float64]] = {}
    for name in predictor_names:
        if name not in supplied:
            offset = row_array(n_observations)
            offset[:] = 0.0
        else:
            try:
                values = np.asarray(supplied[name], dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"offset for {name!r} must contain finite numeric values") from exc
            if values.ndim != 1 or len(values) != n_observations:
                raise ValueError(
                    f"offset for {name!r} must be one-dimensional with length {n_observations}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"offset for {name!r} must contain only finite values")
            offset = row_array(n_observations)
            offset[:] = values
        offset.setflags(write=False)
        resolved[name] = offset
    return resolved


def resolve_predictor_link(parameter: ParameterSpec, predictor: Predictor) -> Link:
    """Resolve one predictor's link against its natural parameter's default."""
    if predictor.link is None and isinstance(parameter.default_link, Link):
        return parameter.default_link
    return resolve_link(
        predictor.link,
        cast(Any, _ParameterLinkDefaults(parameter.default_link)),
    )


def resolve_predictor_links(
    parameters: Sequence[ParameterSpec],
    predictors: Sequence[Predictor],
) -> tuple[Link, ...]:
    """Resolve every predictor's link in ``parameters`` order."""
    return tuple(
        resolve_predictor_link(parameter, predictor)
        for parameter, predictor in zip(tuple(parameters), tuple(predictors), strict=True)
    )


def of_predictor[Response: NDArray | None](response: Response, at: int) -> Response:
    """Return predictor ``at``'s column of a 2D separation response, or the shared 1D response unchanged."""
    return response if response is None or response.ndim == 1 else cast(Any, response)[:, at]


def compile_predictors(
    X: EagerFrame,
    resolved_weights: ResolvedLikelihoodWeights,
    parameters: Sequence[ParameterSpec],
    predictors: Sequence[Predictor],
    *,
    offsets: Mapping[str, NDArray] | None = None,
    model_discrete: bool = False,
    n_bins_config: int | dict[str, int] = 256,
    lambda2: float | dict[str, float] = 0.1,
    separation_boundaries: Sequence[tuple[str, ...]] | None = None,
    separation_response: NDArray | None = None,
    separation_counts: NDArray | None = None,
    claims: Mapping[str, LevelClaims] = MappingProxyType({}),
    response_ends: Sequence[tuple[str, ...]] | None = None,
    rules_must_hold: bool = False,
) -> tuple[CompiledPredictor, ...]:
    """Compile retained predictors under one resolved likelihood-weight root.

    Likelihood and matrix algebra use ``resolved_weights.values``. Learned
    model geometry uses ``resolved_weights.geometry_values``: physical rows
    for prior semantics and literal replication mass for frequency semantics.
    Zero-weight input positions have already been removed at the fit boundary.

    ``separation_boundaries`` carries one response-boundary tuple per
    predictor; a predictor with a non-empty tuple records its categorical
    terms on ``CompiledPredictorDesign.separation_records`` for the fit
    boundary to scan.  ``None`` records nothing.  With ``separation_response``
    too, each varying-coefficient term holds the levels whose curves
    separate under that predictor's boundaries, as SuperGLM's build does
    (``compile_predictor_design``).

    ``response_ends`` supplies the family's separation boundaries regardless of the
    separation policy so blank-row level eligibility can be decided in
    ``compile_predictor_design``.

    ``claims`` maps parameter names to ``LevelClaims`` governing ``sz`` level curve
    eligibility (absent parameters keep every level's curve). The mean predictor runs
    first so any level without a curve there also drops its curves on later non-mean
    parameters; each class-model predictor has ``on_mean=True`` and decides on its own
    counts against the reference.

    ``rules_must_hold=True`` refuses a shape rule that a fit ignores with a warning.
    """
    from superglm.model.reml_setup import collect_reml_groups

    parameter_tuple = tuple(parameters)
    predictor_tuple = tuple(predictors)
    if not parameter_tuple:
        raise ValueError("parameters must not be empty")
    if not all(isinstance(parameter, ParameterSpec) for parameter in parameter_tuple):
        raise TypeError("parameters must contain only ParameterSpec values")
    if not all(isinstance(predictor, Predictor) for predictor in predictor_tuple):
        raise TypeError("predictors must contain only Predictor values")
    # A ``Constraint.postfit`` rule repairs the fitted curve afterwards
    # (``SuperLSS.apply_shape_postfit``, ``shape_repair.py``), so it is fitted without.
    predictor_tuple = tuple(_without_postfit_rules(predictor) for predictor in predictor_tuple)
    by_name = {parameter.name: parameter for parameter in parameter_tuple}
    predictor_tuple = tuple(
        _relativity_rules_on_log_links_only(predictor, by_name.get(predictor.name), rules_must_hold)
        for predictor in predictor_tuple
    )
    _validate_predictor_order(parameter_tuple, predictor_tuple)
    boundary_tuple = (
        tuple(() for _ in predictor_tuple)
        if separation_boundaries is None
        else tuple(tuple(boundary) for boundary in separation_boundaries)
    )
    if len(boundary_tuple) != len(predictor_tuple):
        raise ValueError("separation_boundaries must supply one tuple per predictor")

    n_observations = len(X)
    resolved = _validate_resolved_weights(resolved_weights, n_observations)
    weights = resolved.values
    geometry_weight = resolved.geometry_values
    physical_rows = resolved.provenance.contract.semantics != "frequency"
    resolved_offsets = _resolve_offsets(
        sum_offset_sources(shape_fit_offsets(predictor_tuple, X), np.arange(n_observations))
        if offsets is None
        else offsets,
        tuple(parameter.name for parameter in parameter_tuple),
        n_observations,
    )

    # A row's exposure is in the mean's offset, whichever parameter's responses may stop by chance.
    mean, exposed = parameter_tuple[0], predictor_tuple[0]
    log_link = is_multiplicative(resolve_predictor_link(mean, exposed))
    # A multinomial class-odds offset shifts one class against the reference rather than exposure.
    read = mean.name if log_link and separation_counts is None else None
    offset_unread = any(np.ptp(own) > 0.0 for name, own in resolved_offsets.items() if name != read)
    built: list[CompiledPredictor] = []
    without: dict[Hashable, set] = {}
    # The mean x scale curvature pairs groups of two predictors, so their
    # tensors are numbered apart (``compile_predictor_design``).
    first_tensor_id = 0
    for parameter_index, (parameter, predictor) in enumerate(
        zip(parameter_tuple, predictor_tuple, strict=True)
    ):
        link, told = resolve_predictor_link(parameter, predictor), claims.get(predictor.name)
        # RandomEffect(nested_in=) is a statement about the training rows,
        # checked where they are first bound.
        validate_declared_nesting(predictor.features, X.column_array)
        while True:
            try:
                compiled = compile_predictor_design(
                    X,
                    weights,
                    geometry_weight=geometry_weight,
                    reporting_weight=geometry_weight,
                    physical_rows=physical_rows,
                    specs=predictor.features,
                    feature_order=tuple(predictor.features),
                    interaction_specs=predictor.interaction_specs,
                    interaction_order=predictor.interaction_order,
                    pending_interactions=predictor.interactions,
                    model_discrete=model_discrete,
                    n_bins_config=n_bins_config,
                    lambda2=lambda2,
                    separation_boundaries=boundary_tuple[parameter_index],
                    separation_response=of_predictor(separation_response, parameter_index),
                    separation_offset=resolved_offsets[mean.name] if log_link else None,
                    offset_unread=offset_unread,
                    separation_counts=of_predictor(separation_counts, parameter_index),
                    first_tensor_id=first_tensor_id,
                    # SuperLSS fitted an interaction on a ranged parent before declared
                    # interactions met the pair refusals, and keeps fitting it.
                    ranged_margins=True,
                    term_coordinates=True,
                    intercept=predictor.intercept,
                    parameter=predictor.name,
                    claims=told and told._replace(without={} if told.on_mean else without),
                    response_ends=() if response_ends is None else response_ends[parameter_index],
                    # Non-mean parameters require at least ten informative blank rows for
                    # stability; every class-odds predictor carries role "mean", and hurdle
                    # "zero" is a standalone binary predictor so it follows the mean rule too.
                    least_blank_rows=1
                    if not parameter_index or parameter.role == "mean" or parameter.name == "zero"
                    else 10,
                )
                break
            except FeatureBuildError as exc:
                # SuperLSS accepted every shape rule before it enforced any (it fitted the
                # term unconstrained), so a rule its own term's build refuses is disclosed and
                # dropped, never refused: that fit worked on every earlier release. A rule
                # refused anywhere else, one that cannot reach an interaction, is refused, and so
                # is one no earlier release accepted.
                refused = next(
                    (
                        (name, rules)
                        for name, rules, mode in _constrained_features(predictor)
                        if mode == "fit" and name == exc.feature
                    ),
                    None,
                )
                if refused is None:
                    raise
                spec = predictor.features[refused[0]]
                rules = rules_of(spec)
                # These are newer than that, so their rules are refused.
                anchored = any(rule.kind == "anchor" for rule in rules)
                newer = isinstance(spec, Piecewise) or getattr(spec, "_points", ()) or anchored
                if rules_must_hold or rules.change_points or rules.against or newer:
                    raise
                reaches = rules.reaches_interactions
                warnings.warn(
                    f"SuperLSS ignores shape constraints: {predictor.name}:{refused[0]} asked "
                    f"for {refused[1]} (fit), which cannot be applied as written ({exc}), so "
                    "the smooth is fitted unconstrained"
                    + (", and its interactions as if the rule were not written" if reaches else ""),
                    ShapeConstraintIgnoredWarning,
                    stacklevel=3,
                )
                predictor = _without_rules(predictor, lambda name, _, f=refused[0]: name == f)
        _warn_unapplied_fit_rules(predictor, compiled, stacklevel=3)
        if told is not None and told.on_mean:
            # Levels without a curve on the mean drop their curves on later parameters too, preventing joint drift.
            for spec in compiled.interaction_specs.values():
                if columns := getattr(spec, "_level_columns", ()):
                    without[spec.group] = {spec._levels[code] for code in columns}
        tensor_ids = [getattr(matrix, "tensor_id", -1) for matrix in compiled.design.group_matrices]
        first_tensor_id = max(first_tensor_id, 1 + max(tensor_ids, default=-1))
        compiled = _center_selected_smooths(
            compiled,
            geometry_weight,
            intercept=predictor.intercept,
        )
        if predictor.intercept:
            _center_points(compiled, geometry_weight)
        _record_selected_sz_levels(compiled, weights)
        local_groups = list(compiled.groups)
        local_matrices = list(compiled.design.group_matrices)
        reml_groups = collect_reml_groups(local_groups, local_matrices)
        penalties = tuple(
            build_penalty_components(
                local_matrices,
                cast(list[tuple[int, object]], reml_groups),
                certified=True,
            )
        )
        built.append(
            CompiledPredictor(
                name=predictor.name,
                parameter_index=parameter_index,
                link=link,
                compiled=compiled,
                intercept=predictor.intercept,
                offset=resolved_offsets[predictor.name],
                penalties=penalties,
            )
        )
    return tuple(built)
