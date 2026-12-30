"""Global coefficient and penalty layout for distributional predictors."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import block_diag

from superglm.distributional._common import readonly_float
from superglm.distributional.predictor import CompiledPredictor, PredictorExecutionPlan
from superglm.group_matrix import DesignMatrix
from superglm.links import Link
from superglm.reml.penalty_algebra import _rebind_penalty_context, penalty_component_dense_matrix
from superglm.solvers._structured.arrow import ArrowSum, Matrix, add_block
from superglm.types import GroupSlice, PenaltyComponent, reported_groups


def _readonly_array(value: NDArray | None) -> NDArray | None:
    return None if value is None else readonly_float(value)


def _qualified_term(name: str, predictors: set[str]) -> bool:
    namespace, separator, local_name = name.partition(":")
    return bool(separator and namespace in predictors and local_name and "#" not in local_name)


def _qualified_penalty(name: str, predictors: set[str]) -> bool:
    term, marker, suffix = name.rpartition("#")
    return bool(marker and suffix and _qualified_term(term, predictors))


@dataclass(frozen=True)
class PredictorState:
    """Immutable global placement and local design state for one predictor."""

    name: str
    parameter_index: int
    link: Link
    design: DesignMatrix
    groups: tuple[GroupSlice, ...]
    coefficient_slice: slice
    intercept_index: int | None
    offset: NDArray[np.float64]
    penalties: tuple[PenaltyComponent, ...]
    # Map from each interaction term name to its parent column names.
    crossed: Mapping[Hashable, tuple[Hashable, ...]] | None = None


@dataclass(frozen=True)
class StackedLayout:
    """One authoritative coordinate system for all predictor coefficients."""

    predictors: tuple[PredictorState, ...]
    n_coefficients: int
    coefficient_names: tuple[str, ...]
    term_slices: Mapping[str, slice]
    penalties: tuple[PenaltyComponent, ...]
    # Coefficient indices held fixed during inner fits and stepped beside smoothing (see with_held).
    held: tuple[int, ...] = ()
    # Column-wise basis of held moves whose maximum link change over training rows is 1.
    held_moves: NDArray[np.float64] | None = field(default=None, compare=False, repr=False)
    # Weighted mean over training rows of pairwise link-change products for ``held_moves`` (plus ridge).
    held_metric: NDArray[np.float64] | None = field(default=None, compare=False, repr=False)
    # Penalised-likelihood slopes kept at held columns at the LAML optimum (nan at an unbounded limit).
    held_slopes: tuple[float, ...] | None = None
    # Subset of ``held`` belonging to a scale parameter; stepped with averaged second derivatives
    # (``smoothing.held``), whereas other held columns take full LAML second derivatives on Hessian passes.
    # Clearing it requests full second derivatives for scales too (for corrected covariance and the
    # step after a shortened one).
    held_scales: tuple[int, ...] = ()
    # Subset of ``held`` on boundary-limited parameters (size, tail shape, power); a property
    # of the family regardless of which derivatives ``held_scales`` requests (``counter_curvature``).
    held_limits: tuple[int, ...] = ()
    # Quadratic tilt ``(B, centre)`` subtracting ``0.5 * (t - centre)' B (t - centre)`` alongside
    # ``held_slopes`` so the final covariance refit carries the criterion's curvature on held columns.
    held_bend: tuple[NDArray[np.float64], NDArray[np.float64]] | None = field(
        default=None, compare=False, repr=False
    )
    # Projection onto held directions informed by the data; drops moves affecting only unestimated
    # scale rows (``smoothing.held.informed``), or ``None`` when every held direction is informed.
    held_informed: NDArray[np.float64] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        predictor_names = tuple(state.name for state in self.predictors)
        namespaces = set(predictor_names)
        if len(namespaces) != len(predictor_names):
            raise ValueError("stacked layout has duplicate predictor names")
        if len(self.coefficient_names) != self.n_coefficients:
            raise ValueError("coefficient_names must contain one name per coefficient")
        if any(not _qualified_term(name, namespaces) for name in self.coefficient_names):
            raise ValueError("coefficient names must be predictor-qualified")

        terms = dict(self.term_slices)
        if any(not _qualified_term(name, namespaces) for name in terms):
            raise ValueError("qualified predictor namespace required for every term name")
        if len(terms) != len(self.term_slices):
            raise ValueError("stacked layout has duplicate term names")

        penalty_names = tuple(component.name for component in self.penalties)
        if any(not _qualified_penalty(name, namespaces) for name in penalty_names):
            raise ValueError("qualified predictor namespace required for every penalty name")
        if len(set(penalty_names)) != len(penalty_names):
            raise ValueError("stacked layout has duplicate penalty names")

        expected_start = 0
        for parameter_index, state in enumerate(self.predictors):
            if state.parameter_index != parameter_index:
                raise ValueError("predictor states must remain in family parameter order")
            if state.coefficient_slice.start != expected_start:
                raise ValueError(
                    "predictor coefficient slices must be contiguous and non-overlapping"
                )
            expected_start = state.coefficient_slice.stop
        if expected_start != self.n_coefficients:
            raise ValueError("predictor coefficient slices do not cover the global layout")

        object.__setattr__(self, "term_slices", MappingProxyType(terms))
        object.__setattr__(self, "predictors", tuple(self.predictors))
        object.__setattr__(self, "coefficient_names", tuple(self.coefficient_names))
        object.__setattr__(self, "penalties", tuple(self.penalties))

        # ``_center_selected_smooths`` indexes ``design.group_matrices`` by an
        # index from ``groups``, so the two must stay index-parallel; this is the
        # one place the assembled state is checked.
        for state in self.predictors:
            if len(state.design.group_matrices) != len(state.groups):
                raise ValueError(
                    f"predictor {state.name!r} has {len(state.design.group_matrices)} "
                    f"group matrices for {len(state.groups)} groups"
                )

    @property
    def penalty_names(self) -> tuple[str, ...]:
        return tuple(component.name for component in self.penalties)

    def predictor(self, name: str) -> PredictorState:
        for state in self.predictors:
            if state.name == name:
                return state
        raise KeyError(f"unknown predictor {name!r}")

    @property
    def of_scale(self) -> NDArray[np.bool_]:
        """Return a boolean mask over ``held`` selecting columns in ``held_scales``."""
        return np.isin(self.held, self.held_scales)

    def tilt(self, coefficients: NDArray) -> float:
        """Return the linear and quadratic tilt subtracted from the log-likelihood at ``coefficients``."""
        if self.held_slopes is None:
            return 0.0
        held = coefficients[list(self.held)]
        tilt = float(np.dot(np.nan_to_num(self.held_slopes), held))
        if self.held_bend is not None:
            bend, centre = self.held_bend
            tilt += 0.5 * float((held - centre) @ bend @ (held - centre))
        return tilt

    def without_estimate(
        self, told: NDArray[np.bool_] | None = None
    ) -> tuple[list[str], NDArray[np.intp]]:
        """Return display names of unestimated scale or precision levels and affected coefficient indices.

        Coefficients flagged in ``told`` are omitted because another warning already names them.
        An unestimated non-reference column is reported under its coefficient name; an
        unestimated reference level is reported under its factor term because its spread
        enters the intercept and every contrast of that factor.
        """
        names, columns = [], np.zeros(0, dtype=np.intp)
        if self.held_informed is not None:
            held, lost = np.array(self.held), np.eye(len(self.held)) - self.held_informed
            alone = ~np.any(self.held_informed, axis=0)
            moved = np.max(np.abs(lost), axis=1) > 1e-9 * np.max(np.abs(lost))
            if told is not None:
                alone, moved = alone & ~told[held], moved & ~told[held]
            names = [self.coefficient_names[at] for at in held[alone]]
            columns = held[moved]
            for state in self.predictors:
                own = np.setdiff1d(columns, held[alone]) - state.coefficient_slice.start
                if state.intercept_index is not None and 0 in own:
                    names += [
                        f"{state.name}:{group.feature_name}[reference level]"
                        for group in state.groups
                        if np.any((own > group.start) & (own <= group.end))
                    ]
        return names, columns

    def penalty_matrix(
        self, lambdas: Mapping[str, float], levels: tuple[slice, ...] = ()
    ) -> Matrix:
        """Embed weighted component penalties without cross-predictor terms.

        ``levels`` are the coefficients of each random effect that the result keeps as an
        :class:`Arrow`'s, whose one penalty is the identity.
        """
        expected = set(self.penalty_names)
        unknown = set(lambdas) - expected
        missing = expected - set(lambdas)
        if unknown:
            raise ValueError(f"unknown penalty lambda names: {sorted(unknown)}")
        if missing:
            raise ValueError(f"missing penalty lambda names: {sorted(missing)}")

        result: Matrix = (
            np.zeros((self.n_coefficients, self.n_coefficients), dtype=np.float64)
            if not levels
            else ArrowSum(self.n_coefficients, levels)
        )
        for component in self.penalties:
            lam = float(lambdas[component.name])
            if not np.isfinite(lam) or lam < 0.0:
                raise ValueError(f"lambda for {component.name!r} must be finite and nonnegative")
            # No group matrix is passed: every component ``build_penalty_components``
            # produces for a predictor already carries its solver-space ``omega_ssp``
            # (the ``identity`` kind needs no matrix at all), so a component that
            # reaches here without one is malformed and must fail loudly rather than
            # be lifted from ``omega_raw`` against a matrix looked up by index.
            width = component.group_sl.stop - component.group_sl.start
            if component.group_sl in levels:
                add_block(result, component.group_sl, component.group_sl, np.full(width, lam))
                continue
            omega = penalty_component_dense_matrix(component)
            if omega.shape != (width, width):
                raise ValueError(f"penalty {component.name!r} does not match its global slice")
            add_block(result, component.group_sl, component.group_sl, lam * omega)
        return result.arrow() if isinstance(result, ArrowSum) else result


def _penalty_suffix(component: PenaltyComponent, group: GroupSlice) -> str:
    if component.name == group.name:
        return "wiggle"
    prefix = f"{group.name}:"
    if not component.name.startswith(prefix):
        raise ValueError(f"penalty {component.name!r} does not match local group {group.name!r}")
    suffix = component.name[len(prefix) :]
    if not suffix or "#" in suffix:
        raise ValueError(f"invalid local penalty suffix {suffix!r}")
    return suffix


def _validated_component_group(
    component: PenaltyComponent,
    *,
    predictor: CompiledPredictor,
) -> tuple[GroupSlice, str]:
    local_width = predictor.compiled.design.p
    local_slice = component.group_sl
    if (
        local_slice.start is None
        or local_slice.stop is None
        or local_slice.start < 0
        or local_slice.stop < local_slice.start
        or local_slice.stop > local_width
    ):
        raise ValueError(f"penalty {component.name!r} lies outside predictor {predictor.name!r}")
    if component.group_index < 0 or component.group_index >= len(predictor.compiled.groups):
        raise ValueError(f"penalty {component.name!r} has an invalid local group index")
    group = predictor.compiled.groups[component.group_index]
    if component.group_name != group.name or component.group_sl != group.sl:
        raise ValueError(
            f"penalty {component.name!r} does not match its declared local group block"
        )
    return group, _penalty_suffix(component, group)


def _copy_component(
    component: PenaltyComponent,
    *,
    name: str,
    group_name: str,
    group_index: int,
    group_sl: slice,
) -> PenaltyComponent:
    # ``dataclasses.replace`` carries every field the source component declares,
    # so a field added to the contract cannot be dropped here.
    return replace(
        component,
        name=name,
        group_name=group_name,
        group_index=group_index,
        group_sl=group_sl,
        omega_raw=_readonly_array(component.omega_raw),
        omega_ssp=_readonly_array(component.omega_ssp),
        eigvals_omega=_readonly_array(component.eigvals_omega),
    )


def _qualify_local_component(
    component: PenaltyComponent,
    *,
    predictor: CompiledPredictor,
) -> PenaltyComponent:
    group, suffix = _validated_component_group(component, predictor=predictor)
    qualified_group = f"{predictor.name}:{group.name}"
    return _copy_component(
        component,
        name=f"{qualified_group}#{suffix}",
        group_name=qualified_group,
        group_index=component.group_index,
        group_sl=component.group_sl,
    )


def _embed_component(
    component: PenaltyComponent,
    *,
    predictor: CompiledPredictor,
    slope_start: int,
    global_group_offset: int,
) -> PenaltyComponent:
    group, suffix = _validated_component_group(component, predictor=predictor)

    qualified_group = f"{predictor.name}:{group.name}"
    return _copy_component(
        component,
        name=f"{qualified_group}#{suffix}",
        group_name=qualified_group,
        group_index=global_group_offset + component.group_index,
        group_sl=slice(
            slope_start + component.group_sl.start,
            slope_start + component.group_sl.stop,
        ),
    )


# Parameter roles and names whose likelihood flattens towards a simpler limiting family:
# size (Poisson), tail shape (exponential or log-normal), GB2 tail (generalised gamma),
# Tweedie power, and untied extra_zero. Hurdle zero probabilities and tied zero predictors
# are excluded. Beta precision also joins _LIMITED_ROLES: it has no finite estimate on rows
# without scatter, and maximum likelihood omits the mean's degrees of freedom. It stays
# outside SCALE_POWERS because mean and precision couple near 0 or 1, which the scale
# shortcut omits.
_LIMITED_ROLES = frozenset({"size", "shape", "power", "precision", "tail"})
_EXTRA_ZEROS = "extra_zero"
# Scale parameter roles paired with the power of the scale dividing the first parameter's
# Fisher information (for example, sigma^2 for a standard deviation, phi^1 for a dispersion).
# Their likelihood peaks at the fitted level and understates spread by the level's degrees of
# freedom. A family's first parameter is always its level, regardless of role.
SCALE_POWERS = {"scale": 2.0, "dispersion": 1.0}


def with_held(
    layout: StackedLayout, family: Any, weights: NDArray[np.float64], *, scales: bool
) -> StackedLayout:
    """Return ``layout`` with unpenalised outer-estimated parameter columns marked as ``held``.

    Marks every column not reached by an active smoothing penalty (intercepts,
    unpenalised terms and the unpenalised linear part of a smooth) for any
    parameter in ``_LIMITED_ROLES`` or named ``_EXTRA_ZEROS``. When ``scales``
    is true, also marks scale and dispersion parameters (after the first
    parameter) so LAML estimates them as REML does (for a single Gaussian
    ``scale``, ``scale**2 = RSS / (n - p)``). Mean-parametrised families with
    ``mean_needs_law`` (such as ``GeneralizedGammaLSS()`` and ``GB2LSS()``) keep
    their scale inside inner fits because heavy tails can leave no finite mean,
    so a fit at a held scale may lack a mode. Penalised columns
    remain integrated so a term that shrinks to zero leaves the fit unchanged.
    Returns ``layout`` unchanged for families without continuous curvature (such
    as the two-piece families) and for multi-response families without a scalar
    ``response_support``, whose parameters are all levels and carry user labels.
    """
    if getattr(family, "response_support", None) is None or not getattr(
        getattr(family, "capabilities", None), "continuous_curvature", False
    ):
        return layout
    free = np.ones(layout.n_coefficients, dtype=np.bool_)
    for part in layout.penalties:
        if part.lambda_policy is None or part.lambda_policy.value != 0.0:
            omega = np.ones((1, 1)) if part.omega_ssp is None else part.omega_ssp
            block = free[part.group_sl]
            block &= np.tile(~np.any(omega != 0.0, axis=1), len(block) // len(omega))
    scales = scales and not getattr(family, "mean_needs_law", False)
    held: list[int] = []
    held_scales: list[int] = []
    blocks, metrics = [], []
    for state, parameter in zip(layout.predictors, family.parameters, strict=True):
        scale = scales and parameter.role in SCALE_POWERS and state is not layout.predictors[0]
        if scale or parameter.role in _LIMITED_ROLES or parameter.name == _EXTRA_ZEROS:
            own = np.flatnonzero(free[state.coefficient_slice])
            columns = (own + state.coefficient_slice.start).tolist()
            held += columns
            held_scales += columns if scale else []
            moves, metric = _link_moves(state, own, weights)
            blocks.append(moves)
            metrics.append(metric)
    if not held:
        return layout
    return replace(
        layout,
        held=tuple(held),
        held_moves=block_diag(*blocks),
        held_metric=block_diag(*metrics),
        held_scales=tuple(held_scales),
        held_limits=tuple(at for at in held if at not in held_scales),
    )


def _link_moves(
    state: PredictorState, columns: NDArray[np.intp], weights: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a unit-step basis for held moves and their weighted mean-product metric.

    Each basis column has maximum link change 1 across training rows, with
    non-intercept columns beside an intercept centred at their weighted training
    mean so covariate units and origin shifts do not affect held step lengths.
    The metric is the sample-weight average of pairwise link-change products
    across rows, plus a small ridge to separate collinear columns.
    """
    beside, total = int(state.intercept_index is not None), float(np.sum(weights))
    moves = np.eye(len(columns))
    for at in range(beside, len(columns)):
        column = state.design.matvec(np.eye(1, state.design.p, columns[at] - beside)[0])
        centre = float(weights @ column) / total if beside and np.ptp(column) > 0.0 else 0.0
        largest = float(np.max(np.abs(column - centre))) or 1.0
        moves[0, at] -= beside * centre / largest
        moves[at, at] = 1.0 / largest
    own = np.zeros((state.design.p + beside, len(columns)))
    own[columns] = moves
    # Ridge small against one row in a million (1e-6) yet above centring round-off for large
    # origins, keeping the metric positive definite with collinear columns.
    ridge = 1e-10 + 10.0 * np.finfo(np.float64).eps * float(np.sum(np.abs(moves[:beside])))
    return moves, link_products(state, own, weights) / total + ridge * np.eye(len(columns))


def predictor_values(state: PredictorState, coefficients: NDArray) -> NDArray[np.float64]:
    """``X c`` for one predictor's coefficients, its intercept implicit and no offset."""
    intercept = state.intercept_index is not None
    values = np.full(state.design.n, coefficients[0] if intercept else 0.0, dtype=np.float64)
    if state.design.p:
        values += state.design.matvec(coefficients[int(intercept) :])
    return values


def link_products(
    state: PredictorState, moves: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``(X moves)' diag(weights) (X moves)`` for ``moves`` in one predictor's coefficients.

    Formed one move at a time rather than via the full Gram matrix of ``X``, which
    scales quadratically in random-effect levels and loses precision on large-origin
    columns such as timestamps.
    """
    plan = PredictorExecutionPlan(state.design, state.intercept_index is not None)
    products = np.zeros_like(moves)
    for at, move in enumerate(moves.T):
        products[:, at] = plan.score(weights * predictor_values(state, move))
    return moves.T @ products


def build_stacked_layout(builds: Sequence[CompiledPredictor]) -> StackedLayout:
    """Place locally compiled predictors in one deterministic global layout."""
    compiled = tuple(builds)
    if not compiled:
        raise ValueError("at least one compiled predictor is required")

    states: list[PredictorState] = []
    coefficient_names: list[str] = []
    term_slices: dict[str, slice] = {}
    penalties: list[PenaltyComponent] = []
    global_start = 0
    global_group_offset = 0

    for expected_index, predictor in enumerate(compiled):
        if predictor.parameter_index != expected_index:
            raise ValueError("compiled predictors must remain in family parameter order")
        local_width = predictor.compiled.design.p
        intercept_width = int(predictor.intercept)
        slope_start = global_start + intercept_width
        global_stop = slope_start + local_width
        intercept_index = global_start if predictor.intercept else None
        if predictor.intercept:
            coefficient_names.append(f"{predictor.name}:(intercept)")

        expected_local_start = 0
        seen_local_names: set[str] = set()
        for group in predictor.compiled.groups:
            if group.name in seen_local_names:
                raise ValueError(f"duplicate local term name {group.name!r}")
            seen_local_names.add(group.name)
            if group.start != expected_local_start or group.end < group.start:
                raise ValueError("local predictor groups must be contiguous and non-overlapping")
            expected_local_start = group.end
            qualified_name = f"{predictor.name}:{group.name}"
            if "#" in group.name:
                raise ValueError("local term names may not contain '#' in a stacked layout")
            if group.size == 1:
                coefficient_names.append(qualified_name)
            else:
                coefficient_names.extend(
                    f"{qualified_name}[{column}]" for column in range(group.size)
                )
        if expected_local_start != local_width:
            raise ValueError("local predictor groups do not cover the design columns")
        for group in reported_groups(predictor.compiled.groups):
            term_slices[f"{predictor.name}:{group.name}"] = slice(
                slope_start + group.start,
                slope_start + group.end,
            )

        embedded = tuple(
            _embed_component(
                component,
                predictor=predictor,
                slope_start=slope_start,
                global_group_offset=global_group_offset,
            )
            for component in predictor.penalties
        )
        local_penalties = tuple(
            _qualify_local_component(component, predictor=predictor)
            for component in predictor.penalties
        )
        _rebind_penalty_context(predictor.penalties, embedded)
        _rebind_penalty_context(predictor.penalties, local_penalties)
        penalties.extend(embedded)
        states.append(
            PredictorState(
                name=predictor.name,
                parameter_index=predictor.parameter_index,
                link=predictor.link,
                design=predictor.compiled.design,
                groups=predictor.compiled.groups,
                coefficient_slice=slice(global_start, global_stop),
                intercept_index=intercept_index,
                offset=predictor.offset,
                penalties=local_penalties,
                crossed={
                    name: tuple(spec.parent_names)
                    for name, spec in predictor.compiled.interaction_specs.items()
                },
            )
        )
        global_start = global_stop
        global_group_offset += len(predictor.compiled.groups)

    return StackedLayout(
        predictors=tuple(states),
        n_coefficients=global_start,
        coefficient_names=tuple(coefficient_names),
        term_slices=MappingProxyType(term_slices),
        penalties=tuple(penalties),
    )
