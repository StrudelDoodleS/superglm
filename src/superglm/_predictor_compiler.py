"""Family-neutral compilation of one predictor design.

This module owns feature and interaction build state.  It deliberately knows
nothing about responses, distributions, links, or offsets; scalar SuperGLM
adapts those concerns in :mod:`superglm.dm_builder`, which calls
:func:`compile_predictor_design` for its design build.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import pandas as pd
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm._group_matrix._group_matrix_bins import discretize_positive_support, one_value_a_bin
from superglm._group_matrix._group_matrix_core import _bincount_levels
from superglm._group_matrix._group_matrix_support import gather_rows
from superglm._group_matrix._level_partition import certify_level_partitions
from superglm._parallel import pooled_map
from superglm._warn import feature_build_messages, warn_caller, warn_feature
from superglm.features._change_point_rows import stretch_at, stretches_to_find
from superglm.features._interaction_rules import attach_interaction_rows
from superglm.features._reach import attach_reaching_rows
from superglm.features._shape_rule_rows import with_bends
from superglm.features._spline_build import (
    average_row,
    finish_penalties,
    qp_geometry,
    shape_engine,
)
from superglm.features._spline_config import refuse_rules_off_circle
from superglm.features._spline_penalties import structural_penalty_ranks
from superglm.features._spline_runtime import bin_knots, on_axis, read_elsewhere
from superglm.features._spline_select import build_select_group_info
from superglm.features._stretch import Ends, margins_on_stretches, placed_stretch, stretch_text
from superglm.features.categorical import Categorical
from superglm.features.constraint import reaches_interactions, read_on_link, rules_of
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.given_curve import (
    meetable,
    read_given,
    read_given_crossing,
    say_apart,
    say_free_levels,
)
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    PolynomialCategorical,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
)
from superglm.features.missing import (
    BLOCK,
    LEVEL,
    NUMBER_KINDS,
    Blank,
    blank_rows,
    cap_of,
    cap_on_level,
    check_numbers,
    check_values,
    claimless_stretches,
    coded_support,
    has_level,
    labelled,
    level_in_cap,
    level_of_a_blank,
    mark_dates,
    naming_blanks,
    numbers_of,
    off_stretches,
    placed,
    reads_average,
    refuse_blanks,
    require_pair,
    require_value,
    takes_blanks,
    unpaired,
    where_read,
)
from superglm.features.numeric import NumberScale, Numeric, number_scale, value_with_claims
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    axis_names,
    resolve_interaction_parent_of,
)
from superglm.features.piecewise import _PIECEWISE_BUILD, Piecewise
from superglm.features.points import of_term, points_block, points_of, support
from superglm.features.random_effect import is_free_factor
from superglm.features.spline import _BUILT_IN_SPLINES, _SPLINE_BUILD, _SplineBase
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DesignMatrix,
    DiscretizedSSPGroupMatrix,
    FactorSmoothGroupMatrix,
    GroupMatrix,
    SparseSSPGroupMatrix,
)
from superglm.types import DiscreteTensorBuildResult, FeatureSpec, GroupInfo, GroupSlice

if TYPE_CHECKING:
    from superglm.diagnostics.separation import LevelClaims

# The built-in builds as defined, which the design builder replaces by its own
# (row support found on distinct values or cells). A subclass override, or a
# build() patched in later, is not one of them and keeps its own build.
_SPLINE_KNOT_BUILD = _SplineBase.build_knots_and_penalty
_CATEGORICAL_BUILD = Categorical.build
_TENSOR_BUILD = TensorInteraction.build
_SPLINE_BY_LEVEL_BUILD = SplineCategorical.build
# The term types that bin: exactly these, never a subclass (``_bins_as_built_in``).
_BINNED_TYPES = _BUILT_IN_SPLINES | {
    TensorInteraction,
    SplineNumeric,
    SplineCategorical,
    FactorSmooth,
}


def _bins_as_built_in(name: str, term: Any, asks: bool) -> bool:
    """Whether a term that ``asks`` to bin does: only when its type is exactly a built-in one.

    A binned fit stands in for a term's build and basis evaluation, and its prediction for the
    basis, so a subclass, whatever it overrides, is fitted on its rows and predicted through its
    own methods, with a warning. An interaction on a subclass spline does not ask
    (``should_discretize``), under that spline's warning.
    """
    if not asks or type(term) in _BINNED_TYPES:
        return asks
    remedy = (
        "set discrete=False on it to fit it on its rows without this warning; its "
        "interactions are fitted on their rows too"
        if isinstance(term, _SplineBase)
        else "set discrete=False to fit it on its rows without this warning"
    )
    warn_caller(
        f"Term {name!r} is fitted on its rows, not binned: {type(term).__name__} subclasses a "
        f"built-in term type, and only those bin. Use the built-in type to bin it, or {remedy}."
    )
    return False


@dataclass(frozen=True)
class BinnedRows:
    """A binned block's rows: its basis at the distinct rows, each row's bin, each bin's weight.

    A discrete tensor's block also holds the tensor's build and its id.
    """

    B_unique: NDArray
    bin_idx: NDArray
    exposure_agg: NDArray
    tensor: DiscreteTensorBuildResult | None = None
    tensor_id: int = -1


def _sz_supports_population_turn(
    info: GroupInfo,
    name: str,
    lambda2: float | dict,
    binned: BinnedRows | None,
    labels: NDArray,
    weights: NDArray,
    response: NDArray | None,
    boundaries: tuple[str, ...],
) -> bool:
    """Whether every level anchors the population polynomial beside its free sz deviation.

    After profiling the deviations, a thin level can leave only rounding on a population
    axis. Equilibrating that axis would then identify the rounding. Keep the original
    joint coordinates unless every level resolves the constant and the candidate null
    columns at the pooled design's factor-rank resolution. A separated level loses its
    working weight at the likelihood boundary as well. A dominant penalty
    still needs exact null axes: its rounding in mixed coordinates would
    reach the pooled data curvature of the polynomial itself.
    """
    import pandas as pd

    from superglm._roundoff import UNIT_ROUNDOFF
    from superglm.diagnostics.separation import _separated_flags
    from superglm.reml.penalty_algebra import resolve_component_lambda
    from superglm.solvers.rank import SHARED_RANK_POLICY

    declared = info.null_coordinates
    if declared is None or not declared.basis.shape[1]:
        return True
    members = declared.basis
    if info.projection is not None:
        members = info.projection @ members
    if binned is not None:
        columns = (binned.B_unique @ members)[binned.bin_idx]
    else:
        assert info.columns is not None
        columns = info.columns @ members
    rows = np.column_stack((np.ones(len(weights)), columns)) * np.sqrt(weights)[:, None]
    pooled = np.linalg.svd(rows, compute_uv=False)
    # As in _dominant_penalty_eigenbasis, keep a lambda-scaled penalty from
    # rounding onto a null by more than sqrt(u) of its data curvature.
    assert info.penalty_matrix is not None
    for suffix, omega in info.penalty_components or [("", info.penalty_matrix)]:
        policy = (info.lambda_policies or {}).get(suffix)
        lam = (
            cast(float, policy.value)
            if policy is not None and policy.mode == "fixed"
            else resolve_component_lambda(lambda2, name, suffix)
        )
        if lam * np.sqrt(UNIT_ROUNDOFF) * np.max(np.diag(omega)) > pooled[-1] ** 2:
            return True
    codes, levels = pd.factorize(labels, use_na_sentinel=False)
    if response is not None and any(
        np.any(_separated_flags(codes, len(levels), response, weights, edge)[0])
        for edge in boundaries
    ):
        return False
    cut = SHARED_RANK_POLICY.factor_rcond * pooled[0]
    order = np.argsort(codes, kind="stable")
    stops = np.cumsum(np.bincount(codes, minlength=len(levels)))
    for block in np.split(rows[order], stops[:-1]):
        if len(block) < rows.shape[1] or np.linalg.svd(block, compute_uv=False)[-1] <= cut:
            return False
    return True


@dataclass(frozen=True)
class CompiledPredictorDesign:
    """Owned numerical and learned feature state for one predictor."""

    design: DesignMatrix
    groups: tuple[GroupSlice, ...]
    specs: Mapping[str, FeatureSpec]
    feature_order: tuple[str, ...]
    interaction_specs: Mapping[str, Any]
    interaction_order: tuple[str, ...]
    # Terms the build-time separation scan must look at, in build order; the
    # caller, which owns the response, runs the scan.
    separation_records: tuple[tuple, ...] = ()
    # Each scanned Categorical's row codes from its build, by term name, until
    # that term's scan pops them: scan scratch, left out of pickles, and an init
    # field so ``dataclasses.replace`` carries them.
    scan_codes: dict[str, NDArray] = field(default_factory=dict, repr=False, compare=False)
    # Compiles the same rows again, for a fit with the end of an interaction to find; scratch too.
    again: Callable[..., CompiledPredictorDesign] | None = field(
        default=None, repr=False, compare=False
    )

    def with_stretches(self, positions: Mapping[Any, Any]) -> CompiledPredictorDesign | None:
        """The columns of the interactions whose ends are to find, with those at ``positions``."""
        if self.again is None:
            return None
        specs, typed = dict(self.specs), {}
        for name in dict.fromkeys(n for s in specs.values() for n, _ in stretches_to_find(s)):
            ispec = typed[name] = copy.copy(self.interaction_specs[name])
            ispec._stretch = tuple(
                ends and stretch_at(specs[parent], ends, positions)
                for parent, ends in zip(ispec.parent_names, ispec._stretch)
            )
        placed = self.again(
            specs=specs,
            feature_order=[],
            interaction_specs=typed,
            interaction_order=list(typed),
            pending_interactions=[],
            own_specs=False,
        )
        return replace(
            placed, interaction_specs={**self.interaction_specs, **placed.interaction_specs}
        )

    def on_rows(self, kept: NDArray) -> CompiledPredictorDesign:
        """The design on the rows ``kept``, as it is when compiled again."""
        again = self.again and (lambda **terms: cast(Any, self.again)(**terms).on_rows(kept))
        return replace(self, design=self.design.row_subset(kept), again=again)

    @property
    def left_out(self) -> list[NDArray[np.intp]]:
        """The rows past a level's last response that the fit leaves out, by range."""
        curves = [record for record in self.separation_records if record[0] == "curve"]
        return [rows for record in curves for ranges in record[3:] for rows in ranges]

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k not in ("scan_codes", "again")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        object.__setattr__(self, "scan_codes", {})


def _clone_specification_graph(
    specs: Mapping[str, FeatureSpec],
    feature_order: Sequence[str],
    interaction_specs: Mapping[str, Any],
    interaction_order: Sequence[str],
    pending_interactions: Sequence[tuple[str, str]],
) -> tuple[
    dict[str, FeatureSpec],
    list[str],
    dict[str, Any],
    list[str],
    list[tuple[str, str]],
]:
    """Clone the complete graph once so aliases remain internal to the clone."""
    graph = copy.deepcopy(
        (
            dict(specs),
            tuple(feature_order),
            dict(interaction_specs),
            tuple(interaction_order),
            tuple(tuple(pair) for pair in pending_interactions),
        )
    )
    owned_specs, owned_feature_order, owned_interactions, owned_interaction_order, pending = graph
    return (
        owned_specs,
        list(owned_feature_order),
        owned_interactions,
        list(owned_interaction_order),
        list(pending),
    )


# Transient bytes per data row an interaction's build holds beyond its
# products: weights, gathers and small per-row temporaries (a pool sizing
# estimate, never a result).
_INTERACTION_BUILD_ROW_BYTES = 256


def _interaction_build_row_bytes(
    ispec: Any, widths: Mapping, specs: Mapping[str, FeatureSpec], binned: bool
) -> int:
    """Bytes per data row one interaction's build may hold, from its parents' widths ``a`` and ``b``.

    ``widths`` are the main effects' widths; a tensor's ``n_knots`` override
    builds its margins at that knot count instead, whose B-spline basis has at
    most ``n_knots + degree + 1`` columns.  A binned build forms tables over
    bins, not rows.  A by-level or categorical term holds a basis row per
    parent.  Any other term (a tensor, a numeric or polynomial product) can
    hold ``a b`` entries a row: the row Kronecker's indices and values (12
    bytes each) and the weighted copy the projection forms (12 more), with
    room to spare.
    """
    if binned:
        return _INTERACTION_BUILD_ROW_BYTES
    a, b = (max(widths.get(parent, 1), 1) for parent in ispec.parent_names)
    if isinstance(ispec, TensorInteraction) and ispec._n_knots is not None:
        a, b = (
            max(width, knots + getattr(specs.get(parent), "degree", 3) + 1)
            for width, knots, parent in zip((a, b), ispec._n_knots, ispec.parent_names, strict=True)
        )
    if isinstance(ispec, CategoricalInteraction | SplineCategorical | FactorSmooth):
        return _INTERACTION_BUILD_ROW_BYTES + 32 * (a + b)
    return _INTERACTION_BUILD_ROW_BYTES + 32 * a * b + 8 * (a + b)


def _group_name(term: Any, info: GroupInfo, level: Any = None) -> str:
    """A block's group name: its term, the term's subgroup, or the term's level."""
    if info.subgroup_name == BLOCK:
        level = LEVEL
    if level is not None:
        return f"{term}[{level}]"
    return f"{term}:{info.subgroup_name}" if info.subgroup_name else f"{term}"


class _Block(NamedTuple):
    """One built group: its name, info, matrix, solver map, width and its slice's own fields."""

    name: str
    info: GroupInfo
    matrix: GroupMatrix
    r_inv: NDArray | None
    n_cols: int
    fields: dict[str, Any]


@dataclass
class _BuiltInteraction:
    """One interaction's build: its spec, the spec's groups, each group's block, its records."""

    spec: Any
    result: Any
    blocks: list[_Block]
    records: list[tuple]
    # Per-row group codes for unpenalised-line sz terms without a main group term.
    codes: NDArray | None = None


def _term_test_basis(
    info: GroupInfo, matrix: GroupMatrix, transform: NDArray | None
) -> NDArray | None:
    # A penalized block built directly in its declared columns can acquire
    # another whitening during REML. Its matrix retains the current map.
    retained = getattr(matrix, "R_inv", None)
    if transform is None:
        # Row-compressed blocks (such as Piecewise lines) carry an identity R_inv rather than a smooth basis.
        return None if info.supports_row_compression else retained
    if not transform.shape[1]:
        return None
    basis = info.projection
    if basis is None:
        basis = np.eye(transform.shape[0])
    # A plain dense block already multiplied out its fixed transform.
    return basis if retained is not None else np.linalg.lstsq(transform, basis, rcond=None)[0]


def _priced_group_dimension(
    info: GroupInfo, n_cols: int, group_pricing: str
) -> tuple[int, int | None]:
    """``(p_g, penalty_dim)``: what the penalty prices a group at, and its stamp.

    ``info.penalty_width`` is the width the term spans when its spec withholds columns the
    design cannot identify. ``"rank"`` (default) prices at the emitted, identifiable width with
    stamp ``None``, calibrating the ``sqrt(p_g)`` weight to the group's identifiable df (Yuan &
    Lin 2006; Meier, van de Geer & Buhlmann 2008; Breheny & Huang 2015, sec. 2.1).
    ``"spanned"`` prices at the spanned width, so pruning a dead column is a pure
    reparametrisation. The group-lasso weight and the Breheny-Huang df allocation both read it.
    """
    if info.penalty_width is None or group_pricing == "rank":
        return int(n_cols), None
    return int(info.penalty_width), int(info.penalty_width)


@dataclass
class _Assembly:
    """The design as it is assembled: each group's matrix and slice in build order, and the
    terms the separation scan will read."""

    group_pricing: str
    matrices: list[GroupMatrix] = field(default_factory=list)
    groups: list[GroupSlice] = field(default_factory=list)
    width: int = 0
    separation_records: list[tuple] = field(default_factory=list)
    scan_codes: dict[str, NDArray] = field(default_factory=dict)

    def place(self, block: _Block, feature_name: Any) -> None:
        """Append a block's matrix and its slice at the next free columns."""
        info, n_cols = block.info, block.n_cols
        self.matrices.append(block.matrix)
        priced, penalty_dim = _priced_group_dimension(info, n_cols, self.group_pricing)
        self.groups.append(
            GroupSlice(
                name=block.name,
                term_test_basis=_term_test_basis(info, block.matrix, block.r_inv),
                start=self.width,
                end=self.width + n_cols,
                weight=np.sqrt(priced),
                penalty_dim=penalty_dim,
                feature_name=feature_name,
                ssp_spline=info.uses_ssp,
                constraints=info.constraints,
                monotone_engine=info.monotone_engine,
                **block.fields,
            )
        )
        self.width += n_cols


@dataclass(frozen=True)
class _Build:
    """What every term of one compile reads: the frame, its weights and the build settings."""

    X: EagerFrame
    specs: dict[str, FeatureSpec]
    sample_weight: NDArray
    geometry_weight: NDArray | None
    reporting_weight: NDArray
    model_discrete: bool
    n_bins_config: int | dict[str, int]
    lambda2: float | dict[str, float]
    level_bindings: dict | None
    physical_rows: bool
    separation_boundaries: tuple
    separation_response: NDArray | None
    alias_prune: bool
    eigenbasis_turn: bool
    term_coordinates: bool
    intercept: bool = True
    centre_held_as_scored: bool = False
    separation_offset: NDArray | None = None
    offset_unread: bool = False
    parameter: str = "mean"
    claims: LevelClaims | None = None
    response_ends: tuple = ()
    least_blank_rows: int = 1
    rule_link: str = "log"
    reads_zeros: bool = True

    @cached_property
    def informative(self) -> list[NDArray[np.bool_]]:
        """Return one mask per boundary in ``response_ends`` of positive-weight rows away from it.

        When ``response_ends`` is empty (for example Gamma or Gaussian), returns ``[live]``.
        """
        live, y = self.sample_weight > 0.0, np.asarray(self.separation_response)
        limits = {"zero": 0.0, "one": 1.0, "right-censored": np.inf}
        # Exclude NaN entries (multinomial rows belonging to neither class in the pair) at every boundary.
        return [live & ~((y == limits[end]) | (y != y)) for end in self.response_ends] or [live]

    @cached_property
    def stops(self) -> list[tuple[str, NDArray[np.bool_]]]:
        """Return ``(direction, mask)`` pairs of positive-weight rows that anchor a level.

        ``direction`` is ``"zero"`` when lacking those rows lets the predictor diverge downward
        and ``"one"`` when it diverges upward.
        """
        from superglm.diagnostics.separation import rises_on_zeros

        up = rises_on_zeros(self.parameter, self.rule_link, self.response_ends)
        ways = ["zero" if end == ("one" if up else "zero") else "one" for end in self.response_ends]
        return list(zip(ways or ["zero"], self.informative, strict=True))

    @cached_property
    def evidence(self) -> tuple[NDArray, list[NDArray]] | None:
        """Return ``(cover, seen)`` for claimless-stretch detection, or ``None`` when unavailable.

        ``cover`` is per-row exposure cover (sample weight times exposure, zero where the
        response is ``NaN``). ``seen`` holds one informative-response count array per boundary.
        """
        if not self.response_ends or self.offset_unread:
            return None
        cover, y = self.sample_weight, np.asarray(self.separation_response)
        each = np.ones(1) if self.physical_rows else cover
        seen = [each * at_end for at_end in self.informative]
        # An all-positive stretch is also uninformative for a zero-probability predictor; a
        # standalone zero part already includes that boundary in self.informative.
        if self.parameter in ("zero", "extra_zero") and len(seen) == 1:
            seen.append(each * ((cover > 0.0) & ~self.informative[0]))
        if (offset := self.separation_offset) is not None:
            cover = cover * np.exp(offset - np.max(offset))
        return np.where(y == y, cover, 0.0), seen

    @property
    def scan_curves(self) -> bool:
        """Whether varying-coefficient terms hold their levels' separated curves."""
        return self.separation_response is not None and bool(self.separation_boundaries)

    def claims_at(self, z: NDArray) -> float | None:
        """Return the single value of ``z`` with off-boundary responses, or ``None``."""
        return value_with_claims(z, self.informative) if self.scan_curves else None

    def weight(self, term: Any) -> NDArray | None:
        """The weights a term's build learns from, by the stream its class declares.

        ``"geometry"`` (knots, bins, breaks, centring: learned model geometry),
        ``"reporting"`` (what a parametric or categorical term reports on), and
        the sample weights for every other term.
        """
        stream = getattr(term, "_build_weight", "sample")
        if stream == "geometry":
            return self.geometry_weight
        if stream == "reporting":
            return self.reporting_weight
        return self.sample_weight

    def on_rows(self, kept: NDArray[np.bool_] | None) -> _Build:
        """Return a copy of this build restricted to ``kept`` rows, or ``self`` if ``None``."""
        if kept is None:
            return self
        geometry = self.geometry_weight
        return replace(
            self,
            sample_weight=self.sample_weight[kept],
            geometry_weight=None if geometry is None else geometry[kept],
            reporting_weight=self.reporting_weight[kept],
        )

    def pair(self, ispec: Any) -> tuple[_Build, list[tuple], NDArray[np.bool_] | None]:
        """Resolve an interaction's parent specs and columns for build time.

        Returns ``(build, parents, gap)`` where ``gap`` masks rows with a blank
        continuous parent (or ``None``). Those rows carry zero weight in ``build``
        and a placeholder value during construction before ``_build_interaction``
        zeroes their design rows.
        """
        parents = [
            resolve_interaction_parent_of(ispec, self.specs.get(name), self.X.column_array(name))
            for name in ispec.parent_names
        ]
        # FactorSmooth does not opt in; let its build refuse blanks in either column
        # regardless of any main-effect ``missing=`` setting.
        smooth = isinstance(ispec, FactorSmooth)
        if smooth or not any(takes_blanks(self.specs.get(name)) for name in ispec.parent_names):
            return self, parents, None
        ispec._reads_blanks = True
        gap = unpaired(*(x for _, x in parents))
        if not gap.any():
            return self, parents, None
        live = ~gap & (self.sample_weight > 0.0)
        require_pair(ispec.parent_names, bool(live.any()))
        first = int(np.argmax(live))
        geometry = np.ones(len(gap)) if self.geometry_weight is None else self.geometry_weight
        build = replace(
            self,
            sample_weight=np.where(gap, 0.0, self.sample_weight),
            geometry_weight=np.where(gap, 0.0, geometry),
        )
        return build, [(spec, np.where(gap, x[first], x)) for spec, x in parents], gap


def _number_of(build: _Build, kept: NDArray[np.bool_] | None, name: Hashable) -> NumberScale | None:
    """Return the scale summary of a ``Numeric`` column over rows kept by ``kept`` that have a number.

    Passing ``kept=None`` uses all rows with a number. Matching ``_Build.pair`` keeps
    ``centre`` equal to the paired interaction's centre; returns ``None`` for other terms.
    """
    spec, weight = build.specs.get(cast(str, name)), build.geometry_weight
    if not isinstance(spec, Numeric):
        return None
    z = numbers_of(spec, build.X.column_array(cast(str, name)))
    rows = ~unpaired(z) if kept is None else kept & ~unpaired(z)
    at = build.claims_at(np.where(rows, z, np.nan))
    return number_scale(z[rows], None if weight is None else weight[rows], at)


def _adopt_level_universe(build: _Build, name: str, spec: Any) -> None:
    """Supply level universes the feature cannot discover from its observed rows.

    A column's declared categorical dtype takes precedence over a caller's
    full-frame binding. Both hooks decline when the feature already owns a
    universe; terms without one never gain these hooks.
    """
    declared_categories = build.X.column_declared_categories(name)
    if declared_categories is not None and hasattr(spec, "adopt_dtype_categories"):
        spec.adopt_dtype_categories(declared_categories)
    if build.level_bindings is not None and hasattr(spec, "apply_level_binding"):
        binding = build.level_bindings.get(name)
        if binding is not None:
            spec.apply_level_binding(binding)


@dataclass
class _MainEffect:
    """One main effect as it compiles: its inputs, then its build's output.

    ``n_bins`` is set for a spline that bins at fit time; ``scan`` says the
    separation scan reads its levels; ``points`` is a spline's jumps and kinks.
    ``kept`` masks non-blank rows on non-categorical terms with blanks (``None``
    when all rows are used).
    """

    name: str
    spec: Any
    x_col: NDArray
    weight: NDArray | None
    n_bins: int | None
    scan: bool
    built: Any = None
    points: GroupInfo | None = None
    kept: NDArray[np.bool_] | None = None


def _blanks(build: _Build, order: Sequence[str]) -> dict[str, tuple[Blank | None, NDArray]]:
    """Determine each opted-in term's ``Blank`` state and blank-row mask.

    Skips scanning when no term opts in. Returns ``None`` for ``Blank`` when a
    grouping folds blanks into another group.
    """
    specs, column = cast(dict[str, Any], build.specs), build.X.column_labels
    gaps: dict[str, NDArray[np.bool_]] = {}
    for name in order:
        if takes_blanks(specs[name]):
            if specs[name]._term_kind in NUMBER_KINDS:
                check_values(name, column(name))
            gaps[name] = blank_rows(specs[name], column(name))
    live = build.sample_weight > 0.0
    later = build.parameter if build.least_blank_rows > 1 else None
    held = _level_holders(build, order, gaps) if gaps else {}
    read: dict[str, tuple[Blank | None, NDArray]] = {}
    for name, gap in gaps.items():
        require_value(name, live & ~gap)
        holder, apart = held.get(name, (None, (0, 0)))
        own, n_rows = holder == name, int(np.count_nonzero(gap & live))
        blank = Blank(own, None if own else holder, n_rows, apart=apart, parameter=later)
        read[name] = blank if level_of_a_blank(specs[name]) == LEVEL else None, gap
    return read


def _level_holders(
    build: _Build, order: Sequence[str], gaps: Mapping[str, NDArray[np.bool_]]
) -> dict[str, tuple[str, tuple[int, int]]]:
    """Choose the term holding each eligible ``missing="level"`` term's blank level.

    Returns ``name -> (holder, apart)``; omitted terms lack ``least_blank_rows``
    informative blank rows at some boundary and read the average. Applies the
    holder precedence rule documented in ``features.missing``.
    """
    specs, column = cast(dict[str, Any], build.specs), build.X.column_labels
    live, holders, shared = build.sample_weight > 0.0, {}, []

    @cache
    def may_tell(name: str) -> bool:
        """Return whether ``name`` is an uncapped, complete factor or two-value numeric."""
        kind = getattr(specs[name], "_term_kind", None)
        if kind not in ("numeric", "categorical") or cap_of(specs[name]) is not None:
            return False
        if name in gaps and (gaps[name] & live).any():
            return False
        if kind == "categorical":
            return True
        # Sampling 200 rows rejects multi-valued numerics without scanning the full column.
        x, some = column(name), np.flatnonzero(live)[:200]
        return build.intercept and len(pd.unique(x[some])) <= 2 and len(pd.unique(x[live])) == 2

    for position, name in enumerate(gaps):
        spec, gap = specs[name], gaps[name] & live
        if spec.missing != "level" or not gap.any():
            continue
        sides = [(np.flatnonzero(gap & at), np.flatnonzero(at & ~gap)) for at in build.informative]
        # Under frequency weights, each row contributes its frequency weight to the blank-row count.
        weights = np.ones_like(live) if build.physical_rows else build.sample_weight
        if min(weights[inside].sum() for inside, _ in sides) <= build.least_blank_rows - 1:
            continue
        flag = spec._term_kind == "categorical" and _is_one_level(spec, column(name), live & ~gap)
        for other in () if flag else order:
            if other != name and may_tell(other) and (levels := _told(build, other, sides)):
                marked = _at_levels(specs[other], column(other), levels) & live
                holders[name] = other, _apart(gap, marked)
                break
        else:
            marks = {(end, inside.tobytes()) for end, (inside, _) in enumerate(sides)}
            mass = float(build.sample_weight[gap].sum())
            shared.append((not flag, *_room(spec), -mass, position, name, marks))
    held: list[tuple[str, set]] = []
    for follows, _, _, _, _, name, marks in sorted(shared, key=lambda term: term[:5]):
        holder = next((other for other, theirs in held if follows and marks & theirs), name)
        holders[name] = holder, _apart(gaps[name] & live, gaps[holder] & live)
        if holder == name:
            held.append((name, marks))
    return holders


def _apart(blank: NDArray[np.bool_], marked: NDArray[np.bool_]) -> tuple[int, int]:
    return int(np.count_nonzero(blank & ~marked)), int(np.count_nonzero(marked & ~blank))


def _labels_of(spec: Any, values: Any) -> list:
    """Map raw ``values`` to the grouped level labels that index ``spec``'s coefficients."""
    grouping = getattr(spec, "_grouping", None)
    labels = np.asarray(labelled(spec, values)).tolist()
    if grouping is None:
        return labels
    return [grouping.original_to_group.get(str(label), str(label)) for label in labels]


def _at_levels(spec: Any, x: Any, levels: set) -> NDArray[np.bool_]:
    """Return a boolean mask of rows in ``x`` matching any label in ``levels``."""
    codes, distinct = pd.factorize(x, use_na_sentinel=False)
    return np.array([level in levels for level in _labels_of(spec, distinct)])[codes]


def _is_one_level(spec: Any, x: Any, rows: NDArray[np.bool_]) -> bool:
    some = np.flatnonzero(rows)[:200]
    return all(len(set(_labels_of(spec, pd.unique(x[at])))) < 2 for at in (some, rows))


def _told(build: _Build, name: str, sides: Sequence[tuple[NDArray, NDArray]]) -> set:
    """Return levels of ``name`` that exclusively cover one blank side in ``sides``, or empty.

    Without an intercept, the base level carries no column and cannot hold a level.
    Checks 200 rows per side first to reject non-separating columns cheaply.
    """
    spec, x = cast(Any, build.specs[name]), build.X.column_labels(name)
    clear: list[set] = []
    for size in (200, None):
        found = [[{*_labels_of(spec, pd.unique(x[at[:size]]))} for at in side] for side in sides]
        clear = [inside for inside, outside in found if not inside & outside]
        if not clear:
            return set()
    if not build.intercept and spec.resolve_binding(x, build.weight(spec)).base in clear[0]:
        return set()
    return clear[0]


def _room(spec: Any) -> tuple[bool, float]:
    """Return ``(is_capped, -log_span)`` for ranking holder priority by relativity cap room."""
    cap = cap_on_level(spec)
    return (False, 0.0) if cap is None else (True, float(np.subtract(*cap._predictor_bounds)))


def _say_level_is_free(spec: Any) -> None:
    """Warn at build time when a term's relativity cap does not constrain its blank-row level."""
    cap = cap_of(spec)
    if cap is None or not has_level(spec) or cap_on_level(spec) is not None:
        return
    why = "it is against a given curve" if cap.against is not None else "it reaches interactions"
    warn_feature(
        f"{cap.describe()} does not hold the level of the blank rows ({why}); "
        "that level remains unconstrained.",
        None,
    )


def _average(build: _Build, term: _MainEffect) -> dict[str, Any]:
    """Return the ``Blank`` averaging fields for ``term``, excluding claimless stretches.

    Returns ``{"row", "claimless", "left_out"}``. Stretches are checked only for
    non-numeric terms without a fitted blank level when ``build.evidence`` is available.
    """
    spec, x, weight, stretches = term.spec, term.x_col, term.weight, ()
    here, on, left_out = slice(None) if term.kept is None else term.kept, slice(None), 0
    if not spec._blank.fitted and spec._term_kind != "numeric" and build.evidence:
        (cover, seen), live = build.evidence, build.sample_weight[here] > 0.0
        if spec._term_kind == "ordered":  # Special levels map to NaN, off the curve.
            places, distinct = pd.factorize(x)
            axis = spec._map_to_numeric(spec._resolved_labels(np.asarray(distinct)))[places]
        else:
            axis = where_read(spec, numbers_of(spec, x))
        seen = [held[here][live] for held in seen]
        if stretches := claimless_stretches(axis[live], cover[here][live], seen):
            on = off_stretches(axis, stretches)
            left_out = int(np.count_nonzero(~on & live))
    known = [at_end[here][on] for at_end in build.informative]
    row = _average_row(spec, x[on], None if weight is None else weight[on], known)
    return {"row": row, "claimless": stretches, "left_out": left_out}


def _average_row(
    spec: Any, x: NDArray, weight: NDArray | None, informative: Sequence[NDArray[np.bool_]]
) -> NDArray:
    """Compute the average design row (or ordered level shares) over non-blank ``x``.

    A numeric column whose off-boundary responses all sit at one value evaluates at
    that value. Piecewise and ordered terms with a fitted level use zeros so their
    level measures from base.
    """
    kind, level = spec._term_kind, has_level(spec)
    if kind == "ordered":
        n_levels = len(spec._ordered_levels) - 1
        return np.zeros(n_levels) if level else spec._shares(x, weight, informative)
    if kind == "spline":
        return average_row(spec, x, weight)
    if kind == "piecewise" and level:
        return np.zeros(spec.transform(x[:1]).shape[1] - 1)
    x = numbers_of(spec, x)
    if kind == "numeric" and (at := value_with_claims(x, informative)) is not None:
        return np.array([at])
    return np.average(spec.transform(x)[:, : -1 if level else None], axis=0, weights=weight)


def _main_effect(
    build: _Build, name: str, blanks: dict[str, tuple[Blank | None, NDArray]]
) -> _MainEffect:
    """A main effect's inputs: its spec, its column, the weights it learns from and its route.

    Non-categorical opted-in terms restrict ``x_col`` and ``weight`` to non-blank rows.
    """
    from superglm.dm_builder import resolve_discrete_n_bins, spline_bins

    spec = build.specs[name]
    # The physical-rows rule reaches hosted model geometry too (an
    # OrderedCategorical's inner basis, a hosted Piecewise).
    if isinstance(spec, OrderedCategorical):
        spec._inner_geometry_physical_rows = build.physical_rows
    codes_labels = getattr(spec.build, "__func__", None) is _CATEGORICAL_BUILD
    x_col = build.X.column_labels(name) if codes_labels else build.X.column_array(name)
    if getattr(spec, "_dates_in", None):
        x_col = numbers_of(spec, x_col)
    scan = bool(build.separation_boundaries) and is_free_factor(spec)
    _adopt_level_universe(build, name, spec)
    weight = build.weight(spec)
    bins = _bins_as_built_in(name, spec, spline_bins(spec, build.model_discrete))
    n_bins = resolve_discrete_n_bins(name, spec, build.n_bins_config) if bins else None
    term = _MainEffect(name, spec, x_col, weight, n_bins, scan)
    if name in blanks:
        term.spec._blank, gap = blanks.pop(name)
        if gap.any() and term.spec._term_kind != "categorical":
            term.kept, term.x_col = ~gap, term.x_col[~gap]
            term.weight = None if term.weight is None else term.weight[~gap]
    if isinstance(spec, _SplineBase) and spec.period is not None:
        term.x_col = _round_the_circle(name, spec, term.x_col)
    return term


def _round_the_circle(name: str, spec: _SplineBase, column: NDArray) -> NDArray:
    """Validate a closed term's rules, map its column round the circle, and warn on values read elsewhere."""
    with feature_build_messages(name):
        refuse_rules_off_circle(spec)
        read = on_axis(spec, column)
    said = read_elsewhere(spec, np.asarray(column, dtype=np.float64), read)
    if said is not None:
        warn_feature(said, name)
    return read


def _spline_knots(term: _MainEffect) -> tuple:
    """A binned spline's own build: its knots, penalty and projection, and its QP geometry."""
    spec = cast(_SplineBase, term.spec)
    build_knots = spec.build_knots_and_penalty
    warning_context = (
        {"feature_name": term.name}
        if getattr(build_knots, "__func__", None) is _SPLINE_KNOT_BUILD
        else {}
    )
    omega, n_cols, projection = build_knots(term.x_col, term.weight, term.n_bins, **warning_context)
    # QP monotone constraint metadata (coefficient-space, survives discretization).
    return omega, n_cols, projection, qp_geometry(spec, shape_engine(spec), projection)


def _binned_spline_infos(build: _Build, term: _MainEffect) -> tuple[list[GroupInfo], BinnedRows]:
    """A binned spline's GroupInfos, built on its bin centres, and its binned rows."""
    spec, x_col, weight = cast(_SplineBase, term.spec), term.x_col, term.weight
    omega, n_cols, projection, (constraints, monotone_engine, raw_to_solver_map) = term.built
    bin_centers, bin_idx = discretize_positive_support(
        x_col, cast(int, term.n_bins), weight, bin_knots(spec, x_col, weight)
    )
    spec._one_value_a_bin = one_value_a_bin(
        x_col, bin_centers, bin_idx, cast(int, term.n_bins), weight
    )
    # A bin is read on the basis the unbinned build and prediction read
    # their rows on, under the extrapolation policy.
    B_unique = spec._basis_matrix(bin_centers).toarray()
    exposure_agg = _bincount_levels(bin_idx, build.sample_weight, len(bin_centers))
    info = curve_info(spec, omega, n_cols, projection, B_unique, exposure_agg)
    info.constraints, info.monotone_engine = constraints, monotone_engine
    info.raw_to_solver_map = raw_to_solver_map
    return [info], BinnedRows(B_unique, bin_idx, exposure_agg)


def curve_info(
    spec: _SplineBase,
    omega: NDArray | None,
    n_cols: int,
    projection: NDArray | None,
    rows: NDArray,
    weights: NDArray,
) -> GroupInfo:
    """Build a spline ``GroupInfo`` from projected penalty outputs and raw weighted ``rows``."""
    if getattr(spec, "select", False):
        info = build_select_group_info(spec, None, projection)
        info.structural_ranks = structural_penalty_ranks(spec, info)
        return info
    info = GroupInfo(
        columns=None,
        n_cols=n_cols,
        penalty_matrix=omega,
        reparametrize=(spec.penalty == "ssp"),
        projection=projection,
        penalty_components=getattr(spec, "_penalty_components", None),
    )
    return finish_penalties(spec, info, rows, weights)


def _exact_build(build: _Build, assembly: _Assembly, term: _MainEffect):
    """A main effect's build on its rows: one GroupInfo or a list.

    The built-in builds are replaced by the design's own, which keep the row
    support or codes they find; a subclass override, or a build() patched in
    later, keeps its own build.
    """
    name, spec, x_col, weight = term.name, term.spec, term.x_col, term.weight
    if isinstance(spec, OrderedCategorical):
        return spec._build_with_geometry(
            x_col,
            reporting_weight=build.reporting_weight,
            geometry_weight=weight,
            feature_name=name,
        )
    build_method = getattr(spec.build, "__func__", None)
    if build_method is _CATEGORICAL_BUILD:
        # The scan reads the build's codes; any other build() leaves the scan
        # to code its column itself.
        stops = build.stops if takes_blanks(spec) else ()
        result, row_codes = cast(Categorical, spec)._build_with_codes(
            x_col, sample_weight=weight, feature_name=name, stops=stops
        )
        # Held until the scan, across every other term's build:
        # one byte a row for the usual few levels, not eight.
        if term.scan:
            assembly.scan_codes[name] = row_codes.astype(np.min_scalar_type(len(spec._levels)))
        return result
    if build_method is _SPLINE_BUILD:
        return cast(_SplineBase, spec)._build_with_row_support(
            x_col, sample_weight=weight, precision_weight=build.sample_weight, feature_name=name
        )
    if build_method is _PIECEWISE_BUILD:
        return cast(Piecewise, spec).build(x_col, sample_weight=weight, feature_name=name)
    return spec.build(x_col, sample_weight=weight)


def _resolve_lambda_policies(spec: Any, infos: list[GroupInfo]) -> None:
    """Resolve the spec's lambda_policies onto its infos, as build() does.

    The discrete path builds GroupInfo itself. A single-penalty term gets a
    synthetic ``penalty_components`` so its policy flows through to
    ``build_penalty_components``.
    """
    if getattr(spec, "_lambda_policy", None) is None:
        return
    for info in infos:
        if info.lambda_policies is None:
            info.lambda_policies = spec._resolve_lambda_policies(info)
        if info.penalty_components is None and info.penalty_matrix is not None:
            info.penalty_components = [("wiggle", info.penalty_matrix)]
            info.component_types = {"wiggle": "wiggle"}


def _solver_qp_constraints(spec: Any, name: str, r_inv: NDArray | None, n_cols: int):
    """Return a QP main effect's shape constraints in solver coordinates.

    Returns ``None`` when all rules await a change point's position, or when the
    rules are unmeetable until a searched jump or kink is placed (``given_curve.meetable``).
    """
    raw_builder = getattr(spec, "_build_monotone_constraints_raw", None)
    if raw_builder is None:
        raise RuntimeError(
            f"cannot build QP constraints for feature {name!r}: "
            "its raw constraint geometry is unavailable"
        )
    raw_constraints = level_in_cap(spec, name, with_bends(of_term(raw_builder(), name), spec))
    constraints = raw_constraints if r_inv is None else raw_constraints.compose(r_inv)
    if constraints.n_params != n_cols:
        raise RuntimeError(
            f"QP constraint width for feature {name!r} does not match its solver-coordinate group"
        )
    if not reaches_interactions(spec) and not meetable(name, spec, constraints):
        return None
    waits = not constraints.n_constraints and rules_of(spec).change_points
    return None if waits else constraints


def _sz_turn(build: _Build, info: GroupInfo, name: str, binned, label: Hashable) -> bool:
    """``_sz_supports_population_turn`` for main effect ``name`` beside the sz term on ``label``."""
    return _sz_supports_population_turn(
        info,
        name,
        build.lambda2,
        binned,
        build.X.column_array(label),
        build.sample_weight,
        build.separation_response,
        build.separation_boundaries,
    )


def _widen(info: GroupInfo, kept: NDArray[np.bool_], fill: NDArray) -> None:
    """Expand ``info`` from ``kept`` rows back to full length, placing ``fill`` on other rows."""
    columns, support = info.columns, info.row_support
    if info.cat_codes is not None:
        info.cat_codes = placed(info.cat_codes, kept, -1)
        info.row_support = coded_support(info.cat_codes, ~kept, fill) if fill.any() else None
    if columns is not None:
        place = placed(np.arange(columns.shape[0]), kept, columns.shape[0])
        if sp.issparse(columns):
            one = sp.vstack([columns, sp.csr_matrix(fill[None, :])], format="csr")
            info.columns = gather_rows(one, place)
        else:
            info.columns = np.vstack([np.asarray(columns), fill])[place]
    if isinstance(support, tuple):
        rows, index = support
        info.row_support = np.vstack([rows, fill]), placed(index, kept, len(rows))


def _on_every_row(
    build: _Build, term: _MainEffect, infos: list[GroupInfo], binned: BinnedRows | None
) -> tuple[list[GroupInfo], BinnedRows | None]:
    """Restore blank rows onto ``infos`` and ``binned`` using the average row and any level block."""
    spec, kept = term.spec, cast(NDArray[np.bool_], term.kept)
    row = spec._average_columns() if spec._term_kind == "ordered" else spec._blank.row
    beside = infos[-1] if infos[-1].subgroup_name in ("points", "special") else None
    curve = row[: None if beside is None else -beside.n_cols]
    beside_curve = row[len(curve) :]
    projection = infos[0].projection
    if projection is not None and np.abs(curve @ projection).max(initial=0.0) <= 1e-12:
        curve = np.zeros_like(curve)  # Zero out rounding residue to keep centred columns sparse.
    for info in infos:
        _widen(info, kept, beside_curve if info is beside else curve)
    if binned is not None:
        blank = build.sample_weight[~kept].sum()
        binned = BinnedRows(
            np.vstack([binned.B_unique, curve]),
            placed(binned.bin_idx, kept, len(binned.B_unique)),
            np.append(binned.exposure_agg, blank),
        )
    if spec._blank.fitted:
        codes = np.where(kept, -1, 0)
        infos = [
            *infos,
            GroupInfo(
                columns=None, n_cols=1, cat_codes=codes, penalized=False, subgroup_name=BLOCK
            ),
        ]
    return infos, binned


def _place_main_effect(
    build: _Build, assembly: _Assembly, term: _MainEffect, sz_labels: Sequence[Hashable]
) -> None:
    """Turn a built main effect into groups, place them and hand its spec their solver map.

    ``sz_labels`` are the group columns of the ``sz`` factor smooths on this
    variable, which decide whether its term coordinates hold.
    """
    from superglm.dm_builder import _process_info

    name, spec = term.name, term.spec
    binned = None
    if term.n_bins is not None:
        infos, binned = _binned_spline_infos(build.on_rows(term.kept), term)
    else:
        infos = term.built if isinstance(term.built, list) else [term.built]
    if term.scan:
        # Scanned after the loops, once the spec has learned its levels
        # and the GroupSlices exist for the penalty exemption.
        # A scan that holds the build's codes reads no column.
        column = None if name in assembly.scan_codes else term.x_col
        assembly.separation_records.append(("cat", name, spec, column))
    _resolve_lambda_policies(spec, infos)
    if term.points is not None:
        infos = [*infos, term.points]
    if term.kept is not None:
        infos, binned = _on_every_row(build, term, infos, binned)

    r_inv_parts: list[NDArray] = []
    for info in infos:
        gm, r_inv, n_cols = _process_info(
            info,
            group_name=_group_name(name, info),
            sample_weight=build.sample_weight,
            lambda2=build.lambda2,
            # A point need not be a bin's edge, so its column is read from the rows.
            binned=None if info.subgroup_name in ("points", BLOCK) else binned,
            eigenbasis_turn=build.eigenbasis_turn,
            term_coordinates=build.term_coordinates
            and all(_sz_turn(build, info, name, binned, label) for label in sz_labels),
        )
        # Whether a feature requests SSP must survive REML lambda updates.
        # Interaction blocks have their own coordinate updates.
        if isinstance(gm, (SparseSSPGroupMatrix, DiscretizedSSPGroupMatrix)):
            gm.reparametrize = info.reparametrize
        if info.monotone_engine == "qp":
            info.constraints = _solver_qp_constraints(spec, name, r_inv, n_cols)
        if r_inv is not None:
            r_inv_parts.append(r_inv)
        fields = {"penalized": info.penalized, "subgroup_type": info.subgroup_name}
        assembly.place(_Block(_group_name(name, info), info, gm, r_inv, n_cols, fields), name)

    # Set R_inv on spec for transform/reconstruct
    if r_inv_parts and hasattr(spec, "set_reparametrisation"):
        combined = np.hstack(r_inv_parts) if len(r_inv_parts) > 1 else r_inv_parts[0]
        spec.set_reparametrisation(combined)


def _plan_interactions(
    build: _Build,
    interaction_specs: Mapping[str, Any],
    interaction_order: Sequence[str],
    groups: list[GroupSlice],
    first_tensor_id: int,
    ranged_margins: bool,
) -> tuple[dict[str, tuple[bool, bool, bool]], dict[str, int], int]:
    """Each interaction's binned routes and tensor id, and the bytes a row its builds may hold.

    Discrete tensors are numbered in interaction order before any term
    builds, and every parent column is read here, once, on this thread. Each
    build is priced from its parents' main-effect widths, or a tensor's
    override margins; the pool is sized by the largest
    (``_interaction_build_row_bytes``).
    """
    from superglm.dm_builder import (
        refuse_unsupported_interaction_parents,
        should_discretize_factor_smooth,
        should_discretize_spline_categorical_interaction,
        should_discretize_tensor_interaction,
    )

    specs, model_discrete = build.specs, build.model_discrete
    # Each interaction's (tensor, by-level, factor-smooth) binned route.
    binned_routes: dict[str, tuple[bool, bool, bool]] = {}
    tensor_ids: dict[str, int] = {}
    next_tensor_id = first_tensor_id
    widths: dict = {}
    for g in groups:
        widths[g.feature_name] = widths.get(g.feature_name, 0) + (g.end - g.start)
    build_row_bytes = _INTERACTION_BUILD_ROW_BYTES
    for iname in interaction_order:
        ispec = interaction_specs[iname]
        if not isinstance(ispec, FactorSmooth):
            # A declared spec skips the refusals a (left, right) pair meets in
            # add_interaction, so they run here before any interaction builds.
            left, right = ispec.parent_names
            refuse_unsupported_interaction_parents(
                left, right, specs, ranged_margins=ranged_margins
            )
        for parent in ispec.parent_names:
            build.X.column_array(parent)
        # At most one route asks, by the term's type; the builds read it.
        routes = tuple(
            _bins_as_built_in(iname, ispec, asks)
            for asks in (
                should_discretize_tensor_interaction(ispec, specs, model_discrete),
                should_discretize_spline_categorical_interaction(ispec, specs, model_discrete),
                should_discretize_factor_smooth(ispec, model_discrete),
            )
        )
        binned_routes[iname] = cast("tuple[bool, bool, bool]", routes)
        if routes[0]:
            tensor_ids[iname] = next_tensor_id
            next_tensor_id += 1
        build_row_bytes = max(
            build_row_bytes, _interaction_build_row_bytes(ispec, widths, specs, any(routes))
        )
    return binned_routes, tensor_ids, build_row_bytes


# One parent's stretch on its margin's axis: ``(lo, hi, levels)``, an open end None.
type _Placed = tuple[float | None, float | None, bool]


def _place_stretches(
    build: _Build, interaction_specs: Mapping[str, Any], interaction_order: Sequence[str]
) -> dict[str, tuple[_Placed | None, ...]]:
    """Each interaction's stretch on its margins' axes, with the ends its rows keep.

    Placed from the declared parents, before an ordered term is resolved to its
    spline and its labels are gone, and on this thread, where the warning for a
    dropped end reaches the caller (``kept_stretch``). Two interactions of one
    class over one pair of columns whose stretches come out the same are one
    declaration, and are refused.
    """
    placed: dict[str, tuple[_Placed | None, ...]] = {}
    owners: dict[tuple, str] = {}
    for iname in interaction_order:
        ispec = interaction_specs[iname]
        stretch = getattr(ispec, "_stretch", (None, None))
        if not any(stretch):
            continue
        name = f"Interaction {iname!r}"
        ends: list[_Placed | None] = []
        read: list[Ends | None] = []
        paired, parents, _ = build.pair(ispec)
        weight = paired.weight(ispec)
        for parent, (_, x), declared in zip(ispec.parent_names, parents, stretch):
            if declared is None:
                ends.append(None)
                read.append(None)
                continue
            spec = build.specs[parent]
            if isinstance(spec, _SplineBase) and stretches_to_find(spec):
                spec._support = support(spec, x, np.ones(len(x)) if weight is None else weight)
            found = getattr(spec, "_found", None)
            reports = [] if found is None else found.reports.values()
            at = stretch_at(spec, declared, {r.point: r.position for r in reports})
            read.append(stretch_at(spec, declared, {r.point: r.shown(r.position) for r in reports}))
            ends.append(placed_stretch(parent, spec, x, weight, at, name=name))
        ispec._read_stretch = stretch = (read[0], read[1])
        key = (type(ispec), frozenset(zip(ispec.parent_names, ends)))
        if key in owners:
            raise ValueError(
                f"Interactions {owners[key]!r} and {iname!r} are both "
                f"{stretch_text(ispec.parent_names, stretch, (ends[0], ends[1]))} once the ends "
                "nothing lies beyond are dropped, so the second repeats the first's columns; "
                "declare one"
            )
        owners[key] = iname
        placed[iname] = tuple(ends)
    return placed


def _curve_separation(build: _Build, ispec: Any) -> tuple | None:
    """What a spline-by-factor build needs to hold its levels' separated curves, or ``None``.

    A floor against another model's curves holds them where a flat curve could not follow them.
    The last two elements are the factor's relativity cap when it reaches interactions, or ``None``,
    and whether held all-zero ranges leave their rows out of the fit.
    """
    parents = (rules_of(build.specs.get(name)) for name in ispec.parent_names)
    rules = [rules_of(ispec), *(each for each in parents if each.reaches_interactions)]
    floored = any(each.against and each.hold_from_below for each in rules)
    if floored or not (build.scan_curves and isinstance(ispec, SplineCategorical)):
        return None
    spline = build.specs.get(ispec.spline_name)
    # Unwrap an OrderedCategorical main effect to its underlying spline basis.
    spline = getattr(spline, "_basis_spline", spline)
    factor = rules_of(build.specs.get(ispec.cat_name))
    caps = [rule for rule in factor if rule.kind == "cap" and factor.reaches_interactions]
    return (
        build.separation_response,
        build.sample_weight,
        build.separation_boundaries,
        isinstance(build.specs.get(ispec.cat_name), Categorical),
        spline if isinstance(spline, _SplineBase) else None,
        build.centre_held_as_scored,
        build.separation_offset,
        next(iter(caps), None),
        build.reads_zeros,
    )


def _free_levels(build: _Build, ispec: Any) -> bool:
    """Whether a spline-by-factor term's factor enters the model with unpenalised levels.

    A random effect's levels are shrunk and a selection penalty may shrink any
    level (``alias_prune=False``), so neither duplicates an unpenalised
    constant direction from the curve.
    """
    return build.alias_prune and isinstance(build.specs.get(ispec.cat_name), Categorical)


def _cell_evidence(build: _Build, specs: dict, names: Sequence) -> list[NDArray[np.bool_]]:
    """NEON: Return the masks of rows a cell of two factors needs for an estimate, one per direction.

    NEON: Only a blank that reads a factor's average asks. A cap on a factor that reaches the cells
    holds them along the directions it bounds, so a cell needs no such rows there.
    """
    factors = [specs[name] for name in names]
    if not any(map(reads_average, factors)):
        return []
    capped = [(f, set(f._non_base)) for f in factors if reaches_interactions(f)]
    return [
        rows
        for way, rows in build.stops
        if not any(levels <= f._bounded_levels(levels, way) for f, levels in capped)
    ]


def _exact_interaction_build(
    build: _Build, ispec: Any, x1: NDArray, x2: NDArray, parent_specs: dict, weight, margins
):
    """An interaction's GroupInfos built on its rows.

    A built-in build asks the solver's weights whether its rows identify a
    penalty's null directions (``_rows_identify``); any other build() keeps
    its own, and its product is scanned. ``margins`` holds each parent's
    margin on a stretch (``margins_on_stretches``).
    """
    kwargs: dict[str, Any] = {"sample_weight": weight}
    if getattr(ispec, "accepts_alias_prune_flag", False):
        # A fit-time rule (such as a relativity cap) on the crossing or either parent limits
        # what a main effect can absorb from a cell, so no occupied cell is dropped as a copy.
        capped = any(rules_of(parent_specs[each]) for each in ispec.parent_names) or rules_of(ispec)
        kwargs["alias_prune"] = build.alias_prune and not capped
        kwargs["informative"] = _cell_evidence(build, parent_specs, ispec.parent_names)
    separation = _curve_separation(build, ispec)
    if separation is not None:
        kwargs["separation"] = separation
    build_method = getattr(ispec.build, "__func__", None)
    if build_method is _TENSOR_BUILD:
        # The product on its occupied cells, never over every row when it repeats.
        return cast(TensorInteraction, ispec)._build_exact(
            x1,
            x2,
            parent_specs,
            on_cells=True,
            precision_weight=build.sample_weight,
            intercept=build.intercept,
            margins=margins,
            **kwargs,
        )
    if build_method is _SPLINE_BY_LEVEL_BUILD:
        return ispec.build(
            x1,
            x2,
            parent_specs,
            precision_weight=build.sample_weight,
            margin=margins[0],
            own_effect=_free_levels(build, ispec),
            **kwargs,
        )
    return ispec.build(x1, x2, parent_specs, **kwargs)


def _interaction_blocks(
    build: _Build, iname: str, ispec: Any, result: Any, binned: BinnedRows | None
) -> list[_Block]:
    """An interaction's groups as blocks: its one group, its subgroups, or one per level."""
    from superglm.dm_builder import _process_info

    kwargs: dict[str, Any] = dict(
        sample_weight=build.sample_weight,
        lambda2=build.lambda2,
        binned=binned,
        eigenbasis_turn=build.eigenbasis_turn,
        term_coordinates=build.term_coordinates,
    )
    if not isinstance(result, list):
        # Single group (CategoricalInteraction, NumericCategorical,
        # NumericInteraction, PolynomialInteraction, TensorInteraction)
        block = _process_info(result, group_name=iname, **kwargs)
        return [_Block(iname, result, *block, {"penalized": True, "interaction": True})]
    if any(info.subgroup_name is not None for info in result):
        # A decomposed tensor's subgroups share one basis and its support.
        kwargs["ssp_supports"] = {}
        blocks = []
        for info in result:
            name = _group_name(iname, info)
            fields = {"penalized": info.penalized, "subgroup_type": info.subgroup_name}
            block = _process_info(info, group_name=name, **kwargs)
            blocks.append(_Block(name, info, *block, {**fields, "interaction": True}))
        return blocks
    # Per-level groups (SplineCategorical, PolynomialCategorical)
    blocks = []
    for level, info in zip(ispec._non_base, result):
        name = _group_name(iname, info, level)
        block = _process_info(info, group_name=name, **kwargs)
        fields = {"penalized": True, "interaction": True, "level": level}
        blocks.append(_Block(name, info, *block, fields))
    return blocks


def _built_separation_records(iname: str, ispec: Any) -> list[tuple]:
    """The separation records a varying-coefficient interaction leaves once built.

    A spline-by-factor term records the curves it held. A numeric-by-factor or
    polynomial-by-factor term clears any earlier ranges because per-level slopes are
    scanned from the built design (``separation.separated_slopes``).
    """
    if isinstance(ispec, SplineCategorical) and ispec._separated_curves:
        left_out, ispec._left_out = ispec._left_out, []
        return [("curve", iname, ispec._separated_curves, left_out)]
    if isinstance(ispec, NumericCategorical | PolynomialCategorical):
        ispec._separated_ranges, ispec._separated_places = {}, {}
    return []


def _on_a_zero_row(rows: NDArray, index: NDArray, gap: NDArray[np.bool_]) -> tuple:
    return np.concatenate([rows, np.zeros_like(rows[:1])]), np.where(gap, len(rows), index)


def _zero_rows(infos: Iterable[GroupInfo], gap: NDArray[np.bool_]) -> None:
    """Zero out ``gap`` rows in place across an interaction's built ``GroupInfo`` blocks."""
    done: dict[tuple, tuple] = {}
    for info in infos:
        columns, support = info.columns, info.row_support
        if info.spline_cat_mask is not None:
            if info.spline_cat_bin_idx_is_level:  # One entry per row of spline_cat_mask.
                info.spline_cat_bin_idx = info.spline_cat_bin_idx[~gap[info.spline_cat_mask]]
            info.spline_cat_mask = info.spline_cat_mask & ~gap
            continue
        # Tensor subgroups share one basis and support object; transform each once.
        shared = id(columns), id(support)
        if shared not in done:
            if sp.issparse(columns):
                columns = sp.csr_matrix(sp.diags_array((~gap).astype(np.float64)) @ columns)
            elif columns is not None:
                columns = np.where(gap[:, None], 0.0, np.asarray(columns))
            if isinstance(support, tuple):
                support = _on_a_zero_row(*support, gap)
            done[shared] = columns, support
        info.columns, info.row_support = done[shared]


def _zero_bins(tensor: DiscreteTensorBuildResult, gap: NDArray[np.bool_]) -> None:
    """Route ``gap`` rows of a binned tensor onto an appended zero bin on each axis."""
    for rows, index in (("B_joint", "pair_idx"), ("B1_unique", "idx1"), ("B2_unique", "idx2")):
        table, at = _on_a_zero_row(getattr(tensor, rows), getattr(tensor, index), gap)
        setattr(tensor, rows, table)
        setattr(tensor, index, at)
    if (raw := tensor.raw_channels) is not None:
        bands = ("offsets1", "values1", "offsets2", "values2")
        zeros = {name: np.zeros_like(getattr(raw, name)[:1]) for name in bands}
        longer = {name: np.concatenate([getattr(raw, name), zeros[name]]) for name in bands}
        tensor.raw_channels = replace(raw, **longer)


def _build_interaction(
    build: _Build,
    iname: str,
    ispec: Any,
    routes: tuple[bool, bool, bool],
    tensor_id: int,
    placed: tuple[_Placed | None, ...] | None,
) -> _BuiltInteraction:
    """One interaction's groups: its spec's build and each group matrix (no shared state).

    ``placed`` is the interaction's stretch on its margins' axes (``_place_stretches``).
    """
    from superglm.dm_builder import resolve_discrete_n_bins

    p1, p2 = ispec.parent_names
    build, ((spec1, x1), (spec2, x2)), gap = build.pair(ispec)
    specs, sample_weight, n_bins_config = build.specs, build.sample_weight, build.n_bins_config
    weight = build.weight(ispec)
    # Centre the curve margin on the fitting weights for SplineNumeric.
    along = sample_weight if isinstance(ispec, SplineNumeric) else weight
    declared = (specs.get(p1), x1, along), (specs.get(p2), x2, weight)
    if isinstance(ispec, SplineNumeric):
        ispec._claims_at = build.claims_at(x2)
    read_given_crossing(ispec, iname, build.parameter, declared)
    records: list[tuple] = []
    if isinstance(ispec, SplineCategorical):
        ispec._axis_names = axis_names(specs.get(p1))
    if build.separation_boundaries and isinstance(ispec, CategoricalInteraction):
        records.append(("inter", iname, spec1, spec2, x1, x2, p1, p2))
    if spec1 is specs.get(p1) and spec2 is specs.get(p2):
        parent_specs: dict = specs
    else:
        parent_specs = {**specs, p1: spec1, p2: spec2}
    tensor, by_level, factor_smooth = routes
    margins = (None, None)
    if placed is not None:
        parents = ((p1, spec1, x1), (p2, spec2, x2))
        name = f"Interaction {iname!r}"
        margins = margins_on_stretches(ispec, parents, weight, name=name, placed=placed)
    binned = None
    if factor_smooth:
        n_bins = resolve_discrete_n_bins(p1, ispec, n_bins_config)
        result = ispec.build_discrete(x1, x2, parent_specs, n_bins, sample_weight=weight)
    elif tensor:
        n_bins_pair = (
            resolve_discrete_n_bins(p1, specs[p1], n_bins_config),
            resolve_discrete_n_bins(p2, specs[p2], n_bins_config),
        )
        tensor_build: DiscreteTensorBuildResult = ispec.build_discrete(
            x1,
            x2,
            parent_specs,
            n_bins_pair,
            sample_weight=weight,
            precision_weight=sample_weight,
            intercept=build.intercept,
            margins=margins,
        )
        if gap is not None:
            _zero_bins(tensor_build, gap)
        result = tensor_build.infos
        exposure_agg = np.bincount(
            tensor_build.pair_idx, weights=sample_weight, minlength=tensor_build.B_joint.shape[0]
        )
        binned = BinnedRows(
            tensor_build.B_joint,
            tensor_build.pair_idx,
            exposure_agg,
            tensor=tensor_build,
            tensor_id=tensor_id,
        )
    elif by_level:
        result = ispec.build_discrete(
            x1,
            x2,
            parent_specs,
            resolve_discrete_n_bins(p1, specs[p1], n_bins_config),
            sample_weight=weight,
            separation=_curve_separation(build, ispec),
            precision_weight=sample_weight,
            margin=margins[0],
            own_effect=_free_levels(build, ispec),
        )
    else:
        result = _exact_interaction_build(build, ispec, x1, x2, parent_specs, weight, margins)
    records.extend(_built_separation_records(iname, ispec))
    if gap is not None:
        _zero_rows(result if isinstance(result, list) else [result], gap)
    blocks = _interaction_blocks(build, iname, ispec, result, binned)
    codes = None
    # Beside a main term on the group column (warned as redundant), every level keeps its curve
    # because an unpenalised group term would absorb curveless levels.
    if _has_free_lines(ispec) and ispec.group not in specs:
        codes = cast(FactorSmoothGroupMatrix, blocks[0].matrix).codes
        if build.claims is not None:
            blocks = _curves_with_claims(build, build.claims, ispec, blocks[0])
    return _BuiltInteraction(ispec, result, blocks, records, codes)


def _has_free_lines(ispec: Any) -> bool:
    """Return whether ``ispec`` is an ``sz`` ``FactorSmooth`` with unpenalised per-level lines."""
    return isinstance(ispec, FactorSmooth) and ispec.basis == "sz" and not ispec._selects_lines


def _curves_with_claims(
    build: _Build, claims: LevelClaims, spec: FactorSmooth, block: _Block
) -> list[_Block]:
    """Restrict an ``sz`` block to levels qualifying for a curve and record per-level totals.

    Excludes levels flagged by ``levels_short_of_claims`` and any level without a curve on the
    mean predictor; returns an empty list when fewer than two curves remain.
    """
    from superglm.diagnostics.separation import levels_short_of_claims

    design, weights = cast(FactorSmoothGroupMatrix, block.matrix), build.sample_weight
    short, held = levels_short_of_claims(design, claims, weights)
    short |= pd.Index(spec._levels).isin(claims.without.get(spec.group, ()))
    curves = spec._leave_curves(design, short)
    if spec._curveless:
        exposure = weights
        if (offset := build.separation_offset) is not None:
            exposure = weights * np.exp(offset - np.max(offset))
        *totals, amounts = (
            np.bincount(design.codes, weights=part, minlength=design.n_levels)
            for part in (None, weights, exposure, claims.held[0])
        )
        held = np.asarray([amounts], dtype=np.float64) if held is None else held
        spec._level_totals = np.stack([*totals, held.min(axis=0)]).astype(np.float64)
    spec._level_claims = None if held is None else held[0]
    return [] if curves is None else [block._replace(matrix=curves, n_cols=curves.shape[1])]


def _level_block(
    build: _Build, iname: str, term: _BuiltInteraction, terms: Sequence[tuple[str, Any]]
) -> _Block | None:
    """Build the curveless-level block carried by the last ``sz`` term on ``spec.group``.

    Holds one indicator column per level left curveless by every ``sz`` term on that group
    (or a placeholder column if no curves remain); returns ``None`` when the term keeps
    curves and owns no level columns.
    """
    spec = term.spec
    if term.codes is None or build.claims is None or not spec._curveless:
        return None
    beside = [(name, t) for name, t in terms if _has_free_lines(t) and t.group == spec.group]
    if iname == beside[-1][0]:
        held = set.intersection(*({t._levels[c] for c in t._curveless} for _, t in beside))
        spec._level_columns = tuple(c for c in spec._curveless if spec._levels[c] in held)
    if term.blocks and not spec._level_columns:
        return None
    free = build.claims.on_mean and not build.claims.boundaries
    pulled = cast(NDArray, spec._level_claims) == 0.0 if free else np.ones(len(spec._levels))
    info = spec._level_info(term.codes, build.claims.weight(), pulled)
    [block] = _interaction_blocks(build, iname, spec, [info], None)
    return block if term.blocks else block._replace(name=iname)


def _group_factors(build: _Build, assembly: _Assembly, term: _BuiltInteraction) -> tuple:
    """Return ``Categorical`` main terms that are constant within every level of ``term``.

    Empty when ``term`` has no curves; otherwise those factors lie in the span of the
    unpenalised per-curve intercepts.
    """
    from superglm.solvers._structured.selection import _parent_codes

    if term.codes is None or not term.blocks:
        return ()
    return tuple(
        group.feature_name
        for group, matrix in zip(assembly.groups, assembly.matrices, strict=True)
        if isinstance(build.specs.get(group.feature_name), Categorical)
        and isinstance(matrix, CategoricalGroupMatrix)
        and _parent_codes(term.codes, matrix.codes, len(term.spec._levels)) is not None
    )


def _disclose_unidentified_bilinear(build: _Build, iname: str, term: _BuiltInteraction) -> None:
    """Warn that a decomposed tensor has no bilinear group, and why (``_build_group_infos``)."""
    spec = term.spec
    if not (isinstance(spec, TensorInteraction) and spec._decompose):
        return
    if any(info.subgroup_name == "bilinear" for info in term.result):
        return
    bilinear, wiggly = f"{iname}:bilinear", f"{iname}:wiggly"
    if spec._flat_margins:
        flat = " and ".join(repr(name) for name in spec._flat_margins)
        warn_caller(
            f"Interaction {iname!r} (decompose=True) has no {bilinear!r} group: the flat stretch "
            f"of {flat} is held in this interaction too (.with_interactions), which leaves that "
            f"margin no line to form the bilinear product with. {wiggly!r} holds the whole "
            f"term under both margins' penalties, and {bilinear!r} stays a known name that "
            "selects nothing."
        )
        return
    if spec._closed_margins:
        warn_caller(
            f"Interaction {iname!r} (decompose=True) has no {bilinear!r} group because a closed "
            f"curve with period= ({' and '.join(map(repr, spec._closed_margins))}) has no "
            f"straight-line part; {wiggly!r} holds the whole term."
        )
        return
    held = (
        "constant on the training rows up to rounding, which the intercept already carries"
        if build.intercept
        else "zero on the training rows up to rounding"
    )
    warn_caller(
        f"Interaction {iname!r} (decompose=True) has no {bilinear!r} group in this fit: the "
        f"product of its margins' lines is {held}, so the rows do not identify it. "
        f"{wiggly!r} holds the whole term, and {bilinear!r} stays a known name "
        "that selects nothing. To fit a bilinear part, train on rows where that product varies."
    )


def _hold_interaction_transform(term: _BuiltInteraction) -> None:
    """Hand an interaction's spec its groups' maps to solver coordinates, in its own form.

    One matrix of subgroups side by side, one map per level, or a single
    group's own map.
    """
    ispec = term.spec
    if not hasattr(ispec, "set_reparametrisation"):
        return
    if not isinstance(term.result, list):
        block = term.blocks[0]
        if hasattr(block.matrix, "R_inv"):
            ispec.set_reparametrisation(block.matrix.R_inv)
        elif block.r_inv is not None:
            ispec.set_reparametrisation(block.r_inv)
    elif any(info.subgroup_name is not None for info in term.result):
        parts = [block.r_inv for block in term.blocks if block.r_inv is not None]
        if parts:
            ispec.set_reparametrisation(np.hstack(parts))
    else:
        by_level: dict[Hashable, NDArray] = {
            block.fields["level"]: block.r_inv for block in term.blocks if block.r_inv is not None
        }
        if by_level:
            ispec.set_reparametrisation(by_level)


def compile_predictor_design(
    X: EagerFrame,
    sample_weight: NDArray,
    *,
    geometry_weight: NDArray | None,
    reporting_weight: NDArray,
    specs: Mapping[str, FeatureSpec],
    feature_order: Sequence[str],
    interaction_specs: Mapping[str, Any],
    interaction_order: Sequence[str],
    pending_interactions: Sequence[tuple[str, str]],
    model_discrete: bool,
    n_bins_config: int | dict[str, int],
    lambda2: float | dict[str, float],
    level_bindings: dict | None = None,
    physical_rows: bool = False,
    separation_boundaries: tuple = (),
    group_pricing: str = "rank",
    alias_prune: bool = True,
    own_specs: bool = True,
    first_tensor_id: int = 0,
    ranged_margins: bool = False,
    separation_response: NDArray | None = None,
    eigenbasis_turn: bool = True,
    term_coordinates: bool = False,
    intercept: bool = True,
    centre_held_as_scored: bool = False,
    separation_offset: NDArray | None = None,
    offset_unread: bool = False,
    parameter: str = "mean",
    claims: LevelClaims | None = None,
    response_ends: tuple = (),
    least_blank_rows: int = 1,
    rule_link: str = "log",
    reads_zeros: bool = True,
) -> CompiledPredictorDesign:
    """Compile an owned design without resolving scalar likelihood concerns.

    ``geometry_weight`` is the weights learned geometry follows (an all-rows
    indicator or ``None`` for physical rows, else ``sample_weight``), and
    ``physical_rows`` the same rule as the boolean hosted specs are stamped
    with; the caller's weight contract decides both.  ``reporting_weight`` is
    what parametric and categorical terms report on: a Polynomial's
    standardisation, a Categorical's and an OrderedCategorical's reporting.
    Each term's class declares which of the three streams it learns from
    (``_Build.weight``).

    ``separation_boundaries`` is the caller's response-boundary tuple (empty
    for no scan); the recorded terms come back on
    ``CompiledPredictorDesign.separation_records``.  ``separation_response``
    lets a spline-by-factor term hold a level's separated curve directions at
    their smooth continuation while it builds, recording ``("curve", name,
    curves, rows left out of the fit)``, where ``separation_offset``, a log link's,
    is part of a row's exposure; ``centre_held_as_scored=True`` centres a level's
    curve held past its last response on the curve as scored, so the level's main effect
    is its average relativity as predicted (``SplineCategorical._centred_as_scored``).
    SuperLSS keeps the shared centring.  Each spline curve is centred, and any
    cap or anchor is stated, over ``geometry_weight``.  ``parameter`` names the
    predictor whose own curves a cap against a fitted model reads, and
    ``rule_link`` names that predictor's link, on which cap, step-limit and
    anchor values are interpreted (``read_on_link``).  ``reads_zeros=False`` holds a level's
    curves without dropping all-zero rows from the fit, so a hurdle's ``zero`` predictor still
    sees them.  ``claims`` supplies per-row response counts determining which ``sz`` levels
    qualify for a curve of their own (``None`` keeps every level's curve).  ``group_pricing``
    and ``alias_prune`` are as ``build_design_matrix`` documents them; ``ranged_margins`` as
    ``refuse_unsupported_interaction_parents``.  ``eigenbasis_turn=False``
    keeps every raw block in its declared coordinates (``_process_info``).
    ``term_coordinates=True`` holds each main effect that declares its
    penalty's null basis in null-explicit term coordinates (``_process_info``);
    scalar SuperGLM's penalty algebra reads them.  ``intercept=False`` says the
    predictor has none: a tensor's null products are not centred against one
    (``_rows_identify_null_products``).

    ``response_ends`` names the response boundaries at which a level can separate
    regardless of the separation policy (``separation_boundaries`` is empty under
    ``"ignore"``). Together with ``separation_response`` and ``least_blank_rows``,
    it determines whether blank rows carry enough evidence for a level
    (``_level_holders``). ``offset_unread`` signals a varying offset that shifts
    the chance of an informative response without acting as a log-link exposure
    in ``separation_offset`` (such as on a non-log link, a later parameter, or a
    multinomial class-odds predictor), disabling claimless-stretch exclusion in
    ``_average``.

    ``first_tensor_id`` numbers this design's discrete tensors from that
    value; equal ids share marginals, so a caller pairing two compiled designs
    in one Gram numbers them apart.  ``own_specs=True`` (default) clones the
    spec graph, as a frozen predictor needs; scalar SuperGLM passes ``False``
    for ``build_design_matrix``'s in-place contract.
    """
    again = partial(compile_predictor_design, **locals())
    # dm_builder imports this module at module scope, so these stay local:
    # hoisted, they raise a partially-initialized-module ImportError.
    from superglm.dm_builder import (
        add_interaction,
        validate_fitted_group_names,
        validate_term_name_namespace,
    )

    n = len(sample_weight)
    if own_specs:
        (
            specs,
            feature_order,
            interaction_specs,
            interaction_order,
            pending_interactions,
        ) = _clone_specification_graph(
            specs,
            feature_order,
            interaction_specs,
            interaction_order,
            pending_interactions,
        )
    else:
        # ``own_specs=False`` writes learned state back through these containers
        # and empties ``pending_interactions``, so it needs the caller's own
        # mutable ``dict``/``list``; the casts state that requirement.
        specs = cast("dict[str, FeatureSpec]", specs)
        feature_order = cast("list[str]", feature_order)
        interaction_specs = cast("dict[str, Any]", interaction_specs)
        interaction_order = cast("list[str]", interaction_order)
        pending_interactions = cast("list[tuple[str, str]]", pending_interactions)
    read_on_link({**specs, **interaction_specs}, rule_link, parameter)

    build = _Build(
        X=X,
        specs=specs,
        sample_weight=sample_weight,
        geometry_weight=geometry_weight,
        reporting_weight=reporting_weight,
        model_discrete=model_discrete,
        n_bins_config=n_bins_config,
        lambda2=lambda2,
        level_bindings=level_bindings,
        physical_rows=physical_rows,
        separation_boundaries=separation_boundaries,
        separation_response=separation_response,
        alias_prune=alias_prune,
        eigenbasis_turn=eigenbasis_turn,
        term_coordinates=term_coordinates,
        intercept=intercept,
        centre_held_as_scored=centre_held_as_scored,
        separation_offset=separation_offset,
        offset_unread=offset_unread,
        parameter=parameter,
        claims=claims,
        response_ends=response_ends,
        least_blank_rows=least_blank_rows,
        rule_link=rule_link,
        reads_zeros=reads_zeros,
    )
    designs = [(specs, interaction_specs.values())]
    refuse = partial(refuse_blanks, X, designs)
    mark_dates(X, designs)
    with naming_blanks(X, designs):
        check_numbers(X, designs)
    assembly = _Assembly(group_pricing)
    sz_groups: dict[str, list[str]] = {}
    for ispec in interaction_specs.values():
        if _has_free_lines(ispec):
            sz_groups.setdefault(ispec.variable, []).append(ispec.group)
    blanks = _blanks(build, feature_order)
    for name in feature_order:
        term = _main_effect(build, name, blanks)
        rows = build.on_rows(term.kept)
        # A build's messages are emitted from this frame, so they name the
        # compile's caller (``feature_build_messages``).
        with feature_build_messages(name, refuse):
            number = partial(_number_of, build, term.kept)
            read_given(term.spec, name, parameter, term.x_col, number)
            term.built = (
                _exact_build(rows, assembly, term) if term.n_bins is None else _spline_knots(term)
            )
            say_free_levels(term.spec)
            _say_level_is_free(term.spec)
            if points_of(term.spec):
                term.points = points_block(term.spec, term.x_col, rows.sample_weight)
            blank = getattr(term.spec, "_blank", None)
            if blank is not None and term.spec._term_kind != "categorical":
                average, ends = _average(build, term), None
                if isinstance(term.spec, Numeric):
                    x = numbers_of(term.spec, term.x_col)
                    ends = float(x.min()), float(x.max())
                term.spec._blank = replace(blank, ends=ends, **average)
        _place_main_effect(build, assembly, term, sz_groups.get(name, ()))

    # Resolve pending interactions from constructor
    for pair in pending_interactions:
        if f"{pair[0]}:{pair[1]}" not in interaction_specs and (
            f"{pair[1]}:{pair[0]}" not in interaction_specs
        ):
            add_interaction(pair[0], pair[1], specs, interaction_specs, interaction_order)
    pending_interactions.clear()
    routes, tensor_ids, build_row_bytes = _plan_interactions(
        build,
        interaction_specs,
        interaction_order,
        assembly.groups,
        first_tensor_id,
        ranged_margins,
    )

    placed = _place_stretches(build, interaction_specs, interaction_order)

    def build_interaction(iname: str) -> _BuiltInteraction:
        ispec = interaction_specs[iname]
        return _build_interaction(
            build, iname, ispec, routes[iname], tensor_ids.get(iname, -1), placed.get(iname)
        )

    # Interactions read their parents' learned state and write only their
    # own, so they build on the pool (``_parallel.pooled_map``); the design
    # is assembled from them in interaction order, as the serial loop did.
    built = pooled_map(build_interaction, list(interaction_order), build_row_bytes * n)
    ordered = [(name, interaction_specs[name]) for name in interaction_order]
    try:
        for iname, term in zip(interaction_order, built, strict=True):
            assembly.separation_records.extend(term.records)
            levels = _level_block(build, iname, term, ordered)
            if term.codes is not None:
                term.spec._group_factors = _group_factors(build, assembly, term)
            for block in (*term.blocks, *([] if levels is None else [levels])):
                assembly.place(block, iname)
            _hold_interaction_transform(term)
            _disclose_unidentified_bilinear(build, iname, term)
            if isinstance(ispec := term.spec, SplineNumeric) and ispec._given[1] is not None:
                say_apart(iname, ispec.feat2_name, ispec._number, ispec._given[1])
    except ValueError:
        refuse()
        raise
    finally:
        # A raise in the loop leaves the generator parked inside the pool's
        # BLAS scope; closing it restores the BLAS policy and stops the pool.
        built.close()

    attach_reaching_rows(specs, interaction_specs, assembly.groups, assembly.matrices)
    attach_interaction_rows(specs, interaction_specs, assembly.groups, assembly.matrices)
    validate_term_name_namespace(specs, interaction_specs)
    validate_fitted_group_names(assembly.groups)
    if any(getattr(spec, "_blank_shares", None) for spec in interaction_specs.values()):
        certify_level_partitions(assembly.matrices, n, shared_only=True)
    compiled = CompiledPredictorDesign(
        design=DesignMatrix(assembly.matrices, n, assembly.width),
        groups=tuple(assembly.groups),
        specs=MappingProxyType(specs),
        feature_order=tuple(feature_order),
        interaction_specs=MappingProxyType(interaction_specs),
        interaction_order=tuple(interaction_order),
        separation_records=tuple(assembly.separation_records),
        again=again if any(map(stretches_to_find, specs.values())) else None,
    )
    compiled.scan_codes.update(assembly.scan_codes)
    return compiled
