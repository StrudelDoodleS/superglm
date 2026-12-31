"""
Core types and protocols.

Every feature spec (Spline, Categorical, Numeric) implements FeatureSpec.
The solver never sees feature types — only GroupInfo objects.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

if TYPE_CHECKING:
    from superglm.solvers.scop import SCOPSolverReparam


# ── Linear inequality constraints ──────────────────────────────
@dataclass
class LinearConstraintSet:
    """Linear inequality constraints: A @ theta >= b.

    Generic constraint representation, not spline-specific. The QP solver
    operates on these without knowing which basis produced them.

    Parameters
    ----------
    A : NDArray
        Constraint matrix, shape (n_constraints, n_params).
    b : NDArray
        Right-hand side, shape (n_constraints,).
    linked : tuple of (group name, NDArray)
        The rows' entries on other groups' columns, for rows that sit on more
        than one group: ``A @ theta + sum(part @ theta_of(name)) >= b``, where
        ``A`` holds the entries on the group that carries the set. Each part
        has shape (n_constraints, that group's size), in that group's solver
        coordinates.
    n_equal : int
        How many of the first rows are equalities: pairs of a row and its
        opposite, bounded by zero.
    bends : NDArray, optional
        The rows that only a bend moves, True where a row is zero on every
        straight line of the carrying group's spline
        (``_shape_rule_rows.reads_only_bends``). ``None`` where no term says.
    """

    A: NDArray
    b: NDArray
    linked: tuple[tuple[str, NDArray], ...] = ()
    n_equal: int = 0
    bends: NDArray | None = None

    @property
    def n_constraints(self) -> int:
        return self.A.shape[0]

    @property
    def n_params(self) -> int:
        return self.A.shape[1]

    @property
    def whole(self) -> NDArray:
        """Return the constraint rows across the carrying group and all linked groups."""
        return np.hstack([self.A, *(part for _, part in self.linked)])

    def is_feasible(
        self, theta: NDArray, tol: float = -1e-10, linked: Mapping[str, NDArray] | None = None
    ) -> bool:
        """Check whether theta satisfies all constraints (A @ theta >= b).

        ``linked`` gives the coefficients of each other group the rows sit on, by name.
        """
        slack = self.A @ theta - self.b
        for name, part in self.linked:
            if linked is None or name not in linked:
                raise ValueError(
                    f"these rows also sit on group {name!r}; pass its coefficients in linked="
                )
            slack = slack + part @ linked[name]
        return bool(np.all(slack >= tol))

    def compose(self, P: NDArray) -> LinearConstraintSet:
        """Map the carrying group's columns through a projection: A_new = A @ P.

        ``b`` and the parts on other groups, which have their own coordinates, are unchanged.
        """
        return replace(self, A=self.A @ P, b=self.b.copy())


# The ``LambdaPolicy.mode`` values.
LAMBDA_POLICY_MODES = ("estimate", "fixed")


# ── Per-component lambda control ────────────────────────────────
@dataclass(frozen=True)
class LambdaPolicy:
    """Per-penalty-component lambda control for REML.

    Two modes:
    - ``estimate``: lambda optimised by REML, initialised from ``lambda2_init``.
    - ``fixed(value)``: lambda held at ``value`` throughout fitting.

    ``off()`` is sugar for ``fixed(0.0)`` — the penalty component contributes
    nothing to the penalty matrix.
    """

    mode: Literal["estimate", "fixed"]
    value: float | None = None

    def __post_init__(self):
        if self.mode == "fixed" and self.value is None:
            raise ValueError("LambdaPolicy(mode='fixed') requires a value")
        if self.mode not in LAMBDA_POLICY_MODES:
            raise ValueError(f"Invalid LambdaPolicy mode: {self.mode!r}")

    @classmethod
    def estimate(cls) -> LambdaPolicy:
        """Let REML estimate this penalty component's smoothing parameter."""
        return cls(mode="estimate")

    @classmethod
    def fixed(cls, value: float) -> LambdaPolicy:
        """Hold this penalty component's smoothing parameter fixed at ``value``."""
        return cls(mode="fixed", value=float(value))

    @classmethod
    def off(cls) -> LambdaPolicy:
        """Disable this penalty component (equivalent to ``fixed(0.0)``)."""
        return cls.fixed(0.0)

    @property
    def is_off(self) -> bool:
        """Whether this smoothing parameter is fixed at zero, via ``off()`` or ``fixed(0.0)``."""
        return self.mode == "fixed" and float(cast(float, self.value)) == 0.0


# ── Bound level universe for the categorical family ─────────────
@dataclass(frozen=True)
class LevelBinding:
    """One categorical term's level universe, resolved on the full frame.

    Carried from ``cross_validate`` to every fold so the folds share one
    vocabulary and one base identity.  ``base`` is a level label (not a
    strategy name) or None when the term's base is not a full-frame
    question.
    """

    levels: tuple
    base: Any | None = None


# ── What a feature spec must provide ────────────────────────────
@runtime_checkable
class FeatureSpec(Protocol):
    """Protocol for feature specifications.

    build()       -> fit-time: learn parameters and return columns + metadata
    transform()   -> predict-time: apply stored parameters to new data
    reconstruct() -> turn fitted coefficients back into interpretable output
    """

    def build(
        self,
        x: NDArray[np.floating],
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo | list[GroupInfo]: ...

    def transform(self, x: NDArray[np.floating]) -> NDArray[np.floating]: ...

    def reconstruct(self, beta: NDArray[np.floating]) -> dict[str, Any]: ...


# ── What the solver actually sees ───────────────────────────────
@dataclass(frozen=True)
class NullCoordinates:
    """A term's declared penalty null spaces, nested, with each penalty's square root.

    ``basis`` (n_cols x d) is orthonormal, and its first ``nullities[j]``
    columns span the exact null space of the j-th penalty (the j-th of
    ``GroupInfo.penalty_components``, or ``penalty_matrix`` without them),
    whose factor ``roots[j]`` has ``roots[j]' roots[j]`` that penalty, in the
    same coordinates; ``d`` is the largest nullity and may be 0.
    """

    basis: NDArray
    nullities: tuple[int, ...]
    roots: tuple[NDArray, ...]


@dataclass
class GroupInfo:
    """Uniform interface between feature specs and the solver.

    The solver receives a list of these. It doesn't know or care
    whether the columns came from a spline, a one-hot encoding,
    or a single numeric feature.
    """

    columns: NDArray[np.floating] | sp.spmatrix | None  # (n, p_g) design sub-matrix
    n_cols: int  # p_g — group size
    penalty_matrix: NDArray | None = None  # (p_g, p_g) for SSP, else None
    reparametrize: bool = False  # whether to apply SSP transform
    penalized: bool = True  # whether this group is subject to the penalty
    # Opt-in lossless deduplication of repeated sparse rows, for specs whose
    # rows repeat as the norm (Piecewise). A ``cat_codes`` producer is already
    # compressed and must not set it; everything else keeps plain CSR.
    supports_row_compression: bool = False
    # The basis's row support from the builder's own spline and tensor builds
    # (``detect_cell_support``): ``(B_unique, row_index)``, ``"declined"``, or
    # ``None`` to leave the scan of ``columns`` to the builder.
    row_support: tuple[NDArray, NDArray] | Literal["declined"] | None = None
    cat_codes: NDArray | None = None  # (n,) integer codes for categorical features
    # select=True subgroup support for double-penalty decomposition
    subgroup_name: str | None = None  # "linear" or "spline"
    projection: NDArray | None = None  # (K, n_cols) projection from B-spline basis
    # Multi-penalty: list of (suffix, omega) tuples for shared-block penalties.
    # Each omega is in the same basis as penalty_matrix (projected when projection present).
    # penalty_matrix should equal the sum of the component omegas.
    penalty_components: list[tuple[str, NDArray]] | None = None
    # Optional mapping suffix → component_type for penalty_components.
    # E.g. {"null": "selection"} marks null-space penalty as selection penalty.
    component_types: dict[str, str] | None = None
    # Optional rank of each penalty decided from its structure rather than its
    # spectrum, keyed by penalty_components suffix ("" for penalty_matrix when
    # there are no components). REML takes it where the computed spectrum
    # resolves it (``penalty_algebra._rank_and_logdet``).
    structural_ranks: dict[str, int] | None = None
    # The exact null spaces of the penalties and their square roots, when the term
    # declares them (``_spline_build.declared_null_coordinates``). The design builder
    # then holds the term in null-explicit coordinates.
    null_coordinates: NullCoordinates | None = None
    # True when this main curve's column stands still (holds one value over the
    # positive-weight rows, ``_spline_build.stands_still``), so the design builder
    # writes its rows as exact zeros.
    still: bool = field(default=False, kw_only=True)
    # A select or tensor split can put non-nested penalties directly on exact axes.
    penalty_in_term_coordinates: bool = field(default=False, kw_only=True)
    # Optional per-component lambda control; keys match penalty_components suffixes.
    lambda_policies: dict[str, LambdaPolicy] | None = None
    # Monotone constraint metadata (QP engine).
    # constraints are in post-identifiability space after build(); they become
    # solver-ready only after the DM builder composes with R_inv. "qp" without
    # rows is a term that waits for a change point's position.
    constraints: LinearConstraintSet | None = None
    monotone_engine: str | None = None
    raw_to_solver_map: NDArray | None = None
    # Compact spline-by-categorical level representation.  ``columns`` stays
    # None so the builder can avoid materialising B * level_indicator.
    spline_cat_basis: sp.spmatrix | None = None
    spline_cat_mask: NDArray | None = None
    # Discrete spline-by-categorical support representation.  When populated,
    # the builder can keep fit algebra on B_unique/bin_idx instead of B_level.
    spline_cat_basis_unique: NDArray | None = None
    spline_cat_bin_idx: NDArray | None = None
    # True when the support above is exact distinct rows rather than bin
    # centres, so ``bin_idx`` introduces no discretisation error.  Set only by
    # the exact path; ``discrete=True`` leaves it False.
    spline_cat_support_lossless: bool = False
    # True when ``spline_cat_bin_idx`` is indexed by the level's own rows
    # (``np.flatnonzero(spline_cat_mask)``) rather than by every row: a level
    # whose curve is held past a separated range carries its own support map.
    spline_cat_bin_idx_is_level: bool = False
    spline_cat_level: str | None = None
    spline_cat_feature: str | None = None
    # Structured terms retain compact geometry for specialized solvers.
    structured_kind: Literal["random_effect", "factor_smooth"] | None = None
    # A random effect's declared parent feature (``RandomEffect(nested_in=)``):
    # its nested chain always passes through it.
    random_effect_nested_in: Hashable | None = None
    # Compact all-level factor-smooth geometry.  The repeated penalties stay
    # at marginal ``block_size x block_size`` dimensions rather than being
    # expanded to the full ``(n_levels * block_size)^2`` coefficient space.
    factor_smooth_factor_basis: Literal["fs", "sz"] = "fs"
    factor_smooth_codes: NDArray | None = None
    factor_smooth_basis: sp.spmatrix | None = None
    factor_smooth_basis_unique: NDArray | None = None
    factor_smooth_bin_idx: NDArray | None = None
    factor_smooth_n_levels: int | None = None
    factor_smooth_block_size: int | None = None
    factor_smooth_transform: NDArray | None = None
    factor_smooth_levels: tuple[Any, ...] | None = None
    repeated_penalty_components: tuple[tuple[str, NDArray], ...] | None = None
    # The width this term spans, when a spec emits fewer columns (``n_cols``,
    # which governs the algebra) by withholding unidentifiable cells. Only
    # ``group_pricing="spanned"`` prices the penalty at it; ``None`` = emitted.
    penalty_width: int | None = None

    @property
    def uses_ssp(self) -> bool:
        """Whether the builder whitens this block with its Gram and penalty."""
        return self.reparametrize and self.penalty_matrix is not None

    def __post_init__(self):
        if self.columns is None:
            # Discretized path: columns not needed, skip shape validation
            pass
        elif self.projection is not None:
            # select=True subgroup: columns is the full B-spline basis, projection maps to subspace
            if self.projection.shape[1] != self.n_cols:
                raise ValueError(
                    f"projection has {self.projection.shape[1]} cols but n_cols={self.n_cols}"
                )
            if self.projection.shape[0] != self.columns.shape[1]:
                raise ValueError(
                    f"projection has {self.projection.shape[0]} rows but "
                    f"columns has {self.columns.shape[1]} cols"
                )
        elif self.columns.shape[1] != self.n_cols:
            raise ValueError(f"columns has {self.columns.shape[1]} cols but n_cols={self.n_cols}")
        if self.penalty_matrix is not None and self.penalty_matrix.shape != (
            self.n_cols,
            self.n_cols,
        ):
            raise ValueError(
                f"penalty_matrix shape {self.penalty_matrix.shape} != ({self.n_cols}, {self.n_cols})"
            )
        if self.penalty_components is not None:
            pm_dim = (
                self.penalty_matrix.shape[0] if self.penalty_matrix is not None else self.n_cols
            )
            comp_sum = np.zeros((pm_dim, pm_dim))
            for suffix, omega in self.penalty_components:
                if omega.shape != (pm_dim, pm_dim):
                    raise ValueError(
                        f"penalty_component '{suffix}' shape {omega.shape} != ({pm_dim}, {pm_dim})"
                    )
                comp_sum += omega
            if self.penalty_matrix is not None and not np.allclose(
                comp_sum, self.penalty_matrix, atol=1e-12
            ):
                raise ValueError("penalty_components sum does not match penalty_matrix")


# ── Group bookkeeping for the solver ────────────────────────────
class _FeatureNameUnset:
    """Private identity sentinel that cannot collide with a frame column label."""


_FEATURE_NAME_UNSET = _FeatureNameUnset()


@dataclass
class GroupSlice:
    """Tracks where each group lives in the full coefficient vector."""

    name: str
    start: int
    end: int
    weight: float = 1.0  # sqrt(p_g) by default, or adaptive weight
    penalized: bool = True  # whether this group is subject to the penalty
    feature_name: Hashable = _FEATURE_NAME_UNSET  # parent feature name, defaults to name
    subgroup_type: str | None = None  # "linear", "spline", or None
    constraints: LinearConstraintSet | None = None
    # "qp" without rows is a term that waits for a change point's position.
    monotone_engine: str | None = None
    # The retired SCOP engine's map, on a model 0.41.0 or earlier fitted
    # (``solvers/scop.py``); inference reads its penalty. Nothing sets it now.
    scop_reparameterization: SCOPSolverReparam | None = None
    # Dimension the penalty prices this group at, set only under
    # ``group_pricing="spanned"``; read it through ``penalty_size``.
    penalty_dim: int | None = None
    # The group's identity is set where the group is built and read from
    # here, never parsed back out of ``name``: whether an interaction built it,
    # and a per-level block's own factor level, as the factor holds it.
    interaction: bool = False
    level: Hashable | None = None
    # The builder removed this block's raw covariate units by SSP whitening.
    ssp_spline: bool = False
    # True while fit-time rules are temporarily stripped during passthrough REML
    # (model.reml_setup.strip_qp_constraints), keeping the design built for those rules.
    rules_set_aside: bool = False
    # Constrained term basis in the coordinates held by the group matrix
    # (before its R_inv, if present). It orients the fractional Wood test.
    term_test_basis: NDArray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.feature_name is _FEATURE_NAME_UNSET:
            self.feature_name = self.name

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def penalty_size(self) -> int:
        """Group dimension for penalty and degree-of-freedom purposes.

        Equals :attr:`size` unless a ``group_pricing="spanned"`` build withheld
        unidentifiable columns. Use it wherever ``p_g`` enters a penalty formula
        (the ``sqrt(p_g)`` weight, the Breheny-Huang df) and :attr:`size` for
        the block's own algebra.
        """
        return self.size if self.penalty_dim is None else int(self.penalty_dim)

    @property
    def sl(self) -> slice:
        return slice(self.start, self.end)


def reported_groups(groups: Sequence[GroupSlice]) -> list[GroupSlice]:
    """Merge each ``FactorSmooth`` level block into its term's group slice for reporting.

    A curveless-level block immediately following its term's curve block extends that
    slice's end; a standalone level block (when no level kept a curve) clears
    ``subgroup_type`` so callers treat it as the term's sole group.
    """
    listed: list[GroupSlice] = []
    for group in groups:
        if group.subgroup_type != "level":
            listed.append(group)
        elif listed and listed[-1].name == group.feature_name:
            listed[-1] = replace(listed[-1], end=group.end)
        else:
            listed.append(replace(group, subgroup_type=None))
    return listed


def reported_lambdas(lambdas: Mapping[str, float]) -> dict[str, float]:
    """Return ``lambdas`` without fixed ``ten_claims`` ridge entries for curveless ``sz`` levels.

    Used for user-facing reports and when validating warm-start smoothing maps across fits
    where different levels qualify for a curve.
    """
    fixed = (":ten_claims", "#ten_claims")
    return {name: value for name, value in lambdas.items() if not str(name).endswith(fixed)}


def reported_edf(groups: Sequence[GroupSlice], edf: Mapping[str, float]) -> dict[str, float]:
    """Return ``edf`` with each ``FactorSmooth`` level block's EDF folded into its term name."""
    summed = dict(edf)
    for group in groups:
        if (
            group.subgroup_type == "level"
            and group.name in edf
            and group.name != group.feature_name
        ):
            name = str(group.feature_name)
            summed[name] = summed.get(name, 0.0) + summed.pop(group.name)
    return summed


def stack_group_constraints(
    groups: Sequence[GroupSlice], width: int, *, offset: int = 0
) -> tuple[NDArray, NDArray, list[slice]]:
    """Every group's rows ``A @ beta >= b`` on a coefficient vector of ``width`` columns.

    A group's columns start at ``offset + group.start``. Each constrained group's
    rows follow the previous one's, in group order; a row's entries on another
    group (``LinearConstraintSet.linked``) land at that group's columns. Returns
    ``(A, b, rows)``, ``rows`` holding each constrained group's rows of ``A``.
    """
    columns = {g.name: slice(offset + g.start, offset + g.end) for g in groups}
    ruled = [(g, rows) for g in groups if (rows := g.constraints) is not None]
    stops = np.cumsum([rows.n_constraints for _, rows in ruled], dtype=np.intp).tolist()
    held = [slice(start, stop) for start, stop in zip([0, *stops], stops, strict=False)]
    A = np.zeros((stops[-1] if stops else 0, width))
    for (group, rows), at in zip(ruled, held, strict=True):
        A[at, offset + group.start : offset + group.end] = rows.A
        for name, part in rows.linked:
            # A part is placed whole or refused: never broadcast, never dropped.
            placed = columns.get(name)
            if placed is None:
                raise ValueError(
                    f"rows of group {group.name!r} also sit on group {name!r}, which is not "
                    "among the groups stacked"
                )
            fits = (rows.n_constraints, placed.stop - placed.start)
            if part.shape != fits:
                raise ValueError(
                    f"rows of group {group.name!r} have a part of shape {part.shape} on group "
                    f"{name!r}, which takes {fits[0]} rows on {fits[1]} columns"
                )
            A[at, placed] = part
    b = np.concatenate([rows.b for _, rows in ruled]) if ruled else np.zeros(0)
    return A, b, held


# ── Penalty components for multi-penalty REML ─────────────────
@dataclass
class PenaltyComponent:
    """One (omega, lambda) pair within a term's penalty structure.

    REML operates over a list of these — one per smoothing parameter.
    A single-penalty term has one PenaltyComponent; a multi-penalty
    term (e.g. tensor product, adaptive smooth) has several, each
    with its own lambda optimized by REML.

    The key separation: GroupSlice defines column blocks (term
    structure, used by PIRLS). PenaltyComponent defines smoothing
    parameters (penalty structure, used by REML derivatives).
    """

    name: str  # stable lambda key, e.g. "age:wiggle", "age:null"
    group_name: str  # parent GroupSlice name
    group_index: int  # index into groups list
    group_sl: slice  # coefficient slice from parent GroupSlice
    omega_raw: NDArray | None  # (K, K) penalty in B-spline / raw basis space
    omega_ssp: NDArray | None = None  # (p_g, p_g) in SSP coordinates
    rank: float = 0.0
    log_det_omega_plus: float = 0.0
    eigvals_omega: NDArray | None = None  # positive eigenvalues of omega_ssp
    component_type: str | None = None  # "selection" for null-space select penalty
    lambda_policy: LambdaPolicy | None = None  # per-component lambda control
    penalty_kind: Literal["dense", "identity", "repeated", "sum_to_zero"] = "dense"
    repeat_count: int = 1
    block_width: int | None = None

    @property
    def is_free_effect(self) -> bool:
        """Whether this component is a random effect with its smoothing parameter fixed at zero."""
        policy = self.lambda_policy
        return self.penalty_kind == "identity" and policy is not None and policy.is_off


# ── Tensor marginal ingredients ────────────────────────────────
@dataclass
class TensorMarginalInfo:
    """Pre-computed marginal ingredients for tensor product interactions.

    Produced by ``_SplineBase.tensor_marginal_ingredients()`` so that
    ``TensorInteraction`` can consume parent spline geometry (knot
    vectors, penalties, constraints) without rebuilding from scratch.
    """

    basis: NDArray  # centered + constrained basis on the discrete support; (0, K_eff) for a dense spec once its design is built
    penalty: NDArray  # (K_eff, K_eff) penalty in centered space
    knots: NDArray  # full knot vector (for evaluating at new points)
    lo: float  # training range lower bound
    hi: float  # training range upper bound
    projection: NDArray  # (K_raw, K_eff) raw→centered+constrained projection
    K_eff: int  # effective column count
    degree: int  # B-spline degree (for basis eval at new points)
    raw_basis_eval: Callable[[NDArray], NDArray]  # parent-spec raw basis evaluator
    normalize_penalty: bool = False  # rescale before tensor kron assembly
    # (K_eff, K_eff) penalty with ``penalty``'s null space and no knot-spacing
    # spread, when the spec knows one (``_structural_penalty_for_order``)
    structural_penalty: NDArray | None = None
    # Whether the margin follows its spline's extrapolation policy, reading the basis of the
    # spline ``raw_basis_eval`` is bound to at points as they are: ``tensor_marginal_info``
    # decides, true for superglm's own spline classes. Any other margin, a custom one or one
    # pickled before this (which reads the default), reads ``raw_basis_eval`` at points
    # clamped to ``[lo, hi]``, as every margin did.
    follows_policy: bool = False
    # In the same coordinates and at the same scale as penalty, including
    # cardinal margin normalisation. Earlier and custom margins can omit both.
    penalty_root: NDArray | None = None
    penalty_nullity: int | None = None
    # On a stretch of its parent (``_stretch.stretch_margin``): the stretch as
    # ``(lo, hi, closed)``, outside which the margin's rows are exactly zero, and
    # the parent's range, which the interaction is drawn over. ``lo`` and ``hi``
    # are then the range of the margin's own spline.
    inside: tuple[float, float, bool] | None = None
    drawn: tuple[float, float] | None = None
    # ``(values, index)``: the distinct points the basis was evaluated on and
    # each row's index into them (``distinct_values``).  Set only on a margin
    # ``tensor_marginal_info`` evaluated so, and read with ``getattr``;
    # ``replace`` drops it, so no derived or stored margin keeps it.
    distinct: tuple[NDArray, NDArray] = field(init=False, repr=False, compare=False)


# ── Tensor raw band ────────────────────────────────────────────
@dataclass(frozen=True)
class TensorRawChannels:
    """The raw B-spline band of a discretised tensor term's two margins.

    Row ``r`` of margin ``k``'s raw basis on its support is ``values_k[r]``
    at columns ``offsets_k[r]:offsets_k[r] + values_k.shape[1]`` and zero
    elsewhere, the window clamped inside the raw columns.  The stored centred
    margin is that raw row times the marginal projection, so ``projection =
    kron(P1, P2)`` carries a block accumulated in the raw joint columns
    (``a1 * k2_raw + a2``) onto the centred ones.
    """

    offsets1: NDArray  # (n_bins1,) first column of each window, intp
    values1: NDArray  # (n_bins1, width1) the band
    offsets2: NDArray  # (n_bins2,)
    values2: NDArray  # (n_bins2, width2)
    k2_raw: int  # raw columns of the second margin
    projection: NDArray  # (k1_raw * k2_raw, K1_eff * K2_eff)


# ── Discretized tensor build result ─────────────────────────────
@dataclass
class DiscreteTensorBuildResult:
    """Return type for TensorInteraction.build_discrete().

    Carries the materialized Kronecker product alongside the factored
    marginal bases and bin indices that DiscretizedTensorGroupMatrix uses.
    """

    infos: GroupInfo | list[GroupInfo]
    B_joint: NDArray  # (n_pairs, K1*K2) materialized Kronecker
    pair_idx: NDArray  # (n,) observation → pair mapping
    B1_unique: NDArray  # (n_bins1, K1) first marginal at bin centers
    B2_unique: NDArray  # (n_bins2, K2) second marginal at bin centers
    idx1: NDArray  # (n,) first marginal bin index
    idx2: NDArray  # (n,) second marginal bin index
    raw_channels: TensorRawChannels | None  # the raw band, when narrower than the centred row


# ── Fit statistics (summary without sample arrays) ────────────
@dataclass(frozen=True)
class FitStats:
    """Scalar fit statistics computed at end of fit()/fit_reml().

    Stores everything ``summary()`` needs without the training arrays.
    """

    log_likelihood: float
    null_log_likelihood: float
    null_deviance: float
    explained_deviance: float
    pearson_chi2: float
    n_obs: int
    #: The declared contract's likelihood size (``sum(w)`` under "frequency",
    #: the positive-row count under "prior"), kept because a released fit drops
    #: the weights. None on fits pickled before the field.
    likelihood_size: float | None = None
    #: Whether the fit carried non-unit weights, which ``likelihood_size``
    #: cannot say under "prior".
    weighted: bool | None = None
    #: Score-based row dispersion (``working_rows.score_dispersion``); ``None``
    #: for known-scale families, fits without group spreads and older saved models.
    row_noise: float | None = None
    #: Observation count (matching ``likelihood_size``) with a non-zero response;
    #: ``None`` for known-scale families, Gaussian, and older saved fits.
    nonzero: float | None = None
