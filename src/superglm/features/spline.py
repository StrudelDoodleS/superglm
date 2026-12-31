"""B-spline basis with optional SSP reparametrisation.

Knots are penalised via P-spline (Eilers & Marx, 1996), so 15-20 interior
knots is a safe default. More knots gives the penalty more flexibility to
capture the shape — it will not cause overfitting because the second-difference
penalty controls smoothness, not the knot count.
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from superglm.features import (
    _spline_build,
    _spline_cardinal,
    _spline_config,
    _spline_constraints,
    _spline_knots,
    _spline_penalties,
    _spline_ranges,
    _spline_runtime,
    _spline_select,
    _spline_subclass_ops,
)
from superglm.features.constraint import ConstraintRules, reaches_interactions
from superglm.features.missing import Blank, option_text, set_option, takes_blanks
from superglm.types import GroupInfo, LambdaPolicy, LinearConstraintSet, TensorMarginalInfo

if TYPE_CHECKING:
    from collections.abc import Sequence

    from superglm.features._spline_ranges import PolynomialRange
    from superglm.features.change_point import Found
    from superglm.features.given_curve import GivenCurve
    from superglm.features.points import Point


# A natural spline (``cr``, the default, or ``ns``) has no range to place its
# knots on when the column holds one value.
_ONE_VALUE = (
    "every value of this column is {value}, so a natural spline has no range to place its "
    "knots on. Drop the term, or pass kind='ps', which fits a column with one value."
)


# On one value every derivative penalty of ``bs`` is zero, so there is no null
# space for select=True to split from its range.
_ONE_VALUE_SELECT = (
    "every value of this column is {value}, so this spline's penalty is zero and "
    "select=True has no straight-line part to separate from its curve. Drop the term "
    "or pass select=False."
)


class OneValueError(ValueError):
    """A natural spline's column holds one value, so its knots have no range."""


class _SplineBase:
    """Base class for all spline feature specs.

    Subclasses must implement ``_build_penalty()`` and may override
    ``_constraint_rows()`` to add boundary constraints.

    Basis capability attributes (override in subclasses):
        _penalty_semantics : how the penalty is computed
        _max_penalty_order : static upper bound on m (None = K-dependent)
        _multi_m_supported : whether tuple m is allowed
        _select_supported : whether select=True is allowed at all
        _tensor_supported : whether tensor marginal ingredients are available

    Parameters
    ----------
    n_knots : int
        Number of interior knots. 10 is a good default balancing
        flexibility and refit stability. The second-difference penalty
        controls smoothness, so more knots won't overfit — but fewer
        knots reduce curve drift between refitting periods.
    degree : int
        B-spline polynomial degree. 3 (cubic, default) gives C2 smooth
        curves and is the standard choice. 1 (linear) and 2 (quadratic)
        are acceptable alternatives. Values above 3 are not advised —
        numerical issues increase with no practical benefit.
    knot_strategy : str
        "uniform" (default) spaces knots evenly across the data range.
        "quantile" places knots at quantiles of ``unique(x)`` (mgcv
        convention — resistant to ties). "quantile_rows" places knots
        at quantiles of all rows (``pd.qcut``-style — more knots in
        dense regions). "quantile_tempered" places knots via weighted
        quantiles of ``unique(x)`` with weights ``count^knot_alpha``
        (density-weighted support quantiles; ``alpha=0`` recovers
        ``"quantile"``, higher values concentrate knots in dense regions).
    penalty : str
        "ssp" enables SSP reparametrisation, "none" disables it.
    knots : array-like or None
        Explicit interior knot positions. When provided, ``n_knots`` and
        ``knot_strategy`` are ignored. Use this for reproducibility
        across refits with different data.
    discrete : bool or None
        If True, bin the covariate at fit time into at most ``n_bins`` bins on its knots and rows:
        O(n) algebra becomes O(n_bins). If None (default), defers to the model-level ``discrete``.
        A subclass is fitted on its rows by its own methods, with a warning, as are its
        interactions. A method patched onto a built-in class or instance is not supported.
    n_bins : int or None
        Number of bins when the column bins. If None (default), defers to the model-level
        ``n_bins`` setting (which defaults to 256).
    extrapolation : {"clip", "extend", "error"}
        Prediction-time behavior outside the training range. ``"clip"``
        (default) freezes the spline at the boundary value. ``"extend"``
        evaluates the spline basis outside the training range using its
        native continuation. ``"error"`` raises on out-of-range values.
    """

    # What the term is, and the weights its build learns from
    # (``_predictor_compiler._Build.weight``). Knots and centring follow the model geometry.
    _term_kind = "spline"
    _build_weight = "geometry"
    # Blank-value policy and the built term's blank-row state (``features.missing``).
    missing: Literal["error", "level", "average"] = "error"
    _blank: Blank | None = None

    # ── Basis capability metadata (override in subclasses) ────────
    _penalty_semantics: str = "difference"
    # Whether the knot vector is clamped at ``(lo, hi)`` without padding, so each end is already
    # a knot; other kinds pad past the data, where a knot on ``lo`` or ``hi`` stays interior.
    _ends_on_boundary: bool = False
    _max_penalty_order: int | None = None  # None = K-dependent (phase 2)
    _multi_m_supported: bool = True
    _select_supported: bool = True
    _tensor_supported: bool = True

    # Class-level defaults for the polynomial-range state. Unpickling bypasses
    # `__init__`, so a spec pickled before this state existed reads these: no
    # ranges, and base knots equal to the fitted ones. Immutable, because a
    # class attribute is shared by every instance that never assigns its own.
    _polynomial_ranges: tuple[PolynomialRange, ...] = ()
    _base_interior_knots: NDArray | None = None
    # Unpickled specs saved before rule collections read the empty default;
    # ``rules_of`` then derives their single rule from ``constraint_kind``.
    constraint_rules: ConstraintRules = ConstraintRules(())
    # A rule collection's pieces, slope limits and flat equality rows, resolved on
    # the placed knots at each build (``_spline_subclass_ops.prepare_shape_rules``).
    _shape_pieces: list[tuple[str, float, float]] | None = None
    _slope_limits: list[tuple[float, float, float, float]] | None = None
    _flat_rows: NDArray | None = None
    # Units in one turn of a closed curve; None for an open curve.
    period: float | None = None
    # Set on the margin of an interaction on a stretch (``_stretch.stretch_margin``):
    # the equality rows that bring the curve to zero at each stretch end, those of a
    # flat stretch that reaches it among them, and the stretch as ``(lo, hi, closed)``,
    # outside which its rows are zero.
    _stretch_rows: NDArray | None = None
    _stretch_inside: tuple[float, float, bool] | None = None
    # The flat stretches a held level's curve is level on, as shape pieces.
    _flats: tuple[tuple[str, float, float], ...] = ()
    # Whether that margin is a straight line, which the penalty leaves alone.
    _straight_margin: bool = False
    # The training basis mean a cap's rows are centred by, stored at each build
    # (``_spline_build.training_basis_mean``).
    _training_basis_mean: NDArray | None = None
    # The curve its cap is against, read at each fit (``given_curve.read_given``), and that
    # curve's mean over the same rows.
    _given: GivenCurve | None = None
    _given_mean: float = 0.0
    # ``(value, label)`` of each level when the spline is an ordered term's basis,
    # so a message names levels rather than their values; None otherwise.
    _axis_levels: tuple[tuple[float, Any], ...] | None = None
    # Value endpoints of an ordered term's convex/concave rules so empty end levels lie on the
    # constrained curve rather than a flat extension; ``_read_to`` extends linearly past an explicit boundary.
    _bent_to: tuple[float, ...] = ()
    _read_to: tuple[float, float] | None = None
    # Its term's ``_change_point_rows.always_level``, where the spline cannot tell it.
    _always_level: ConstraintRules | None = None
    # The jumps and kinks in the curve, and the training means of their columns,
    # which centre them as ``_R_inv`` centres the curve's. The column's values and how many
    # rows have each, while there is a place to find, and the places found.
    _points: tuple[Point, ...] = ()
    _point_means: NDArray | None = None
    _support: tuple[NDArray, ...] | None = None
    _found: Found | None = None
    # Refusal message when rules are unmeetable before change points are placed (given_curve.meetable).
    _unmet: str | None = None
    # True when every bin of a binned fit holds one distinct column value, read by curve_check().
    _one_value_a_bin: bool = False
    # The default policy (REML estimates the smoothing parameter), for a spline
    # pickled before the field existed.
    _lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None

    # Configuration and build-time state, assigned by ``_spline_config``,
    # ``_spline_runtime``, and ``CardinalCRSpline``. Annotations
    # only: they declare the types for the checker and add no class attribute, so
    # runtime lookups are unchanged.
    n_knots: int
    degree: int
    knot_strategy: Literal["uniform", "quantile", "quantile_rows", "quantile_tempered"]
    knot_alpha: float
    penalty: Literal["ssp", "none"] | None
    discrete: bool | None
    n_bins: int | None
    extrapolation: Literal["clip", "extend", "error", "wrap"]
    select: bool
    constraint_kind: str | None
    constraint_mode: str
    _m_orders: tuple[int, ...]
    _explicit_knots: NDArray | None
    _named_knots: list[Any] | None
    _explicit_boundary: tuple[float, float] | None
    _knot_strategy_actual: str
    _difference_penalty: dict[int, str]
    _lo: float
    _hi: float

    def _select_compatible(self, m_orders: tuple[int, ...]) -> bool:
        """Whether select=True is supported with these m orders.

        Default (BS): supported when max(m_orders) <= 2.
        Subclasses override for different null-space structures.
        """
        if not self._select_supported:
            return False
        return max(m_orders) <= 2

    # ── Validation ────────────────────────────────────────────────

    def _validate_m_orders_build(self) -> None:
        """Phase 2: dimension-dependent m validation. Called after knot placement."""
        _spline_config.validate_m_orders_build(self)

    def __init__(
        self,
        n_knots: int = 10,
        degree: int = 3,
        knot_strategy: Literal[
            "uniform", "quantile", "quantile_rows", "quantile_tempered"
        ] = "uniform",
        penalty: Literal["ssp", "none"] | None = "ssp",
        knots: ArrayLike | None = None,
        discrete: bool | None = None,
        n_bins: int | None = None,
        extrapolation: Literal["clip", "extend", "error", "wrap"] = "clip",
        boundary: tuple[float, float] | None = None,
        knot_alpha: float = 0.2,
        select: bool = False,
        constraint=None,
        m: int | tuple[int, ...] = 2,
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        polynomial_ranges: Sequence[PolynomialRange] | None = None,
        *,
        missing: Literal["error", "level", "average"] = "error",
    ):
        set_option(self, missing)
        _spline_config.initialize_spec(
            self,
            n_knots=n_knots,
            degree=degree,
            knot_strategy=knot_strategy,
            penalty=penalty,
            knots=knots,
            discrete=discrete,
            n_bins=n_bins,
            extrapolation=extrapolation,
            boundary=boundary,
            knot_alpha=knot_alpha,
            select=select,
            constraint=constraint,
            m=m,
            lambda_policy=lambda_policy,
            polynomial_ranges=polynomial_ranges,
        )

    def _basis_matrix(self, x: NDArray):
        """Evaluate the raw B-spline basis under the extrapolation policy.

        Override it to change a subclass's basis: ``build`` reads it, and
        predictions read it through the module ``transform``. Overriding
        ``transform`` alone leaves the fit and its predictions on this basis.
        """
        return _spline_runtime.basis_matrix(self, x)

    def _raw_basis_matrix(self, x: NDArray) -> NDArray:
        """Evaluate the raw (pre-projection) basis at points clipped to training range.

        Returns a dense ``(n, n_basis)`` array.  All code outside spline.py
        that needs to evaluate a spline's basis should call this method
        rather than constructing a ``BSpline.design_matrix`` directly, so
        that non-B-spline subclasses (e.g. :class:`CardinalCRSpline`) get
        their own evaluation strategy.
        """
        return _spline_runtime.raw_basis_matrix(self, x)

    def _linear_tail_basis_matrix(self, x: NDArray):
        """Evaluate the raw basis with explicit linear continuation outside the fit range."""
        return _spline_runtime.linear_tail_basis_matrix(self, x)

    def _place_knots(
        self,
        x: NDArray,
        sample_weight: NDArray | None = None,
        n_bins: int | None = None,
    ) -> None:
        """Place interior knots and build the full knot vector (``n_bins``: a binned fit's)."""
        _spline_runtime.place_knots(self, x, sample_weight, n_bins)

    def _assemble_knot_vector(self, interior: NDArray) -> None:
        """Build the full knot vector from interior knots.

        Default: clamped (repeated-end) construction.  Subclasses may
        override for open knot vectors.
        """
        _spline_runtime.assemble_clamped_knot_vector(self, interior)

    def __repr__(self) -> str:
        cls = type(self).__name__
        parts = [f"n_knots={self.n_knots}"]
        if self.period is not None:
            parts.append(f"period={self.period:g}")
        if self.select:
            parts.append("select=True")
        if self.degree != 3:
            parts.append(f"degree={self.degree}")
        if takes_blanks(self):
            parts.append(option_text(self))
        return f"{cls}({', '.join(parts)})"

    def _build_penalty(self) -> NDArray:
        """Return (K, K) penalty matrix. Subclasses must implement."""
        raise NotImplementedError

    @property
    def fitted_knots(self) -> NDArray | None:
        """Interior knot locations from the fitted spline, or None before fit.

        These are the data-driven (or explicit) interior knot positions,
        excluding the boundary knots.  After fitting, these are frozen and
        reused on every subsequent ``transform()`` / ``predict()`` call.
        Pass them back via ``Spline(knots=..., boundary=...)`` to
        guarantee identical placement *and* boundary on a refit with
        different data. With polynomial ranges they hold the repeated edge
        knots, which ``knots=`` refuses; pass ``fitted_base_knots`` instead.
        """
        if self._n_basis == 0:
            return None
        return self._knots[self.degree + 1 : -(self.degree + 1)].copy()

    @property
    def fitted_boundary(self) -> tuple[float, float] | None:
        """Training-range boundary ``(lo, hi)``, or None before fit."""
        if self._n_basis == 0:
            return None
        return (self._lo, self._hi)

    @property
    def fitted_base_knots(self) -> NDArray | None:
        """Interior knots as placed before any range edges went in, or None before fit.

        ``fitted_knots`` less the polynomial ranges' edge knots, and with the
        placed knots inside a range still present. Pass these back as
        ``knots=`` (with ``boundary=fitted_boundary``) to keep the free part's
        knots fixed when the ranges change.
        """
        if self._base_interior_knots is None:
            return self.fitted_knots
        return self._base_interior_knots.copy()

    @property
    def polynomial_ranges(self) -> tuple[PolynomialRange, ...]:
        """The pinned ranges; sorted, with float edges, once the spline is built."""
        return self._polynomial_ranges

    @property
    def absorbs_intercept(self) -> bool:
        """Whether the smooth should absorb the intercept-like direction.

        Centered smooth terms are constrained so that the unweighted
        mean contribution over the training data is zero, making the model
        intercept carry the constant part.  This is True by default for all
        spline kinds.

        When ``select=True`` the eigendecompose step removes the
        constant direction instead, so identifiability is skipped.
        """
        return not self.select

    def _constraint_rows(self) -> NDArray:
        """Equality rows C with ``C @ beta = 0`` on the raw coefficients.

        Default: the polynomial ranges' pinning rows, empty without ranges.
        """
        return _spline_ranges.pinning_rows(self._knots, self.degree, self._polynomial_ranges)

    def _apply_constraints(
        self, B, omega: NDArray, *, main_effect: bool = True
    ) -> tuple[Any, NDArray, int, NDArray | None]:
        """Absorb ``C beta = 0`` as ``beta = Z theta``. Returns (B, omega, n_cols, projection).

        Z spans the null space of C (Wood 2017, section 1.8.1); without rows
        the basis is left as it is. The main effect's rows include its flat
        stretches (``_flat_rows``). An interaction margin (``main_effect=False``)
        takes them only when the term's rules reach its interactions, where the
        stretch is then flat in every slice, and never records ``_Z``. The margin
        of an interaction on a stretch adds its ends' rows (``_stretch_rows``).
        """
        C = self._constraint_rows()
        flat = self._flat_rows
        if flat is not None and flat.shape[0] and (main_effect or reaches_interactions(self)):
            C = np.vstack([C, flat])
        if self._stretch_rows is not None:
            C = np.vstack([C, self._stretch_rows])
        if C.shape[0] == 0:
            return B, omega, self._n_basis, None
        if self.period is not None and _spline_subclass_ops.leaves_a_constant(self, C, main_effect):
            raise ValueError(
                f"These constraints leave only a flat curve on a circle of "
                f"{len(self.fitted_knots) + 1} knots. A closed curve must return to its start and "
                "needs at least 3 knots outside a flat stretch (or 1 outside a monotone or curved "
                "stretch): shorten a stretch, raise n_knots=, or place a knot outside the stretch."
            )
        Z = _spline_ranges.constraint_null_space(C)
        if main_effect:
            self._Z = Z
        return B, Z.T @ omega @ Z, Z.shape[1], Z

    def _require_range(self) -> None:
        """Refuse a natural spline's one-value column: its knots have no range (``OneValueError``).

        Values within four float64 spacings of each other count as one value because no knots fit
        between them.
        """
        size = max(abs(self._lo), abs(self._hi))
        if not self._hi - self._lo > 4.0 * np.spacing(size):
            raise OneValueError(_ONE_VALUE.format(value=f"{self._lo:g}"))

    def _natural_constraint_rows(self) -> NDArray:
        """The 2 x K natural boundary rows f''(lo) = f''(hi) = 0."""
        self._require_range()
        return _spline_constraints.build_natural_constraint_rows(
            self._knots,
            self.degree,
            lo=self._lo,
            hi=self._hi,
        )

    def _eigendecompose_select(self, omega_c: NDArray, Z: NDArray | None) -> None:
        """Eigendecompose the constrained penalty for select=True splitting.

        A split that fails on a column with one value is refused by naming it.
        """
        max_order = max(self._m_orders)
        structural = self._structural_penalty_for_order(max_order)
        if structural is not None and Z is not None:
            structural = Z.T @ structural @ Z
        self._select_from_root = False
        try:
            if type(self) in _BUILT_IN_SPLINES:
                null_raw = self._penalty_null_basis(max_order)
                root_raw = self._penalty_root_for_order(max_order)
                if null_raw is not None and root_raw is not None:
                    split = _spline_select.root_select_split(
                        omega_c,
                        Z,
                        null_raw=null_raw,
                        root_raw=root_raw,
                        n_basis=self._n_basis,
                        structural=structural,
                    )
                    if split is not None:
                        self._U_null, self._U_range, self._omega_range = split
                        self._select_from_root = True
                        return
            self._U_null, self._U_range, self._omega_range = _spline_select.eigendecompose_select(
                omega_c,
                Z,
                n_basis=self._n_basis,
                spline_kind=type(self).__name__,
                structural=structural,
            )
        except ValueError as exc:
            if self._hi > self._lo:
                raise
            raise ValueError(_ONE_VALUE_SELECT.format(value=f"{self._lo:g}")) from exc

    def _structural_penalty_for_order(self, order: int) -> NDArray | None:
        """A penalty with this one's exact null space and no knot-spacing spread, if known."""
        del order
        return None

    def _penalty_null_basis(self, order: int) -> NDArray | None:
        """Raw coefficients of the polynomials the order-``order`` penalty annihilates, if known.

        A kind states the null space its penalty's construction gives it, as
        it states its rank (mgcv ``smooth.construct``'s ``null.space.dim``,
        with the basis itself), so the term's null space is exact rather than
        read from the rounded penalty's spectrum (``term_null_basis``).
        """
        del order
        return None

    def _penalty_root_for_order(self, order: int) -> NDArray | None:
        """A factor ``R`` with ``R' R`` the order-``order`` penalty, if the kind builds one.

        The penalty is formed as its Gram, which squares the root's
        conditioning; the term's null-explicit coordinates form their range
        block from the root instead (``_spline_build.declared_null_coordinates``).
        """
        del order
        return None

    def _resolve_lambda_policies(self, info: GroupInfo) -> dict[str, LambdaPolicy] | None:
        """Resolve lambda_policy parameter into a per-component dict."""
        return _spline_select.resolve_lambda_policies(
            self._lambda_policy, info, self._m_orders, self.select
        )

    def build(
        self, x: NDArray, sample_weight: NDArray | None = None, *, feature_name: str | None = None
    ) -> GroupInfo | list[GroupInfo]:
        """Build B-spline basis and penalty matrix."""
        return _spline_build.build_group_info(self, x, sample_weight, feature_name=feature_name)

    def _build_with_row_support(
        self,
        x: NDArray,
        sample_weight: NDArray | None = None,
        *,
        precision_weight: NDArray,
        feature_name: str | None = None,
    ) -> GroupInfo | list[GroupInfo]:
        """``build``, with the basis's row support found on its rows per value.

        The design builder's build: it stores ``GroupInfo.row_support`` in
        place of scanning the basis.
        """
        return _spline_build.build_group_info(
            self,
            x,
            sample_weight,
            find_row_support=True,
            precision_weight=precision_weight,
            feature_name=feature_name,
        )

    def build_knots_and_penalty(
        self,
        x: NDArray,
        sample_weight: NDArray | None = None,
        n_bins: int | None = None,
        *,
        feature_name: str | None = None,
    ) -> tuple[NDArray | None, int, NDArray | None]:
        """Place knots and return penalty info, without building the full basis.

        Used by the discretization path, binning ``x`` to ``n_bins``, to avoid
        the O(n) basis construction.
        Applies boundary constraints (NaturalSpline/CRS) and identifiability
        so the returned penalty and column count match the exact ``build()``
        path.

        For ``select=True``, also runs the eigendecompose step to populate
        ``_U_null``, ``_U_range``, ``_omega_range``.

        Returns
        -------
        omega : (n_cols, n_cols) penalty matrix (projected if constrained), or
            None when polynomial ranges pin every knot interval.
        n_cols : effective number of basis columns.
        projection : (K, n_cols) constraint projection, or None.
        """
        return _spline_build.build_knots_and_penalty(
            self, x, sample_weight, n_bins, feature_name=feature_name
        )

    def transform(self, x: NDArray) -> NDArray:
        """Build design matrix using knots learned during build()."""
        return _spline_runtime.transform(self, x)

    def score(self, x: NDArray, beta: NDArray) -> NDArray:
        """Score the fitted spline contribution on new data."""
        return _spline_runtime.score(self, x, beta)

    def set_reparametrisation(self, R_inv: NDArray) -> None:
        """Store the inverse reparametrisation matrix mapping back to raw basis coefficients.

        The map comes uncentred, so the term's points are uncentred with it.
        """
        self._R_inv = R_inv
        self.__dict__.pop("_point_means", None)

    def reconstruct(self, beta: NDArray, n_points: int = 200) -> dict[str, Any]:
        """Evaluate the fitted smooth curve and relativities on an evenly spaced grid."""
        return _spline_runtime.reconstruct(self, beta, n_points=n_points)

    def tensor_marginal_ingredients(
        self,
        x: NDArray,
        *,
        support: NDArray | None = None,
        counts: NDArray | None = None,
    ) -> TensorMarginalInfo:
        """Marginal basis, penalty and projection of a built spec for tensor products.

        Reuses the parent's knots, penalty type and boundary constraints, and
        returns a ``TensorMarginalInfo``: the centred, constrained marginal basis,
        its penalty and the projection from the raw B-spline space to the centred one.

        An override taking ``support`` and ``counts`` evaluates its basis on
        ``support`` (the column's distinct values) and centres it on ``counts``
        (their weights), as this one does; one that ignores them is centred on
        its rows, off centre under zero or unequal weights.
        """
        return _spline_build.tensor_marginal_info(
            self,
            x,
            support=support,
            counts=counts,
        )


class _BSplineBase(_SplineBase):
    """Shared base for unconstrained B-spline smooths (PSpline, BSplineSmooth).

    Provides the open knot-vector assembly used by both PSpline and
    BSplineSmooth. CubicRegressionSpline has its own clamped knot assembly
    and does not inherit from it.
    """

    def _assemble_knot_vector(self, interior: NDArray) -> None:
        """Open knot vector with 0.001*range edge padding.

        Instead of repeating the boundary knot ``degree + 1`` times
        (clamped construction), extend the knot vector beyond the data
        range at regular spacing.  The internal effective boundary is
        expanded by ``0.001 * range`` on each side.  This keeps the
        spline basis open while leaving the public fitted boundary tied
        to the observed training range.

        The public boundary (``self._lo``, ``self._hi``) is unchanged,
        so ``fitted_boundary``, clipping, and extrapolation still refer
        to the data range.
        """
        _spline_subclass_ops.assemble_open_knot_vector(self, interior)


class _IntegratedPenaltySpline(_SplineBase):
    """Shared base for the derivative-penalty splines (BSplineSmooth, CubicRegressionSpline).

    The penalty integrates the squared m-th derivative knot interval by knot
    interval, so it skips the intervals the polynomial ranges pin.
    """

    _penalty_semantics = "integrated_derivative"

    def _build_penalty_for_order(self, order: int) -> NDArray:
        """Integrated f^(m) squared penalty via Gauss-Legendre quadrature.

        With polynomial ranges, the penalty is certified to keep its rank
        under REML's threshold (``certify_penalty_rank``).
        """
        excluded = self._unpenalised_intervals()
        omega = _spline_penalties.build_integrated_derivative_penalty(
            self._knots, self.degree, order, excluded=excluded, intervals=self._penalty_intervals()
        )
        if self._polynomial_ranges:
            structural = self._structural_penalty_for_order(order)
            _spline_ranges.certify_penalty_rank(omega, structural, self._constraint_rows())
        return omega

    def _penalty_null_basis(self, order: int) -> NDArray:
        """The polynomials of degree below ``order``, which every interval's block annihilates."""
        return _spline_penalties._polynomial_coefficients(self._knots, self.degree, order)

    def _penalty_root_for_order(self, order: int) -> NDArray:
        """The quadrature root over the unpinned intervals (``integrated_derivative_root``)."""
        excluded = self._unpenalised_intervals()
        return _spline_penalties.integrated_derivative_root(
            self._knots, self.degree, order, excluded=excluded, intervals=self._penalty_intervals()
        )

    def _structural_penalty_for_order(self, order: int) -> NDArray:
        """Each unpinned knot interval's block at unit norm (``structural_derivative_penalty``)."""
        excluded = self._unpenalised_intervals()
        return _spline_penalties.structural_derivative_penalty(
            self._knots, self.degree, order, excluded=excluded, intervals=self._penalty_intervals()
        )

    def _unpenalised_intervals(self) -> list[tuple[float, float]]:
        """The intervals the penalty skips: the ones a range pins, or all of a straight margin."""
        if self._straight_margin:
            return [(-np.inf, np.inf)]
        return _spline_ranges.pinned_intervals(self._polynomial_ranges, self._lo, self._hi)

    def _penalty_intervals(self) -> int | None:
        """The base layout's knot intervals, which the penalty's ``hbar`` divides the domain into.

        A polynomial range swaps the knots inside it for its edges; counting
        the merged knots would rescale the penalty everywhere else when a range
        is drawn, at a fixed ``spline_penalty``.
        """
        if not self._polynomial_ranges or self._base_interior_knots is None:
            return None
        return int(np.unique(self._base_interior_knots).size) + 1


class PSpline(_BSplineBase):
    """P-spline: B-spline basis with a discrete-difference penalty.

    This is the concrete P-spline implementation. For the recommended
    public API, use :func:`Spline` which dispatches to ``PSpline``,
    ``BSplineSmooth``, ``NaturalSpline``, ``CubicRegressionSpline``, or
    ``CardinalCRSpline`` based on ``kind``.

    The ``m`` parameter controls the discrete difference order(s) for the
    penalty (default 2, second-difference).

    Evenly spaced knots, placed by the ``"uniform"`` rule or stated at its
    positions, take the standard difference penalty of Eilers and Marx
    (1996). On unevenly spaced stated or quantile-placed knots the standard
    penalty no longer measures wiggliness, so they take the general
    difference penalty of Li and Cao (2022, arXiv:2201.06808), whose null
    space is the polynomials of degree below ``m`` however the knots are
    spaced, scaled to the standard penalty's size. Knots too uneven for it
    in double precision take the standard penalty with those polynomials
    projected out. A penalty order above ``degree`` keeps the standard
    penalty.

    Parameters
    ----------
    n_knots : int, default 10
        Number of interior knots.
    degree : int, default 3
        B-spline polynomial degree.
    knot_strategy : {"uniform", "quantile", "quantile_rows", "quantile_tempered"}, default "uniform"
        Interior knot placement rule when ``knots`` is ``None``.
    penalty : {"ssp", "none"} or None, default "ssp"
        ``"ssp"`` enables SSP reparametrisation; ``"none"`` or ``None`` leaves
        the basis un-reparametrised.
    select : bool, default False
        If True, decompose the spline into null-space (linear) and
        range-space (wiggly) subgroups for three-way selection:
        nonlinear -> linear -> dropped.

        **Double penalty**: The null-space (linear) subgroup is
        penalised with a ridge penalty (``penalty_matrix=eye(1)``).
        With ``fit_reml()``, REML estimates separate lambdas for the
        linear and spline subgroups — driving the linear lambda to
        infinity effectively zeros the linear component (Wood, 2011).

    knots : array-like or None, default None
        Explicit interior knot positions. Overrides ``n_knots`` and
        ``knot_strategy`` when given.
    discrete : bool or None, default None
        If True, bin the covariate into at most ``n_bins`` bins at fit time.
        ``None`` defers to the model-level ``discrete`` setting.
    n_bins : int or None, default None
        Maximum bin count when discretised. ``None`` defers to the model-level
        ``n_bins`` setting.
    extrapolation : {"clip", "extend", "error"}, default "clip"
        Prediction-time behaviour outside the training range.
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` boundary knots; defaults to the training range.
    knot_alpha : float, default 0.2
        Density-weighting exponent for ``knot_strategy="quantile_tempered"``.
    constraint : ConstraintSpec, ConstraintRules or None, default None
        Public shape-constraint token, or fit-time rules joined with ``&``
        into a :class:`ConstraintRules`. Use ``Constraint.fit.increasing``,
        ``Constraint.fit.decreasing``, ``Constraint.fit.convex``,
        ``Constraint.fit.concave``, ``Constraint.postfit.increasing``,
        ``Constraint.postfit.decreasing``, ``Constraint.postfit.convex``, or
        ``Constraint.postfit.concave``. Fit-time shape constraints apply on
        the spline term's linear-predictor contribution via the constrained
        QP solver: monotone rules constrain adjacent B-spline coefficient
        differences to one sign, and convex/concave rules enforce exact
        curvature constraints. Both exact and ``discrete=True`` fits are
        supported; fit-time rules require ``select=False``, and ``max_step``
        needs ``per=``. With ``fit_reml()``, fixed lambdas work directly;
        automatic lambda estimation runs unconstrained REML followed by a
        constrained refit. Whole-range fit-time convexity/concavity is
        supported for degrees 1 to 3 (higher degrees require
        ``Constraint.postfit.*``); stretch rules require ``degree >= 2`` for
        direction and ``degree >= 3`` for curvature.
    m : int or tuple of int, default 2
        Discrete difference order(s) for the penalty.
    lambda_policy : LambdaPolicy, dict of LambdaPolicy, or None, default None
        Per-component smoothing parameter policy for ``fit_reml()``.
    missing : {"error", "level", "average"}, default "error"
        Blank-value policy; see :func:`Spline`. ``"error"`` refuses blanks,
        ``"level"`` adds an unpenalised blank-row level, and ``"average"``
        reads the curve's average.
    shape_engine : {"qp", "scop"}, default "qp"
        Engine for fit-time shape constraints. ``"qp"`` uses the constrained
        QP solver. ``"scop"`` names the retired SCOP reparameterisation
        (Pya and Wood, 2015); passing it emits :class:`SCOPRetiredWarning` and
        fits on the QP solver instead, as does refitting a saved SCOP spline.
    """

    # A spline pickled before ``shape_engine`` existed reads this: 0.41.0 and
    # earlier fitted every fit-time constrained P-spline on SCOP, and its next
    # build warns that it now fits on the QP (``_spline_build``).
    shape_engine: Literal["qp", "scop"] | None = None

    def __init__(
        self,
        n_knots: int = 10,
        degree: int = 3,
        knot_strategy: Literal[
            "uniform", "quantile", "quantile_rows", "quantile_tempered"
        ] = "uniform",
        penalty: Literal["ssp", "none"] | None = "ssp",
        select: bool = False,
        knots: ArrayLike | None = None,
        discrete: bool | None = None,
        n_bins: int | None = None,
        extrapolation: Literal["clip", "extend", "error"] = "clip",
        boundary: tuple[float, float] | None = None,
        knot_alpha: float = 0.2,
        constraint=None,
        m: int | tuple[int, ...] = 2,
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        shape_engine: Literal["qp", "scop"] = "qp",
        *,
        missing: Literal["error", "level", "average"] = "error",
    ):
        if shape_engine not in _spline_config.SHAPE_ENGINES:
            raise ValueError(
                f"shape_engine must be one of {_spline_config.SHAPE_ENGINES}, got {shape_engine!r}"
            )
        super().__init__(
            n_knots,
            degree,
            knot_strategy,
            penalty,
            knots,
            discrete,
            n_bins,
            extrapolation,
            boundary,
            knot_alpha,
            select=select,
            constraint=constraint,
            m=m,
            lambda_policy=lambda_policy,
            missing=missing,
        )
        if shape_engine == "scop":
            fit_time = getattr(self, "constraint_kind", None) is not None and (
                getattr(self, "constraint_mode", "postfit") == "fit"
            )
            _spline_config.warn_scop_retired(moves_fit=fit_time)
        self.shape_engine = "qp"

    def _build_monotone_constraints_raw(self) -> LinearConstraintSet:
        """Build fit-time shape constraints on raw B-spline coefficients (the QP engine).

        Returns constraints on K raw (pre-projection) coefficients.
        """
        return _spline_subclass_ops.build_shape_constraints_raw(self)

    def _build_penalty_for_order(self, order: int) -> NDArray:
        return _spline_penalties.difference_penalty_for(self, order)

    def _penalty_null_basis(self, order: int) -> NDArray | None:
        return _spline_penalties.difference_null_basis(self, order)

    def _penalty_root_for_order(self, order: int) -> NDArray:
        return _spline_penalties.difference_penalty_root(self, order)

    def _build_penalty(self) -> NDArray:
        return self._build_penalty_for_order(self._m_orders[0])


class BSplineSmooth(_IntegratedPenaltySpline, _BSplineBase):
    """B-spline smooth: B-spline basis with an integrated-derivative penalty.

    Same raw B-spline basis as ``PSpline``, but penalised via the
    *integrated squared m-th derivative* rather than the discrete
    difference penalty.  This is the analogue of mgcv's ``"bs"`` smooth.

    The penalty matrix is::

        omega_ij = int B_i^(m)(x) B_j^(m)(x) dx

    computed by Gauss--Legendre quadrature over each knot span.  ``m``
    is the integrated derivative order (default 2 = integrated
    second-derivative penalty).  Compare with ``PSpline`` where ``m``
    is the finite-difference order on the coefficient vector.

    Cubic by default (``degree=3``) but general degree is allowed.

    Parameters
    ----------
    n_knots : int, default 10
        Number of interior knots.
    degree : int, default 3
        B-spline polynomial degree.
    knot_strategy : {"uniform", "quantile", "quantile_rows", "quantile_tempered"}, default "uniform"
        Interior knot placement rule when ``knots`` is ``None``.
    penalty : {"ssp", "none"} or None, default "ssp"
        ``"ssp"`` enables SSP reparametrisation; ``"none"`` or ``None`` leaves
        the basis un-reparametrised.
    select : bool, default False
        If True, add double-penalty shrinkage (null + range space).
    knots : array-like or None, default None
        Explicit interior knot positions. Overrides ``n_knots`` and
        ``knot_strategy`` when given.
    discrete : bool or None, default None
        If True, bin the covariate into at most ``n_bins`` bins at fit time.
        ``None`` defers to the model-level ``discrete`` setting.
    n_bins : int or None, default None
        Maximum bin count when discretised. ``None`` defers to the model-level
        ``n_bins`` setting.
    extrapolation : {"clip", "extend", "error"}, default "clip"
        Prediction-time behaviour outside the training range.
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` boundary knots; defaults to the training range.
    knot_alpha : float, default 0.2
        Density-weighting exponent for ``knot_strategy="quantile_tempered"``.
    constraint : ConstraintSpec, ConstraintRules or None, default None
        Public shape-constraint token, or fit-time rules joined with ``&``
        into a :class:`ConstraintRules`. Use ``Constraint.fit.increasing``,
        ``Constraint.fit.decreasing``, ``Constraint.fit.convex``,
        ``Constraint.fit.concave``, ``Constraint.postfit.increasing``,
        ``Constraint.postfit.decreasing``, ``Constraint.postfit.convex``, or
        ``Constraint.postfit.concave``. Fit-time monotone and curvature
        constraints apply on the spline term's linear-predictor contribution
        via the constrained QP solver (requires ``select=False``; ``max_step``
        needs ``per=``). With ``fit_reml()``, fixed lambdas work
        directly; automatic lambda estimation runs unconstrained REML followed
        by a constrained refit rather than joint constrained REML. Whole-range
        fit-time convexity/concavity is supported for degrees 1 to 3 (higher
        degrees require ``Constraint.postfit.*``); stretch rules require
        ``degree >= 2`` for direction and ``degree >= 3`` for curvature.
    m : int or tuple of int, default 2
        Integrated derivative order(s) for the penalty.
    lambda_policy : LambdaPolicy, dict of LambdaPolicy, or None, default None
        Per-component smoothing parameter policy for ``fit_reml()``.
    missing : {"error", "level", "average"}, default "error"
        Blank-value policy; see :func:`Spline`. ``"error"`` refuses blanks,
        ``"level"`` adds an unpenalised blank-row level, and ``"average"``
        reads the curve's average.
    polynomial_ranges : sequence of PolynomialRange or None, default None
        Ranges of the axis on which the curve is pinned to a polynomial of
        the range's degree; the rest stays the penalised smooth, and the
        penalty skips the pinned intervals.
    """

    _max_penalty_order: int | None = None  # validated dynamically in _build_penalty_for_order

    def __init__(
        self,
        n_knots: int = 10,
        degree: int = 3,
        knot_strategy: Literal[
            "uniform", "quantile", "quantile_rows", "quantile_tempered"
        ] = "uniform",
        penalty: Literal["ssp", "none"] | None = "ssp",
        select: bool = False,
        knots: ArrayLike | None = None,
        discrete: bool | None = None,
        n_bins: int | None = None,
        extrapolation: Literal["clip", "extend", "error"] = "clip",
        boundary: tuple[float, float] | None = None,
        knot_alpha: float = 0.2,
        constraint=None,
        m: int | tuple[int, ...] = 2,
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        polynomial_ranges: Sequence[PolynomialRange] | None = None,
        *,
        missing: Literal["error", "level", "average"] = "error",
    ):
        super().__init__(
            n_knots,
            degree,
            knot_strategy,
            penalty,
            knots,
            discrete,
            n_bins,
            extrapolation,
            boundary,
            knot_alpha,
            select=select,
            constraint=constraint,
            m=m,
            lambda_policy=lambda_policy,
            polynomial_ranges=polynomial_ranges,
            missing=missing,
        )

    def _build_monotone_constraints_raw(self) -> LinearConstraintSet:
        """Build fit-time shape constraints on raw B-spline coefficients.

        Returns constraints on K raw (pre-projection) coefficients.
        """
        return _spline_subclass_ops.build_shape_constraints_raw(self)

    def _build_penalty(self) -> NDArray:
        return self._build_penalty_for_order(self._m_orders[0])


class NaturalSpline(_SplineBase):
    """Natural P-spline: ``f'' = 0`` at boundaries, linear tails.

    Applies natural boundary constraints ``f''(boundary) = 0`` at both ends.
    The underlying basis therefore has linear tails beyond the boundary knots,
    preventing tail explosions common with unconstrained B-splines.
    Prediction behaviour outside the training range is controlled by
    ``extrapolation``: ``"clip"`` (default) freezes at the boundary, while
    ``"extend"`` exposes the linear tails.

    Uses a discrete difference penalty (like :class:`PSpline`) rather than the
    integrated-``f''`` penalty of :class:`CubicRegressionSpline`. The boundary
    constraints reduce the penalty null space to 1 dimension (constant only),
    so ``select=True`` is not supported — use ``kind="cr"`` or ``kind="ps"``
    for double-penalty selection.

    Parameters
    ----------
    n_knots : int, default 10
        Number of interior knots.
    degree : int, default 3
        B-spline polynomial degree (natural boundary constraints apply when
        ``degree >= 3``).
    knot_strategy : {"uniform", "quantile", "quantile_rows", "quantile_tempered"}, default "uniform"
        Interior knot placement rule when ``knots`` is ``None``.
    penalty : {"ssp", "none"} or None, default "ssp"
        ``"ssp"`` enables SSP reparametrisation; ``"none"`` or ``None`` leaves
        the basis un-reparametrised.
    select : bool, default False
        Not supported for ``NaturalSpline`` (must remain ``False``).
    knots : array-like or None, default None
        Explicit interior knot positions. Overrides ``n_knots`` and
        ``knot_strategy`` when given.
    discrete : bool or None, default None
        If True, bin the covariate into at most ``n_bins`` bins at fit time.
        ``None`` defers to the model-level ``discrete`` setting.
    n_bins : int or None, default None
        Maximum bin count when discretised. ``None`` defers to the model-level
        ``n_bins`` setting.
    extrapolation : {"clip", "extend", "error"}, default "clip"
        Prediction-time behaviour outside the training range.
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` boundary knots; defaults to the training range.
    knot_alpha : float, default 0.2
        Density-weighting exponent for ``knot_strategy="quantile_tempered"``.
    m : int or tuple of int, default 2
        Discrete difference order(s) for the penalty.
    lambda_policy : LambdaPolicy, dict of LambdaPolicy, or None, default None
        Per-component smoothing parameter policy for ``fit_reml()``.
    missing : {"error", "level", "average"}, default "error"
        Blank-value policy; see :func:`Spline`. ``"error"`` refuses blanks,
        ``"level"`` adds an unpenalised blank-row level, and ``"average"``
        reads the curve's average.
    """

    _select_supported = False

    def __init__(
        self,
        n_knots: int = 10,
        degree: int = 3,
        knot_strategy: Literal[
            "uniform", "quantile", "quantile_rows", "quantile_tempered"
        ] = "uniform",
        penalty: Literal["ssp", "none"] | None = "ssp",
        select: bool = False,
        knots: ArrayLike | None = None,
        discrete: bool | None = None,
        n_bins: int | None = None,
        extrapolation: Literal["clip", "extend", "error"] = "clip",
        boundary: tuple[float, float] | None = None,
        knot_alpha: float = 0.2,
        m: int | tuple[int, ...] = 2,
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        *,
        missing: Literal["error", "level", "average"] = "error",
    ):
        super().__init__(
            n_knots,
            degree,
            knot_strategy,
            penalty,
            knots,
            discrete,
            n_bins,
            extrapolation,
            boundary,
            knot_alpha,
            select=select,
            m=m,
            lambda_policy=lambda_policy,
            missing=missing,
        )

    def _build_penalty_for_order(self, order: int) -> NDArray:
        return _spline_penalties.build_difference_penalty(self._n_basis, order)

    def _penalty_null_basis(self, order: int) -> NDArray:
        """Polynomial sequences of degree below ``order`` on the B-spline coefficients."""
        return np.vander(np.arange(self._n_basis, dtype=np.float64), order, increasing=True)

    def _penalty_root_for_order(self, order: int) -> NDArray:
        """The ``order``-th difference operator ``D`` whose Gram ``D' D`` is the penalty."""
        return np.diff(np.eye(self._n_basis), n=order, axis=0)

    def _build_penalty(self) -> NDArray:
        return self._build_penalty_for_order(self._m_orders[0])

    def _basis_matrix(self, x: NDArray):
        if self.extrapolation != "extend" or self.degree < 3:
            return super()._basis_matrix(x)
        return self._linear_tail_basis_matrix(x)

    def _constraint_rows(self) -> NDArray:
        if self.degree < 3:
            return super()._constraint_rows()
        return self._natural_constraint_rows()


class CubicRegressionSpline(_IntegratedPenaltySpline):
    """CR spline: integrated f'' squared penalty + natural boundary constraints.

    Compatible with the standard cubic regression spline construction
    used in GAM packages. Always cubic (degree=3).
    Natural boundary constraints (f''=0 at boundaries) and linear tails apply
    unless ``period`` is set, in which case value, slope, and curvature match
    across the join instead. Default prediction still clips at the training
    boundary unless ``extrapolation="extend"`` is used (open curves only).

    The penalty matrix is the wiggliness penalty: omega_ij = int B_i''(x) B_j''(x) dx,
    computed via Gauss-Legendre quadrature over each knot interval.

    Multi-order penalties (m tuple) are a SuperGLM extension, not strict
    mgcv ``bs="cr"`` parity.

    Parameters
    ----------
    n_knots : int, default 10
        Number of interior knots.
    knot_strategy : {"uniform", "quantile", "quantile_rows", "quantile_tempered"}, default "uniform"
        Interior knot placement rule when ``knots`` is ``None``.
    penalty : {"ssp", "none"} or None, default "ssp"
        ``"ssp"`` enables SSP reparametrisation; ``"none"`` or ``None`` leaves
        the basis un-reparametrised.
    select : bool, default False
        If True, decompose into linear (null-space) and wiggly (range-space)
        subgroups for double-penalty selection.
    knots : array-like or None, default None
        Explicit interior knot positions. Overrides ``n_knots`` and
        ``knot_strategy`` when given.
    discrete : bool or None, default None
        If True, bin the covariate into at most ``n_bins`` bins at fit time.
        ``None`` defers to the model-level ``discrete`` setting.
    n_bins : int or None, default None
        Maximum bin count when discretised. ``None`` defers to the model-level
        ``n_bins`` setting.
    extrapolation : {"clip", "extend", "error", "wrap"}, default "clip"
        Behaviour outside the boundary: ``"clip"``, ``"extend"`` (open curves
        only), ``"error"``, or ``"wrap"`` (closed curves with ``period`` only,
        silencing the fit-time out-of-turn warning).
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` boundary knots; defaults to the training range,
        or ``(0, period)`` when ``period`` is set.
    knot_alpha : float, default 0.2
        Density-weighting exponent for ``knot_strategy="quantile_tempered"``.
    constraint : ConstraintSpec, ConstraintRules or None, default None
        Public shape-constraint token, or fit-time rules joined with ``&``
        into a :class:`ConstraintRules`. Use ``Constraint.fit.increasing``,
        ``Constraint.fit.decreasing``, ``Constraint.fit.convex``,
        ``Constraint.fit.concave``, or any of the corresponding
        ``Constraint.postfit.*`` kinds. Fit-time constraints apply on the
        spline term's linear-predictor contribution via the constrained QP
        solver (requires ``select=False``; ``max_step`` needs
        ``per=``). An increasing or decreasing rule holds adjacent B-spline
        coefficient differences of the natural cubic to one sign; this is
        sufficient for monotonicity (like Wood 1994 behind mgcv's
        ``mono.con``) and more knots narrow the gap to all monotone curves.
        Convex and concave rules are exact. With ``fit_reml()``, fixed lambdas
        work directly; automatic lambda estimation runs unconstrained REML
        followed by a constrained refit rather than joint constrained REML.
    m : int or tuple of int, default 2
        Integrated derivative order(s) for the penalty (at most 3).
    lambda_policy : LambdaPolicy, dict of LambdaPolicy, or None, default None
        Per-component smoothing parameter policy for ``fit_reml()``.
    missing : {"error", "level", "average"}, default "error"
        Blank-value policy; see :func:`Spline`. ``"error"`` refuses blanks,
        ``"level"`` adds an unpenalised blank-row level, and ``"average"``
        reads the curve's average.
    polynomial_ranges : sequence of PolynomialRange or None, default None
        Ranges of the axis on which the curve is pinned to a polynomial of
        the range's degree; the rest stays the penalised smooth, and the
        penalty skips the pinned intervals. A range reaching an end replaces
        that end's natural boundary condition.
    period : float or None, default None
        Units in one turn of a closed curve (for example 12 for months). Value,
        slope, and curvature match across the two ends instead of natural
        boundary conditions. Defaults ``boundary`` to ``(0, period)``.
    """

    _max_penalty_order = 3
    _ends_on_boundary = True

    def _select_compatible(self, m_orders: tuple[int, ...]) -> bool:
        """CR: natural constraints always produce 2 null eigenvalues."""
        return True  # any m <= 3 works with select

    def __init__(
        self,
        n_knots: int = 10,
        knot_strategy: Literal[
            "uniform", "quantile", "quantile_rows", "quantile_tempered"
        ] = "uniform",
        penalty: Literal["ssp", "none"] | None = "ssp",
        select: bool = False,
        knots: ArrayLike | None = None,
        discrete: bool | None = None,
        n_bins: int | None = None,
        extrapolation: Literal["clip", "extend", "error", "wrap"] = "clip",
        boundary: tuple[float, float] | None = None,
        knot_alpha: float = 0.2,
        constraint=None,
        m: int | tuple[int, ...] = 2,
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        polynomial_ranges: Sequence[PolynomialRange] | None = None,
        period: float | None = None,
        *,
        missing: Literal["error", "level", "average"] = "error",
    ):
        if period is not None:
            self.period, boundary = _spline_config.periodic_settings(
                period, boundary=boundary, extrapolation=extrapolation, constraint=constraint
            )
        super().__init__(
            n_knots,
            degree=3,
            knot_strategy=knot_strategy,
            penalty=penalty,
            knots=knots,
            discrete=discrete,
            n_bins=n_bins,
            extrapolation=extrapolation,
            boundary=boundary,
            knot_alpha=knot_alpha,
            select=select,
            constraint=constraint,
            m=m,
            lambda_policy=lambda_policy,
            polynomial_ranges=polynomial_ranges,
            missing=missing,
        )
        if period is not None:
            # A closed curve's roughness penalty acts on every non-constant direction, so select adds none.
            self.select = False

    def _assemble_knot_vector(self, interior: NDArray) -> None:
        """Clamped knot vector with exact boundary knots (no padding).

        CRS applies f''=0 constraints at the boundary, so the boundary
        knots must be exactly at the data range — not offset by an
        epsilon like the base-class default.
        """
        _spline_subclass_ops.assemble_clamped_knot_vector(self, interior)

    def _build_penalty(self) -> NDArray:
        return self._build_penalty_for_order(self._m_orders[0])

    def _basis_matrix(self, x: NDArray):
        if self.extrapolation != "extend":
            return super()._basis_matrix(x)
        return self._linear_tail_basis_matrix(x)

    def _build_monotone_constraints_raw(self) -> LinearConstraintSet:
        """Build fit-time shape constraints on raw B-spline coefficients.

        CRS is built on a raw B-spline basis projected through a
        natural-boundary Z matrix. Raw coefficient constraints are
        composed through Z and the identifiability projection by
        _SplineBase.build().

        Returns constraints on K raw (pre-projection) coefficients.
        """
        return _spline_subclass_ops.build_shape_constraints_raw(self)

    def _constraint_rows(self) -> NDArray:
        """Natural boundary rows f''(lo) = f''(hi) = 0, then the ranges' pinning rows.

        A range reaching an end sets the curve's shape there, so that end's
        natural row goes: for a Flat or Line range it is implied (a dependent
        duplicate), and for a Quadratic or Cubic one it would flatten the range.
        With ``period`` set, value, slope, and curvature match across the two
        ends instead.
        """
        if self.period is not None:
            ends = np.array([self._lo, self._hi])
            joined = [
                np.diff(_spline_ranges.derivative_design(self._knots, 3, ends, order), axis=0)
                for order in range(3)
            ]
            return np.vstack([*joined, super()._constraint_rows()])
        free_ends = self._free_ends()
        return np.vstack([self._natural_constraint_rows()[free_ends], super()._constraint_rows()])

    def _free_ends(self) -> list[bool]:
        """Whether no polynomial range reaches the lower end, then the upper end."""
        if self.period is not None:
            return [False, False]
        ranges = self._polynomial_ranges
        return [all(r.lo > self._lo for r in ranges), all(r.hi < self._hi for r in ranges)]


class CardinalCRSpline(_SplineBase):
    """Cardinal cubic regression spline (mgcv ``bs="cr"`` parameterisation).

    The basis functions are the natural cubic spline cardinal functions:
    basis function *j* is the unique natural cubic spline that equals 1
    at knot *j* and 0 at every other knot.  The penalty is the exact
    integrated squared second derivative, ``S = B_d^T D^{-1} B_d``,
    computed from the tridiagonal second-derivative system.

    Natural boundary conditions (``f''=0`` at endpoints) are built into
    the cardinal construction — no Z-projection is needed.

    This is an **experimental** implementation for A/B comparison against
    the existing ``CubicRegressionSpline`` (which uses a B-spline basis
    projected via Z).  It is not yet the default for ``kind="cr"``.

    Parameters
    ----------
    n_knots : int
        Number of interior knots.  Total knots K = n_knots + 2
        (boundaries are added automatically).
    knot_strategy : str
        ``"uniform"`` (default), ``"quantile"``, ``"quantile_rows"``,
        or ``"quantile_tempered"``.
    penalty : str
        ``"ssp"`` enables SSP reparametrisation, ``"none"`` disables it.
    select : bool
        If True, decompose into linear + wiggly subgroups (double penalty).
    knots : array-like or None
        Explicit interior knot positions.
    constraint : ConstraintSpec, ConstraintRules or None
        Public shape-constraint token. Cardinal CR splines support
        ``Constraint.postfit.increasing``, ``Constraint.postfit.decreasing``,
        ``Constraint.postfit.convex``, and ``Constraint.postfit.concave``.
        Fit-time shape constraints are not implemented for this experimental
        basis and raise ``NotImplementedError``.
    missing : {"error", "level", "average"}, default "error"
        Blank-value policy; see :func:`Spline`. ``"error"`` refuses blanks,
        ``"level"`` adds an unpenalised blank-row level, and ``"average"``
        reads the curve's average.
    """

    _ends_on_boundary = True
    _penalty_semantics = "fixed"
    _max_penalty_order = 2
    _multi_m_supported = False
    _tensor_supported = True

    def _select_compatible(self, m_orders: tuple[int, ...]) -> bool:
        """CardinalCR: only m=(2,) supports select."""
        return m_orders == (2,)

    def __init__(
        self,
        n_knots: int = 10,
        knot_strategy: Literal[
            "uniform", "quantile", "quantile_rows", "quantile_tempered"
        ] = "uniform",
        penalty: Literal["ssp", "none"] | None = "ssp",
        select: bool = False,
        knots: ArrayLike | None = None,
        discrete: bool | None = None,
        n_bins: int | None = None,
        extrapolation: Literal["clip", "extend", "error"] = "clip",
        boundary: tuple[float, float] | None = None,
        knot_alpha: float = 0.2,
        constraint=None,
        m: int | tuple[int, ...] = 2,
        lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
        *,
        missing: Literal["error", "level", "average"] = "error",
    ):
        super().__init__(
            n_knots,
            degree=3,
            knot_strategy=knot_strategy,
            penalty=penalty,
            knots=knots,
            discrete=discrete,
            n_bins=n_bins,
            extrapolation=extrapolation,
            boundary=boundary,
            knot_alpha=knot_alpha,
            select=select,
            constraint=constraint,
            m=m,
            lambda_policy=lambda_policy,
            missing=missing,
        )
        if self._m_orders != (2,):
            raise ValueError(
                "CardinalCRSpline penalises the squared second derivative, so it takes only "
                f"m=2, got m={self._m_orders[0]}. Pass kind='cr' for a penalty of that order."
            )
        self._cr_knots: NDArray | None = None
        self._cr_M: NDArray | None = None
        self._cr_S: NDArray | None = None

    def _place_knots(
        self,
        x: NDArray,
        sample_weight: NDArray | None = None,
        n_bins: int | None = None,
    ) -> None:
        """Place K = n_knots + 2 knots and build the cardinal CR matrices.

        ``n_bins`` certifies polynomial ranges, which this kind refuses.
        """
        del n_bins
        x, sample_weight = _spline_knots.knot_geometry_data(x, sample_weight)
        if self._explicit_boundary is not None:
            self._lo, self._hi = self._explicit_boundary
        else:
            self._lo, self._hi = float(x.min()), float(x.max())
        self._require_range()
        self._basis_lo = None
        self._basis_hi = None
        self._basis_d1_lo = None
        self._basis_d1_hi = None

        interior, self._knot_strategy_actual = _spline_knots.resolve_interior_knots(
            x,
            lo=self._lo,
            hi=self._hi,
            n_knots=self.n_knots,
            knot_strategy=self.knot_strategy,
            knot_alpha=self.knot_alpha,
            explicit_knots=self._explicit_knots,
            explicit_boundary=self._explicit_boundary,
            sample_weight=sample_weight,
            # The cardinal system needs distinct knots: a quantile knot on the boundary
            # (all rows at one end of an explicit range) falls back to uniform knots.
            narrowest=0.0,
        )
        self._cr_knots = np.concatenate([[self._lo], interior, [self._hi]])
        self._n_basis = len(self._cr_knots)
        self._knots = self._cr_knots
        self._cr_M, self._cr_S = _spline_cardinal.build_cr_penalty_matrices(self._cr_knots)

    def _build_penalty(self) -> NDArray:
        return self._cr_S

    def _structural_penalty_for_order(self, order: int) -> NDArray:
        """The fixed penalty's null space without its spread (``structural_cr_penalty``)."""
        del order
        return _spline_cardinal.structural_cr_penalty(cast(NDArray, self._cr_knots))

    def _penalty_null_basis(self, order: int) -> NDArray:
        """The straight lines: a cardinal coefficient is the curve's value at its knot."""
        del order
        knots = cast(NDArray, self._cr_knots)
        return np.column_stack(
            [np.ones_like(knots), _spline_penalties.normalized_knots(knots, 0, -1)]
        )

    def _penalty_root_for_order(self, order: int) -> NDArray:
        """The fixed penalty's factor ``L^{-1} B_u`` (``cr_penalty_root``)."""
        del order
        return _spline_cardinal.cr_penalty_root(cast(NDArray, self._cr_knots))

    def _basis_matrix(self, x: NDArray):
        """Evaluate the cardinal CR basis at data points."""
        x_eval, extrapolate = _spline_runtime.prepare_eval_points(self, x)
        knots = cast(NDArray, self._cr_knots)
        cr_M = cast(NDArray, self._cr_M)
        if not extrapolate:
            return _spline_cardinal.eval_cardinal_basis(x_eval, knots, cr_M)
        return _spline_cardinal.linear_tail_cardinal_basis(
            x_eval,
            lo=self._lo,
            hi=self._hi,
            knots=knots,
            M=cr_M,
        )

    def _raw_basis_matrix(self, x: NDArray) -> NDArray:
        x = np.asarray(x, dtype=np.float64).ravel()
        x_clip = np.clip(x, self._lo, self._hi)
        return _spline_cardinal.eval_cardinal_dense(
            x_clip, cast(NDArray, self._cr_knots), cast(NDArray, self._cr_M)
        )

    @property
    def fitted_knots(self) -> NDArray | None:
        if self._cr_knots is None:
            return None
        return self._cr_knots[1:-1].copy()

    def _apply_constraints(
        self, B, omega: NDArray, *, main_effect: bool = True
    ) -> tuple[Any, NDArray, int, NDArray | None]:
        """No Z-projection needed — natural BCs are built into M."""
        del main_effect
        return B, omega, self._n_basis, None

    # reconstruct, tensor_marginal_ingredients: inherited from _SplineBase


#: The spline types that bin at fit time and that the compiled kernels evaluate: exactly these.
#: A subclass, whatever it overrides, is fitted and predicted through its own methods. Only
#: these give interaction margins their extrapolation policy; a subclass's margins read
#: ``_raw_basis_matrix`` as they always have.
_SPLINE_BUILD = _SplineBase.build
_BUILT_IN_SPLINES = frozenset(
    {PSpline, BSplineSmooth, NaturalSpline, CubicRegressionSpline, CardinalCRSpline}
)


# ═══════════════════════════════════════════════════════════════════
# Public Spline factory
# ═══════════════════════════════════════════════════════════════════


_VALID_SPLINE_KINDS = ("bs", "ps", "ns", "cr", "cr_cardinal")

_SPLINE_KIND_MAP: dict[str, type[_SplineBase]] = {
    "bs": BSplineSmooth,
    "ps": PSpline,
    "ns": NaturalSpline,
    "cr": CubicRegressionSpline,
    "cr_cardinal": CardinalCRSpline,
}


def _warn_kindless_ps(reason: str, prefix: str = "", built: str = "kind='ps'") -> None:
    """Warn that a spline with no kind builds as ``built``, at the caller's line outside superglm."""
    message = (
        f"{prefix}This spline names no kind, and the default kind='cr' {reason}. It builds as "
        f"{built}, the P-spline a spline with no kind was before 0.40. Pass kind= to "
        f"choose the kind and silence this warning; {built} keeps this fit."
    )
    here = os.path.dirname(os.path.abspath(__file__))
    package = os.path.dirname(here) + os.sep
    warnings.warn(message, UserWarning, skip_file_prefixes=(package,))


def n_knots_from_k(kind: str, k: int, degree: int = 3) -> int:
    """Convert basis dimension ``k`` to the interior knot count for a spline ``kind``.

    Parameters
    ----------
    kind : {"bs", "ps", "ns", "cr", "cr_cardinal"}
        Spline family identifier.
    k : int
        Requested basis dimension. Must satisfy the minimum for ``kind`` and
        ``degree`` (``degree + 2`` for ``"bs"``/``"ps"``, ``3`` for
        ``"cr_cardinal"``, ``degree`` for ``"cr"``/``"ns"``).
    degree : int, default 3
        B-spline polynomial degree.

    Returns
    -------
    int
        Number of interior knots corresponding to ``k``.
    """
    if kind not in _VALID_SPLINE_KINDS:
        raise ValueError(
            f"Unknown spline kind {kind!r}, expected one of {sorted(_VALID_SPLINE_KINDS)}"
        )

    if kind in ("bs", "ps"):
        n_knots = k - degree - 1
        min_k = degree + 2
    elif kind == "cr_cardinal":
        n_knots = k - 2
        min_k = 3
    else:
        n_knots = k - degree + 1
        min_k = degree

    if k < min_k:
        raise ValueError(
            f"k={k} is too small for kind={kind!r} with degree={degree}. Minimum k is {min_k}."
        )

    return n_knots


def Spline(
    kind: Literal["cr", "ps", "bs", "ns", "cr_cardinal"] | None = None,
    *,
    k: int | None = None,
    n_knots: int | None = None,
    degree: int = 3,
    knot_strategy: Literal["uniform", "quantile", "quantile_rows", "quantile_tempered"] = "uniform",
    penalty: Literal["ssp", "none"] | None = "ssp",
    select: bool = False,
    knots: ArrayLike | None = None,
    discrete: bool | None = None,
    n_bins: int | None = None,
    extrapolation: Literal["clip", "extend", "error", "wrap"] = "clip",
    boundary: tuple[float, float] | None = None,
    knot_alpha: float = 0.2,
    constraint=None,
    m: int | tuple[int, ...] = 2,
    lambda_policy: LambdaPolicy | dict[str, LambdaPolicy] | None = None,
    polynomial_ranges: Sequence[PolynomialRange] | None = None,
    shape_engine: Literal["qp", "scop"] = "qp",
    period: float | None = None,
    missing: Literal["error", "level", "average"] = "error",
) -> _SplineBase:
    """Create a spline feature specification.

    Parameters
    ----------
    kind : {"cr", "ps", "bs", "ns", "cr_cardinal"} or None, default None
        Spline family. When omitted, defaults to ``"cr"``
        (:class:`CubicRegressionSpline`), except when ``degree != 3`` or
        ``max(m) > 3`` (which ``"cr"`` cannot serve), in which case it falls
        back to ``"ps"`` (:class:`PSpline`) with a ``UserWarning``; pass
        ``kind`` explicitly to choose and silence the warning.
    k : int or None, default None
        Basis dimension, converted to ``n_knots`` via :func:`n_knots_from_k`.
        Mutually exclusive with ``n_knots``.
    n_knots : int or None, default None
        Number of interior knots (defaults to 10 when both ``k`` and
        ``n_knots`` are omitted, or 11 when ``period`` is set). Mutually
        exclusive with ``k``.
    degree : int, default 3
        B-spline polynomial degree. ``"cr"`` and ``"cr_cardinal"`` require
        ``degree=3``; use ``kind="ps"`` or ``kind="bs"`` for other degrees.
    knot_strategy : {"uniform", "quantile", "quantile_rows", "quantile_tempered"}, default "uniform"
        Interior knot placement rule when ``knots`` is ``None``.
    penalty : {"ssp", "none"} or None, default "ssp"
        ``"ssp"`` enables SSP reparametrisation; ``"none"`` or ``None`` leaves
        the basis un-reparametrised.
    select : bool, default False
        If True, add a second penalty on the null space for double-penalty
        selection (not supported for ``kind="ns"``).
    knots : array-like or None, default None
        Explicit interior knot positions.
    discrete : bool or None, default None
        Whether to bin this covariate into at most ``n_bins`` bins at fit time.
        ``None`` defers to the model-level ``discrete`` setting.
    n_bins : int or None, default None
        Maximum bin count when discretised. ``None`` defers to the model-level
        ``n_bins`` setting.
    extrapolation : {"clip", "extend", "error", "wrap"}, default "clip"
        Behaviour outside the boundary: ``"clip"``, ``"extend"`` (open curves
        only), ``"error"``, or ``"wrap"`` (closed curves with ``period`` only,
        silencing the fit-time out-of-turn warning).
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` boundary knots; defaults to the training range,
        or ``(0, period)`` when ``period`` is set.
    knot_alpha : float, default 0.2
        Density-weighting exponent for ``knot_strategy="quantile_tempered"``.
    constraint : ConstraintSpec, ConstraintRules, or None, default None
        Shape constraint(s) for the curve. Fit-time rules (``Constraint.fit.*``;
        ``max_step`` needs ``per=``) are supported for ``"cr"``, ``"ps"``, and
        ``"bs"`` with ``select=False`` (whole-range curvature requires
        ``degree <= 3``; stretch rules require ``degree >= 2`` for direction
        and ``degree >= 3`` for curvature). ``"cr_cardinal"`` supports
        ``Constraint.postfit.*`` only (fit-time rules raise
        ``NotImplementedError``), and ``"ns"`` supports no constraints (raises
        ``NotImplementedError``).
    m : int or tuple of int, default 2
        Penalty order(s) (difference order for ``"ps"``/``"ns"``, integrated
        derivative order for ``"bs"``/``"cr"``; ``"cr"`` accepts up to 3 and
        ``"cr_cardinal"`` only 2).
    lambda_policy : LambdaPolicy, dict of LambdaPolicy, or None, default None
        Per-component smoothing parameter policy for ``fit_reml()``.
    polynomial_ranges : sequence of PolynomialRange or None, default None
        Ranges on which the curve is pinned to a polynomial while the rest
        remains a penalised smooth (``kind="bs"`` or ``kind="cr"`` only).
    shape_engine : {"qp", "scop"}, default "qp"
        Engine for fit-time shape constraints. Supported kinds (``"cr"``,
        ``"ps"``, and ``"bs"``) fit on the constrained QP solver;
        ``"cr_cardinal"`` takes post-fit constraints only and ``"ns"`` takes no
        constraints. ``"scop"`` names the retired SCOP engine and is accepted
        with :class:`SCOPRetiredWarning` while fitting on the QP solver instead.
    period : float or None, default None
        Units in one turn of a closed curve: 12 for months, 7 for weekdays, 24
        for hours, 366 for days of the year, 360 for bearings. Value, slope,
        and curvature meet at the join. Supports ``kind="cr"`` only, with ``k``
        counting the free values (12 by default, at least 3) and the circle cut
        at ``(0, period)`` unless ``boundary=(a, a + period)`` is given. Values
        outside one turn are read round the circle with a warning at fit; pass
        ``extrapolation="wrap"`` to accept them silently or ``"error"`` to
        refuse them.
    missing : {"error", "level", "average"}, default "error"
        How to handle blank values (``NaN``, ``None``, pandas ``NA``, Polars
        ``null``) in this column. ``"error"`` refuses them. ``"level"`` gives
        blank rows an unpenalised number of their own beside the curve.
        ``"average"`` gives them no level and reads the curve's average.

    Returns
    -------
    _SplineBase
        Configured spline specification instance matching ``kind``.

    See Also
    --------
    SuperGLM.curve_check : Check on a fitted model whether ``k`` was large enough.
    SuperLSS.curve_check : Check basis sizes across every parameter of a fitted ``SuperLSS``.
    """
    if shape_engine not in _spline_config.SHAPE_ENGINES:
        raise ValueError(
            f"shape_engine must be one of {_spline_config.SHAPE_ENGINES}, got {shape_engine!r}"
        )
    if period is not None:
        if kind not in (None, "cr"):
            raise ValueError(
                f"period= supports kind='cr' only, got kind={kind!r}; leave kind= out or pass kind='cr'."
            )
        kind = "cr"
    if shape_engine == "scop" and kind not in (None, "ps"):
        # A P-spline warns itself, knowing its constraint; no other basis ever fitted on SCOP.
        _spline_config.warn_scop_retired(moves_fit=False)
        shape_engine = "qp"
    if kind is None:
        declared = {name: value for name, value in locals().items() if name != "kind"}
        cap = CubicRegressionSpline._max_penalty_order
        order = max((m,) if isinstance(m, int) else tuple(m))
        if degree != 3:
            reason = f"is always cubic, so it cannot take degree={degree}"
        elif order > cap:
            reason = f"takes penalty orders up to {cap}, so it cannot take m={order}"
        else:
            reason = None
        if reason is not None:
            _warn_kindless_ps(reason)
        spec = Spline(kind="cr" if reason is None else "ps", **declared)
        setattr(spec, "_kindless_args", declared)
        return spec

    if kind in _spline_config.CYCLIC_NAMES:
        raise ValueError(
            f"kind={kind!r} is not a spline kind in superglm. For a closed curve, use "
            "Spline(period=...) (for example Spline(period=12) for months)."
        )
    if kind not in _SPLINE_KIND_MAP:
        raise ValueError(
            f"Unknown spline kind {kind!r}, expected one of {sorted(_VALID_SPLINE_KINDS)}"
        )

    if k is not None and n_knots is not None:
        raise ValueError(
            "Cannot specify both k and n_knots. Use k (public basis size) or n_knots (interior knots), not both."
        )

    if polynomial_ranges and kind not in ("bs", "cr"):
        raise ValueError(
            f"polynomial_ranges needs kind='bs' or kind='cr', got kind={kind!r}: range edges "
            "repeat knots, which the equal-spacing difference penalties of 'ps' and 'ns' and "
            "the knot-gap penalty of 'cr_cardinal' cannot take."
        )
    # Only the two supporting classes take the keyword; the others never see it.
    range_kwargs: dict[str, Any] = (
        {"polynomial_ranges": polynomial_ranges} if polynomial_ranges else {}
    )
    if period is not None:
        range_kwargs["period"] = period

    if kind in ("cr", "cr_cardinal") and degree != 3:
        raise ValueError(
            f"A cubic regression spline (kind={kind!r}) is always cubic, "
            f"so degree={degree} cannot apply. Pass kind='ps' or kind='bs' for a "
            f"degree-{degree} spline."
        )

    if kind in ("cr", "cr_cardinal"):
        # The cap is the class's own, so the refusal moves with it.
        cap = _SPLINE_KIND_MAP[kind]._max_penalty_order
        orders = (m,) if isinstance(m, int) else tuple(m)
        worst = max((order for order in orders if isinstance(order, int)), default=0)
        if worst > cap:
            raise ValueError(
                f"A cubic regression spline (kind={kind!r}) takes penalty "
                f"orders up to {cap}, so m={worst} cannot apply. Pass kind='ps' for a penalty "
                f"of order {worst}."
            )

    if constraint is not None and kind == "ns":
        raise NotImplementedError(
            "constraint is not supported for kind='ns'. "
            "Use kind='cr', kind='ps', or remove the constraint."
        )

    if k is not None:
        if period is not None:
            resolved_n_knots = k - 1  # The join supplies the kth free value.
        elif kind in ("cr", "cr_cardinal"):
            resolved_n_knots = n_knots_from_k(kind, k, degree=3)
        else:
            resolved_n_knots = n_knots_from_k(kind, k, degree)
    elif n_knots is not None:
        resolved_n_knots = n_knots
    else:
        resolved_n_knots = 10 if period is None else _spline_config.PERIODIC_N_KNOTS

    cls = _SPLINE_KIND_MAP[kind]

    if kind in ("bs", "ps"):
        # Only a P-spline takes the keyword; ``bs`` never sees it.
        engine_kwargs = {"shape_engine": shape_engine} if kind == "ps" else {}
        return cast(
            "_SplineBase",
            cls(
                n_knots=resolved_n_knots,
                degree=degree,
                knot_strategy=knot_strategy,
                penalty=penalty,
                select=select,
                knots=knots,
                discrete=discrete,
                n_bins=n_bins,
                extrapolation=extrapolation,
                boundary=boundary,
                knot_alpha=knot_alpha,
                constraint=constraint,
                m=m,
                lambda_policy=lambda_policy,
                missing=missing,
                **range_kwargs,
                **engine_kwargs,
            ),
        )
    if kind in ("cr", "cr_cardinal"):
        return cast(
            "_SplineBase",
            cls(
                n_knots=resolved_n_knots,
                knot_strategy=knot_strategy,
                penalty=penalty,
                select=select,
                knots=knots,
                discrete=discrete,
                n_bins=n_bins,
                extrapolation=extrapolation,
                boundary=boundary,
                knot_alpha=knot_alpha,
                constraint=constraint,
                m=m,
                lambda_policy=lambda_policy,
                missing=missing,
                **range_kwargs,
            ),
        )
    return cast(
        "_SplineBase",
        cls(
            n_knots=resolved_n_knots,
            degree=degree,
            knot_strategy=knot_strategy,
            penalty=penalty,
            select=select,
            knots=knots,
            discrete=discrete,
            n_bins=n_bins,
            extrapolation=extrapolation,
            boundary=boundary,
            knot_alpha=knot_alpha,
            m=m,
            lambda_policy=lambda_policy,
            missing=missing,
        ),
    )


__all__ = [
    "BSplineSmooth",
    "CardinalCRSpline",
    "CubicRegressionSpline",
    "NaturalSpline",
    "PSpline",
    "Spline",
    "n_knots_from_k",
]
