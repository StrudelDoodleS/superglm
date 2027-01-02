"""Per-parameter term inference for a fitted distributional model.

Every predictor of a location-scale-shape fit carries its own terms, and this
module reports each one on its own link scale: the fitted effect over the
term's grid or level set, its Bayesian standard error, pointwise and
simultaneous bands, the Wood (2013) test of "this term is zero", and one
summary table over all of them.

The band construction is the Bayesian posterior ``N(beta_hat, V)`` whose
across-the-function coverage is Nychka (1988) as extended component-wise by
Marra and Wood (2012), *Scandinavian Journal of Statistics* 39(1), 53-74; the
max-deviation simultaneous critical value is Ruppert, Wand and Carroll (2003),
*Semiparametric Regression*, section 6.5, and comes from
:func:`superglm.distributional.posterior.simultaneous_critical_value`.

The term test is Wood (2013), *Biometrika* 100(1), 221-228, "On p-values for
smooth components of an extended generalized additive model", evaluated by
:func:`superglm.stats.wood_pvalue.wood_test_smooth` -- the same routine the
scalar path uses, so the two report the same statistic.  Its statistic is
``T_r = f_hat' V_f^{r-} f_hat`` with ``V_f`` the Bayesian covariance of the
term evaluated on a set of points and ``V_f^{r-}`` a rank-``r`` pseudo-inverse.

**The rank rule.**  Wood (2013), section 2.2, on why the rank is neither the
numerical rank of ``V_f`` nor a rounded EDF:

    "One way to avoid both this dropping of important terms, and the
    overweighting of highly penalized terms, is to relax the requirement for
    integer degrees of freedom in the test statistic.  Instead use ``r = nu``
    in a generalized ``T_r``, which is well defined for non-integer ``r``,
    varies smoothly with ``r``, but recovers a conventional Wald statistic
    when ``r = nu`` is integer."

Section 2.4 states which effective degrees of freedom ``nu`` is, for one term
of a multi-term model:

    "Note that if ``F = V X^T W X / phi`` then ``nu_j``, the required
    effective degrees of freedom for ``f_hat_j``, can be obtained by summing
    the diagonal elements of ``2F - FF`` corresponding to ``beta_hat_j``."

That is Wood's alternative EDF, and it is *not* the model's reported EDF
(``tr F`` over the same block, which this module reports as ``edf``);
:func:`_alternative_edf` computes it from ``JointInference.influence``, which
is exactly the ``F`` of that sentence.  Section 2.3 gives the reference
distribution the fractional rank implies, with ``k = floor(r) + 1`` and
``nu = r - k + 1``:

    "It follows that in the large sample limit under (2) and the null
    hypothesis, ``T_r ~ chi^2_r``, if ``r`` is integer, while for non-integer
    ``r``, ``T_r ~ chi^2_{k-2} + lambda_1 chi^2_1 + lambda_2 chi^2_1``, where
    ``lambda_1 = {nu + 1 + (1 - nu^2)^{1/2}}/2`` and
    ``lambda_2 = nu + 1 - lambda_1``."

The scale of a distributional model is modelled rather than estimated as a
free dispersion, so the reference is that chi-square mixture and never an F:
``wood_test_smooth`` is called with the residual degrees of freedom set to its
"scale known" sentinel.

Section 2.4 also settles which rows ``f_hat`` is evaluated on: the statistic is
computed through the QR factor of the term's model matrix, and "for large
datasets, little is usually gained by using the whole of ``X_j`` to compute
``T_r``, and we might as well use a random sample of ``n_s`` of its rows".
That matrix is the working-weighted design behind ``F`` above, so its factor is a root of the
term's own block of the fit's unpenalised information (``_information_root``): each row enters
with its working weight (sample weight and local curvature), matching mgcv's "weighted by the
iterative fitting weights", without reading training rows. Categorical cell
interactions and numeric-by-categorical slopes use the same coefficient-block
Wald chi-square test as a factor, without reading training rows.

**An ``"fs"`` interaction** has no effect when all its variance components are zero, on the
boundary of the parameter space. It is tested with a restricted likelihood ratio statistic
whose null distribution is simulated (Crainiceanu and Ruppert 2004, *JRSS B* 66(1), 165-185;
Greven et al. 2008, *JCGS* 17(4), 870-891, holding other variance components fixed; Chen,
Xiao and Staicu 2019, arXiv:1906.03320, on working responses).

**A random effect** is tested by Wood (2013), *Biometrika* 100(4), 1005-1010, "A simple
test for random effects in regression models": ``b' V^-1 b`` for its levels ``b`` and their
Bayesian covariance block ``V``.  With no effect ``b`` has covariance ``F V``, for the term's
influence block ``F = I - lambda V``, so the statistic is a sum of ``chi^2_1`` variables
weighted by the eigenvalues of ``F``.  It averages the EDF, which shrinkage holds well below
the number of levels.  The smoothing parameters are taken as known.
Where the data curve against the penalty on a limited parameter, ``F V`` is not a covariance
and the statistic has no reference distribution (even with the adjusted influence reported by
the fit), so the p-value is left blank.

**Closed curves.**  A curve with a ``period``, and an interaction with the whole of one,
leaves no direction unpenalised and uses the same Wald test against its own block of ``F``.

**Two shapes a level term takes.**  A term whose free levels live in a second
block -- an ``OrderedCategorical`` with ``specials=``, whose special levels sit
beside the smooth in the qualified term ``<parameter>:<term>:special`` --
reports both blocks in one payload, so a special level reads its own
coefficient and standard error instead of the smooth's exact zero;
:attr:`ParameterTermEffect.special` says which levels those are.  And a level
term the fit cannot identify -- one exactly collinear with an interaction on
the same feature, which a factor smooth carrying its own main effect produces
-- has an EDF and a covariance block of zero while the min-norm solve still
writes a number into its coefficients; :func:`summary_table` annotates that row
rather than leaving a reader to price off it.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import scipy.spatial
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._row_arrays import holds_dates, label_values
from superglm._warn import quiet_warnings
from superglm.diagnostics.convergence import lss_nonconvergence_reason
from superglm.diagnostics.separation import left_out_notes
from superglm.distributional._common import json_floats, json_number
from superglm.distributional.posterior import (
    CovarianceChoice,
    CovarianceKind,
    _posterior_draw_count,
    _posterior_draws_from_covariance,
    _resolved_posterior_covariance,
    simultaneous_critical_value,
)
from superglm.distributional.prediction_design import (
    DesignRows,
    _required_columns,
    build_feature_rows,
    build_predictor_design,
    own_predictor,
)
from superglm.distributional.predictor import designs_of, on_fitted_axis
from superglm.distributional.shared_noise import JointNoise, shared_of
from superglm.features._interaction_rules import rules_outcome
from superglm.features._spline_runtime import circle, closes
from superglm.features._stretch import stretch_texts
from superglm.features.categorical import Categorical, levels_without_rows
from superglm.features.change_point import FoundChangePoint
from superglm.features.constraint import (
    declared_rules,
    held_with,
    rule_reach,
    together_with,
)
from superglm.features.factor_smooth import (
    population_curve_columns,
    population_curve_contrasts,
    population_curve_terms,
)
from superglm.features.hand_drawn import drawn_at_base, drawn_on, drawn_part, point_change
from superglm.features.interaction import SplineNumeric, declared_group_names
from superglm.features.missing import (
    BLOCK,
    LEVEL,
    blanks_pass,
    number_readers,
    numbers_of,
    reads_average,
)
from superglm.features.numeric import Numeric
from superglm.features.piecewise import Piecewise
from superglm.features.points import Point, TermPoint, found_points, points_of, with_points_on
from superglm.features.random_effect import RandomEffect
from superglm.links import _is_shifted_log_link
from superglm.reml.penalty_algebra import penalty_component_dense_matrix
from superglm.solvers._structured.arrow import (
    ArrowInverse,
    Matrix,
    kept,
    principal_block,
    retained_form,
    row_forms,
    square_trace,
)
from superglm.stats.wood_pvalue import shrunk_tail, term_test_basis, wood_test_smooth
from superglm.terms import resolve_label
from superglm.types import reported_lambdas

if TYPE_CHECKING:
    from superglm.inference._sandwich_core import SandwichCovariance
    from superglm.inference._term_types import MissingLevel
    from superglm.inference.prediction_errors import LinkPredictor

TermKind = Literal["spline", "categorical", "numeric", "other"]

#: Payload schema version shared by the term-result serializers.
_SCHEMA_VERSION = 1
#: ``wood_test_smooth`` reads a non-positive residual df as "scale known".
_SCALE_MODELLED_RESIDUAL_DF = -1.0
#: Column order of :func:`summary_table`.
_SUMMARY_COLUMNS = (
    "parameter",
    "term",
    "edf",
    "lambda",
    "statistic",
    "rank",
    "p_value",
    "estimate",
    "se",
    "note",
)
#: Row label the summary gives a predictor's intercept.
_INTERCEPT = "(intercept)"
#: The groups that hold the rest of a term: its free levels, or its jumps and kinks.
_BESIDE = ("special", "points")
#: An EDF at or below this counts as "this term has no estimable direction".
_ABSORBED_EDF = 1.0e-10
#: A level block's eigenvalue at or below this share of its largest is an aliased direction's.
_LEVEL_RANK_RTOL = 1.0e-7
#: A random effect whose EDF a level is at or below this is fitted as none: its p-value is one.
_NO_EFFECT_EDF = 1.0e-6
#: What a term repaired after the fit reports in place of its inference.
REPAIRED_NOTE = "repaired after the fit (Constraint.postfit): inference withheld"
#: What a main curve reported on its ``sz`` population has in place of a test.
POPULATION_NOTE = (
    "test withheld: the reported curve is the unseen-level prediction less any constant placed "
    "in the intercept, not this term's coefficients alone; judge it from its standard errors or "
    "confidence band"
)
#: Note reported in place of a term test when the training rows leave the term aliased.
UNTOLD_NOTE = "no test: the training rows do not tell it from the other terms"
#: Note reported in place of a term test for an ``"fs"`` interaction under non-unit case weights.
CASE_WEIGHTS_NOTE = "no test: null distribution is unknown for case weights other than 1"
#: Note reported in place of a term test for an ``"fs"`` factor smooth under ``cluster=``.
#: The simulated test draws rows that share nothing, and the closed-curve test called real, at 5%, 12
#: curves without any effect in 8 (mean) and 19 (spread) of 100 datasets of 40 clusters.
CLUSTER_CURVES_NOTE = (
    "no test under cluster=: with one curve per level, curves that have no effect come out "
    "significant too often"
)
#: Note reported in place of a term test when the test's effective degrees of freedom are below 0.
NO_RANK_NOTE = (
    "no test: this term's effective degrees of freedom are below 0; "
    "simplify the term or compare the fit without it"
)
#: Note reported in place of a random-effect test when data curve against a limited parameter's penalty.
LIMIT_NOTE = (
    "no test: on part of this term the parameter sits near its limit, "
    "where the test has no valid null distribution; compare the fit without the term"
)
#: What the intercept of a parameter with a repaired term reports in place of its inference.
REPAIRED_INTERCEPT_NOTE = (
    "re-estimated after the post-fit repair of {terms} (Constraint.postfit): inference withheld"
)


def _json_array(values: NDArray | None) -> list[float | None] | None:
    return None if values is None else json_floats(values)


@dataclass(frozen=True)
class ParameterTermEffect:
    """One term of one predictor, reported on that predictor's link scale.

    ``special`` is aligned with ``levels`` and is true at each level whose
    effect comes from the term's free ``:special`` block rather than from its
    smooth; it is ``None`` for a term that has no such block, which is every
    term except an ``OrderedCategorical`` fitted with ``specials=``.

    ``separated`` marks levels whose contrasts have no finite estimate. Their
    fitted effects are shown with blank standard errors and intervals.

    ``change_points`` is what the fit found for each change point the term's
    rules end at, and ``points`` a spline's jumps and kinks with their sizes.
    ``missing`` holds a :class:`MissingLevel` for opted-in terms, on the same
    scale as the summary (for ``Numeric``, against a value of 0).
    """

    parameter: str
    link: str
    term: str
    kind: TermKind
    x: NDArray[np.float64] | None
    levels: tuple[str, ...] | None
    special: tuple[bool, ...] | None
    effect: NDArray[np.float64]
    se: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    lower_simultaneous: NDArray[np.float64] | None
    upper_simultaneous: NDArray[np.float64] | None
    critical_value: float | None
    multiplier: NDArray[np.float64] | None
    edf: float
    lambdas: Mapping[str, float]
    covariance_kind: str
    alpha: float
    schema_version: int = field(default=_SCHEMA_VERSION)
    separated: tuple[bool, ...] | None = None
    change_points: tuple[FoundChangePoint, ...] = ()
    points: tuple[TermPoint, ...] = ()
    missing: MissingLevel | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "lambdas", MappingProxyType(dict(self.lambdas)))

    def to_json(self) -> dict[str, Any]:
        """Emit the payload as lists, floats, strings and ``None`` only."""
        payload = {
            "schema_version": int(self.schema_version),
            "parameter": self.parameter,
            "link": self.link,
            "term": self.term,
            "kind": self.kind,
            "x": _json_array(self.x),
            "levels": None if self.levels is None else list(self.levels),
            "special": None if self.special is None else [bool(value) for value in self.special],
            "effect": _json_array(self.effect),
            "se": _json_array(self.se),
            "lower": _json_array(self.lower),
            "upper": _json_array(self.upper),
            "lower_simultaneous": _json_array(self.lower_simultaneous),
            "upper_simultaneous": _json_array(self.upper_simultaneous),
            "critical_value": (
                None if self.critical_value is None else json_number(self.critical_value)
            ),
            "multiplier": _json_array(self.multiplier),
            "edf": json_number(self.edf),
            "lambdas": {name: float(value) for name, value in self.lambdas.items()},
            "covariance_kind": self.covariance_kind,
            "alpha": float(self.alpha),
        }
        if self.separated is not None:
            payload["separated"] = list(self.separated)
        if self.change_points:
            payload["change_points"] = [found.to_dict() for found in self.change_points]
        if self.points:
            payload["points"] = [asdict(point) for point in self.points]
        if self.missing is not None:
            payload["missing"] = {
                name: json_number(value) if isinstance(value, float) else value
                for name, value in asdict(self.missing).items()
            }
        return payload


@dataclass(frozen=True)
class TermTest:
    """The Wood (2013) test of a term against zero, or its Wald analogue.

    ``rank`` is the degrees of freedom ``statistic`` is read against. For a random effect it
    is the EDF: what ``statistic`` averages where there is no effect.

    ``note`` explains when separation limits the test or a corrected covariance
    request falls back to the fixed covariance, and says where an interaction on
    a stretch applies.
    """

    parameter: str
    term: str
    statistic: float
    rank: float
    p_value: float
    edf: float
    schema_version: int = field(default=_SCHEMA_VERSION)
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        """Emit the payload as floats, strings and ``None`` only."""
        return {
            "schema_version": int(self.schema_version),
            "parameter": self.parameter,
            "term": self.term,
            "statistic": json_number(self.statistic),
            "rank": json_number(self.rank),
            "p_value": json_number(self.p_value),
            "edf": json_number(self.edf),
            "note": self.note,
        }


@dataclass(frozen=True, eq=False)
class _BlankContrast:
    """Linear contrast ``row`` over ``columns`` giving a term's reported blank-row effect.

    ``shown`` is true when the fit identifies the contrast; ``runs_off`` is true when
    the reference value (base level or a two-value numeric's zero) is separated.
    ``own`` records whether the blank-row indicator coefficient alone is identified, and ``alone``
    flags whether a single cluster settles the contrast under ``cluster=``.
    """

    columns: NDArray[np.intp]
    row: NDArray[np.float64]
    shown: bool
    runs_off: bool
    own: bool = True
    alone: bool = False

    @property
    def read(self) -> NDArray[np.intp]:
        """Return the active columns of ``columns`` carrying non-zero weights in ``row``."""
        return self.columns[self.row != 0.0]

    def value(self, beta: NDArray) -> float:
        return float(self.row @ beta[self.columns])

    def error(self, matrix: Matrix) -> float:
        if self.runs_off or not self.shown:
            return float("nan")
        block = matrix[np.ix_(self.columns, self.columns)]
        return math.sqrt(max(float(self.row @ block @ self.row), 0.0))


@dataclass(frozen=True)
class _PreparedTermEffect:
    """Covariance-independent state of one fully validated effect panel."""

    parameter: str
    link: str
    term: str
    kind: TermKind
    x: NDArray[np.float64] | None
    levels: tuple[str, ...] | None
    special: tuple[bool, ...] | None
    design: DesignRows
    # The term's own columns at its reference, which ``design`` is measured from.
    anchor: NDArray[np.float64]
    columns: NDArray[np.intp]
    beta: NDArray[np.float64]
    effect: NDArray[np.float64]
    multiplier: NDArray[np.float64] | None
    edf: float
    lambdas: Mapping[str, float]
    alpha: float
    # One number, or one a level under ``cluster=`` (Student's t on its degrees of freedom).
    pointwise_critical: float | NDArray[np.float64]
    draw_count: int | None
    seed: int | None
    withheld: bool = False
    separated: NDArray[np.bool_] | None = None
    points: tuple[TermPoint, ...] = ()
    # Opted-in term spec and blank-row contrast, or ``None``.
    at_blank: tuple[Any, _BlankContrast] | None = None
    # Main curve reported on its ``sz`` population (``population_curve_contrasts``), or a
    # factor's levels at their per-level slopes' training averages (``_level_contrasts``):
    # ``design`` acts on these coefficient contrasts rather than on ``columns``.
    contrasts: NDArray[np.float64] | None = None
    # Rows whose reported standard error is blank (unidentified, separated or without training rows).
    blank: NDArray[np.bool_] | None = None
    # Under ``cluster=``, per-point degrees of freedom (whose minimum sets the simultaneous band)
    # and the degrees of freedom behind any blank-row level.
    freedom: NDArray[np.float64] | None = None
    blank_freedom: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "lambdas", MappingProxyType(dict(self.lambdas)))


@dataclass(frozen=True)
class _PreparedTermTest:
    """Covariance-independent state of one fully validated term test."""

    qualified: str
    parameter: str
    term: str
    term_slice: slice
    beta: NDArray[np.float64]
    edf: float
    level_term: bool
    # Fixed-covariance block read by the test of a random effect or closed curve
    # (paired with ``closed_influence``).
    random_effect: Matrix | None
    # Term's diagonal block of unpenalised data curvature for smooth-term tests, or ``None``.
    information: NDArray[np.float64] | None
    alternative_edf: float | None
    closed_influence: NDArray[np.float64] | None = None
    # Cached ``_drawn_curves_test`` triple for an ``"fs"`` term, or ``None``.
    drawn: tuple[float, float, float] | None = None
    term_basis: NDArray | None = None
    # Why there is no test, or "".
    withheld: str = ""
    identified: NDArray[np.intp] | None = None
    separation_note: str = ""
    unrecorded_note: str = ""
    stretch_note: str = ""
    # The jumps and kinks that the block's coefficients are the sizes of.
    points: tuple[Point, ...] = ()
    # Link-scale jump or slope change added by a hand edit at the point.
    point_move: float = 0.0
    # True for discovered change-point knot values or a linear numeric blank-row level
    # (whole factor against 0, not tested against 1).
    found: bool = False
    # Robust covariance supplied for this test, or ``None`` for model-based covariance.
    robust: SandwichCovariance | None = None
    # Contrast printed for a blank-row level block, or ``None``.
    at_blank: _BlankContrast | None = None
    # Evaluation grid used for a one-dimensional curve term, or ``None``.
    grid: NDArray[np.float64] | None = None
    # Coefficient contrasts held by ``beta`` for a factor with per-level numeric slopes
    # (``_level_contrasts``), or ``None``.
    contrasts: NDArray[np.float64] | None = None
    # Persisted ``JointNoise`` when fitted with ``cluster=``, or ``None``.
    shared: JointNoise | None = None


def _opened(fitted: Any, at: NDArray, rows: DesignRows | None = None, *, robust: bool) -> NDArray:
    """Call :func:`link_predictors.opened` lazily so prediction on a saved model skips loading it."""
    from superglm.distributional.link_predictors import opened

    return opened(fitted, at, rows, robust=robust)


def _level_domain(spec: Any) -> tuple[Any, ...] | None:
    """Return a term's fitted level domain, or ``None`` if it has no levels.

    A ``Categorical`` names it ``_levels``; an ``OrderedCategorical`` keeps the
    ordered domain in ``_ordered_levels``.  Reading the compiled spec is what
    makes the reference level and any level pinned to it come back on the same
    footing as the estimated ones: neither owns a design column, so both read
    back as an exact zero effect: the reference level carries a zero standard
    error, whereas a pinned level carries a blank one (``levels_without_rows``).
    """
    for attribute in ("_levels", "_ordered_levels"):
        levels = getattr(spec, attribute, None)
        if levels is not None and len(levels) > 0:
            return tuple(levels)
    return None


def _special_domain(spec: Any) -> tuple[str, ...]:
    """Return the level labels a term reports through its free ``:special`` block.

    ``OrderedCategorical`` reports each special under the label its own domain
    spells it with, which is the namespace ``_level_domain`` returns them in, so
    the two line up by string without re-deriving either list (including ``"(missing)"``).
    """
    return tuple(str(level) for level in getattr(spec, "_free_levels", ()))


def _term_kind(spec: Any) -> TermKind:
    from superglm.features.polynomial import Polynomial
    from superglm.features.spline import _SplineBase

    if _level_domain(spec) is not None:
        return "categorical"
    if isinstance(spec, _SplineBase | Polynomial):
        return "spline"
    if isinstance(spec, Numeric):
        return "numeric"
    return "other"


def _resolve_term(fitted: Any, parameter: str, term: str) -> tuple[str, Any, slice]:
    """Return ``(qualified name, predictor state, global term slice)``."""
    state = fitted.layout.predictor(parameter)
    qualified = f"{parameter}:{term}"
    try:
        term_slice = fitted.layout.term_slices[qualified]
    except KeyError:
        absent = _unfitted_group_note(fitted, parameter, term)
        if absent:
            raise KeyError(f"{qualified!r} has no coefficients: {absent}") from None
        known = sorted(
            name for name in fitted.layout.term_slices if name.startswith(f"{parameter}:")
        )
        raise KeyError(f"unknown term {qualified!r}; predictor {parameter!r} has {known}") from None
    return qualified, state, term_slice


def _unfitted_group_note(fitted: Any, parameter: str, term: str) -> str:
    """Why a group the predictor declares has no coefficients, or ``""`` for any other name."""
    if f"{parameter}:{term}" in fitted.layout.term_slices:
        return ""
    specs = _compiled_predictor(fitted, parameter).compiled.interaction_specs
    if str(term) not in declared_group_names(specs):
        return ""
    name = str(term).rpartition(":")[0]
    return (
        f"{str(term)!r} was not fitted, because the training rows do not identify a "
        f"bilinear direction for {name!r}; {name + ':wiggly'!r} holds the whole term."
    )


def _stretch_note(fitted: Any, parameter: str, term: Hashable) -> str:
    """Where the interaction that owns ``term`` applies, when it is on a stretch; ``""`` otherwise.

    The interaction's own text (``stretch_text``): the stretch with the ends the fit kept,
    where the interaction is 1.0, and what the rows do not determine or the fit held there.
    """
    compiled = _compiled_predictor(fitted, parameter).compiled
    texts = stretch_texts(compiled.interaction_specs)
    owners = (g.feature_name for g in compiled.groups if g.interaction and g.name == str(term))
    return next((texts.get(owner, "") for owner in owners), "")


def repaired_terms(fitted: Any) -> tuple[str, ...]:
    """Qualified names of the terms a ``Constraint.postfit`` rule repaired after the fit."""
    edit = fitted.fit_state.hand_edit
    return () if edit is None else edit.repaired_terms


def repair_covering(fitted: Any, qualified: str) -> str | None:
    """The repaired term whose record covers ``qualified``: the term itself, or, for a free-level
    block ``<term>:special``, the smooth it belongs to; ``None`` when neither was repaired.

    A column whose own name ends in ``:special`` is a term of its own, matched exactly.
    """
    repaired = repaired_terms(fitted)
    if qualified in repaired:
        return qualified
    if not repaired:
        return None
    parameter, _, label = qualified.partition(":")
    parent = _free_level_parent(fitted, parameter, label)
    qualified_parent = f"{parameter}:{parent}"
    return qualified_parent if parent is not None and qualified_parent in repaired else None


def _inference_withheld(fitted: Any, qualified: str) -> bool:
    """Whether a term's inference is withheld: it, or the smooth its free levels belong to, was
    repaired after the fit, and the projection has no reference distribution of the fit's."""
    return repair_covering(fitted, qualified) is not None


def _compiled_predictor(fitted: Any, parameter: str) -> Any:
    """Return one predictor's compiled state."""
    for predictor in fitted.compiled_predictors:
        if predictor.name == parameter:
            return predictor
    raise KeyError(f"unknown predictor {parameter!r}")


def _feature_label(fitted: Any, parameter: str, term: Hashable) -> Any:
    """The column label of the main term ``term`` names, or ``term`` itself.

    A term is found by its label or by the label's text, as ``_resolve_term``
    finds its coefficients: ``0`` and ``"0"`` name one term, and no predictor
    holds two labels with one text.
    """
    return resolve_label(term, _compiled_predictor(fitted, parameter).compiled.specs)


def _compiled_spec(fitted: Any, parameter: str, term: Hashable) -> Any:
    """Return the compiled feature spec of a term, or ``None`` for an interaction."""
    specs = _compiled_predictor(fitted, parameter).compiled.specs
    return specs.get(_feature_label(fitted, parameter, term))


def _interaction_blocks(fitted: Any, parameter: str) -> dict[Any, slice]:
    """Return a mapping from each interaction key of ``parameter`` to its coefficient slice."""
    specs = _compiled_predictor(fitted, parameter).compiled.interaction_specs
    slices = fitted.layout.term_slices
    return {key: slices[name] for key in specs if (name := f"{parameter}:{key}") in slices}


def _population_columns(
    fitted: Any, parameter: str, term: Hashable, x: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return what active ``sz`` terms add to main curve ``term`` at ``x`` (``population_curve_columns``)."""
    compiled = _compiled_predictor(fitted, parameter).compiled
    name = _feature_label(fitted, parameter, term)
    return population_curve_columns(
        name,
        compiled.specs.get(name),
        x,
        compiled.interaction_specs,
        _interaction_blocks(fitted, parameter),
        len(fitted.coefficients),
        intercept=fitted.layout.predictor(parameter).intercept_index is not None,
    )


def average_slopes(
    fitted: Any, parameter: str, term: Hashable
) -> list[tuple[NDArray[np.float64], slice]]:
    """Return ``(averages, slice)`` pairs for per-level numeric slopes attached to factor ``term``.

    Each entry pairs the numeric column's training average per non-base level
    (``average_numbers``) with that interaction's coefficient slice.
    """
    from superglm.features.interaction import average_numbers

    specs = _compiled_predictor(fitted, parameter).compiled.interaction_specs
    blocks = _interaction_blocks(fitted, parameter)
    averages = average_numbers(_feature_label(fitted, parameter, term), specs)
    return [(average, blocks[pair]) for pair, average in averages.items()]


def _level_contrasts(
    fitted: Any, parameter: str, term: Hashable, columns: NDArray[np.intp]
) -> NDArray[np.float64] | None:
    """Return coefficient contrasts evaluating factor ``term``'s levels at their slopes' averages.

    Returns one column per entry in ``columns``, or ``None`` when ``term`` has no per-level
    numeric slope.
    """
    slopes = average_slopes(fitted, parameter, term)
    if not slopes:
        return None
    each = np.arange(len(columns))
    contrasts = np.zeros((len(fitted.coefficients), len(columns)))
    contrasts[columns, each] = 1.0
    for average, block in slopes:
        contrasts[np.arange(block.start, block.stop), each] = average
    return contrasts


def _free_level_parent(fitted: Any, parameter: str, term: Hashable) -> str | None:
    """The feature that owns the block ``term`` (``_BESIDE``), or None for any other term.

    Main columns and interactions can also end in ``:special``. Their names
    alone do not make them a block of another term.
    """
    for group in _compiled_predictor(fitted, parameter).compiled.groups:
        if group.name == term and group.subgroup_type in (*_BESIDE, BLOCK):
            return str(group.feature_name)
    return None


def _block_beside(fitted: Any, parameter: str, term: Hashable) -> str | None:
    """The qualified name of the block that holds the rest of ``term`` (``_BESIDE``), if any."""
    for group in _compiled_predictor(fitted, parameter).compiled.groups:
        if group.subgroup_type in _BESIDE and str(group.feature_name) == str(term):
            return f"{parameter}:{group.name}"
    return None


def _all_blocks(fitted: Any, parameter: str, term: Hashable) -> list[str]:
    """Return every compiled block name of ``term`` in column order, blank-level block last."""
    groups = _compiled_predictor(fitted, parameter).compiled.groups
    return [group.name for group in groups if str(group.feature_name) == str(term)]


def _free_level_slice(fitted: Any, parameter: str, term: Hashable) -> slice | None:
    """The coefficients of the block that holds the rest of ``term``, if any."""
    block = _block_beside(fitted, parameter, term)
    return None if block is None else fitted.layout.term_slices[block]


def _interaction_on(fitted: Any, parameter: str, feature: Hashable) -> str | None:
    """Name the predictor's first interaction built on ``feature``, if any."""
    compiled = _compiled_predictor(fitted, parameter).compiled
    label = resolve_label(feature, compiled.specs)
    for name in compiled.interaction_order:
        if label in compiled.interaction_specs[name].parent_names:
            return name
    return None


def _fitted_level_specs(fitted: Any, name: Hashable) -> list[Any]:
    """Every term that reads column ``name`` with levels: the main terms in
    predictor order, then the factor smooths whose group it is."""
    from superglm.features.factor_smooth import FactorSmooth

    mains: list[Any] = []
    groups: list[Any] = []
    for predictor in fitted.compiled_predictors:
        compiled = predictor.compiled
        spec = compiled.specs.get(name)
        if spec is not None and _level_domain(spec) is not None:
            mains.append(spec)
        groups.extend(
            spec
            for spec in getattr(compiled, "interaction_specs", {}).values()
            if isinstance(spec, FactorSmooth) and spec.group == name and _level_domain(spec)
        )
    return mains + groups


def _fitted_level_spec(fitted: Any, name: Hashable) -> Any | None:
    """Return the first of :func:`_fitted_level_specs`, or ``None`` if no term
    reads column ``name`` with levels."""
    specs = _fitted_level_specs(fitted, name)
    return specs[0] if specs else None


def _read_by_all(specs: Sequence[Any], labels: Sequence[Any]) -> NDArray[np.bool_]:
    """Which raw labels every term in ``specs`` reads at one of its own fitted levels."""
    readable = np.ones(len(labels), dtype=bool)
    for spec in specs:
        domain = set(_level_domain(spec) or ())
        readable &= np.array([level in domain for level in _read_levels(spec, labels)], dtype=bool)
    return readable


def _fitted_levels(fitted: Any, name: Hashable) -> tuple[Any, ...] | None:
    """Return the level domain of the first term that reads column ``name`` with levels."""
    spec = _fitted_level_spec(fitted, name)
    return None if spec is None else _level_domain(spec)


def _read_levels(spec: Any, labels: Sequence[Any]) -> NDArray:
    """Return the fitted level a categorical term reads each raw label at.

    This is the term's own predict-time resolution, so its spelling, grouping
    and unseen policy decide, as they do in ``predict``.  A label the term
    refuses as unseen at fit keeps its raw spelling, so it matches no fitted
    level.  A term without a resolver, such as a ``RandomEffect``, reads its
    raw labels as its levels.
    """
    resolve = getattr(spec, "_resolved_labels", None) or getattr(
        spec, "_resolve_predict_labels", None
    )
    labels = label_values(labels, _level_domain(spec) or ())
    if resolve is None:
        return np.asarray(labels, dtype=object)
    try:
        return _resolve_quietly(resolve, labels)
    except ValueError:
        return np.array([_read_one_level(resolve, label) for label in labels], dtype=object)


def _resolve_quietly(resolve: Any, labels: Sequence[Any]) -> NDArray:
    """Resolve raw labels without the routing warnings ``predict`` reports."""
    with quiet_warnings():
        return np.asarray(resolve(np.asarray(labels, dtype=object)), dtype=object)


def _read_one_level(resolve: Any, label: Any) -> Any:
    """Return the fitted level one raw label is read at, or the label if refused."""
    try:
        return _resolve_quietly(resolve, [label])[0]
    except ValueError:
        return label


def _level_inputs(readers: Sequence[Any], levels: Sequence[Any], values: Any) -> list[Any]:
    """Return the input label that reads each fitted level of ``readers[0]``.

    ``readers`` are :func:`_fitted_level_specs` of the column. A term's levels
    can differ from the labels it reads: a grouped term's are its group labels,
    and another reader may spell them differently. Each level is swept through
    the first of the frame's labels, in sorted order, that the term reads at it,
    preferring labels every reader reads at one of its fitted levels. A level
    with no label in the frame is swept through its first member every reader
    reads, else its first member.
    """
    spec = readers[0] if readers else None
    grouping = None if spec is None else getattr(spec, "_grouping", None)
    if grouping is None and len(readers) < 2:
        return list(levels)
    _, labels = pd.factorize(values, sort=True)
    present: dict[Any, Any] = {}
    readable = _read_by_all(readers, labels)
    for label, level, _ in sorted(
        zip(labels, _read_levels(spec, labels), readable, strict=True), key=lambda row: not row[2]
    ):
        present.setdefault(level, label)

    def member(level: Any) -> Any:
        members = (
            [level] if grouping is None else grouping.group_to_originals.get(str(level), [level])
        )
        readable = _read_by_all(readers, members)
        return members[int(np.argmax(readable))]

    return [present[level] if level in present else member(level) for level in levels]


def _column_levels(fitted: Any, frame: EagerFrame, name: Hashable) -> list[Any] | None:
    """Return a column's level order, or ``None`` for a numeric column without levels.

    The fitted level domain (:func:`_fitted_levels`) when a term reads the column
    with levels; otherwise, for a non-numeric column, its declared categories or
    else its observed labels sorted.  Term effects and the surfaces sweep this
    domain and break a tied mode by it.
    """
    levels = _fitted_levels(fitted, name)
    if levels is not None:
        return list(levels)
    if frame.column_kind(name) == "numeric":
        return None
    declared = frame.column_declared_categories(name)
    if declared is not None:
        return list(declared)
    return list(pd.factorize(frame.column_array(name), sort=True)[1])


def _numeric_range(
    frame: EagerFrame, name: Hashable, n_points: int, spec: Any = None
) -> NDArray[np.float64]:
    """Return ``n_points`` evenly spaced points spanning ``name``'s non-missing range.

    Date columns are converted onto ``spec``'s fitted date axis.
    """
    if not len(frame):
        raise ValueError(
            f"Cannot evaluate {name!r} because the frame has no rows. Pass a non-empty "
            "DataFrame, such as the rows the model was fitted on."
        )
    values = numbers_of(spec, frame.column_array(name))
    return np.linspace(float(np.nanmin(values)), float(np.nanmax(values)), n_points)


def _held_as_number(fitted: Any, frame: EagerFrame, name: Hashable) -> bool:
    """Return whether column ``name`` is held and described as a number rather than by levels.

    True when no term reads ``name`` with levels and it is stored as numbers, or a built-in
    numeric term reads it from non-numeric storage (for dates, only ``Numeric``). Booleans
    keep their levels so they are held at a value they take, not at a median such as 0.5.
    """
    if _fitted_levels(fitted, name) is not None:
        return False
    kind, designs = frame.column_kind(name), designs_of(fitted.compiled_predictors)
    if kind in ("numeric", "boolean"):
        return kind == "numeric"
    read, dated = number_readers(designs), holds_dates(frame.column_array(name))
    return any(n == name and (isinstance(spec, Numeric) or not dated) for n, spec in read)


def _reference_value(fitted: Any, frame: EagerFrame, name: Hashable) -> Any:
    """Return a column's training centre, missing values ignored.

    A column :func:`_held_as_number` is held at the median of its values as
    ``Numeric`` converts them.  Any other column is held at its most frequent
    fitted level, counted over the labels the term reads at it; a tie goes to the
    level that comes first in :func:`_column_levels` order.
    A label the term reads at no fitted level is held only if no fitted level is
    present.  The value returned is the chosen level's most frequent label, so a
    grouped term is held at one of its members; when some label is read at a
    fitted level by every term that reads the column with levels, only such
    labels are chosen, so no other term is handed a label it never fitted.
    """
    values = frame.column_array(name)
    empty = (
        f"column {name!r} has no non-missing values to take a training centre from; "
        "pass rows that have values for it, or name its value in the reference"
    )
    if _held_as_number(fitted, frame, name):
        # Missing entries are dropped before conversion: ``pd.NA`` in an object or
        # string column does not convert to a float, and the centre ignores them.
        present = values[~pd.isna(values)]
        if present.size == 0:
            raise ValueError(empty)
        numeric = on_fitted_axis(fitted.compiled_predictors, name, present)
        if np.all(np.isnan(numeric)):
            raise ValueError(empty)
        return float(np.nanmedian(numeric))
    codes, labels = pd.factorize(values, sort=True)
    present = codes[codes >= 0]
    if present.size == 0:
        raise ValueError(empty)
    counts = np.bincount(present, minlength=len(labels))
    spec = _fitted_level_spec(fitted, name)
    read = list(labels) if spec is None else list(_read_levels(spec, labels))
    rank = {
        level: position for position, level in enumerate(_column_levels(fitted, frame, name) or ())
    }
    if not any(level in rank for level in read):
        # No fitted level is present, so each label stands for itself.
        read = list(labels)
    level_counts: dict[Any, int] = {}
    for level, count in zip(read, counts.tolist(), strict=True):
        level_counts[level] = level_counts.get(level, 0) + count
    # A label read at no fitted level is held only when no fitted level is present.
    candidates = {level: count for level, count in level_counts.items() if level in rank}
    candidates = candidates or level_counts
    readable = _read_by_all(_fitted_level_specs(fitted, name), labels)
    readable |= not readable.any()
    usable = {read[code] for code in np.flatnonzero(readable)}
    candidates = {level: count for level, count in candidates.items() if level in usable}
    top = max(candidates.values())
    level = min(
        (level for level, count in candidates.items() if count == top),
        key=lambda level: rank.get(level, len(rank)),
    )
    members = [code for code, read_at in enumerate(read) if read_at == level and readable[code]]
    return labels[max(members, key=lambda code: counts[code])]


def centre_row(fitted: Any, frame: EagerFrame, names: Sequence[Hashable]) -> pd.DataFrame:
    """Return a one-row DataFrame holding each column in ``names`` at its training centre.

    An all-blank column keeps a blank where every term reading it accepts blanks.
    """
    passing = blanks_pass(designs_of(fitted.compiled_predictors))

    def centre(name: Hashable) -> Any:
        values = frame.column_array(name)
        if name in passing and len(values) and pd.isna(values).all():
            return values[0]
        return _reference_value(fitted, frame, name)

    row = {name: [centre(name)] for name in names}
    return pd.DataFrame(row, index=[0])  # One row, even for a model that reads no column.


def _term_grid(
    frame: EagerFrame, spec: Any, column: Hashable, n_points: int
) -> NDArray[np.float64]:
    """Return the sweep grid for a non-level main effect, including its declared points."""
    # Draw a closed curve over one turn regardless of how many turns the data span.
    drawn = (
        _numeric_range(frame, column, n_points, spec)
        if getattr(spec, "period", None) is None
        else np.linspace(*circle(spec), n_points)
    )
    return with_points_on(drawn, spec)


def _sweep(
    fitted: Any,
    frame: EagerFrame,
    parameter: str,
    term: str,
    n_points: int,
) -> tuple[pd.DataFrame, NDArray[np.float64] | None, tuple[str, ...] | None]:
    """Build the one-term evaluation frame and the grid or levels it sweeps.

    The frame contains only the columns read by ``term``'s own design columns: its own column and,
    where a folding ``sz`` term adds to it, that interaction's curve column held at its training
    centre.
    """
    spec = _compiled_spec(fitted, parameter, term)
    if spec is None:
        ispec = _compiled_predictor(fitted, parameter).compiled.interaction_specs.get(term)
        if isinstance(ispec, SplineNumeric):
            curve, number = ispec.parent_names
            raise NotImplementedError(
                f"term {parameter}:{term!r} is a slope showing how the effect of {number!r} varies "
                f"along {curve!r}, which SuperLSS does not plot or tabulate yet; to read the "
                f"{parameter!r} link-scale slope and its standard error at any {curve!r}, call "
                f"predict_link(rows, reference=..., se_fit=True) with rows one step of {number!r} "
                "apart"
            )
        raise NotImplementedError(
            f"term {parameter}:{term!r} is an interaction and has no one-dimensional "
            "effect grid; report it as a surface instead"
        )
    column = _feature_label(fitted, parameter, term)
    columns = _required_columns((own_predictor(_compiled_predictor(fitted, parameter), column),))

    levels = _level_domain(spec)
    if levels is not None:
        readers = [
            spec,
            *(other for other in _fitted_level_specs(fitted, column) if other is not spec),
        ]
        swept: Any = _level_inputs(readers, levels, frame.column_array(column))
        grid = None
        names = tuple(str(level) for level in levels)
    else:
        swept = grid = _term_grid(frame, spec, column, n_points)
        names = None

    rows = len(swept)
    data: dict[Hashable, pd.Series] = {
        name: pd.Series(swept)
        if name == column
        else pd.Series([_reference_value(fitted, frame, name)] * rows)
        for name in columns
    }
    return pd.DataFrame(data), grid, names


def _reference_row(
    spec: Any, levels: tuple[str, ...] | None, design: DesignRows
) -> NDArray[np.float64]:
    """The row of ``design``, one row per level, at the term's reference level; else zeros.

    An effect by level is a contrast with this row. A term whose columns are
    centred on fitting reads a constant there, which the intercept carries.
    """
    base = getattr(spec, "_base_level", None)
    if levels is None or base is None or str(base) not in levels:
        return np.zeros(design.shape[1], dtype=np.float64)
    at = levels.index(str(base))
    return np.asarray(design[at : at + 1])[0]


def _own_columns(
    fitted: Any, state: Any, column: Hashable, values: NDArray, *term_slices: slice
) -> NDArray[np.float64]:
    """Return a non-level main effect's design columns evaluated from ``values`` alone."""
    local = build_feature_rows(_compiled_predictor(fitted, state.name), state, column, values)
    offset = state.coefficient_slice.start
    return np.hstack(
        [local[:, block.start - offset : block.stop - offset] for block in term_slices]
    )


def _numeric_anchor(
    fitted: Any, frame: EagerFrame, parameter: str, term: str, state: Any, *term_slices: slice
) -> NDArray[np.float64]:
    """A ``Numeric`` term's own columns at its column's training centre, which it is read against.

    That centre (:func:`_reference_value`) is the value a sweep holds the column at for
    every other term, so the term's effect is ``beta (x - x_ref)``.  The term reads its
    own column alone, so no other column is read.
    """
    column = _feature_label(fitted, parameter, term)
    values = np.array([_reference_value(fitted, frame, column)])
    return _own_columns(fitted, state, column, values, *term_slices)[0]


def _reference_design(
    fitted: Any,
    frame: EagerFrame,
    parameter: str,
    term: str,
    state: Any,
    *term_slices: slice,
    reference: Callable[[], pd.DataFrame] | None = None,
) -> NDArray[np.float64]:
    """The term's own columns at its reference, or zeros for a term with none.

    A term with levels is read against its reference level and a ``Numeric`` term
    against its column's training centre (:func:`_numeric_anchor`); a spline's
    columns are centred on fitting and are read as they are.  ``reference`` returns
    a one-row frame of every column the model reads, such as the row a caller holds
    at the training centre; only a level term calls it, and is then evaluated at its
    reference level in that row alone, not in a sweep of every level.  The term's
    own columns read only its own column, so the other values change only the cost.
    """
    spec = _compiled_spec(fitted, parameter, term)
    if spec is not None and _term_kind(spec) == "numeric":
        return _numeric_anchor(fitted, frame, parameter, term, state, *term_slices)
    zeros = np.zeros(sum(block.stop - block.start for block in term_slices), dtype=np.float64)
    domain = _level_domain(spec) if spec is not None else None
    if domain is None:
        return zeros
    if reference is None:
        evaluation, _, levels = _sweep(fitted, frame, parameter, term, 2)
        rows = _term_rows(fitted, evaluation, state, *term_slices, term=term)
        return _reference_row(spec, levels, rows)
    base = getattr(spec, "_base_level", None)
    names = [str(level) for level in domain]
    if base is None or str(base) not in names:
        return zeros
    column = _feature_label(fitted, parameter, term)
    readers = [
        spec,
        *(other for other in _fitted_level_specs(fitted, column) if other is not spec),
    ]
    # ``_level_inputs`` reads the column only for a grouped term or a column several terms read.
    plain = getattr(spec, "_grouping", None) is None and len(readers) < 2
    values = None if plain else frame.column_array(column)
    evaluation = reference().copy()
    evaluation[column] = _level_inputs(readers, [domain[names.index(str(base))]], values)
    return np.asarray(_term_rows(fitted, evaluation, state, *term_slices, term=term))[0]


def _blank_contrast(
    fitted: Any, parameter: str, term: str, state: Any, spec: Any, robust: bool = False
) -> _BlankContrast:
    """Build the contrast giving ``term``'s blank-row effect on its reporting scale.

    For a factor with per-level numeric slopes, evaluates the blank row at the numeric
    partners' training averages alongside the other levels.
    """
    from superglm.features.interaction import average_numbers
    from superglm.model.separated_levels import separated_labels

    names = _all_blocks(fitted, parameter, term)
    blocks = [fitted.layout.term_slices[f"{parameter}:{name}"] for name in names]
    column = _feature_label(fitted, parameter, term)
    row = _own_columns(fitted, state, column, np.array([np.nan]), *blocks)[0]
    columns, held = _coefficient_columns(*blocks), separated_labels(spec)
    if _level_domain(spec) is None:  # A separated numeric slope moves any non-zero blank value.
        runs_off = bool(held) and row[0] != 0.0
    else:
        # A grouped term expects raw column labels, not the collapsed group name.
        base = np.array(_level_inputs([spec], [spec._base_level], np.empty(0, dtype=object)))
        row = row - _own_columns(fitted, state, column, base, *blocks)[0]
        runs_off = spec._base_level in held
    specs = _compiled_predictor(fitted, parameter).compiled.interaction_specs
    for pair in average_numbers(column, specs):
        # Prepend so the blank level's own column stays last for downstream ``own`` checks.
        read = specs[pair].transform([specs[pair]._number.centre], np.array([LEVEL]))[0]
        at, block = np.flatnonzero(read), _interaction_blocks(fitted, parameter)[pair]
        columns, row = np.append(block.start + at, columns), np.append(read[at], row)
    rows = np.array([row, np.eye(1, len(row), len(row) - 1)[0]])
    rows = DesignRows(rows, np.arange(len(row)), (), len(row))
    shown, own = ~_opened(fitted, columns, rows, robust=robust)
    alone, shared = False, None if robust else shared_of(fitted)
    if shared is not None:
        wide = replace(rows, columns=columns, width=len(fitted.coefficients))
        alone = bool(shared.unjudged(wide)[0])
    shown = spec._blank.fitted and bool(shown)
    return _BlankContrast(columns, row, shown, runs_off, bool(own), alone)


def _missing_level(
    fitted: Any,
    spec: Any,
    contrast: _BlankContrast,
    beta: NDArray,
    matrix: Matrix,
    critical: float,
    *,
    ratio: bool,
    withheld: bool,
    freedom: float | None = None,
) -> MissingLevel:
    """Convert ``contrast`` into a ``MissingLevel`` (with ``NaN`` SE when ``withheld``).

    On a linear numeric term, also computes the contrast against the column average.
    """
    from superglm.inference._term_types import MissingLevel

    def read(part: _BlankContrast) -> tuple[float, float]:
        return part.value(beta), np.nan if withheld else part.error(matrix)

    beside = None
    if spec._blank.fitted and _term_kind(spec) == "numeric":
        beside = read(_BlankContrast(contrast.columns[-1:], np.ones(1), contrast.own, False))
    return MissingLevel._of(
        spec, *read(contrast), critical, ratio=ratio, beside=beside, interval_df=freedom
    )


def _term_rows(
    fitted: Any,
    evaluation_frame: FrameLike | EagerFrame,
    state: Any,
    *term_slices: slice,
    term: Hashable | None = None,
) -> DesignRows:
    """Return the term's own columns of its predictor's local design.

    Multiple slices are concatenated in order so a level term whose free levels live in a second
    block is evaluated as one function. Only the term's own predictor is built, avoiding
    cross-parameter column parsing. When ``term`` names the main effect, only its columns (and any
    folding ``sz`` contributions) are built.
    """
    label = None if term is None else _feature_label(fitted, state.name, term)
    predictor = _compiled_predictor(fitted, state.name)
    local = build_predictor_design(evaluation_frame, predictor, state, label)
    offset = state.coefficient_slice.start
    return local.part(*(slice(block.start - offset, block.stop - offset) for block in term_slices))


def _term_design(
    fitted: Any,
    evaluation_frame: FrameLike | EagerFrame,
    state: Any,
    *term_slices: slice,
) -> NDArray[np.float64]:
    """``_term_rows`` as a matrix."""
    return np.asarray(_term_rows(fitted, evaluation_frame, state, *term_slices))


def _coefficient_columns(*term_slices: slice) -> NDArray[np.intp]:
    """The global coefficient indices of a sequence of term slices, in order."""
    return np.concatenate(
        [np.arange(block.start, block.stop, dtype=np.intp) for block in term_slices]
    )


def _band_variance(design: DesignRows, block: Matrix) -> NDArray[np.float64]:
    variance = row_forms(block)(design)
    tolerance = 64.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(variance), initial=0.0)))
    if np.any(variance < -tolerance):
        raise ValueError("a term band variance is materially negative")
    return np.maximum(variance, 0.0)


def _term_lambdas(fitted: Any, qualified: str) -> dict[str, float]:
    lambdas = reported_lambdas(fitted.lambdas)
    return {
        name: float(lambdas[name])
        for name in fitted.layout.penalty_names
        if name.rpartition("#")[0] == qualified and name in lambdas
    }


def _curves_against_its_penalty(fitted: Any, state: Any, term_slice: slice, edf: float) -> bool:
    """Return whether data curve against the penalty on part of a random effect (``counter_curvature``).

    Wood's random-effect test treats data curvature as score variance, which fails when data
    curve against the penalty; ``counter_curvature.flattened`` then lifts the reported EDF above
    ``tr(I - V S)`` on the term's block.
    """
    own = range(len(fitted.coefficients))[state.coefficient_slice]
    if not any(at in own for at in fitted.layout.held_limits):
        return False
    result, count = fitted.result, term_slice.stop - term_slice.start
    parts = result.terminal_pseudo_inverse(), kept(result, "penalty")
    spread, penalty = (part.diagonal()[term_slice] for part in parts)
    return edf - (count - float(spread @ penalty)) > _NO_EFFECT_EDF * count


def _alternative_edf(influence: Matrix, term_slice: slice) -> float:
    """Return Wood's (2013, sec. 2.4) alternative EDF ``2 tr F_jj - tr(F_j. F_.j)``, floored at ``tr F_jj``.

    When data curvature ``H`` is positive semidefinite, ``F - FF = V H V S`` has non-negative
    block trace, so the floor is inactive; with indefinite observed curvature it stops a negative
    direction from collapsing a positive-EDF term's test rank to zero.
    """
    edf = float(np.sum(influence.diagonal()[term_slice]))
    return max(edf, 2.0 * edf - square_trace(influence, term_slice))


def _block_wald(
    beta: NDArray[np.float64],
    block: Matrix,
    tolerance: float,
) -> tuple[float, float, float]:
    """Return ``(statistic, rank, p_value)`` for the chi-square Wald test of a level block.

    Standardises ``beta`` and ``block`` by each level's standard error before
    taking the pseudo-inverse at ``tolerance`` relative to the largest eigenvalue,
    so a level with a huge standard error cannot mask well-estimated levels.
    """
    from scipy import stats

    own = np.sqrt(block.diagonal())
    own = np.where(own > 0.0, own, 1.0)
    statistic, rank = retained_form(np.asarray(block) / np.outer(own, own), beta / own, tolerance)
    if rank == 0:
        return 0.0, 0.0, 1.0
    return statistic, float(rank), float(stats.chi2.sf(statistic, rank))


def _random_effect_wald(
    beta: NDArray[np.float64],
    block: Matrix,
    edf: float,
) -> tuple[float, float, float]:
    """Wood's test of a random effect (module docstring): statistic, EDF and p-value.

    The tail is one scaled chi-squared's, of the mixture's mean ``tr(F)`` and variance
    ``2 tr(F F)`` (Satterthwaite 1946, *Biometrics Bulletin* 2(6)), so no eigenvalue is needed.
    """
    from scipy import stats

    count = len(beta)
    # The penalty makes the block definite, so only rounding's share is left out: the levels'
    # common shift, which the intercept absorbs, can exceed the rest a million times.
    statistic, rank = retained_form(block, beta, count * np.finfo(np.float64).eps)
    if rank == 0 or edf <= _NO_EFFECT_EDF * count:
        return statistic, edf, 1.0
    squares = (
        block.level_squares(0, 0) if isinstance(block, ArrowInverse) else np.sum(block * block)
    )
    shrinkage = (count - edf) / np.sum(block.diagonal())
    # tr(F F), between its values for equal weights and for weights of 0 and 1.
    squares = min(max(2.0 * edf - count + shrinkage**2 * squares, edf**2 / count), edf)
    scale = squares / edf
    return statistic, edf, float(stats.chi2.sf(statistic / scale, edf / scale))


def _closed_curve_wald(
    beta: NDArray[np.float64], block: Matrix, own: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Return ``(statistic, tr(own), p_value)`` for a closed curve's Wald test (see module docstring)."""
    statistic, _ = retained_form(block, beta, len(beta) * np.finfo(np.float64).eps)
    return statistic, float(np.trace(own)), shrunk_tail(statistic, np.linalg.eigvals(own).real)


def _drawn_curves_test(
    beta: NDArray, block: NDArray, own: NDArray, penalties: Sequence[NDArray]
) -> tuple[float, float, float]:
    """Return ``(statistic, tr(own), p_value)`` for an ``"fs"`` term (see module docstring).

    Evaluates twice the restricted log-likelihood gain over a grid of variance ratios and
    active penalty subsets. Null draws use standard normals for the whitened score with a
    fixed seed so repeated calls agree, and compute Barnard's p-value.
    """
    inverse, width = np.linalg.pinv(block, hermitian=True), len(beta)
    information = inverse @ own
    size, axes = np.linalg.eigh(0.5 * (information + information.T))
    read = size > 1e-12 * max(size[-1], np.finfo(np.float64).tiny)
    size, axes = np.sqrt(size[read]), axes[:, read]
    draws = int(np.clip(2e7 / width**2, 999, 9_999))
    # Draw in coefficient coordinates oriented by each estimate's sign so eigensolver
    # and basis-column sign choices leave the simulated p-value unchanged.
    signed = np.copysign(1.0, beta)[:, None] * axes
    normals = np.random.default_rng(0).standard_normal((draws, width)) @ signed
    scores = np.vstack([axes.T @ (inverse @ beta) / size, normals])
    # Each penalty acts on a diagonal subset of coefficients; penalties from the third onward share one variance.
    on = [penalty.diagonal() > 0.0 for penalty in penalties]
    roots = [(axes * size)[at] for at in (*on[:2], np.any(on[2:], axis=0)) if np.any(at)]
    shares = [root.T @ root * (len(size) / np.sum(root**2)) for root in roots if root.any()]
    gain = np.zeros(1 + draws)
    for acting in list(product((0.0, 1.0), repeat=len(shares)))[1:]:
        ratio, turn = np.linalg.eigh(sum(a * share for a, share in zip(acting, shares)))
        squares = (scores @ turn) ** 2
        for variance in np.logspace(-3.0, 4.0, 15):
            grown = variance * np.maximum(ratio, 0.0)
            gain = np.maximum(gain, squares @ (grown / (1.0 + grown)) - np.log1p(grown).sum())
    p_value = np.mean(gain >= gain[0] * (1.0 - 1e-9))
    return float(gain[0]), float(np.trace(own)), float(p_value)


def term_effect(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    parameter: str,
    term: str,
    *,
    covariance: CovarianceChoice = "fixed",
    n_points: int = 200,
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 42,
    simultaneous: bool = True,
) -> ParameterTermEffect:
    """Report one term of one predictor on that predictor's link scale.

    A one-variable term is swept over ``n_points`` points spanning its training
    range with every other covariate held at its training median or mode
    (:func:`_reference_value`: missing values ignored, a tied mode going to the
    level first in the fitted level order); a term with levels reports one row per
    fitted level, the reference level (and any level pinned to it) reading back as
    an exact zero. Any level carrying no positive-weight training rows shows a
    blank standard error and confidence interval. A ``Numeric`` term is read
    against its column's training
    centre, so its effect is ``beta (x - x_ref)`` and is zero there.  Bands are the
    Bayesian pointwise interval and, unless ``simultaneous=False``, the
    max-deviation simultaneous band of Ruppert, Wand and Carroll (2003),
    section 6.5, over ``n_sim`` posterior draws.  ``multiplier`` is
    ``exp(effect)`` when the predictor's link is a log-type link, and ``None``
    otherwise, because only then does an additive link-scale effect read as a
    multiplicative one.

    A term whose free levels sit in a ``<parameter>:<term>:special`` block --
    an ``OrderedCategorical`` fitted with ``specials=`` -- reports both blocks
    together: each special level reads its own coefficient from that block, less
    the curve at the reference level, with that contrast's standard error;
    ``special`` marks which levels those are, and ``edf`` and ``lambdas`` cover
    the union.  Read on the smooth block
    alone a special level would come back as an exact zero with no band, which
    is the one number the model does not claim for it.
    """
    prepared = _prepare_term_effect(
        fitted,
        X_train,
        parameter,
        term,
        n_points=n_points,
        alpha=alpha,
        n_sim=n_sim,
        seed=seed,
        simultaneous=simultaneous,
        robust=not isinstance(covariance, str),
    )
    matrix, resolved = _resolved_posterior_covariance(fitted, covariance)
    return _term_effect_from_covariance(fitted, prepared, matrix, resolved)


def _prepare_term_effect(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    parameter: str,
    term: str,
    *,
    n_points: int = 200,
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 42,
    simultaneous: bool = True,
    robust: bool = False,
) -> _PreparedTermEffect:
    """Validate and retain every covariance-independent part of one panel."""
    from scipy import stats

    from superglm.inference._term_types import critical_value

    points = int(n_points)
    if points < 2:
        raise ValueError("n_points must place at least two points on the term's grid")
    resolved_alpha = float(alpha)
    if not 0.0 < resolved_alpha < 1.0:
        raise ValueError("alpha must lie strictly inside (0, 1)")

    qualified, state, term_slice = _resolve_term(fitted, parameter, term)
    frame = as_eager_frame(X_train)
    evaluation, grid, levels = _sweep(fitted, frame, parameter, term, points)
    spec = _compiled_spec(fitted, parameter, term)
    declared = points_of(spec)
    beside = _block_beside(fitted, parameter, term)
    names = (qualified,) if beside is None else (qualified, beside)
    if levels is not None:  # Ordered blank rows belong to the level table via all blocks.
        names = tuple(f"{parameter}:{name}" for name in _all_blocks(fitted, parameter, term))
    blocks = tuple(fitted.layout.term_slices[name] for name in names)
    design = _term_rows(fitted, evaluation, state, *blocks, term=term)
    if _term_kind(spec) == "numeric":
        anchor = _numeric_anchor(fitted, frame, parameter, term, state, *blocks)
    else:
        anchor = _reference_row(spec, levels, design)
    design = design.less(anchor)
    columns = _coefficient_columns(*blocks)
    beta = np.asarray(fitted.coefficients, dtype=np.float64)
    contrasts = None if levels is None else _level_contrasts(fitted, parameter, term, columns)
    effect = design @ (beta[columns] if contrasts is None else beta @ contrasts)
    at_blank = None
    if getattr(spec, "_blank", None) is not None:
        at_blank = spec, _blank_contrast(fitted, parameter, term, state, spec, robust)
        if contrasts is not None and reads_average(spec):
            # An averaged blank row reads its levels' numeric slopes by share.
            effect[-1] = at_blank[1].value(beta)
    beside_it = None if grid is None else _population_columns(fitted, parameter, term, grid)
    if beside_it is not None:
        added, parts = beside_it
        if _term_kind(spec) == "numeric":  # Measure against the column's training centre.
            centre = _reference_value(fitted, frame, _feature_label(fitted, parameter, term))
            at = _population_columns(fitted, parameter, term, np.array([centre]))
            added = added - cast(tuple, at)[0]
        rows, contrasts = population_curve_contrasts(np.asarray(design), columns, added, parts)
        effect = rows @ (contrasts.T @ beta)
        design = DesignRows(rows, np.arange(rows.shape[1]), (), rows.shape[1])
    read = columns if contrasts is None else contrasts
    blank = _opened(fitted, read, design, robust=robust)
    if drawn_on(spec) is not None:
        swept = evaluation[_feature_label(fitted, parameter, term)].to_numpy()
        effect = effect + drawn_part(spec, swept) - drawn_at_base(spec)

    draw_count: int | None = None
    resolved_seed: int | None = None
    shared = None if robust else shared_of(fitted)
    critical: float | NDArray[np.float64] = float(stats.norm.isf(0.5 * resolved_alpha))
    each = blank_freedom = None
    if shared is not None:
        if isinstance(spec, Piecewise):
            each = _knot_freedom(shared, read, design)
        else:  # A level's own count is taken where it is reported, its slopes' averages included.
            own = read if levels is None else columns
            each = _point_freedom(shared, own, design, levels is not None)
        critical = critical_value(resolved_alpha, each)
        if at_blank is not None:
            blank_freedom = shared.freedom(at_blank[1].read)
    withheld = _inference_withheld(fitted, qualified)
    if simultaneous and not withheld:
        draw_count = _posterior_draw_count(n_sim)
        resolved_seed = int(seed)

    special: tuple[bool, ...] | None = None
    if levels is not None and len(names) > 1:
        marked = set(_special_domain(spec))
        special = tuple(str(level) in marked for level in levels)
    from superglm.model.separated_levels import level_flags

    separated = None
    if levels is not None:
        compiled = _compiled_predictor(fitted, parameter).compiled
        separated, _ = level_flags(
            compiled.groups,
            compiled.specs,
            compiled.interaction_specs,
            _feature_label(fitted, parameter, term),
            getattr(spec, "_ordered_levels", None) or spec._levels,
        )
    if levels is not None:
        blank |= levels_without_rows(spec)
        if separated is not None:
            blank |= separated
        if at_blank is not None:
            blank[-1] |= at_blank[1].runs_off or not at_blank[1].shown
    return _PreparedTermEffect(
        parameter=parameter,
        link=type(state.link).__name__,
        term=term,
        kind=_term_kind(spec),
        x=grid,
        levels=levels,
        special=special,
        design=design,
        anchor=anchor,
        columns=columns,
        beta=beta,
        effect=effect,
        multiplier=np.exp(effect) if _is_shifted_log_link(state.link) else None,
        edf=float(sum(fitted.inference.term_edf[name] for name in names)),
        lambdas={
            key: value for name in names for key, value in _term_lambdas(fitted, name).items()
        },
        alpha=resolved_alpha,
        pointwise_critical=critical,
        draw_count=draw_count,
        seed=resolved_seed,
        withheld=withheld,
        separated=separated,
        at_blank=at_blank,
        points=tuple(
            TermPoint(
                **vars(point), size=float(size) + point_change(drawn_on(spec), point), se=None
            )
            for point, size in zip(
                declared, beta[columns[len(columns) - len(declared) :]], strict=True
            )
        ),
        contrasts=contrasts,
        blank=blank if blank.any() else None,
        freedom=each,
        blank_freedom=blank_freedom,
    )


def _point_freedom(
    shared: JointNoise, read: NDArray, design: DesignRows, levels: bool
) -> NDArray[np.float64]:
    """Return Student's t degrees of freedom for each row of ``design`` over coefficients ``read``.

    Curve points share the minimum across all read coefficients, while level terms take the
    minimum over the active coefficients in each row (``inf`` at a zero reference row).
    """
    if read.ndim == 1:
        own = shared.each_freedom(read)
    else:
        each = shared.each_freedom(np.arange(len(read)))
        own = np.min(np.where(read != 0.0, each[:, None], np.inf), axis=0, initial=np.inf)
    if not levels:
        return np.full(design.shape[0], np.min(own, initial=np.inf))
    return np.min(np.where(np.asarray(design) != 0.0, own, np.inf), axis=1, initial=np.inf)


def _knot_freedom(shared: JointNoise, read: NDArray, design: DesignRows) -> NDArray[np.float64]:
    """Return Student's t degrees of freedom along a ``Piecewise`` term.

    Returns each knot's own degrees of freedom at the knots, and weights reciprocal degrees of
    freedom by each column's absolute variance share between knots (matching ``MeanFreedom.of``).
    """
    rows, at = np.asarray(design), read
    if read.ndim == 2:
        rows, at = rows @ read.T, np.arange(len(read))
    part = np.abs((rows @ shared.errors[np.ix_(at, at)]) * rows)
    whole, below = np.sum(part, axis=1), part @ (1.0 / shared.each_freedom(at))
    return np.divide(whole, below, out=np.full(len(rows), np.inf), where=below > 0.0)


def _term_effect_from_covariance(
    fitted: Any,
    prepared: _PreparedTermEffect,
    matrix: Matrix,
    covariance_kind: CovarianceKind,
) -> ParameterTermEffect:
    """Evaluate one fully prepared term effect from a resolved covariance.

    ``covariance_kind`` is the kind ``matrix`` is, which is ``"fixed"`` where a
    corrected request fell back to the conditional covariance.
    """
    design = prepared.design
    columns = prepared.columns
    sizes = columns[len(columns) - len(prepared.points) :]
    lost = _opened(fitted, sizes, robust=covariance_kind == "robust")
    effect = prepared.effect
    if prepared.withheld:
        se = np.full(effect.shape, np.nan)
    else:
        whole = slice(int(columns[0]), int(columns[-1]) + 1)
        if prepared.contrasts is not None:
            block = prepared.contrasts.T @ (matrix @ prepared.contrasts)
        elif whole.stop - whole.start == len(columns):
            block = principal_block(matrix, whole)
        else:
            block = matrix[np.ix_(columns, columns)]
        se = np.sqrt(_band_variance(design, block))
    separated, blank = prepared.separated, prepared.blank
    if blank is not None:
        se[blank] = np.nan
    missing = None
    if prepared.at_blank is not None:
        from superglm.inference._term_types import critical_value

        reach = cast(float, prepared.pointwise_critical)
        if prepared.blank_freedom is not None:
            reach = critical_value(prepared.alpha, prepared.blank_freedom)
        missing = _missing_level(
            fitted,
            *prepared.at_blank,
            prepared.beta,
            matrix,
            reach,
            ratio=prepared.multiplier is not None,
            withheld=prepared.withheld,
            freedom=prepared.blank_freedom,
        )

    critical: float | None = None
    lower_simultaneous: NDArray[np.float64] | None = None
    upper_simultaneous: NDArray[np.float64] | None = None
    if prepared.draw_count is not None:
        healthy_design = design if blank is None else design[~blank]
        healthy_se = se if blank is None else se[~blank]
        if len(healthy_se):
            assert prepared.seed is not None
            draws = _posterior_draws_from_covariance(
                fitted,
                matrix,
                prepared.draw_count,
                covariance=covariance_kind,
                seed=prepared.seed,
            )
            drawn, beta, read = draws.coefficients, prepared.beta, columns
            if prepared.contrasts is not None:
                # Project each posterior draw into the contrast coordinates that ``design`` uses.
                drawn, beta = drawn @ prepared.contrasts, beta @ prepared.contrasts
                read = np.arange(design.shape[1])
            behind = prepared.freedom
            if behind is not None and blank is not None:
                behind = behind[~blank]
            critical = simultaneous_critical_value(
                healthy_design,
                read,
                drawn,
                beta,
                healthy_se,
                alpha=prepared.alpha,
                freedom=math.inf if behind is None else float(np.min(behind)),
            )
        width = (np.nan if critical is None else critical) * se
        lower_simultaneous = effect - width
        upper_simultaneous = effect + width

    return ParameterTermEffect(
        parameter=prepared.parameter,
        link=prepared.link,
        term=str(prepared.term),  # results name a term by its label's text
        kind=prepared.kind,
        x=prepared.x,
        levels=prepared.levels,
        special=prepared.special,
        effect=effect,
        se=se,
        lower=effect - prepared.pointwise_critical * se,
        upper=effect + prepared.pointwise_critical * se,
        lower_simultaneous=lower_simultaneous,
        upper_simultaneous=upper_simultaneous,
        critical_value=critical,
        multiplier=prepared.multiplier,
        edf=prepared.edf,
        lambdas=prepared.lambdas,
        covariance_kind=covariance_kind,
        alpha=prepared.alpha,
        separated=None if separated is None else tuple(map(bool, separated)),
        change_points=tuple(
            found
            for found in found_change_points(fitted)
            if f"{prepared.parameter}:{prepared.term}" in found.terms
        ),
        points=tuple(
            replace(point, se=math.nan if none else math.sqrt(max(matrix[at, at], 0.0)))
            for point, at, none in zip(prepared.points, sizes, lost, strict=True)
        ),
        missing=missing,
    )


def term_test(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    parameter: str,
    term: str,
    *,
    covariance: CovarianceChoice = "fixed",
    n_points: int = 200,
) -> TermTest:
    """Test one term against zero.

    A curve or smooth interaction uses the Wood (2013) statistic quoted in
    the module docstring, at rank ``nu = max(tr F_jj, 2 tr F_jj - tr(F_j. F_.j))``
    over the term's coefficients and against the chi-square mixture of section
    2.3 — the scale is modelled here, so the reference is never an F. Smooth
    terms are tested on their block of the fit's unpenalised information
    (``n_points`` is ignored), and the test is withheld with ``NO_RANK_NOTE``
    when the test rank is below zero. When a fit-time shape rule binds, smooth
    terms, closed curves and ``"fs"`` interactions draw their covariance,
    information and influence from the unconstrained fit. An ``"fs"``
    interaction uses the simulated restricted likelihood ratio test.  A factor,
    a categorical cell interaction, or a numeric-by-categorical slope term gets
    the chi-square Wald test of its coefficient block without reading training
    rows.  A random effect, a closed curve with a period, and an interaction
    with the whole of one use the test described in the module docstring, from
    the fixed covariance whichever ``covariance`` asks for.  A group the
    predictor declares but its rows left out has no test: EDF 0 and no
    statistic, with a note.
    """
    absent = _unfitted_group_note(fitted, parameter, term)
    if absent:
        nan = float("nan")
        return TermTest(
            parameter=parameter,
            term=str(term),
            statistic=nan,
            rank=0.0,
            p_value=nan,
            edf=0.0,
            note=absent,
        )
    frame = as_eager_frame(X_train)
    prepared = _prepare_term_test(
        fitted,
        frame,
        parameter,
        term,
        n_points=n_points,
        robust=None if isinstance(covariance, str) else covariance,
    )
    matrix, resolved = _resolved_posterior_covariance(fitted, covariance)
    note = _covariance_note(covariance, resolved)
    if prepared.separation_note:
        note = _join_notes(_convergence_note(fitted), note)
    return _term_test_from_covariance(prepared, matrix, note)


def _coefficient_labels(spec: Any) -> list[Any]:
    """Return the label (level or ``"a:b"`` cell) for each coefficient of a factor, cell or slope block, else ``[]``."""
    from superglm.features.interaction import CategoricalInteraction, NumericCategorical

    if isinstance(spec, CategoricalInteraction):
        return [":".join(map(str, pair)) for pair in spec._pairs]
    return list(spec._non_base) if isinstance(spec, Categorical | NumericCategorical) else []


def _prepare_term_test(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    parameter: str,
    term: str,
    *,
    n_points: int,
    robust: SandwichCovariance | None = None,
) -> _PreparedTermTest:
    """Validate and retain every covariance-independent part of one term test."""

    points = int(n_points)
    if points < 2:
        raise ValueError("n_points must place at least two points on the term's grid")

    qualified, state, term_slice = _resolve_term(fitted, parameter, term)
    frame = as_eager_frame(X_train)
    # A test is of the fit: a hand edit moves the curve, not the evidence behind it.
    fit_beta = np.asarray(fitted.fitted_result.coefficients, dtype=np.float64)
    columns = _coefficient_columns(term_slice)
    contrasts = _level_contrasts(fitted, parameter, term, columns)
    beta = fit_beta[term_slice] if contrasts is None else fit_beta @ contrasts
    read = columns if contrasts is None else contrasts
    lost = _opened(fitted, read, robust=robust is not None)
    edf = float(fitted.inference.term_edf[qualified])

    parent = _free_level_parent(fitted, parameter, term)
    spec = _compiled_spec(fitted, parameter, term if parent is None else parent)
    at_blank = None
    if parent is not None and term == f"{parent}[{LEVEL}]":
        at_blank = _blank_contrast(fitted, parameter, parent, state, spec, robust is not None)
        beta, lost = np.array([at_blank.value(fit_beta)]), np.array([not at_blank.shown])
    tested = () if parent is None or at_blank is not None else points_of(spec)
    compiled = _compiled_predictor(fitted, parameter).compiled
    labels = _coefficient_labels(compiled.interaction_specs.get(term) if spec is None else spec)
    # Test a spline-backed ordered factor as a smooth curve rather than level by level.
    ordered_curve = parent is None and getattr(spec, "basis_kind", None) == "spline"
    # Jumps, kinks, categorical cells and numeric-by-level slopes use the block Wald test.
    level_term = (
        bool(tested or labels)
        or at_blank is not None
        or (spec is not None and _level_domain(spec) is not None and not ordered_curve)
    )
    identified = None
    separation_note = ""
    from superglm.model.separated_levels import separated_coefficients, separated_labels

    flags = separated_coefficients(compiled.groups, compiled.specs, compiled.interaction_specs)
    own = [group.sl for group in compiled.groups if group.name == str(term)]
    moved = np.zeros(0, dtype=bool) if flags is None or not own else flags[own[0]]
    held = separated_labels(spec) if isinstance(spec, Categorical) else ()
    if held and spec._base_level in held:
        separation_note = (
            f"SEP: Reference level {spec._base_level!r} is separated. Choose a healthy base "
            'such as the default base="most_exposed" when it has responses off the boundary.'
        )
    elif labels:
        if moved.any():
            identified = np.flatnonzero(~(moved | lost))
            out = [labels[i] for i in np.flatnonzero(moved)]
            # Preserve the spec's recorded separated labels first, then append any additional separated coefficients.
            named = ", ".join(map(repr, dict.fromkeys([*held, *out])))
            separation_note = f"SEP: Joint test excluded separated levels {named}."
            if not identified.size:
                separation_note += " There are no identified contrasts."
    elif at_blank is not None and at_blank.runs_off:
        separation_note = (
            "SEP: standard error omitted because the reference value is separated "
            "(responses there are all 0, all 1, never 0, or all right-censored)."
        )
    elif at_blank is None and isinstance(spec, Numeric) and (held := separated_labels(spec)):
        labels = ", ".join(map(str, held))
        separation_note = (
            f"SEP: Every response at {labels} is 0 or 1, so the effect has no finite estimate."
        )
    elif spec is None and moved.any():
        separation_note = (
            "SEP: Test withheld because this level's responses outside the stretch all sit on one "
            "boundary, so the data do not determine the curve's height."
        )
    unrecorded_note = ""
    if isinstance(spec, Categorical) and _scanned_without_record(fitted, parameter, spec):
        unrecorded_note = (
            "SEP not checked: an earlier superglm fitted this model and did not record separated "
            "levels. If a level's training responses were all 0, or all 1, this test is not "
            "reliable; refit the model to check."
        )
    withheld = ""
    if _inference_withheld(fitted, qualified):
        withheld = REPAIRED_NOTE
    elif not level_term and population_curve_terms(
        _feature_label(fitted, parameter, term), compiled.interaction_specs
    ):
        withheld = POPULATION_NOTE
    elif (
        isinstance(spec, RandomEffect)
        and edf > _NO_EFFECT_EDF * len(beta)
        and _curves_against_its_penalty(fitted, state, term_slice, edf)
    ):
        withheld = LIMIT_NOTE
    elif not separation_note and lost.any():
        # A penalised smooth keeps its Wood test; an unpenalised aliased curve is withheld as a whole.
        if lost.all() or not level_term and not any(_term_lambdas(fitted, qualified).values()):
            withheld = UNTOLD_NOTE
        elif level_term:
            identified = np.flatnonzero(~lost)
    owner = next((g.feature_name for g in compiled.groups if g.name == str(term)), None)
    drawn_curves = getattr(compiled.interaction_specs.get(owner), "basis", None) == "fs"
    weights = fitted.fit_state.weight_provenance
    if drawn_curves and weights.contract.semantics == "case" and not weights.all_unit:
        withheld = withheld or CASE_WEIGHTS_NOTE
    # Closed curve or full-circle interaction only, not free special levels beside it.
    closed = parent is None and closes(compiled.specs, compiled.interaction_specs, owner)

    information, influence = fitted.inference.rule_free or (
        kept(fitted.result, "terminal_data_curvature"),
        kept(fitted.inference, "influence"),
    )
    own_information = alternative_edf = drawn = basis = grid = None
    shared = None if robust is not None else shared_of(fitted)
    if drawn_curves and shared is not None:
        withheld = withheld or CLUSTER_CURVES_NOTE
    elif drawn_curves and not withheld:
        known = fitted.fit_state.drawn_tests or {}
        if qualified not in known:
            parts = [kept(fitted.inference, "covariance"), influence]
            blocks = [np.asarray(principal_block(part, term_slice)) for part in parts]
            own = [part for part in fitted.layout.penalties if part.group_sl == term_slice]
            own = [penalty_component_dense_matrix(part) for part in own]
            known = {**known, qualified: _drawn_curves_test(beta, *blocks, own)}
            object.__setattr__(fitted.fit_state, "drawn_tests", known)
        drawn = known[qualified]
    if spec is not None and not level_term and not ordered_curve:
        grid = _term_grid(frame, spec, _feature_label(fitted, parameter, term), points)
    if not (level_term or closed or drawn_curves or withheld):
        own_information = np.asarray(principal_block(information, term_slice))
        alternative_edf = _alternative_edf(influence, term_slice)
        if alternative_edf < -fitted.inference.reconciliation_tolerance:
            withheld = NO_RANK_NOTE
        for group, matrix in zip(compiled.groups, compiled.design.group_matrices, strict=True):
            if group.name == str(term):
                basis = term_test_basis(group, matrix)
                break

    return _PreparedTermTest(
        qualified=qualified,
        parameter=parameter,
        term=term,
        term_slice=term_slice,
        beta=beta,
        edf=edf,
        level_term=level_term,
        shared=shared,
        random_effect=(
            principal_block(kept(fitted.inference, "covariance"), term_slice)
            if isinstance(spec, RandomEffect) or closed
            else None
        ),
        closed_influence=principal_block(influence, term_slice) if closed else None,
        drawn=drawn,
        information=own_information,
        alternative_edf=alternative_edf,
        term_basis=basis,
        withheld=withheld,
        identified=identified,
        separation_note=separation_note,
        unrecorded_note=unrecorded_note,
        stretch_note=_stretch_note(fitted, parameter, term),
        points=tested,
        found=(
            isinstance(spec, Piecewise) and bool(found_points(spec))
            if at_blank is None
            else _term_kind(spec) == "numeric"
        ),
        robust=robust,
        at_blank=at_blank,
        grid=grid,
        contrasts=contrasts,
    )


def _information_root(
    information: NDArray, covariance: NDArray, root: NDArray | None = None
) -> NDArray[np.float64]:
    """Return a basis-invariant root ``R`` of ``information`` on the range of ``covariance``.

    With ``V = L L'`` and ``L' H L = U D U'``, setting ``R = D^(-1/2) U' L' H`` over the
    positive eigenvalues of ``D`` gives ``R V R' = D`` and ``R' R = H`` on the positive
    subspace (Wood 2013, sec. 2.4). Clipping in ``V``-whitened coordinates ``D`` rather than
    on ``H`` discards negative observed-curvature directions identically in every basis.
    Beside a near-copy, ``root`` is an ``L`` that keeps the small variances ``covariance`` has
    rounded away, and ``D`` spans too much to clip unless it must.
    """
    if root is not None:
        with contextlib.suppress(np.linalg.LinAlgError):
            return np.linalg.cholesky(information).T
    size, axes = np.linalg.eigh(covariance)
    half = axes * np.sqrt(np.maximum(size, 0.0)) if root is None else root
    size, axes = np.linalg.eigh(half.T @ information @ half)
    size[size <= len(size) * np.finfo(np.float64).eps * size[-1]] = np.inf
    return (half @ axes / np.sqrt(size)).T @ information


def _scanned_without_record(fitted: Any, parameter: str, spec: Any) -> bool:
    """Whether the build scanned ``spec`` and kept no record: a model saved before the record."""
    records = _compiled_predictor(fitted, parameter).compiled.separation_records
    scanned = any(record[0] == "cat" and record[2] is spec for record in records)
    return scanned and "_separated_levels_at_fit" not in vars(spec)


def _tested_columns(prepared: _PreparedTermTest) -> NDArray[np.intp]:
    """Return global coefficient indices tested for ``prepared`` (restricted to ``identified``).

    Excludes per-level numeric slopes because factor levels are already counted at the numeric
    training average where they are reported.
    """
    columns = np.arange(prepared.term_slice.start, prepared.term_slice.stop)
    return columns if prepared.identified is None else columns[prepared.identified]


def _term_test_from_covariance(
    prepared: _PreparedTermTest,
    matrix: Matrix,
    note: str = "",
) -> TermTest:
    """Evaluate one prepared term test from a resolved covariance matrix.

    Under robust covariance, only unpenalised blocks receive a Wald test; penalised smooth and
    random-effect tests assume the Bayesian covariance and are withheld, as in ``SuperGLM.summary``.
    """
    from scipy import stats

    note = _join_notes(
        prepared.withheld,
        prepared.stretch_note,
        prepared.separation_note,
        prepared.unrecorded_note,
        note,
    )
    identified = prepared.identified
    # a place chosen on these data
    found = prepared.found or any(point.found for point in prepared.points)
    if prepared.withheld or found or (prepared.separation_note and identified is None):
        return TermTest(
            parameter=prepared.parameter,
            term=str(prepared.term),
            statistic=float("nan"),
            rank=float("nan"),
            p_value=float("nan"),
            edf=prepared.edf,
            note=note,
        )
    if prepared.contrasts is None:
        block = principal_block(matrix, prepared.term_slice)
    else:
        block = prepared.contrasts.T @ (matrix @ prepared.contrasts)
    beta, shared, at = prepared.beta, prepared.shared, prepared.term_slice
    columns = _tested_columns(prepared)
    if identified is not None:
        beta, block = beta[identified], block[np.ix_(identified, identified)]
    if prepared.at_blank is not None:
        statistic, rank = float((prepared.beta[0] / prepared.at_blank.error(matrix)) ** 2), 1.0
        p_value = float(stats.chi2.sf(statistic, rank))
        if shared is not None:
            p_value = shared.tail(statistic, rank, prepared.at_blank.read)
    elif prepared.robust is not None:
        from superglm.inference._sandwich_core import wald_block_statistic

        note = _join_notes(note, why := _robust_note(prepared))
        tested = (None, None) if why else wald_block_statistic(beta, np.asarray(block))
        # Also returns ``(None, None)`` when a rank-deficient block cannot be inverted.
        statistic, p_value = (np.nan if each is None else each for each in tested)
        rank = np.nan if np.isnan(statistic) else float(len(beta))
    elif prepared.drawn is not None:
        statistic, rank, p_value = prepared.drawn
    elif shared is not None and prepared.random_effect is not None:
        statistic, p_value = shared.scatter_test(prepared.beta, at)
        rank = prepared.edf
    elif prepared.closed_influence is not None:
        assert prepared.random_effect is not None
        statistic, rank, p_value = _closed_curve_wald(
            prepared.beta, prepared.random_effect, prepared.closed_influence
        )
    elif prepared.random_effect is not None:
        statistic, rank, p_value = _random_effect_wald(
            prepared.beta, prepared.random_effect, prepared.edf
        )
    elif prepared.level_term:
        statistic, rank, p_value = _block_wald(beta, block, _LEVEL_RANK_RTOL)
        if shared is not None and rank:
            p_value = shared.tail(statistic, rank, columns)
        if identified is not None and not identified.size:
            statistic = p_value = np.nan
    else:
        assert prepared.information is not None
        assert prepared.alternative_edf is not None
        residual_df, root = _SCALE_MODELLED_RESIDUAL_DF, None
        if shared is not None:  # The curve's test leaves out the allowance for its smoothing.
            from superglm.model.shared_noise import root_at

            block, residual_df = shared.tests[at, at], shared.freedom(columns)
            root = None if shared.root is None else root_at(shared.root, at)
        statistic, p_value, rank = wood_test_smooth(
            prepared.beta,
            _information_root(prepared.information, block, root),
            block,
            prepared.alternative_edf,
            residual_df,
            term_basis=prepared.term_basis,
            covariance_root=root,
        )

    return TermTest(
        parameter=prepared.parameter,
        term=str(prepared.term),  # results name a term by its label's text
        statistic=float(statistic),
        rank=float(rank),
        p_value=float(p_value),
        edf=prepared.edf,
        note=note,
    )


def _robust_note(prepared: _PreparedTermTest) -> str:
    """Return the note explaining why a term has no robust test, or ``""`` when testable."""
    robust = prepared.robust
    if robust is None or prepared.at_blank is not None:
        return ""
    if prepared.qualified in robust.penalized_group_names:
        return "no test: penalised terms are not tested with robust errors"
    own, limit = prepared.identified, robust.wald_df_limit
    size = len(prepared.beta if own is None else own)
    if limit is not None and size > limit:
        return f"no test: {size} coefficients cannot be jointly tested with {robust.n_clusters} clusters"
    return ""


def _intercept_row(
    fitted: Any, state: Any, own: LinkPredictor, matrix: Matrix, robust: bool
) -> tuple[dict[str, Any], float, float]:
    """Return one predictor's reported intercept: its summary row, pre-edit estimate and degrees of
    freedom (infinite without ``cluster=``).

    Evaluates the intercept at ``own.origin`` (every factor's base level plus any ``sz``
    population curve shift), leaving the standard error and test statistic as NaN if the
    shifted contrast is not identifiable or the fit held it.
    """
    from scipy import stats

    index = state.intercept_index
    fit_beta = np.asarray(fitted.fitted_result.coefficients, dtype=np.float64)
    contrast = np.zeros(len(fit_beta))
    contrast[state.coefficient_slice] = own.origin
    moved = np.any(contrast)
    contrast[index] = 1.0
    variance = float(contrast @ (matrix @ contrast) if moved else matrix.diagonal()[index])
    lost = _opened(fitted, contrast[:, None], robust=robust)[0]
    se = float("nan") if lost or variance <= 0.0 else math.sqrt(variance)
    fit = float(contrast @ fit_beta)
    statistic = (fit / se) ** 2 if se > 0.0 else float("nan")
    p_value, freedom = float(stats.chi2.sf(statistic, 1.0)), math.inf
    if not robust and (shared := shared_of(fitted)) is not None:
        from superglm.inference.coef_tables import _block_tail

        freedom = shared.of(state.parameter_index).mean_freedom(own.origin)
        p_value = _block_tail(statistic, 1.0, freedom)
    row = {
        "parameter": state.name,
        "term": _INTERCEPT,
        "edf": float(fitted.inference.intercept_edf[f"{state.name}:{_INTERCEPT}"]),
        "lambda": float("nan"),
        "statistic": statistic,
        "rank": 1.0,
        "p_value": p_value,
        "estimate": float(contrast @ np.asarray(fitted.coefficients, dtype=np.float64))
        + sum(own.drawn_at_origin.values()),
        "se": se,
    }
    return row, fit, freedom


def _each_point(fitted: Any, prepared: _PreparedTermTest) -> list[_PreparedTermTest]:
    """A block of jumps and kinks as a term each; any other term as it is."""
    if not prepared.points:
        return [prepared]
    parent = _free_level_parent(fitted, prepared.parameter, prepared.term)
    drawn = None if parent is None else drawn_on(_compiled_spec(fitted, prepared.parameter, parent))
    edf = np.diag(fitted.inference.influence)[prepared.term_slice]
    told = range(len(edf)) if prepared.identified is None else prepared.identified
    return [
        replace(
            prepared,
            term=f"{parent}[{point}]",
            points=(point,),
            point_move=point_change(drawn, point),
            term_slice=slice(prepared.term_slice.start + i, prepared.term_slice.start + i + 1),
            beta=prepared.beta[[i]],
            edf=float(edf[i]),
            identified=None,
            withheld=prepared.withheld or ("" if i in told else UNTOLD_NOTE),
        )
        for i, point in enumerate(prepared.points)
    ]


def _size_note(prepared: _PreparedTermTest, state: Any, size: float) -> str:
    """A jump's or a kink's size in words; ``""`` for any other term."""
    if not prepared.points:
        return ""
    point = TermPoint(**vars(prepared.points[0]), size=size, se=None)
    return point.sentence(_is_shifted_log_link(state.link), state.name)


def _separated_intercept_note(fitted: Any, parameter: str, origin: NDArray) -> str:
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE
    from superglm.model.separated_levels import (
        intercept_moves,
        separated_labels,
        separated_sets_of,
        separation_flags,
    )

    compiled = _compiled_predictor(fitted, parameter).compiled
    flags = separation_flags(compiled.groups, compiled.specs, compiled.interaction_specs)
    if flags is None or not intercept_moves(flags, origin[1:]):
        return ""
    names = [
        f"{name!r} ({spec._base_level!r})"
        for name, spec in compiled.specs.items()
        if isinstance(spec, Categorical) and spec._base_level in separated_labels(spec)
    ]
    # Include any separated base cell of a categorical interaction.
    for name, spec in compiled.interaction_specs.items():
        cell = (getattr(spec, "_base1", None), getattr(spec, "_base2", None))
        names += [f"{name!r} {cell!r}"] if cell in separated_labels(spec) else []
    for block in flags.blocks:  # Numeric terms and per-level slopes that move the intercept.
        if flags.width - 1 in block.free:
            names += map(repr, block.terms - compiled.specs.keys() or block.terms)
    row = np.append(1.0, origin[1:])  # Intercept plus the ordered base-level offsets.
    for its in separated_sets_of(compiled.specs, compiled.interaction_specs):
        moved = sum(row[place] * by for place, by in its.places.items())
        if abs(moved) <= PREDICTION_TOLERANCE * sum(map(abs, its.places.values())):
            continue
        own = its.terms[0] if len(its.terms) == 1 else None
        base = getattr(compiled.specs.get(own), "_base_level", "")
        names += its.labels if own is None else [f"{own!r} {at}" for at in its.labels or [base]]
    names = list(dict.fromkeys(names))
    return f"SEP: The intercept depends on separated {', '.join(names)}."


def _summary_label(term: str, *, special_parent: str | None = None) -> str:
    """The row label of a term: a free level block says so instead of its suffix."""
    if special_parent is not None:
        return f"{special_parent} (special level)"
    return term


def _absorption_note(
    fitted: Any,
    parameter: str,
    term: str,
    edf: float,
    coefficients: NDArray[np.float64],
) -> str:
    """Say when a level term's whole contribution has gone to an interaction.

    A level block exactly collinear with an interaction on the same feature --
    what a factor smooth carrying its own main effect produces -- leaves the
    fit with no estimable direction of its own: its EDF and its covariance
    block are zero, so its statistic is zero and its p-value one, while the
    min-norm solve still writes a non-zero number into its coefficients.  That
    number is not a relativity anyone may price off, so the row says where the
    effect went instead of standing there unexplained.
    """
    if abs(float(edf)) > _ABSORBED_EDF or not np.any(coefficients != 0.0):
        return ""
    spec = _compiled_spec(fitted, parameter, term)
    if spec is None or _level_domain(spec) is None:
        return ""
    interaction = _interaction_on(fitted, parameter, term)
    return "" if interaction is None else f"absorbed by {interaction}"


def _convergence_note(fitted: Any) -> str:
    """Every row of a fit that did not converge says so: its numbers are an iterate's."""
    smoothing = getattr(fitted, "smoothing", None)
    why = lss_nonconvergence_reason(
        getattr(fitted, "fitted_result", None),
        None if smoothing is None else smoothing.convergence_reason,
        getattr(getattr(fitted, "result", None), "convergence_reason", None),
    )
    return "" if why is None else f"fit not converged: {why}"


def _negative_edf_note(edf: float, tolerance: float) -> str:
    """A negative EDF is no degree of freedom; the row must not read as one.

    Below the fit's EDF reconciliation ``tolerance`` a negative value is
    rounding of a zero EDF, and is not flagged.
    """
    return f"negative EDF ({float(edf):.3g}) is not interpretable" if edf < -tolerance else ""


def _covariance_note(requested: CovarianceChoice, resolved: CovarianceKind) -> str:
    """Say so when the covariance a row reads is not the kind that was asked for."""
    if resolved in (requested, "robust"):
        return ""
    return f"{requested} covariance unavailable: {resolved} shown"


def _join_notes(*notes: str) -> str:
    """Join non-empty notes with ``"; "``, stripping any trailing full stop before a semicolon."""
    said = [note for note in notes if note]
    return "; ".join([*(note.removesuffix(".") for note in said[:-1]), *said[-1:]])


def found_change_points(fitted: Any) -> tuple[FoundChangePoint, ...]:
    """What the fit found for every change point its terms' rules end at."""
    state = fitted.fit_state
    if state.change_points is None:
        return ()
    if state.hand_edit is None:
        return state.change_points.reports
    return tuple(replace(found, edited_after_fit=True) for found in state.change_points.reports)


def _change_point_notes(fitted: Any, reach_notes: Mapping[str, str]) -> dict[str, str]:
    """Each row's rules as the fit placed them, unless ``reach_notes`` has them, and its change
    points' paragraphs."""
    found = found_change_points(fitted)
    notes: dict[str, str] = {}
    for predictor in fitted.compiled_predictors if found else ():
        for group in predictor.compiled.groups:
            on = f"{predictor.name}:{group.feature_name}"
            said = [" ".join(point.sentences) for point in found if on in point.terms]
            if said and group.subgroup_type not in (*_BESIDE, BLOCK):
                declared = declared_rules(predictor.compiled.specs[group.feature_name])
                rules = fitted.fit_state.change_points.read(declared).describe()
                row = f"{predictor.name}:{group.name}"
                notes[row] = " ".join([f"{rules}."] * bool(rules and row not in reach_notes) + said)
    return notes


def _reach_notes(fitted: Any) -> dict[str, str]:
    """Each row's note on an interaction's rules or a reaching rule, by qualified term.

    A reaching term's row names its rules, the interactions they hold with it
    and the rule rows the refit held; a row of such an interaction names each
    parent whose rules hold it, after its own. The rules are those of the terms the fit was
    compiled from, which have lost a rule the fit dropped. A term held only by
    flat stretches has no rows: its basis and its interactions' hold them. A
    refit that could not start left the rows unmet, and both rows say so.
    """
    shape = getattr(fitted.fit_state, "shape_fit", None)
    rows = {} if shape is None else {record.term: record for record in shape.terms}
    unmet = shape is not None and shape.unruled
    placements = getattr(fitted.fit_state, "change_points", None)
    notes: dict[str, str] = {}
    for predictor in fitted.compiled_predictors:
        compiled = predictor.compiled
        reach = rule_reach(compiled.specs, compiled.interaction_specs, placements)
        qualified = {f"{predictor.name}:{g.name}": g.feature_name for g in compiled.groups}
        ruled = {name for row, name in qualified.items() if row in rows}
        for row, name in qualified.items():
            owners = reach.held.get(name, ())
            own = ""
            if name in compiled.interaction_specs and row in rows:
                held = rows[row]
                outcome = rules_outcome(
                    held.n_rows, held.n_binding, held.largest_change, held.log_scale
                )
                own = f"{held.rules} ({'could not be applied' if unmet else outcome})"
            if name in reach.reaches:
                rules = dict(reach.held[reach.reaches[name][0]])[name]
                owners = ((name, rules),)
                text = f"{rules.describe()} {together_with(reach.reaches[name])}"
            elif owners:
                text = held_with(owners, compiled.interaction_specs[name])
            else:
                if own:
                    notes[row] = own
                continue
            if unmet and not ruled.isdisjoint(owner for owner, _ in owners):
                text += " (could not be applied)"
            elif row in rows and not own:
                text += f" ({rows[row].n_rows} checkpoints)"
            notes[row] = _join_notes(own, text)
    return notes


def _blank_notes(fitted: Any, matrix: Matrix, robust: bool) -> dict[str, str]:
    """Return ``blank_notes`` across all predictors, keyed by qualified level or term row."""
    from scipy import stats

    from superglm.inference._term_types import blank_notes, critical_value

    notes: dict[str, str] = {}
    counted = getattr(fitted.family, "count_response", False)
    beta = np.asarray(fitted.coefficients, dtype=np.float64)
    normal, shared = float(stats.norm.isf(0.025)), None if robust else shared_of(fitted)
    for predictor, state in zip(fitted.compiled_predictors, fitted.layout.predictors, strict=True):
        read: dict[Any, tuple] = {}
        rows: dict[Any, str] = {}
        reach: dict[Any, float] = {}
        alone: list[Any] = []
        for name, spec in predictor.compiled.specs.items():
            if getattr(spec, "_blank", None) is None or getattr(spec, "_base_level", 0) == LEVEL:
                continue
            row, level = f"{state.name}:{name}", None
            contrast = _blank_contrast(fitted, state.name, name, state, spec, robust)
            freedom = None if shared is None else shared.freedom(contrast.read)
            reach[name] = critical = normal if freedom is None else critical_value(0.05, freedom)
            if spec._blank.fitted:
                withheld, ratio = _inference_withheld(fitted, row), _is_shifted_log_link(state.link)
                how = {"ratio": ratio, "withheld": withheld, "freedom": freedom}
                level = _missing_level(fitted, spec, contrast, beta, matrix, critical, **how)
                if withheld or contrast.runs_off:  # Row-level note already explains the missing SE.
                    level = replace(level, se_log_relativity=None)
                if _all_blocks(fitted, state.name, name)[-1] != name:
                    row = f"{row}[{LEVEL}]"
            own = beta[contrast.columns]
            for average, block in average_slopes(fitted, state.name, name):
                own = own[-len(average) :] + average * beta[block]
            read[name], rows[name] = (spec, level, own), row
            alone += [name] if contrast.alone else []
        said = blank_notes(read, reach, counted=counted, alone=alone)
        notes |= {rows[name]: note for name, note in said.items()}
    return notes


@dataclass(frozen=True)
class SummaryRow:
    """One row of ``summary_table`` together with the extra state the printed report reads.

    ``notes`` stores ``(text, show_under_row)`` pairs in table order; fit-wide notes and
    per-level separation lists set ``show_under_row=False`` because the report places them
    elsewhere. ``fit`` is the pre-edit estimate, and ``why`` records ``"separated"`` or
    ``"withheld"`` when a missing standard error is already known. ``freedom`` holds the Student's
    t degrees of freedom for a single-coefficient row under ``cluster=``.
    """

    cells: dict[str, Any]
    notes: tuple[tuple[str, bool], ...]
    fit: float
    why: Literal["", "separated", "withheld"] = ""
    prepared: Any = None  # ``_PreparedTermTest`` for term rows, or ``None`` for an intercept.
    freedom: float = math.inf


def table_of(rows: Sequence[SummaryRow]) -> pd.DataFrame:
    """Assemble the ``summary_table`` DataFrame from ``rows``."""
    said = [{**row.cells, "note": _join_notes(*(text for text, _ in row.notes))} for row in rows]
    return pd.DataFrame(said, columns=list(_SUMMARY_COLUMNS))


def summary_table(
    fitted: Any,
    X_train: FrameLike | EagerFrame,
    *,
    covariance: CovarianceChoice = "fixed",
) -> pd.DataFrame:
    """One table of every predictor's intercept and terms.

    Rows follow the fit's own layout order: each predictor's intercept, then
    its terms.  ``statistic``, ``rank`` and ``p_value`` come from
    :func:`term_test`; ``estimate`` and ``se`` are filled for an intercept and
    for a term holding a single coefficient, and are NaN for a term that holds
    a block.  ``lambda`` is the term's smoothing parameter when it has exactly
    one penalty component and NaN otherwise -- a term with several carries them
    all in ``term_effect(...).lambdas``.

    A term's free level block reads as ``"<term> (special level)"`` rather than
    under its raw ``:special`` suffix, a jump or a kink has a row of its own, as
    in ``"age[jump at 25]"``, with its size in words, and a fitted blank-row
    level on a non-categorical term has a row ``"age[(missing)]"`` whose
    ``estimate`` uses the term's own reporting reference (base level, curve
    average, or 0 for ``Numeric``, which is not tested; a plain ``Categorical``
    keeps ``"(missing)"`` among its levels and attaches any blank note to the
    term's row); and ``note`` carries what a row cannot
    state in numbers: ``"absorbed by <interaction>"`` where a level term has no
    estimable direction left because an interaction on the same feature spans
    it; where an interaction on a stretch applies and where it is 1.0, as in
    ``"on age below 30: 1.0 from 30 upward"``, on each of its rows, with what
    the rows do not determine there; ``"fit not converged: ..."`` on every row
    of a fit that stopped before its convergence test passed
    (``result_.converged`` is False); and
    ``"negative EDF (...) is not interpretable"`` where a term's EDF is below
    zero (a smooth term whose test rank is below zero also withholds its test
    with ``NO_RANK_NOTE``). Where ``covariance="corrected"`` could not be formed, every row says
    ``"corrected covariance unavailable: fixed shown"``, because its ``se``,
    statistic and p-value are then the conditional ones. A term whose rules
    reach its interactions (``.with_interactions``) says which, with the rule
    rows the refit held, as in ``"increasing.with_interactions together with
    a:r (18 checkpoints)"``, and each row of such an interaction says whose
    rules hold it, ``"held with a: increasing"``. A row of an interaction with
    rules of its own says what they did, as in ``"cap(0.8, 1.25) (held: 3 of 72
    checkpoints bind, moved it by at most 4.1%)"``. A term whose rules end at a
    change point says where the fit put it: its rules there, then
    ``FoundChangePoint.sentences``. Notes join with ``"; "``, and a row with
    none reads ``""``.

    After a hand edit, ``estimate`` is the coefficient the model predicts with;
    ``se``, the statistic, the p-value and the notes describe the fit before the
    edit, as its standard errors do. A term repaired after the fit to obey a
    ``Constraint.postfit`` rule reports its EDF and estimate, and NaN for ``se``,
    the statistic, its rank and the p-value, with ``note`` saying so, as
    ``SuperGLM``'s summary withholds a repaired term's inference. So does the
    intercept of its parameter, which the repair re-estimated: the fit's standard
    error and test do not describe the estimate shown.
    """
    return table_of(summary_rows(fitted, X_train, covariance=covariance)[0])


def summary_rows(
    fitted: Any, X_train: FrameLike | EagerFrame, *, covariance: CovarianceChoice = "fixed"
) -> tuple[list[SummaryRow], list[LinkPredictor], CovarianceKind]:
    """Compute summary rows, link predictors with the resolved covariance, and the resolved covariance kind."""
    from superglm.features.interaction import average_note

    beta = np.asarray(fitted.coefficients, dtype=np.float64)
    fit_beta = np.asarray(fitted.fitted_result.coefficients, dtype=np.float64)
    frame = as_eager_frame(X_train)
    convergence_note = _convergence_note(fitted)
    robust = None if isinstance(covariance, str) else covariance
    prepared_tests: dict[str, list[_PreparedTermTest]] = {}
    has_intercept = False
    for state in fitted.layout.predictors:
        has_intercept = has_intercept or state.intercept_index is not None
        for qualified in fitted.layout.term_slices:
            namespace, _, term = qualified.partition(":")
            if namespace != state.name:
                continue
            prepared = _prepare_term_test(
                fitted,
                frame,
                state.name,
                term,
                n_points=200,
                robust=robust,
            )
            prepared_tests.setdefault(state.name, []).extend(_each_point(fitted, prepared))

    from superglm.distributional.link_predictors import link_predictors

    if not has_intercept and not prepared_tests:
        kind = cast(CovarianceKind, covariance if isinstance(covariance, str) else "robust")
        return [], link_predictors(fitted), kind
    matrix, resolved = _resolved_posterior_covariance(fitted, covariance)
    covariance_note = _covariance_note(covariance, resolved)
    predictors = link_predictors(fitted, matrix)

    reach_notes = _reach_notes(fitted)
    change_point_notes = _change_point_notes(fitted, reach_notes)
    blank_notes = _blank_notes(fitted, matrix, robust is not None)
    left_out = {
        f"{predictor.name}:{term}": note
        for predictor in fitted.compiled_predictors
        for specs in (predictor.compiled.specs, predictor.compiled.interaction_specs)
        for term, note in left_out_notes(specs, driven=True).items()
    }
    # A factor's base level has no interaction row; attach its curve note to the main-effect spline.
    for predictor in fitted.compiled_predictors:
        for name, spec in predictor.compiled.interaction_specs.items():
            level = getattr(spec, "_base_level", None)
            if note := left_out.pop(f"{predictor.name}:{name}[{level}]", ""):
                left_out[f"{predictor.name}:{spec.spline_name}[{spec.cat_name}={level}]"] = note
    nan, found = float("nan"), []
    for at, (state, own) in enumerate(zip(fitted.layout.predictors, predictors, strict=True)):
        rows: list[SummaryRow] = []
        crossed = _compiled_predictor(fitted, state.name).compiled.interaction_specs
        if state.intercept_index is not None:
            cells, fit, freedom = _intercept_row(fitted, state, own, matrix, robust is not None)
            repaired = ", ".join(
                name for name in repaired_terms(fitted) if name.partition(":")[0] == state.name
            )
            separation_note = _separated_intercept_note(fitted, state.name, own.origin)
            if repaired or separation_note:
                cells.update(statistic=nan, rank=nan, p_value=nan, se=nan)
            notes = (
                (REPAIRED_INTERCEPT_NOTE.format(terms=repaired) if repaired else "", True),
                (separation_note, True),
                (convergence_note, False),
                (covariance_note, False),
            )
            why = "separated" if separation_note else "withheld" if repaired else ""
            rows.append(SummaryRow(cells, notes, fit, why, freedom=freedom))
        for prepared in prepared_tests.get(state.name, ()):
            qualified, term, term_slice = prepared.qualified, prepared.term, prepared.term_slice
            outcome = _term_test_from_covariance(prepared, matrix)
            lambdas = _term_lambdas(fitted, qualified)
            # A Numeric line beside thin ``sz`` levels has a different reported slope from its raw coefficient.
            single = (
                term_slice.stop - term_slice.start == 1 and prepared.withheld != POPULATION_NOTE
            )
            at_blank = prepared.at_blank
            estimate = error = fit = nan
            if at_blank is not None:
                estimate, fit = at_blank.value(beta), at_blank.value(fit_beta)
                error = at_blank.error(matrix)
            elif single:
                estimate, fit = float(beta[term_slice][0]), float(fit_beta[term_slice][0])
                if prepared.point_move:
                    estimate += prepared.point_move
                if prepared.contrasts is not None:  # Two-level factor with a per-level slope.
                    read = prepared.contrasts[:, 0]
                    estimate, fit = float(beta @ read), float(fit_beta @ read)
                    error = math.sqrt(max(float(read @ (matrix @ read)), 0.0))
                else:
                    error = math.sqrt(max(float(matrix.diagonal()[term_slice.start]), 0.0))
            cells = {
                "parameter": state.name,
                "term": _summary_label(
                    term,
                    special_parent=None
                    if at_blank is not None
                    else _free_level_parent(fitted, state.name, term),
                ),
                "edf": outcome.edf,
                "lambda": float(next(iter(lambdas.values()))) if len(lambdas) == 1 else nan,
                "statistic": outcome.statistic,
                "rank": outcome.rank,
                "p_value": outcome.p_value,
                "estimate": estimate,
                "se": nan if prepared.withheld or prepared.separation_note else error,
            }
            no_test = bool(prepared.separation_note) and prepared.identified is None
            notes = (
                (_size_note(prepared, state, estimate), True),
                (reach_notes.get(qualified, ""), True),
                (prepared.withheld, not single or prepared.withheld != UNTOLD_NOTE),
                (prepared.stretch_note, True),
                (average_note(_feature_label(fitted, state.name, term), crossed), True),
                (prepared.separation_note, no_test),
                (prepared.unrecorded_note, True),
                # FactorSmooth (fs/sz) terms collect all level-range notes onto one summary row.
                (
                    "; ".join(
                        f"{label.removeprefix(qualified)} {note}".strip()
                        for label, note in left_out.items()
                        if label == qualified or label.startswith(f"{qualified}[")
                    ),
                    True,
                ),
                (blank_notes.get(f"{state.name}:{term}", ""), True),
                (
                    _absorption_note(fitted, state.name, term, outcome.edf, fit_beta[term_slice]),
                    True,
                ),
                (convergence_note, False),
                (covariance_note, False),
                # Omit from per-term printed notes on penalised terms; the report footnote states this once.
                (
                    _robust_note(prepared),
                    robust is None or qualified not in robust.penalized_group_names,
                ),
                (
                    _negative_edf_note(outcome.edf, fitted.inference.reconciliation_tolerance),
                    True,
                ),
                (change_point_notes.get(qualified, ""), True),
            )
            why = (
                "withheld" if prepared.withheld == REPAIRED_NOTE else "separated" if no_test else ""
            )
            freedom = math.inf
            if single and prepared.shared is not None:
                columns = _tested_columns(prepared) if at_blank is None else at_blank.read
                freedom = prepared.shared.freedom(columns)
            rows.append(SummaryRow(cells, notes, fit, why, prepared, freedom))
        for row in rows[
            : int(robust is None)
        ]:  # Robust errors already allow for excess dispersion.
            spread = fitted.fit_state.excess_spread(fitted.family, at)
            rows[0] = replace(row, notes=(*row.notes, (spread, False)))
        found += rows
    return found, predictors, resolved


__all__ = [
    "ParameterTermEffect",
    "TermTest",
    "summary_table",
    "term_effect",
    "term_test",
]
