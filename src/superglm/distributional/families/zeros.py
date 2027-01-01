"""Zero-inflated and hurdle distributional families for ``SuperLSS``.

``ZIP``, ``ZINB`` and ``ZIT`` return a zero-inflated ``PoissonLS``,
``NegativeBinomialLS`` or ``TweedieLSS`` family: ``_ZeroInflated`` adds an
``extra_zero`` predictor beside the base law's own zeros, and ``tied=True``
returns ``_TiedZeroInflated``, which ties the extra-zero log-odds to the mean
through ``zero_level`` and ``zero_slope``. ``Hurdle`` pairs a ``zero``
probability predictor with a positive-outcome or zero-truncated count law.

Not here: row-level derivative composition (``superglm.distributional.kernels.zeros``).

Method: Modelling overall ``E[Y]`` directly is the marginalised parametrisation of
Long et al. (2014, *Statistics in Medicine*, doi:10.1002/sim.6293) and Smith et al.
(2014, *Statistics in Medicine*, doi:10.1002/sim.6263). Tying the extra-zero log-odds to
the base log-mean by a level and slope is the COZIGAM of Liu and Chan (2010, *Journal of
Statistical Software*, doi:10.18637/jss.v035.i11); with level fixed at zero it reduces to
the ``ZIP(tau)`` model of Lambert (1992, *Technometrics*, doi:10.2307/1269547) and
equation (17) of So (2024, arXiv:2307.07771).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from functools import lru_cache, partial
from math import comb
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._base import readonly, second_direction_arrays
from superglm.distributional.families._declared import (
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
)
from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
from superglm.distributional.families._predictors import (
    ExtraZeroPredictor,
    LocationPredictor,
    MeanPredictor,
    MixturePredictors,
    ScalePredictor,
    ShapePredictor,
    SkewPredictor,
    TailPredictor,
    ThetaPredictor,
    TweediePredictors,
    ZeroPredictor,
)
from superglm.distributional.families.beta import BetaLSS
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gamma_mixture import GammaMixtureLSS, _MeanAlone
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.families.gb2 import GB2LSS
from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
from superglm.distributional.families.log_logistic import LogLogisticLSS
from superglm.distributional.families.log_normal import LogNormalLS
from superglm.distributional.families.negative_binomial import NegativeBinomialLS
from superglm.distributional.families.poisson import PoissonLS
from superglm.distributional.families.tweedie import BoundedPowerLink, TweedieLSS
from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    family_label,
)
from superglm.distributional.kernels._curvature_direction import (
    curvature_second_direction,
    packed_tuples,
)
from superglm.distributional.kernels._declared_adapter import ScalarJetResult, probabilities
from superglm.distributional.kernels.zeros import (
    BLOCK_ROWS,
    BaseRows,
    ZeroLaw,
    ZeroRows,
    compose_first,
    forget,
    zero_part,
)
from superglm.distributional.likelihood_identity import LGAMMA_ERROR_UNITS
from superglm.distributional.weights import (
    UnsupportedLikelihoodContractError,
    WeightContract,
    resolve_likelihood_weights,
)
from superglm.links import (
    IdentityLink,
    Link,
    LogitLink,
    LogLink,
    between_walls,
    compiled_link_eligible,
)

_COUNTS = (PoissonLS, NegativeBinomialLS)
_INFLATED = {PoissonLS: "ZIP", NegativeBinomialLS: "ZINB", TweedieLSS: "ZIT"}
# Homogeneous weights that recover log P_base(0) from a zero row's predictor-scale score.
_LOG_ZERO = {PoissonLS: (1.0,), NegativeBinomialLS: (1.0, 1.0), TweedieLSS: (0.0, -1.0, 0.0)}
# NB2 size threshold at or above which a row drops size derivatives and follows its Poisson limit.
# A uniform threshold switches all rows together for a constant size; per-row thresholds would
# switch staggered rows and can produce negative size curvature in between.
_POISSON_SIZE = 2.0**40
# Base-law P(Y > 0) threshold below which a count hurdle evaluates its upper tail from the
# survival function: subtracting two CDFs near 1 and dividing by P(Y > 0) amplifies float64
# rounding (u = 2**-53) above u / _RARE = 2**-33 (about 1.2e-10).
_RARE = 2.0**-20
_ZERO_LINKS: dict[type, str] = {LogitLink: "logit", ZeroCloglogLink: "cloglog"}
# Inclusive endpoints allow zero-part probabilities that round to 0 or 1 (e.g. stacked all-zero
# effects) to pass support validation before ``_theta`` moves them strictly inside (0, 1).
_CHANCE = ParameterSupport(lower=0.0, upper=1.0, lower_inclusive=True, upper_inclusive=True)
_CUT_MEAN = (
    "Mean of the count law",
    "Mean of the untruncated count distribution (including its zeros); the mean of positive "
    "counts is this divided by P(Y > 0) under that count distribution.",
)


@lru_cache(maxsize=64)
def _spec(kind: type[_ZeroFamily], base: Any, overall: bool) -> DeclaredScalarSpec:
    first, *others = base.parameters
    if first.name == "mean" and not overall:
        label, description = (
            _CUT_MEAN if kind is Hurdle and type(base) in _COUNTS else kind._BASE_MEAN
        )
        first = replace(first, label=label, description=description)
    return DeclaredScalarSpec(
        law_key=f"{kind.__name__}/{type(base).__name__}/{'mean' if overall else 'base'}/v1",
        schema_version=1,
        kernel_module=kind.__module__,
        parameters=(first, *others, kind._ZERO, *kind._TIE),
        response_lower=0.0,
        response_lower_inclusive=True,
        capabilities=FamilyCapabilities(2, False, True, True, False, True),
        default_prediction_name="conditional_mean",
        # Inherited from base log or lgamma carrier.
        carrier_rounding_parameters=(LGAMMA_ERROR_UNITS, 1.0),
    )


@dataclass(frozen=True)
class _ZeroFamily(
    DeclaredScalarFamily,
    MeanPredictor,
    MixturePredictors,
    TweediePredictors,
    LocationPredictor,
    ScalePredictor,
    ThetaPredictor,
    ShapePredictor,
    SkewPredictor,
    TailPredictor,
):
    """Shared adapter for :class:`_ZeroInflated`, :class:`_TiedZeroInflated` and :class:`Hurdle`.

    Natural parameters follow the base family's order, ending with the zero-part probability
    (or ``zero_level`` and ``zero_slope`` when tied).
    """

    stacked_curvature_directions: ClassVar[bool] = True
    # Parameter indices whose wall-bound coefficients drop out of data curvature (``solver._seen``).
    vanishes_at_walls: ClassVar[tuple[int, ...]] = (-1,)
    default_prediction_name: ClassVar[str] = "conditional_mean"
    prior_weight_refusal: ClassVar[str] = (
        "does not support non-unit prior weights because an average of responses does not follow "
        "this distribution. Pass raw counts or totals with a log offset, or use "
        "weight_semantics='case' or 'frequency'."
    )
    _ZERO: ClassVar[ParameterSpec]
    _TIE: ClassVar[tuple[ParameterSpec, ...]] = ()  # Extra parameter specs after _ZERO when tied.
    _BASE_MEAN: ClassVar[tuple[str, str]]
    _NO_ZEROS: ClassVar[str]
    # Suffixes appended to _NO_ZEROS when every row, or only some rows, hit zero.
    _EVERY_ROW: ClassVar[str] = ""
    _SOME_LEFT: ClassVar[str] = ""

    base: Any  # Wrapped base family instance.
    parametrisation: Literal["mean", "base"] | None = None

    def __post_init__(self) -> None:
        if self.parametrisation not in (None, "mean", "base"):
            raise ValueError("parametrisation must be 'mean' or 'base'.")
        object.__setattr__(self, "_parameters", deepcopy(self.spec.parameters))

    @property
    def starting_lambda(self) -> float:
        """Return the base family's starting smoothing parameter, or ``1.0`` by default.

        The ``1.0`` fallback sits above the ``0.1`` default for families without expected
        information so small groups do not separate in the zero predictor on the first fit.
        """
        return getattr(self.base, "starting_lambda", 1.0)

    @property
    def _cut(self) -> bool:
        return isinstance(self, Hurdle) and self.count_response

    @property
    def _overall(self) -> bool:
        """Return whether the first predictor models overall ``E[Y]``.

        Defaults to ``True`` whenever the base family has a ``mean`` parameter, except for a
        hurdle on counts where ``E[Y] > P(Y > 0)`` makes overall-mean fits fragile on rare counts.
        """
        if self.parametrisation is None:
            return self.base.parameters[0].name == "mean" and not self._cut
        return self.parametrisation == "mean"

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by base law
        return _spec(type(self), self.base, self._overall)

    @property
    def _law(self) -> ZeroLaw:
        inflated, tied = not isinstance(self, Hurdle), isinstance(self, _TiedZeroInflated)
        return ZeroLaw(len(self.base.parameters), inflated, self._cut, self._overall, tied)

    @property
    def count_response(self) -> bool:
        return type(self.base) in _COUNTS

    @property
    def mean_parameter(self) -> str | None:
        return "mean" if self._overall else None

    def to_config(self) -> dict[str, Any]:
        config = {"type": family_label(self), "base": self.base.to_config()}
        return {**config, "parametrisation": "mean" if self._overall else "base"}

    @property
    def rating_notes(self) -> tuple[str, ...]:
        """Return rating-table notes when the tabulated mean is the base law's rather than overall ``E[Y]``."""
        if self._overall:
            return ()
        if self._TIE:
            return (
                f"These rating tables describe {type(self.base).__name__}() alone. Each row's "
                "expected value is that distribution's mean times (1 - extra-zero probability), "
                "which is determined by mean, zero_level and zero_slope; read it with "
                'predict_zero(X)["extra"].',
            )
        zero, kept = self._ZERO.name, f"(1 - {self._ZERO.name})"
        cut = " / P(Y > 0 under the base count law)" if self._law.cut else ""
        return (
            f"These rating tables describe {type(self.base).__name__}() alone. Each row's expected "
            f"value is {kept} times that distribution's mean{cut}. Read {zero} from its own table, "
            "or from the constant value above (or predict_parameters()) when it has no table.",
        )

    def response_boundaries(self, links: Sequence[Link]) -> tuple[tuple[str, ...], ...]:
        """Return each predictor's response boundaries for separation scanning.

        An all-zero level drives the zero-part probability to 1; for hurdles it also leaves every
        base-law predictor without positive rows, while inflated laws keep the base boundaries.
        A standalone zero part (where ``predictor_responses`` is present) adds ``"one"``, because
        a level without a zero drives its probability to 0.
        """
        own, ends = links[: self._law.k], ("zero", "one")
        ends = ends if hasattr(self, "predictor_responses") else ends[:1]
        if not self._law.inflated:
            return (*[("zero",)] * len(own), ends)
        return (*self.base.response_boundaries(own), ends, *(() for _ in self._TIE))

    @property
    def predictor_responses(self) -> Callable[[NDArray], NDArray[np.float64]]:
        """Return a scan-column mapper: ``y`` for base predictors, ``y > 0`` for the zero part.

        Raises ``AttributeError`` when the first predictor models the overall mean or ties the
        zero part to it, where positive responses can still identify a level without a zero.
        """
        if self._overall or self._TIE:
            raise AttributeError("predictor_responses")
        return lambda y: np.column_stack((*[y] * self._law.k, y > 0.0))

    def _theta(self, theta, n_observations=None) -> NDArray[np.float64]:
        """Validate natural parameters and nudge boundary zero-part probabilities inside ``(0, 1)``.

        Values that rounded to exact 0 or 1 move to the adjacent float64 inside the open interval.
        """
        values = np.array(super()._theta(theta, n_observations))
        values[:, -1] = between_walls(values[:, -1], 0.0, 1.0)
        return values

    def _claim_information(self, start: NDArray) -> float:
        """Return the base family's per-event information at its own starting parameters."""
        told = getattr(self.base, "_claim_information", lambda own: 1.0)
        return told(self._base_theta(start[None])[0])

    # -- the likelihood --------------------------------------------------------------------------

    def _response(self, y, observation=None, weights=None):
        response = super()._response(y, observation, weights)
        if self.count_response:
            PoissonLS()._response(response)
        return response

    def _bound(self, y: NDArray, weight: NDArray, contract=WeightContract("case")):
        weights = resolve_likelihood_weights(weight, n_observations=len(y), contract=contract)
        return self.base.bind_likelihood(y, weights, COMPLETE_OBSERVATION)

    @property
    def _kernel(self) -> Any:
        return self

    def carrier(self, y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
        """Return the base family's parameter-independent carrier on positive rows and zero at ``y == 0``."""
        above, result = y > 0.0, np.zeros(len(y))
        if above.any():
            plan = self._bound(y[above], multiplier[above])
            result[above] = getattr(plan, "parameter_independent_carrier", 0.0)
        return result

    def _natural_jet(self, y, theta, weight, order: int):
        """Return ``(jet, valid)`` for the base family, reparametrising column 0 to ``log(mean)`` when ``_overall`` or tied."""
        found = self.base.evaluate_natural(y, theta, self._bound(y, weight), derivative_order=order)
        jet = [found.optimizing_log_likelihood[:, None], found.score, found.hessian_packed]
        jet, mean = [np.array(part) for part in jet[: order + 1]], theta[:, 0]
        if type(self.base) is NegativeBinomialLS:
            forget(jet, np.flatnonzero(theta[:, 1] >= _POISSON_SIZE), 1, theta.shape[1])
        if self._overall or self._law.tied:
            jet = compose_first(jet, {1: {(0,): mean}, 2: {(0, 0): mean}}, theta.shape[1])
        return jet, np.ones(len(y), bool) if found.valid is None else found.valid

    def _log_zero(self, theta: NDArray, order: int):
        """Return the base family's ``_natural_jet`` evaluated at ``y = 0`` (``log P_base(Y = 0)``)."""
        return self._natural_jet(np.zeros(len(theta)), theta, np.ones(len(theta)), order)

    def _zero_jets(self, theta: NDArray) -> tuple[Any, Any]:
        """Return ``zero_part`` jets for ``theta``, differentiated with respect to the zero probability."""
        return zero_part("natural", theta[:, -1])

    def _base_theta(self, theta: NDArray) -> NDArray[np.float64]:
        """Return base-law natural parameters, with ``NaN`` in column 0 where no truncated count achieves ``E[Y]``."""
        base = np.array(theta[:, : self._law.k], dtype=np.float64)
        if self._overall:

            def at_zero(rows, first):
                moved = base[rows]
                moved[:, 0] = np.exp(first)
                return self._log_zero(moved, 1)[0]

            share = self._zero_jets(theta)[1]
            base[:, 0] = np.exp(self._law.base_first(np.log(base[:, 0]), share, at_zero))
        return base

    def density_jets(self, y, theta, multiplier, *, order: int) -> ScalarJetResult:
        """Return natural-coordinate density jets up to ``order`` (at most 2) for ``_declared_adapter``."""
        law, k = self._law, theta.shape[1]
        jets = [np.zeros((len(y), comb(k + m - 1, m))) for m in range(order + 1)]
        valid = np.zeros(len(y), bool)
        with np.errstate(all="ignore"):
            whole = self._base_theta(theta)
            usable = np.isfinite(whole).all(axis=1)
            for above in (True, False):
                rows = np.flatnonzero(usable & ((y > 0.0) == above))
                if not len(rows):
                    continue
                base, weight = whole[rows], multiplier[rows]
                zero, h = self._zero_jets(theta[rows]), None
                good = np.ones(len(rows), bool)
                if law.cut if above else law.inflated:
                    h, good = self._log_zero(base, order)
                if above:
                    jet, held = self._natural_jet(y[rows], base, weight, order)
                    jet, good = law.above(jet, h, zero[1], weight[:, None]), good & held
                else:
                    jet = law.at_zero(h, zero, weight[:, None], order)
                if law.tied:
                    jet = law.tie(jet, np.column_stack((np.log(theta[rows, 0]), theta[rows, 1:])))
                if law.overall or law.tied:
                    inverse = 1.0 / theta[rows, 0]
                    jet = compose_first(jet, {1: {(0,): inverse}, 2: {(0, 0): -(inverse**2)}}, k)
                for entry, part in zip(jets, jet):
                    entry[rows] = part
                    good = good & np.isfinite(part).all(axis=1)
                valid[rows] = good
        return ScalarJetResult((jets[0][:, 0], *jets[1:]), np.zeros(len(y)), valid)

    # -- a fit's rows ----------------------------------------------------------------------------

    def predictor_rows(
        self, y: NDArray, plan, links: Sequence[Link], shared_last: bool
    ) -> ZeroRows | None:
        """Return compiled predictor-scale rows composed over the base family, or ``None`` if unsupported."""
        del shared_last
        law = self._law
        own, last = links[: law.k], links[-1]
        kind = _ZERO_LINKS.get(type(last)) if compiled_link_eligible(last) else None
        if law.tied:
            kind = "logit" if all(type(link) is IdentityLink for link in links[law.k :]) else None
        if kind is None or ((law.overall or law.tied) and type(own[0]) is not LogLink):
            return None
        y, plan = np.asarray(y, dtype=np.float64), self._plan(plan, len(y))
        above, weight = y > 0.0, plan.multiplier
        parts = [(y[above], weight[above])]
        if law.cut or law.inflated:
            parts.append((np.zeros(BLOCK_ROWS), np.ones(BLOCK_ROWS)))
        base = [self._base_rows(*part, own) for part in parts]
        if any(rows is None for rows in base):
            return None
        value = np.array(_LOG_ZERO.get(type(self.base), ()))
        carrier = float(np.sum(plan.parameter_independent_carrier))
        limit = None
        if type(self.base) is NegativeBinomialLS:
            limit = 1, float(own[1].link(np.array([_POISSON_SIZE]))[0])
        return ZeroRows(law, kind, y, weight, carrier, base[0], base[-1], value, limit)

    def predictor_third_rows(self, y, plan, links: Sequence[Link]) -> ZeroRows | None:
        """Return compiled predictor-scale rows for third-derivative gradient passes."""
        return self.predictor_rows(y, plan, links, False)

    def _base_rows(self, y: NDArray, weight: NDArray, links) -> BaseRows | None:
        plan = self._bound(y, weight)
        second = self.base.predictor_rows(y, plan, links, False)
        third = self.base.predictor_third_rows(y, plan, links)
        k = len(links)
        pairs = packed_tuples(k, 2)
        axes = np.eye(k)[:, None]
        left, right = (axes[[pair[side] for pair in pairs]] for side in (0, 1))

        def fourth(rows: slice, eta: NDArray) -> NDArray[np.float64]:
            values = self.base.predictor_curvature_second_directional_derivative(
                y[rows], eta, left, right, links, plan.take(np.arange(rows.start, rows.stop))
            )
            at = pairs.index
            entries = [-values[at((c, d)), :, at((a, b))] for a, b, c, d in packed_tuples(k, 4)]
            return np.stack(entries, axis=1)

        return None if second is None or third is None else BaseRows(second, third, fourth)

    def _composed_rows(self, y, links, plan) -> ZeroRows:
        rows = self.predictor_rows(y, plan, links, False)
        if rows is None:
            raise UnsupportedLikelihoodContractError(
                "the zero part's higher derivatives need the family's own links"
            )
        return rows

    def predictor_curvature_directional_derivative(self, y, eta, eta_direction, links, plan):
        """Return the directional derivative of predictor-scale negative Hessian along ``eta_direction``."""
        k = eta.shape[1]
        values = np.empty((k, len(eta), comb(k + 1, 2)))
        if not self._composed_rows(y, links, plan).blocks(eta, values)(0, len(eta)):
            raise UnsupportedLikelihoodContractError("a row is outside the compiled range")
        return np.einsum("...iq,qic->...ic", np.asarray(eta_direction, dtype=np.float64), values)

    def predictor_curvature_second_directional_derivative(
        self, y, eta, direction_a, direction_b, links, plan
    ):
        """Return the second directional derivative of predictor-scale negative Hessian along ``direction_a`` and ``direction_b``."""
        single = np.ndim(direction_a) == 2
        eta, first, second = second_direction_arrays(y, eta, direction_a, direction_b, len(links))
        fourth = self._composed_rows(y, links, plan).fourth(eta)
        if fourth is None:
            raise UnsupportedLikelihoodContractError("a row is outside the compiled range")
        result = curvature_second_direction(fourth, first, second)
        return result[0] if single else result

    # -- starting values -------------------------------------------------------------------------

    @property
    def start_law(self) -> _ZeroFamily | None:
        """Return the base-parametrised companion family for solver initialisation, or ``None``.

        All-zero levels carry little direct signal about overall ``E[Y]`` beside their zero
        probability, so starting from a short base-form fit puts their initial mean near zero.
        """
        return replace(self, parametrisation="base") if self._overall else None

    def initialize(self, y: NDArray, plan) -> InitialParameterState:
        # Constant starting parameters from the base start and observed zero proportion. Continuous
        # hurdles initialise the base law on positive rows; inflated laws subtract the base start's
        # own zero probability from the observed zero share.
        response = self.validate_likelihood_plan(y, plan)
        weight, law = plan.multiplier, self._law
        rows = np.ones(len(response), bool) if law.inflated or law.cut else response > 0.0
        start = self.base.initialize(response[rows], self._bound(response[rows], weight[rows]))
        theta = np.append(start.theta[0], 0.5)
        share = float(np.average(response == 0.0, weights=weight))
        if law.inflated:
            own = float(np.exp(self._log_zero(theta[None, :-1], 0)[0][0][0, 0]))
            share = max((share - own) / (1.0 - own), 0.02)
        theta[-1] = min(max(share, 0.5 / len(response)), 1.0 - 0.5 / len(response))
        if self._count_bound:  # Ensure initial E[Y] > P(Y > 0) for any shared log-exposure offset.
            theta[0] = max(theta[0], -1.05 * np.log(theta[-1]))
        elif self._overall and not law.inflated:
            theta[0] *= 1.0 - theta[-1]
        elif not self._overall and law.inflated:
            theta[0] /= 1.0 - theta[-1]
        return InitialParameterState(np.tile(theta, (len(response), 1)))

    # -- the law's functions ---------------------------------------------------------------------

    def has_law(self, theta: NDArray) -> NDArray[np.bool_]:
        """Return per-row validity: base validity plus ``E[Y] > P(Y > 0)`` for overall-mean count hurdles."""
        values = self._theta(theta)
        own = getattr(self.base, "has_law", None)
        lawful = np.ones(len(values), bool) if own is None else own(values[:, : self._law.k])
        return lawful & (values[:, 0] > 1.0 - values[:, -1]) if self._count_bound else lawful

    def with_law(self, theta: NDArray) -> NDArray[np.float64]:
        """Return substitute valid parameters on invalid rows so downstream callers can evaluate and blank them."""
        values = np.array(self._theta(theta), dtype=np.float64)
        if self._count_bound:
            values[:, 0] = np.maximum(values[:, 0], 1.0)
        else:
            k = self._law.k
            values[:, :k] = self.base.with_law(values[:, :k])
        return values

    @property
    def mean_needs_law(self) -> bool:
        """Return whether a row's mean requires a valid distribution."""
        return self._count_bound or getattr(self.base, "mean_needs_law", False)

    @property
    def _count_bound(self) -> bool:
        """Return whether the family enforces the count-hurdle bound ``E[Y] > P(Y > 0)``."""
        return self._overall and self._cut

    @property
    def no_law_reason(self) -> str:
        return self.no_start_reason or self.base.no_law_reason

    @property
    def no_start_reason(self) -> str:
        """Return extra guidance appended when starting coefficients leave some rows outside the law's domain."""
        if not self._count_bound:
            return ""
        return (
            "Every count above zero is at least 1, so a row's mean must exceed its probability of a "
            "count above zero; where most positive counts are 1, the two are nearly equal. Give mean "
            "and zero the same terms and offsets, or omit parametrisation='mean': the base count "
            "parametrisation has no such bound and predict() still returns the overall mean."
        )

    def diagnose_repeated_curvature_failure(self, y, weights) -> Exception | None:
        """Return the count-hurdle diagnosis, or the amount base family's diagnosis, or ``None``.

        Count base families are skipped because their own diagnosis reads an untruncated law.
        """
        if self._count_bound:
            return ValueError(self.no_start_reason)
        own = getattr(self.base, "diagnose_repeated_curvature_failure", None)
        return None if own is None or self.count_response else own(y, weights)

    @property
    def limit_disclosure(self) -> Callable[..., str | None] | None:
        """Return the base family's ``limit_disclosure`` hook bound to this wrapper name, or ``None``."""
        own = getattr(self.base, "limit_disclosure", None)
        return own and partial(own, wrapper=type(self).__name__)

    def limit_row_count(self, theta: NDArray, plan) -> tuple[int, int]:
        """Return the NB2 size index and count of rows at ``_POISSON_SIZE`` for ``LimitRowDisclosingFamily``."""
        if type(self.base) is not NegativeBinomialLS:
            return 0, 0
        return 1, int(np.count_nonzero(theta[:, 1] >= _POISSON_SIZE))

    def limit_row_disclosure(
        self, n_limit: int, n_rows: int, constant_offered: bool, offset_varies: bool = False
    ) -> str:
        """Return the Poisson-limit warning for ``LimitRowDisclosingFamily``."""
        del constant_offered, offset_varies
        remedy = (
            "The other rows keep their size; remove terms from theta to fit one size for all rows."
        )
        if n_limit == n_rows:
            plain = "Hurdle(PoissonLS())" if self._cut else replace(self, base=PoissonLS())
            remedy = f"Use {plain} instead, or remove terms from theta."
        return (
            f"SuperLSS {family_label(self)} fit: outside the zero part, counts in "
            f"{n_limit} of {n_rows} rows show no overdispersion beyond Poisson, so theta has no finite estimate and the fit matches "
            f"the Poisson limit there. {remedy}"
        )

    @property
    def run_to(self) -> dict[int, tuple[float, ...]]:
        """Return boundary values per parameter index where sparse levels can leave it undetermined.

        Includes ``(0.0, 1.0)`` for an untied zero-part probability (all-positive or all-zero
        levels), and adds ``0.0`` for ``mean`` on base-form count hurdles (levels whose positive
        counts are all 1). Tied families are handled jointly via ``tied_chance``.
        """
        own = {0: (0.0,)} if self._cut and not self._overall else {}
        return own if self._TIE else own | {len(self.base.parameters): (0.0, 1.0)}

    def walls(self) -> tuple[int, float, float]:
        """Return the zero-part parameter index and probability walls ``(0.0, 1.0)`` for ``WallDisclosingFamily``."""
        return len(self.base.parameters), 0.0, 1.0

    def wall_disclosure(
        self, pressed, clipped, n_rows: int, *, unresolved=False, settled=True, lost=(0, 0)
    ) -> str | None:
        """Return a notice when the zero-part probability fell to zero, or ``None``.

        Counts ``pressed[0] + lost[0]``, so clipped rows along a well-estimated slope are not
        reported. Probabilities driven to 1 correspond to all-zero levels and are reported by
        the separation scan instead.
        """
        del clipped, unresolved, settled
        none = pressed[0] + lost[0]
        if not none:
            return None
        where = "any row" if none == n_rows else f"{none} of the {n_rows} rows"
        text = self._NO_ZEROS + (self._EVERY_ROW if none == n_rows else self._SOME_LEFT)
        text = text.format(where=where, base=f"{type(self.base).__name__}()")
        return f"SuperLSS {family_label(self)} fit: {text}"

    def limit_notes(
        self, theta: NDArray, y: NDArray, plan, log_likelihood: float
    ) -> tuple[str, ...]:
        """Return the base family's limit warnings evaluated on the positive rows."""
        if not hasattr(self.base, "limit_notes"):
            return ()
        above, (zero, base, kept) = y > 0.0, self._parts(theta)
        own = self._bound(y[above], plan.multiplier[above], plan.weights.provenance.contract)
        log_likelihood -= plan.multiplier @ np.log(np.where(above, kept, zero))
        return self.base.limit_notes(base[above], y[above], own, log_likelihood, hurdle=True)

    def _parts(self, theta: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Return ``(zero_prob, base_theta, positive_scale)`` where ``positive_scale`` is ``1 - z`` or ``(1 - z) / P_base(Y > 0)``."""
        values = self._theta(theta)
        base, zero = self._base_theta(values), values[:, -1]
        kept = 1.0 - zero
        return zero, base, kept / self._base_above(0.0, base) if self._law.cut else kept

    def _base_above(self, y, theta: NDArray) -> NDArray[np.float64]:
        if hasattr(self.base, "survival"):
            return self.base.survival(y, theta)
        return np.exp(self.base.log_window_probability(y, np.inf, theta))

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        if self._overall:
            return readonly(self._theta(theta)[:, 0])
        _, base, kept = self._parts(theta)
        return readonly(kept * self.base.default_prediction(base))

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        _, base, kept = self._parts(theta)
        mean = self.base.default_prediction(base)
        return readonly(kept * (self.base.variance(base) + (1.0 - kept) * mean**2))

    def survival(self, y, theta: NDArray, weights=None) -> NDArray[np.float64]:
        """Return ``P(Y > y)`` per row."""
        _, base, kept = self._parts(theta)
        y = np.broadcast_to(np.asarray(y, dtype=np.float64), kept.shape)
        return readonly(np.where(y < 0.0, 1.0, kept * self._base_above(np.maximum(y, 0.0), base)))

    def cdf(self, y, theta: NDArray) -> NDArray[np.float64]:
        """Return ``P(Y <= y)`` per row."""
        zero, base, kept = self._parts(theta)
        y = np.broadcast_to(np.asarray(y, dtype=np.float64), kept.shape)
        below = np.asarray(self.base.cdf(np.maximum(y, 0.0), base))
        if self._law.cut:
            below = below - np.asarray(self.base.cdf(0.0, base))
        below = np.minimum(zero + kept * below, 1.0)
        if (rare := (y >= 1.0) & self._rare(zero, kept)).any():
            below[rare] = 1.0 - kept[rare] * self._base_above(y[rare], base[rare])
        return readonly(np.where(y < 0.0, 0.0, below))

    def _rare(self, zero: NDArray, kept: NDArray) -> NDArray[np.bool_]:
        """Return count-hurdle rows where base-law ``P(Y > 0)`` falls below ``_RARE``."""
        return self._law.cut & (1.0 - zero < _RARE * kept)

    def cdf_left_limit(self, y, theta: NDArray, weights=None) -> NDArray[np.float64]:
        """Return ``P(Y < y)`` per row (zero for ``y <= 0``)."""
        y = np.asarray(y, dtype=np.float64)
        below = np.nextafter(y, -np.inf) if self.count_response else y
        return readonly(np.where(y <= 0.0, 0.0, self.cdf(below, theta)))

    def zero_chances(self, theta: NDArray) -> dict[str, NDArray[np.float64]]:
        """Return ``P(Y = 0)`` under ``"zero"``, plus ``"extra"`` and ``"own"`` for zero-inflated families."""
        if not self._law.inflated:
            return {"zero": self._theta(theta)[:, -1]}
        zero, base, kept = self._parts(theta)
        own = kept * np.asarray(self.base.cdf(0.0, base))
        return {"zero": zero + own, "extra": zero, "own": own}

    def quantile(self, p, theta: NDArray) -> NDArray[np.float64]:
        """Return the smallest ``y`` with ``P(Y <= y) >= p``, equal to 0 up to ``P(Y = 0)``."""
        return self._at_level(probabilities(p, len(theta)), theta, self.base.quantile)

    def draw(self, u, theta: NDArray) -> NDArray[np.float64]:
        """Return one simulated response per row from uniform draws ``u``, using ``base.draw`` when available."""
        return self._at_level(u, theta, getattr(self.base, "draw", self.base.quantile))

    def _at_level(self, p, theta: NDArray, read) -> NDArray[np.float64]:
        """Return 0 up to ``P(Y = 0)``, then apply ``read(level, base_theta)`` to the remaining probability."""
        zero, base, kept = self._parts(theta)
        p = np.broadcast_to(np.asarray(p, dtype=np.float64), kept.shape)
        none = np.asarray(self.base.cdf(0.0, base))
        own = none if self._law.cut else np.zeros_like(none)
        at_zero = p <= zero + kept * (none - own)
        value, above = np.zeros(p.shape), ~at_zero
        level = np.minimum(own + (p - zero) / kept, 1.0)
        rare = above & (self._rare(zero, kept) | (self._law.cut & (level == 1.0)))
        above &= ~rare
        if np.any(above):
            value[above] = read(level[above], base[above])
        if self.count_response:  # Step down by 1 if rounding pushed the count quantile past p.
            below = np.maximum(value - 1.0, 0.0)
            value = np.where(self.cdf(below, theta) >= p, below, value)
        if np.any(rare):
            value[rare] = self._far_count(p[rare], kept[rare], base[rare])
        return readonly(value)

    def _far_count(self, p: NDArray, kept: NDArray, base: NDArray) -> NDArray[np.float64]:
        """Return the smallest integer ``y >= 1`` with ``P(Y > y) <= 1 - p``.

        Doubles from 1 to bracket ``y`` then bisects using the survival function; returns ``NaN``
        past ``2**53``, matching ``NegativeBinomialLS.quantile``.
        """
        low, high, count = np.zeros(len(p)), np.full(len(p), np.inf), np.ones(len(p))
        while (apart := (high - low > 1.0) & (low < 2.0**53)).any():
            met = kept * self._base_above(count, base) <= 1.0 - p
            high, low = np.where(apart & met, count, high), np.where(apart & ~met, count, low)
            count = np.where(np.isfinite(high), np.floor(0.5 * (low + high)), 2.0 * low)
        return np.where(np.isfinite(high), high, np.nan)


# Saved models record _ZeroInflated and _TiedZeroInflated by name; renaming either breaks loading.
@dataclass(frozen=True, repr=False)
class _ZeroInflated(ExtraZeroPredictor, _ZeroFamily):
    """Zero-inflated family returned by :func:`ZIP`, :func:`ZINB` and :func:`ZIT`, with ``extra_zero``."""

    # An all-zero level can drive mean to 0 alongside extra_zero, so both leave the step at walls.
    vanishes_at_walls = (0, -1)
    _ZERO = ParameterSpec(
        "extra_zero",
        LogitLink(),
        "zero",
        _CHANCE,
        label="Extra zeros",
        description=(
            "Probability that an observation is an extra zero, in addition to zeros from the "
            "base distribution."
        ),
        raising="neither",
    )
    _BASE_MEAN = (
        "Mean without the extra zeros",
        "Mean of the base distribution: expected response for observations that are not extra zeros.",
    )

    _NO_ZEROS = (
        "the data show no extra zeros in {where}: {base} already produces at least as many zeros, "
        "so extra_zero went to zero and predictions match {base} alone. Standard errors for "
        "extra_zero are unreliable there. Fit {base} directly, or remove terms from extra_zero."
    )

    @property
    def _label(self) -> str:
        return _INFLATED[type(self.base)] + "(tied=True)" * bool(self._TIE)

    def __repr__(self) -> str:
        """Return the call that builds this family, without arguments left at their defaults."""
        options = ((f, getattr(self.base, f.name)) for f in fields(self.base))
        given = {f.name: value for f, value in options if value != f.default}
        given |= {"tied": True} if self._TIE else {}
        given |= {} if self._overall else {"parametrisation": "base"}
        return f"{_INFLATED[type(self.base)]}({', '.join(f'{k}={v!r}' for k, v in given.items())})"


class _TiedZeroInflated(_ZeroInflated):
    """Zero-inflated family returned for ``tied=True``: ``logit(p) = zero_level - zero_slope * log(mean)``."""

    # When extra zeros vanish, zero_level and zero_slope leave the coefficient step together.
    vanishes_at_walls = (-2, -1)
    # Limit values (zero_level, zero_slope) once no row keeps an extra zero: probability e**-64
    # at every mean, so new rows outside the training mean range stay free of extra zeros too.
    vanished_at: ClassVar[tuple[float, ...]] = (-64.0, 0.0)
    # Maximum magnitude where a constant zero_slope is held while the data still push it outward.
    # At 32 the extra-zero probability drops from 90% to 10% over a 15% rise in the mean (a step);
    # data without extra zeros can otherwise drive the slope towards infinity with diminishing gain.
    slope_limit: ClassVar[float] = 32.0
    _ZERO = ParameterSpec(
        "zero_level",
        IdentityLink(),
        "zero",
        ParameterSupport(),
        label="Level of the extra zeros",
        description="Log-odds of an extra zero for an observation whose mean is 1.",
        raising="neither",
    )
    _TIE = (
        ParameterSpec(
            "zero_slope",
            IdentityLink(),
            "zero",
            ParameterSupport(),
            label="Slope of the extra zeros",
            description=(
                "Fall in the log-odds of an extra zero per unit increase in log(mean); "
                "values above 0 give rows with a higher mean fewer extra zeros."
            ),
            raising="neither",
        ),
    )
    _NO_ZEROS = (
        "the data show no extra zeros in {where}: {base} already produces at least as many zeros, "
        "so the extra-zero probability went to zero and predictions there match {base} alone."
    )
    _EVERY_ROW = (
        " zero_level and zero_slope have no finite estimate and no standard error. "
        "Fit {base} directly."
    )
    _SOME_LEFT = (
        " However, the other rows keep a positive extra-zero probability. If these are a few rows "
        "at one end of the mean, data without extra zeros often behave the same way: compare with "
        "{base} before relying on them."
    )

    def slope_disclosure(self) -> str:
        """Return the fit notice when a constant ``zero_slope`` is held at ``slope_limit``."""
        return (
            f"SuperLSS {self._label} fit: zero_slope stopped at its limit, "
            f"{self.slope_limit:g}: the data ask for an extra-zero probability that jumps from "
            "almost 0 to almost 1 at one value of the mean. Predictions are usable, but "
            "zero_slope has no standard error. Compare the fit with "
            f"{type(self.base).__name__}() (a few rows at one end of the mean often cause this in "
            f"data without extra zeros) and with {_ZeroInflated(self.base, self.parametrisation)}."
        )

    def _theta(self, theta, n_observations=None) -> NDArray[np.float64]:
        """Validate natural parameters without nudging the unbounded level and slope."""
        return DeclaredScalarFamily._theta(self, theta, n_observations)

    def tied_chance(self, theta: NDArray) -> tuple[NDArray, NDArray]:
        """Return each row's extra-zero probability and its log-odds change per unit of ``zero_slope``."""
        slope_moves = -np.log(theta[:, 0])
        return np.exp(self._zero_jets(theta)[0][0][:, 0]), slope_moves

    def initialize(self, y: NDArray, plan) -> InitialParameterState:
        # Start from the untied family's values, with zero_slope at 0 and zero_level at its log-odds.
        theta = super().initialize(y, plan).theta
        level = np.log(theta[:, -1:]) - np.log1p(-theta[:, -1:])
        return InitialParameterState(np.hstack((theta[:, :-1], level, np.zeros_like(level))))

    def _zero_jets(self, theta: NDArray) -> tuple[Any, Any]:
        """Return ``zero_part`` jets on the logit scale from ``mean``, ``zero_level`` and ``zero_slope``."""
        return zero_part("logit", theta[:, -2] - theta[:, -1] * np.log(theta[:, 0]))

    def _parts(self, theta: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        values = self._theta(theta)
        log_zero, share = (jet[0][:, 0] for jet in self._zero_jets(values))
        return np.exp(log_zero), self._base_theta(values), np.exp(-share)


@dataclass(frozen=True)
class Hurdle(ZeroPredictor, _ZeroFamily):
    """Hurdle family pairing a zero probability with a law for positive outcomes.

    An observation is zero with probability ``zero``; positive observations follow ``base``
    (zero-truncated when ``base`` is a count family). Pass the base parameters and ``zero``
    as keywords to ``SuperLSS``, or call their helpers on this ``Hurdle`` instance.

    Parameters
    ----------
    base : GammaLS, GammaMixtureLSS, LogNormalLS, GeneralizedGammaLSS, GB2LSS, LogLogisticLSS, PoissonLS or NegativeBinomialLS
        Distribution for positive outcomes. Its predictor helpers are called on this
        ``Hurdle`` instance rather than on ``base``.
    parametrisation : {"mean", "base"}, optional
        Controls what the ``mean`` predictor models. ``"mean"`` models overall ``E[Y]``
        including zeros; this is the default for positive-amount bases that have a ``mean``
        parameter. ``"base"`` models the base law's own mean (for amounts, ``E[Y | Y > 0]``;
        for counts, the untruncated count mean) and decouples the fit into two separate
        models; this is the default for count bases and for bases without a ``mean``
        parameter. :meth:`SuperLSS.predict` returns overall ``E[Y]`` in both forms. For
        counts with ``parametrisation="mean"``, ``E[Y]`` must exceed ``P(Y > 0)`` on every
        row, which can prevent convergence when most positive counts are 1.

    See Also
    --------
    ZIP, ZINB, ZIT : Structural extra zeros alongside a base law's own zeros.
    """

    named_links: ClassVar = {("zero", "cloglog"): ZeroCloglogLink()}
    _BASES: ClassVar = (
        GammaLS,
        GammaMixtureLSS,
        LogNormalLS,
        GeneralizedGammaLSS,
        GB2LSS,
        LogLogisticLSS,
        *_COUNTS,
    )
    _ZERO = ParameterSpec(
        "zero",
        LogitLink(),
        "zero",
        _CHANCE,
        label="Chance of zero",
        description="Probability that the response is zero.",
        raising="neither",
    )
    _BASE_MEAN = (
        "Mean above zero",
        "Mean of the base distribution: expected response given a positive outcome.",
    )

    _NO_ZEROS = (
        "no response is zero in {where}, so zero went to zero and its standard errors are "
        "unreliable there. Merge any level with no zero responses, or remove terms from zero."
    )

    @property
    def vanishes_at_walls(self) -> tuple[int, ...]:  # ty: ignore[invalid-attribute-override] -- by base law
        return (0, -1) if 0 in self.run_to else (-1,)

    @property
    def start_law(self) -> _ZeroFamily | None:
        """Return this ``Hurdle`` wrapped around ``base.start_law`` in ``"base"`` form, else the parent's start law."""
        own = None if self._overall else getattr(self.base, "start_law", None)
        return super().start_law if own is None else replace(self, base=own)

    def starts_at(
        self, y: NDArray, plan, theta: NDArray, design: Callable[[int, NDArray], tuple | None]
    ) -> tuple[InitialParameterState, ...]:
        """Return candidate starting states from ``base.starts_at`` on positive rows, or ``()`` if unavailable."""
        if self._overall or not hasattr(self.base, "starts_at"):
            return ()
        above, k = np.flatnonzero(y > 0.0), self._law.k
        own = self._bound(y[above], plan.multiplier[above])
        starts = []
        for start in self.base.starts_at(
            y[above], own, theta[above, :k], lambda index, rows: design(index, above[rows])
        ):
            moved = np.array(theta)
            moved[:, 1:k] = start.theta[0, 1:]
            hints = start.coefficient_hints
            starts.append(InitialParameterState(moved, hints and (*hints, None)))
        return tuple(starts)

    def groups(self, theta: NDArray, y: NDArray | None = None) -> dict[str, NDArray[np.float64]]:
        """Return ``GammaMixtureLSS.groups`` for the positive-response distribution given this ``Hurdle``'s ``theta``.

        When ``y`` is supplied, ``"high_chance"`` is ``NaN`` on rows with ``y == 0``.
        """
        return self.base.groups(self._base_theta(self._theta(theta)), y)

    def __post_init__(self) -> None:
        if type(self.base) not in (*self._BASES, _MeanAlone):
            taken = ", ".join(f"{kind.__name__}()" for kind in self._BASES)
            message = f"Hurdle requires one of {taken}, not {self.base!r}."
            if type(self.base) is TweedieLSS:
                message += " TweedieLSS() already has a point mass at zero; use ZIT() instead."
            if type(self.base) is BetaLSS:
                message += (
                    " BetaLSS has its own point mass at zero; use BetaLSS(zeros=True) instead."
                )
            raise TypeError(message)
        if self.parametrisation == "mean" and self.base.parameters[0].name != "mean":
            raise ValueError(
                f"{self.base!r} has no mean parameter, so Hurdle cannot use parametrisation='mean'; "
                "omit parametrisation or pass 'base'."
            )
        super().__post_init__()


def _inflated(base, tied: bool, parametrisation: Literal["mean", "base"]) -> _ZeroInflated:
    if not isinstance(tied, bool):
        raise TypeError("tied must be bool")
    return (_TiedZeroInflated if tied else _ZeroInflated)(base, parametrisation)


def ZIP(*, tied: bool = False, parametrisation: Literal["mean", "base"] = "mean") -> _ZeroInflated:
    """Return a zero-inflated Poisson family for ``SuperLSS``.

    Each observation is a structural zero with probability ``extra_zero``;
    otherwise it follows ``PoissonLS()``, which already puts mass at zero.
    Total ``P(Y = 0)`` is ``extra_zero + (1 - extra_zero) * P_base(Y = 0)``.
    Pass ``mean=[...]`` and, when ``tied=False``, ``extra_zero=[...]`` to
    ``SuperLSS``; any parameter left out is estimated as a constant across
    all rows.

    Parameters
    ----------
    tied : bool, default=False
        Tie the extra-zero log-odds to each row's mean ``m`` (including its
        offset) by ``logit(p) = zero_level - zero_slope * log(m)`` instead of
        fitting an ``extra_zero`` predictor. A positive ``zero_slope`` gives
        rows with a higher mean fewer extra zeros, though its sign is
        unconstrained. Both ``zero_level`` and ``zero_slope`` default to one
        scalar across all rows; pass ``zero_level=[...]`` or
        ``zero_slope=[...]`` to ``SuperLSS`` to add terms to either.
    parametrisation : {"mean", "base"}, default="mean"
        What ``mean`` (and ``m`` in the tie) models. ``"mean"`` (marginalised
        form) models overall ``E[Y]`` including extra zeros, so relativities
        and rating tables read as in other families. ``"base"`` models the
        Poisson component's own mean, matching standard software and, when
        ``tied=True``, COZIGAM (Liu and Chan 2010,
        doi:10.18637/jss.v035.i11) and, with ``zero_level`` at zero,
        ``ZIP(tau)`` (Lambert 1992, doi:10.2307/1269547; So 2024,
        arXiv:2307.07771); :meth:`SuperLSS.predict` still returns overall
        ``E[Y]``.

    See Also
    --------
    ZINB : Zero-inflated negative binomial family.
    ZIT : Zero-inflated Tweedie family.
    Hurdle : Separate zero probability paired with a positive-outcome or truncated-count law.
    """
    return _inflated(PoissonLS(), tied, parametrisation)


def ZINB(*, tied: bool = False, parametrisation: Literal["mean", "base"] = "mean") -> _ZeroInflated:
    """Return a zero-inflated negative binomial family for ``SuperLSS``.

    Like :func:`ZIP`, over ``NegativeBinomialLS()`` with parameters ``mean``,
    ``theta`` and ``extra_zero`` (or ``zero_level`` and ``zero_slope`` when
    ``tied=True``).

    Parameters
    ----------
    tied : bool, default=False
        Tie the extra-zero log-odds to ``mean`` instead of fitting an
        ``extra_zero`` predictor; see :func:`ZIP`.
    parametrisation : {"mean", "base"}, default="mean"
        Whether ``mean`` models overall ``E[Y]`` or the base family's mean;
        see :func:`ZIP`.

    See Also
    --------
    ZIP : Zero-inflated Poisson family.
    ZIT : Zero-inflated Tweedie family.
    Hurdle : Separate zero probability paired with a positive-outcome or truncated-count law.
    """
    return _inflated(NegativeBinomialLS(), tied, parametrisation)


def ZIT(
    *,
    tied: bool = False,
    parametrisation: Literal["mean", "base"] = "mean",
    power_lower: float = 1.05,
    power_upper: float = 1.95,
) -> _ZeroInflated:
    """Return a zero-inflated Tweedie family for ``SuperLSS``.

    Like :func:`ZIP`, over ``TweedieLSS(power_lower, power_upper)`` with
    parameters ``mean``, ``dispersion``, ``power`` and ``extra_zero`` (or
    ``zero_level`` and ``zero_slope`` when ``tied=True``). The base helpers
    are ``mu``, ``phi`` and ``p``.

    Parameters
    ----------
    tied : bool, default=False
        Tie the extra-zero log-odds to ``mean`` instead of fitting an
        ``extra_zero`` predictor; see :func:`ZIP`.
    parametrisation : {"mean", "base"}, default="mean"
        Whether ``mean`` models overall ``E[Y]`` or the base family's mean;
        see :func:`ZIP`.
    power_lower : float, default=1.05
        Lower bound on fitted power; see :class:`TweedieLSS`.
    power_upper : float, default=1.95
        Upper bound on fitted power; see :class:`TweedieLSS`.

    See Also
    --------
    ZIP : Zero-inflated Poisson family.
    ZINB : Zero-inflated negative binomial family.
    Hurdle : Separate zero probability paired with a positive-outcome or truncated-count law.
    """
    return _inflated(TweedieLSS(power_lower, power_upper), tied, parametrisation)


for _kind in (_ZeroInflated, _TiedZeroInflated, Hurdle):
    _register_likelihood_reuse_contract(
        _kind,
        DeclaredScalarPlan,
        prepared_array_fields=("exact_response", "parameter_independent_carrier"),
        link_types=(
            LogitLink,
            BoundedLogitLink,
            ZeroCloglogLink,
            LowerBoundedLogLink,
            BoundedPowerLink,
        ),
    )
