"""Family metadata and natural-parameter likelihood contracts."""

from __future__ import annotations

import copy
import keyword
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from superglm._row_arrays import row_array
from superglm.distributional.observation import ResponseBounds, resolve_response_bounds
from superglm.distributional.response import response_spec
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import Link

CurvatureKind = Literal["observed", "fisher", "hybrid"]
SpreadDirection = Literal["widens", "narrows", "neither"]


ObservationKind = Literal["complete", "censored_truncated"]


@dataclass(frozen=True)
class ObservationContract:
    """Versioned shape of one family observation.

    ``"complete"`` rows contribute their density.  ``"censored_truncated"``
    carries per-row :class:`ResponseBounds`; a family that has not
    implemented them refuses the contract at ``bind_likelihood``.
    """

    kind: ObservationKind
    schema_version: int
    bounds: ResponseBounds | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("complete", "censored_truncated") or self.schema_version != 1:
            raise UnsupportedLikelihoodContractError(
                "only complete or censored/truncated observations under schema version 1 "
                "are supported"
            )
        if (self.kind == "complete") != (self.bounds is None):
            raise UnsupportedLikelihoodContractError(
                "censored/truncated observations carry response bounds; complete ones do not"
            )
        if self.bounds is not None and not isinstance(self.bounds, ResponseBounds):
            raise UnsupportedLikelihoodContractError("observation bounds must be ResponseBounds")

    @property
    def is_complete(self) -> bool:
        return self.bounds is None

    def take(self, indices: NDArray[np.integer]) -> ObservationContract:
        """The contract of the selected rows."""
        if self.bounds is None:
            return self
        return ObservationContract(self.kind, self.schema_version, self.bounds.take(indices))


COMPLETE_OBSERVATION = ObservationContract(kind="complete", schema_version=1)


def bounded_observation(bounds: ResponseBounds | None) -> ObservationContract:
    """The contract for resolved bounds; complete when there are none."""
    if bounds is None:
        return COMPLETE_OBSERVATION
    return ObservationContract(kind="censored_truncated", schema_version=1, bounds=bounds)


def observed_rows(family, response: NDArray, arrays, positions: NDArray) -> ObservationContract:
    """Resolve the observation contract for rows at ``positions``, refusing unsupported bounds.

    ``arrays`` comes from :func:`unvalidated_bound_arrays` over the full input
    table, while ``response`` holds only the rows at ``positions``. Vector
    families refuse any non-``None`` ``arrays``; scalar families without
    truncation/censoring support accept open, uncensored entries as
    ``COMPLETE_OBSERVATION`` and refuse any remaining bounds.
    """
    if arrays is not None and response_spec(family).shape:
        raise UnsupportedLikelihoodContractError(
            "scalar truncation and censoring bounds do not apply to vector responses"
        )
    kept = None if arrays is None else tuple(each[positions] for each in arrays)
    bounds = resolve_response_bounds(response, kept, positions)
    reads_bounds = getattr(getattr(family, "capabilities", None), "censored_response", False)
    if bounds is not None and not reads_bounds:
        raise UnsupportedLikelihoodContractError(
            f"{family_label(family)} does not fit truncated or censored rows. "
            "Every built-in scalar family except BetaLSS, GammaMixtureLSS, PoissonLS, ZIP, ZINB, "
            "ZIT and Hurdle supports these observations; use a compatible family or drop "
            "truncation= and censored= to read every row as complete"
        )
    return bounded_observation(bounds)


def plan_observation(plan: object) -> ObservationContract:
    """A plan's observation contract; complete for a plan that declares none."""
    observation = getattr(plan, "observation", COMPLETE_OBSERVATION)
    return observation if isinstance(observation, ObservationContract) else COMPLETE_OBSERVATION


def complete_row_plan(plan: FamilyLikelihoodPlan) -> FamilyLikelihoodPlan:
    """Return ``plan`` with its truncation and censoring bounds cleared.

    It keeps the same likelihood weights without rebinding the response, so use
    it only for complete-row expected information, not for evaluating a
    likelihood on censored or truncated rows.
    """
    if plan_observation(plan).is_complete:
        return plan
    return replace(plan, observation=COMPLETE_OBSERVATION)  # type: ignore[type-var]


@runtime_checkable
class FamilyLikelihoodPlan(Protocol):
    """Family-bound likelihood law and immutable positional weights."""

    @property
    def weights(self) -> ResolvedLikelihoodWeights: ...

    @property
    def plan_identifier(self) -> str: ...

    def take(self, indices: NDArray[np.integer]) -> FamilyLikelihoodPlan: ...


@runtime_checkable
class ChunkPreparedLikelihoodFamily(Protocol):
    """Optional binding whose root prepares owned likelihood children on demand."""

    def bind_chunked_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> FamilyLikelihoodPlan: ...


@dataclass(frozen=True)
class _LikelihoodReuseContract:
    """Adapter-declared numerical inputs eligible for fixed-point certification."""

    plan_type: type
    prepared_array_fields: tuple[str, ...]
    link_types: tuple[type, ...]
    # (prepared field, storage-mode field, audited derivation identifier).
    derived_prepared_fields: tuple[tuple[str, str, str], ...] = ()


_LIKELIHOOD_REUSE_CONTRACTS: dict[type, _LikelihoodReuseContract] = {}


def _register_likelihood_reuse_contract(
    family_type: type,
    plan_type: type,
    *,
    prepared_array_fields: tuple[str, ...],
    link_types: tuple[type, ...] = (),
    derived_prepared_fields: tuple[tuple[str, str, str], ...] = (),
) -> None:
    """Register an audited adapter after its exact family/plan types exist.

    Contracts do not import adapters. Registration follows the existing
    adapter-to-contract edge, including when an adapter is imported directly.
    Subclasses receive no inherited eligibility.
    """
    contract = _LikelihoodReuseContract(
        plan_type,
        tuple(prepared_array_fields),
        tuple(link_types),
        tuple(derived_prepared_fields),
    )
    previous = _LIKELIHOOD_REUSE_CONTRACTS.get(family_type)
    if previous is not None and previous != contract:
        raise ValueError("a family already has a different likelihood reuse contract")
    _LIKELIHOOD_REUSE_CONTRACTS[family_type] = contract


def _likelihood_reuse_contract(family: object) -> _LikelihoodReuseContract | None:
    return _LIKELIHOOD_REUSE_CONTRACTS.get(type(family))


def _prepared_field_modes(
    plan: FamilyLikelihoodPlan, contract: _LikelihoodReuseContract
) -> tuple[tuple[str, str], ...] | None:
    """Refuse absent prepared arrays unless their exact derivation is declared."""
    derived = {
        name: (mode_field, identifier)
        for name, mode_field, identifier in contract.derived_prepared_fields
    }
    modes = []
    for name in contract.prepared_array_fields:
        value = getattr(plan, name, None)
        declaration = derived.get(name)
        if declaration is not None:
            mode_field, identifier = declaration
            mode = getattr(plan, mode_field, None)
            if type(mode) is not str:
                return None
            if value is None and mode == identifier:
                modes.append((name, identifier))
                continue
            if mode != "stored":
                return None
        if type(value) is not np.ndarray:
            return None
        modes.append((name, "stored"))
    return tuple(modes)


@runtime_checkable
class LikelihoodPlanValidatingFamily(Protocol):
    """Optional one-shot validation for a family-owned likelihood plan.

    The returned canonical response must be an exact-shape, finite, family-owned
    read-only float64 array, as required by the chunk dispatcher.
    """

    def validate_likelihood_plan(
        self,
        y: NDArray,
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]: ...


def _readonly_float_array(value: NDArray, *, name: str) -> NDArray[np.float64]:
    """``value`` itself where it is a read-only array that owns its memory, else a copy."""
    held = type(value) is np.ndarray and value.flags.owndata and not value.flags.writeable
    array = np.array(value, dtype=np.float64, copy=None if held else True)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class ParameterSupport:
    """Open or closed scalar bounds for one natural parameter."""

    lower: float | None = None
    upper: float | None = None
    lower_inclusive: bool = False
    upper_inclusive: bool = False

    def __post_init__(self) -> None:
        for name in ("lower_inclusive", "upper_inclusive"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        for name in ("lower", "upper"):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite when specified")
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            raise ValueError("lower must be strictly less than upper")

    def contains(self, values: NDArray) -> NDArray[np.bool_]:
        """Return the elementwise finite-support mask."""
        array = np.asarray(values)
        valid = np.isfinite(array)
        if self.lower is not None:
            lower_ok = array >= self.lower if self.lower_inclusive else array > self.lower
            valid &= lower_ok
        if self.upper is not None:
            upper_ok = array <= self.upper if self.upper_inclusive else array < self.upper
            valid &= upper_ok
        return valid

    def inside(self, values: NDArray) -> NDArray[np.float64]:
        """Return ``values`` with entries on a non-zero open support bound moved one float inside.

        An inverse link approaching a non-zero open bound — such as ``floor + exp(eta)``
        at a large negative predictor, or a bounded link at a non-zero wall — can round
        onto the bound itself even though the value there is usable. An open bound at
        zero stays put: hitting zero is float64 underflow, not rounding onto a non-zero
        parameter bound.
        """
        for bound, towards, open_ in (
            (self.lower, np.inf, not self.lower_inclusive),
            (self.upper, -np.inf, not self.upper_inclusive),
        ):
            if bound and open_ and np.any(on := values == bound):
                values = np.where(on, np.nextafter(bound, towards), values)
        return values


# The sentence every family with a mean parameter declares for it.
_MEAN_DESCRIPTION = "The mean: the expected value of the response."


@dataclass(frozen=True)
class ParameterSpec:
    """Ordered metadata for one family-defined natural parameter.

    ``label`` is the name a user reads, ``description`` one sentence saying what the
    parameter is, and ``quantity`` what the link acts on when that is not the label
    (the log-normal's scale reads "CV" and its link acts on σ). Each is ``None`` or
    non-empty text; a model pickled before they existed loads with the defaults.

    ``raising`` is what raising the parameter, the family's other parameters held,
    does to the spread of the response: ``"widens"``, ``"narrows"``, or ``"neither"``
    where it has no single direction (it moves skew or a tail, or its effect on the
    width turns with the other parameters). ``None`` states nothing, which the
    average parameter needs; a reading guide then names no direction.
    """

    name: str
    default_link: str | Link
    role: str
    support: ParameterSupport
    curvature: CurvatureKind = "observed"
    label: str | None = None
    description: str | None = None
    quantity: str | None = None
    raising: SpreadDirection | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.isidentifier()
            or keyword.iskeyword(self.name)
        ):
            raise ValueError("parameter name must be a non-keyword identifier")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("parameter role must be a non-empty string")
        if not isinstance(self.support, ParameterSupport):
            raise TypeError("support must be a ParameterSupport")
        if self.curvature not in ("observed", "fisher", "hybrid"):
            raise ValueError(f"invalid curvature declaration: {self.curvature!r}")
        for field in ("label", "description", "quantity"):
            text = getattr(self, field)
            if text is not None and (not isinstance(text, str) or not text.strip()):
                raise ValueError(f"parameter {field} must be None or a non-empty string")
        if self.raising not in (None, "widens", "narrows", "neither"):
            raise ValueError(
                f"parameter raising must be None, 'widens', 'narrows' or 'neither', "
                f"not {self.raising!r}"
            )
        if isinstance(self.default_link, str):
            if not self.default_link.strip():
                raise ValueError("default_link string must not be empty")
        elif not isinstance(self.default_link, Link):
            raise TypeError("default_link must be a link name or Link")


@dataclass(frozen=True)
class FamilyCapabilities:
    """Operations and derivative orders implemented by a family.

    ``censored_response`` declares that the family binds the
    ``"censored_truncated"`` observation contract: truncated and censored rows.
    ``continuous_curvature`` declares that the log density's curvature in the
    natural parameters is continuous. Newton steps in log smoothing parameters
    assume this (Wood, Pya and Säfken 2016, section 3): only families with
    continuous curvature profile unpenalised boundary-prone parameters outside
    the Laplace determinant, measure plain-EFS stop slopes, retry an
    exact-Hessian ``objective_rejected`` finish from its start, and receive the
    ``outer="efs+newton"`` recommendation in the corrected-covariance warning.
    Families without it receive the curvature-jump warning when a search with a
    finish stops on ``objective_rejected``.
    """

    max_derivative_order: int
    expected_information: bool
    cdf: bool
    quantile: bool
    random: bool
    response_mean: bool
    censored_response: bool = False
    continuous_curvature: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_derivative_order, bool)
            or not isinstance(self.max_derivative_order, int)
            or self.max_derivative_order < 0
        ):
            raise ValueError("max_derivative_order must be a non-negative integer")
        for name in (
            "expected_information",
            "cdf",
            "quantile",
            "random",
            "response_mean",
            "censored_response",
            "continuous_curvature",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


@dataclass(frozen=True)
class InitialParameterState:
    """Owned, finite natural-parameter initialization for all rows."""

    theta: NDArray
    coefficient_hints: tuple[NDArray | None, ...] | None = None

    def __post_init__(self) -> None:
        source = np.asarray(self.theta, dtype=np.float64)
        if source.ndim != 2:
            raise ValueError("theta must be two-dimensional")
        if not np.all(np.isfinite(source)):
            raise ValueError("theta must contain only finite values")
        theta = row_array(*source.shape)
        theta[:] = source
        theta.setflags(write=False)
        if theta.shape[1] < 1:
            raise ValueError("theta must contain at least one parameter")
        object.__setattr__(self, "theta", theta)

        if self.coefficient_hints is not None:
            hints: list[NDArray | None] = []
            for index, hint in enumerate(self.coefficient_hints):
                if hint is None:
                    hints.append(None)
                    continue
                owned = _readonly_float_array(hint, name=f"coefficient_hints[{index}]")
                if owned.ndim != 1:
                    raise ValueError("each coefficient hint must be one-dimensional")
                hints.append(owned)
            object.__setattr__(self, "coefficient_hints", tuple(hints))

    def validate_shape(self, *, n_observations: int, k_parameters: int) -> None:
        """Require the initialization to match the current chunk contract."""
        expected = (n_observations, k_parameters)
        if self.theta.shape != expected:
            raise ValueError(f"theta shape {self.theta.shape} does not match {expected}")
        if self.coefficient_hints is not None and len(self.coefficient_hints) != k_parameters:
            raise ValueError("coefficient_hints must have one entry per parameter")


@dataclass(frozen=True)
class NaturalLikelihoodEvaluation:
    """Weighted likelihood derivatives with a raw signed Hessian.

    ``hessian_packed`` is exactly the raw signed Hessian of the weighted
    per-observation log likelihood in canonical upper-triangular order.  It is
    neither negated curvature nor Fisher information. Absent score and Hessian
    arrays represent exact derivative orders zero and one, respectively.
    """

    optimizing_log_likelihood: NDArray
    parameter_independent_carrier: NDArray
    score: NDArray | None
    hessian_packed: NDArray | None
    valid: NDArray | None = None

    def __post_init__(self) -> None:
        optimizing = _readonly_float_array(
            self.optimizing_log_likelihood,
            name="optimizing_log_likelihood",
        )
        carrier = _readonly_float_array(
            self.parameter_independent_carrier,
            name="parameter_independent_carrier",
        )
        if optimizing.ndim != 1:
            raise ValueError("optimizing_log_likelihood must be one-dimensional")
        if carrier.ndim != 1:
            raise ValueError("parameter_independent_carrier must be one-dimensional")
        n_observations = len(optimizing)
        if len(carrier) != n_observations:
            raise ValueError("likelihood arrays must have the same row count")

        score = None
        if self.score is not None:
            score = _readonly_float_array(self.score, name="score")
            if score.ndim != 2:
                raise ValueError("score must be two-dimensional")
            if score.shape[1] < 1:
                raise ValueError("score must contain at least one parameter")
            if score.shape[0] != n_observations:
                raise ValueError("likelihood derivative arrays must have the same row count")

        hessian = None
        if self.hessian_packed is not None:
            if score is None:
                raise ValueError("hessian_packed requires a score")
            hessian = _readonly_float_array(self.hessian_packed, name="hessian_packed")
            if hessian.ndim != 2:
                raise ValueError("hessian_packed must be two-dimensional")
            expected_channels = score.shape[1] * (score.shape[1] + 1) // 2
            if hessian.shape[0] != n_observations:
                raise ValueError("likelihood derivative arrays must have the same row count")
            if hessian.shape[1] != expected_channels:
                raise ValueError(
                    f"hessian_packed has {hessian.shape[1]} packed channels; "
                    f"expected {expected_channels}"
                )

        valid = self.valid
        if valid is not None:
            valid_array = np.asarray(valid)
            if valid_array.dtype != np.bool_:
                raise TypeError("valid must be a boolean array")
            if valid_array.shape != (n_observations,):
                raise ValueError("valid must have shape (n_observations,)")
            valid_array = np.array(valid_array, dtype=bool, copy=True)
            valid_array.setflags(write=False)
            valid = valid_array

        object.__setattr__(self, "optimizing_log_likelihood", optimizing)
        object.__setattr__(self, "parameter_independent_carrier", carrier)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "hessian_packed", hessian)
        object.__setattr__(self, "valid", valid)

    @property
    def derivative_order(self) -> int:
        """Highest natural derivative represented by this result."""

        if self.score is None:
            return 0
        if self.hessian_packed is None:
            return 1
        return 2

    @property
    def reported_log_likelihood(self) -> NDArray[np.float64]:
        """Normalized row likelihood, including its fixed carrier."""

        return _readonly_float_array(
            self.optimizing_log_likelihood + self.parameter_independent_carrier,
            name="reported_log_likelihood",
        )

    def log_likelihood_delta(self, reference: NaturalLikelihoodEvaluation) -> float:
        """Sum rowwise optimizing differences without subtracting large totals."""

        if not isinstance(reference, NaturalLikelihoodEvaluation):
            raise TypeError("reference must be a NaturalLikelihoodEvaluation")
        if reference.optimizing_log_likelihood.shape != self.optimizing_log_likelihood.shape:
            raise ValueError("likelihood deltas require matching row shapes")
        delta = np.sum(
            self.optimizing_log_likelihood - reference.optimizing_log_likelihood,
            dtype=np.float64,
        )
        if not np.isfinite(delta):
            raise ValueError("optimizing likelihood delta must be finite")
        return float(delta)


@runtime_checkable
class DistributionalFamily(Protocol):
    """Array-oriented family boundary for a regular multi-parameter likelihood."""

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]: ...

    def bind_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> FamilyLikelihoodPlan: ...

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState: ...

    def evaluate_natural(
        self,
        y: NDArray,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
        *,
        derivative_order: int = 2,
    ) -> NaturalLikelihoodEvaluation:
        """Evaluate one likelihood target; derivative order only controls work.

        At fixed rows, parameters and plan, order zero must return the same
        optimizing value and carrier as order two wherever the latter is valid.
        A value-only screen must not refuse a point that has valid derivatives.
        """
        ...


@runtime_checkable
class ConfigurableDistributionalFamily(Protocol):
    """Optional complete-fit configuration metadata."""

    def to_config(self) -> Mapping[str, object]: ...


@runtime_checkable
class VectorDefaultPredictionFamily(Protocol):
    """Optional ordered labels for a row-first vector default prediction."""

    @property
    def default_prediction_columns(self) -> tuple[str, ...]: ...


@runtime_checkable
class ClassFamily(Protocol):
    """Protocol for nominal class families whose ``default_prediction`` returns class probabilities.

    Implementations expose ``classes`` in column order, ``logit_gradients`` for delta-method
    probability intervals, and ``quantile`` / ``labels`` for posterior predictive class draws.
    """

    classes: tuple[Hashable, ...]

    def logit_gradients(self, theta: NDArray, never: NDArray) -> tuple[NDArray, NDArray]: ...

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray: ...

    def labels(self, codes: NDArray) -> NDArray: ...


@runtime_checkable
class DefaultPredictionFamily(Protocol):
    """Optional default response prediction from natural parameters.

    A family can declare ``default_prediction_parameters``, a tuple of natural
    parameter names used to compute its default prediction. Separation
    warnings for ``predict()`` then check only those predictors. Without the
    declaration, they check all predictors.

    A family whose default prediction is one natural parameter, unchanged, can
    name it in ``mean_parameter`` (``None`` where it is not); ``posterior_bounds``
    then draws that parameter alone. It counts only where it is declared at least
    as far down the class hierarchy as ``default_prediction``.
    """

    @property
    def default_prediction_name(self) -> str: ...

    def default_prediction(self, theta: NDArray) -> NDArray: ...


@runtime_checkable
class MedianPredictionFamily(Protocol):
    """Optional protocol for families whose ``predict()`` returns a median because the mean may not exist.

    Implement this instead of :class:`DefaultPredictionFamily` so callers that require a predicted
    mean refuse via :func:`no_mean`.
    """

    def predicted_median(self, theta: NDArray) -> NDArray: ...


def no_mean(family: object) -> str:
    """Return the refusal clause following a family's name when it defines no predicted mean."""
    if isinstance(family, MedianPredictionFamily):
        return "predicts a median, not a mean"
    return "names no default prediction"


@runtime_checkable
class DistributionFunctionFamily(Protocol):
    """Optional row-wise distribution function and quantile from natural parameters.

    ``theta`` is the ``(n, k)`` natural-parameter matrix; ``y`` and ``p``
    broadcast to ``n``.  ``p`` is strictly inside ``(0, 1)``.
    """

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray: ...

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray: ...


@runtime_checkable
class PriorWeightedDistributionFunctionFamily(Protocol):
    """Optional row law under non-unit prior weights.

    A prior weight is part of the row's own distribution -- it scales the
    Gaussian variance as ``sigma^2 / w``, the gamma shape and scale, the
    Tweedie rate and its compound scale -- so the probability-integral
    transform of a prior-weighted row is not the unit-weight one.  ``weights``
    is the positive prior weight of each row and broadcasts to ``n``; a family
    that cannot represent the weighted law simply does not implement this
    protocol, and the caller refuses rather than silently reading the
    unit-weight distribution function.
    """

    def cdf_prior_weighted(self, y: NDArray, theta: NDArray, weights: NDArray) -> NDArray: ...

    def quantile_prior_weighted(self, p: NDArray, theta: NDArray, weights: NDArray) -> NDArray: ...


@runtime_checkable
class SurvivalFunctionFamily(Protocol):
    """Optional row-wise survival probability ``P(Y > y)`` from natural parameters.

    Evaluates the upper tail directly instead of ``1 - cdf(y, theta)``, avoiding
    cancellation far in the tail. ``y`` broadcasts to ``n``; ``weights`` carries non-unit
    prior weights as in :class:`PriorWeightedDistributionFunctionFamily`. Implement this
    when ``log_window_probability`` is too costly to call across an entire dataset;
    ``evaluation._tail.row_chance_above`` checks it before ``1 - cdf`` and the window fallback.
    """

    def survival(self, y: NDArray, theta: NDArray, weights: NDArray | None = None) -> NDArray: ...


@runtime_checkable
class ExpectedShortfallFamily(Protocol):
    """Optional row-wise upper conditional tail mean from natural parameters.

    ``expected_shortfall(p, theta)`` is ``E[Y | Y > q_p]`` for each row and
    ``p`` is strictly inside ``(0, 1)``.  This is independent of
    :class:`DistributionFunctionFamily`: endpoint-singular quantile quadrature
    is not a certified implementation of a family's tail mean.
    """

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray: ...


@runtime_checkable
class MeanExcessFamily(Protocol):
    """Optional row-wise mean excess ``E[Y - v | Y > v]`` from natural parameters.

    ``mean_excess(v, theta)`` returns the expected amount by which a row's
    response exceeds ``v``, given that it exceeds ``v``. ``v`` is a finite scalar
    or one finite amount per row (broadcast to ``theta``); missing or infinite
    amounts are refused with ``ValueError``. At or below the lower end of the
    response support, survival is one and the result is ``E[Y] - v``. Where a
    row's mean is infinite (such as ``LomaxLSS`` or ``LogLogisticLSS`` with
    shape at most one, or location-form ``GeneralizedGammaLSS`` without a finite
    mean), the result is ``inf``.

    A family that implements this protocol also declares ``response_support``,
    the response's :class:`ParameterSupport`. Implementations evaluate the mean
    excess directly from tail-safe forms rather than ``expected_shortfall(F(v))
    - v``, which loses accuracy once ``F(v)`` rounds to one.
    """

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray: ...


@runtime_checkable
class PriorWeightedExpectedShortfallFamily(Protocol):
    """Optional upper conditional tail mean under non-unit prior weights.

    A prior weight changes the row law for reproductive families, so the
    weighted tail mean is a separate structural capability.  Callers refuse
    when this method is absent rather than substituting the unit-weight law.
    """

    def expected_shortfall_prior_weighted(
        self,
        p: NDArray,
        theta: NDArray,
        weights: NDArray,
    ) -> NDArray: ...


@runtime_checkable
class VarianceFamily(Protocol):
    """Optional closed-form predictive variance of one row from its parameters.

    A family that knows ``Var(Y | theta)`` in closed form spares every caller
    that needs a second moment -- an actual-versus-expected standard error, a
    sharpness table -- the cost and the Monte-Carlo error of simulating one.
    The method is the law at unit prior weight; the weighted law is the
    business of :class:`PriorWeightedVarianceFamily`.
    """

    def variance(self, theta: NDArray) -> NDArray: ...


@runtime_checkable
class CoefficientOfVariationFamily(Protocol):
    """Optional direct evaluation of a finite CV at unit prior weight.

    The ratio of standard deviation to mean may fit in float64 even when the
    variance overflows. A family providing this method has a finite CV for
    every valid row, so an infinite result means the ratio itself overflowed.
    """

    def coefficient_of_variation(self, theta: NDArray) -> NDArray: ...


@runtime_checkable
class PriorWeightedVarianceFamily(Protocol):
    """Optional closed-form predictive variance under non-unit prior weights.

    A prior weight is part of the row's own law, so a row at a fifth of a
    year's exposure does not have the variance of a full year's.  For the
    reproductive families the weight divides it -- ``sigma^2 / w`` for the
    Gaussian, ``phi mu^p / w`` for the Tweedie -- but that is a property of the
    family and not a rule a caller may apply on its own, which is why this is
    a separate protocol from :class:`VarianceFamily`: a family that knows the
    unit-weight variance and has no weighted law implements only the first.
    """

    def variance_prior_weighted(self, theta: NDArray, weights: NDArray) -> NDArray: ...


@runtime_checkable
class AtomFamily(Protocol):
    """A family with point masses: the CDF's left limit at ``y`` for randomised PIT.

    ``weights`` carries the positive prior weights when the caller is working
    under a non-unit prior-weight contract and is ``None`` otherwise; an
    implementation whose atoms do not move with the prior weight accepts the
    keyword and ignores it.
    """

    def cdf_left_limit(
        self,
        y: NDArray,
        theta: NDArray,
        weights: NDArray | None = None,
    ) -> NDArray: ...


def point_masses(family: object) -> tuple[float, ...]:
    """Return the response values at which ``family`` places a point mass.

    Reads ``family.point_masses`` when declared on an :class:`AtomFamily` (empty when
    no mass is active), defaulting to ``(0.0,)`` for any other :class:`AtomFamily`
    and ``()`` otherwise.
    """
    if not isinstance(family, AtomFamily):
        return ()
    return getattr(family, "point_masses", (0.0,))


@runtime_checkable
class FitFailureDiagnosingFamily(Protocol):
    """Optional diagnosis of a complete-response fit's failure or curvature fallback.

    An unconverged fit or a fit whose terminal curvature fell back finishes
    and warns; a returned exception's text is appended to ``result_.warnings``,
    never raised. This hook receives no observation law, so it is called only
    for complete observations. Censoring limits must not be read as exact data.
    """

    def diagnose_repeated_curvature_failure(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
    ) -> Exception | None: ...


@runtime_checkable
class LimitRowDisclosingFamily(Protocol):
    """Optional family disclosure of rows at a parameter's limit.

    A family whose kernel treats some rows as at a parameter's limit (where the
    parameter has no expected information) counts them, and says so when the
    fit's own terminal rank decision then leaves one of that parameter's
    coefficients not estimable. The fit does not ask whether the limit rows
    cause that null direction: a block singular by construction (nested
    factors, or a level term beside its own factor smooth) is disclosed
    whenever any row is at the limit. The text is appended to ``result_.warnings``,
    never raised; a hook that raises is dropped.
    """

    def limit_row_count(self, theta: NDArray, plan: FamilyLikelihoodPlan) -> tuple[int, int]:
        """Return the parameter's index and the number of rows at its limit."""
        ...

    def limit_row_disclosure(
        self,
        n_limit: int,
        n_rows: int,
        constant_offered: bool,
        offset_varies: bool,
    ) -> str:
        """Return the warning for ``n_limit`` of ``n_rows`` rows at the limit.

        ``constant_offered`` is true when a constant parameter (the same
        predictor without terms) is offered as a remedy: the predictor has terms
        to drop and, with an intercept, the retained curvature identifies it;
        without one, some row is off the limit. The second is unchecked, since
        the fit holds no curvature for a constant it never estimated, and rows
        the offset pins (a factor's base level) are never at the limit.
        ``offset_varies`` is true when the parameter's offset differs across
        the rows.
        """
        ...


@runtime_checkable
class WallDisclosingFamily(Protocol):
    """Optional family disclosure of a parameter fitted at a wall of its bounded link.

    A bounded link keeps the parameter strictly inside its walls, so data that
    put the estimate at or beyond a wall drive its predictor without limit and
    the fit stops wherever its tolerance does. The family names the parameter
    and its walls (``walls``); the fit decides which rows it pressed there, and
    the family says what that does to its functionals (``wall_disclosure``).
    The text is appended to ``result_.warnings``, never raised; a hook that
    raises is dropped.

    Where the bounded quantity is determined by two consecutive predictors (as
    in ``ZIP(tied=True)``), ``walls`` returns the index of the first, the
    second follows immediately after it, and ``tied_chance(theta)`` returns each
    row's bounded probability together with the amount a unit increase in the
    second predictor adds to its log-odds.
    """

    def walls(self) -> tuple[int, float, float]:
        """Return the bounded parameter's index and its lower and upper walls."""
        ...

    def wall_disclosure(
        self,
        pressed: tuple[int, int],
        clipped: tuple[int, int],
        n_rows: int,
        *,
        unresolved: bool = False,
    ) -> str | None:
        """Return the warning for ``n_rows`` rows, or ``None`` when there is nothing to say.

        ``pressed`` counts the rows at the (lower, upper) wall that the data press
        against it, and ``clipped`` the rows the link clipped to its last float
        inside it, where no fit can resolve how close they are. ``unresolved``
        says the fit lost the bounded parameter's curvature at clipped rows,
        along a direction its rank decision dropped or under a step that still
        presses them. A hook that also takes ``settled`` is passed
        ``settled=False`` when the coefficient fit stopped before converging,
        where an outward step does not establish that the optimum lies at a wall.
        A hook that takes ``lost`` receives ``(lower, upper)`` counts of the
        clipped rows lying on a direction the fit lost; ``pressed`` and ``lost``
        are disjoint, so their sum counts every row at that wall.
        """
        ...


@runtime_checkable
class ExpectedInformationFamily(Protocol):
    """Optional family capability for natural-scale Fisher information."""

    def expected_information_natural(
        self,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
    ) -> NDArray: ...


@runtime_checkable
class ResponseWindowFamily(Protocol):
    """Optional tail-safe ``log P(lower < Y <= upper)`` under each row's law.

    ``lower`` may be ``-inf`` and ``upper`` ``+inf``; a row with both is the
    whole support and returns zero.  ``weights`` are non-unit prior weights,
    as in ``cdf_prior_weighted``.  A family that binds censored or truncated
    rows supplies it, so their probabilities never come from a difference of
    distribution-function values that round to one.
    """

    def log_window_probability(
        self,
        lower: NDArray,
        upper: NDArray,
        theta: NDArray,
        weights: NDArray | None = None,
    ) -> NDArray[np.float64]: ...


def expected_information_provider(family: object, plan: object) -> ExpectedInformationFamily | None:
    """The family as a Fisher-information provider for ``plan``, or ``None``.

    Expected information is the complete-row law's; no family supplies it for
    truncated or censored rows, so a bounded plan has none.
    """
    if not isinstance(family, ExpectedInformationFamily):
        return None
    return family if plan_observation(plan).is_complete else None


@runtime_checkable
class PredictorCurvatureDirectionalFamily(Protocol):
    """Optional exact directional derivative of observed predictor curvature.

    ``eta_direction`` is ``(n, K)``.  A family whose class sets
    ``stacked_curvature_directions = True`` also takes ``(m, n, K)``, ``m``
    directions sharing one evaluation of the state, and returns their leading
    shape; the LAML derivatives then ask for all ``K`` axes in one call.
    """

    def predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray: ...


@runtime_checkable
class CertifiedCurvatureDirectionalFamily(Protocol):
    """Optional analytic curvature direction that carries a certified error.

    Returns ``(values, certificate)``: ``values`` is what
    ``predictor_curvature_directional_derivative`` returns and
    ``certificate`` an entrywise non-negative absolute bound on the error the
    family's kernel certifies for it (a series or recurrence that is exact
    only to a bound).  A family whose analytic channels are closed forms
    leaves this out and its direction counts as exact.  Stacked directions
    follow ``PredictorCurvatureDirectionalFamily``.
    """

    def certified_predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> tuple[NDArray, NDArray]: ...


@runtime_checkable
class PredictorCurvatureSecondDirectionalFamily(Protocol):
    """Optional exact second directional derivative of observed predictor curvature.

    ``predictor_curvature_second_directional_derivative(y, eta, a, b, links,
    plan)`` returns the packed ``-sum_kl l_ijkl a_k b_l``, the curvature's
    derivative along ``a`` and then ``b``, from the row log-likelihood's
    fourth derivatives in the predictors.  ``a`` and ``b`` are ``(n, K)``, or
    ``(m, n, K)`` for ``m`` pairs that share one evaluation; the result has
    their leading shape.  A family refuses links or rows it cannot
    differentiate four times with ``UnsupportedLikelihoodContractError``, and
    the caller then differences the curvature instead.
    """

    def predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray: ...


@runtime_checkable
class CertifiedCurvatureSecondDirectionalFamily(Protocol):
    """Optional analytic second curvature direction that carries an error bound.

    Returns ``(values, certificate)``: ``values`` as
    ``predictor_curvature_second_directional_derivative`` and ``certificate``
    an entrywise non-negative absolute bound on the error of a channel the
    family computes only to a bound (a series or recurrence), or a trust
    signal where the curvature jumps within reach of a row.  ``step`` is the
    engine's derivative step (``DistributionalEFSConfig.derivative_step``),
    the reach a near-kink certificate uses; a series bound ignores it.  A
    family whose fourth derivatives are closed forms leaves this out.
    """

    def certified_predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
        *,
        step: float = 1.0e-3,
    ) -> tuple[NDArray, NDArray]: ...


@runtime_checkable
class ResponseBoundaryFamily(Protocol):
    """Optional declaration of the response boundaries a predictor can escape to.

    One tuple per natural parameter, in ``parameters`` order, each a subset of
    ``("zero", "one")``.  A categorical level on that predictor whose rows all
    sit on a listed boundary has no finite maximum-likelihood effect: the
    likelihood increases as the predictor walks to infinity.  An empty inner
    tuple means that predictor cannot separate under the supplied link.
    """

    def response_boundaries(self, links: Sequence[Link]) -> tuple[tuple[str, ...], ...]: ...


@runtime_checkable
class CensoredSeparationFamily(Protocol):
    """Optional declaration of where a one-sided censored level escapes.

    ``censored_recession(bounds)`` gives one flag per row and natural
    parameter, in ``parameters`` order: true where that row, censored on its
    side within its truncation window, has a bound probability that nears its
    supremum only as the parameter walks off in one direction, the same for
    every row censored on that side.  A categorical level whose rows are all
    censored on one side and all flagged on a predictor has no finite
    maximum-likelihood effect there.  Rows left unflagged anchor their level;
    whether such a level has a finite estimate can depend on the fit, so the
    scan does not report it.  A flag monotone in its parameter holds under a
    link that maps the line strictly monotonically onto an open interval, and
    the scan reads it on the parameter's default link class and on such links.
    A family whose flags on some parameter are not monotone names it in a
    ``censored_recession_link_sensitive`` tuple of parameter names; the scan
    reads that parameter's flags only when its link is of the parameter's
    default link class.
    """

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]: ...


def _validated_complete_fit_configuration(
    family: object,
) -> Mapping[str, object]:
    serializer = getattr(family, "to_config", None)
    if not callable(serializer) or not isinstance(family, ConfigurableDistributionalFamily):
        raise TypeError(
            "complete-fit distributional family must implement "
            "ConfigurableDistributionalFamily.to_config()"
        )
    raw = serializer()
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("family to_config() must return a non-empty mapping")
    config = copy.deepcopy(dict(raw))
    if any(not isinstance(key, str) or not key for key in config):
        raise ValueError("family configuration keys must be non-empty strings")
    return MappingProxyType(config)


def _validated_derivative_order(value: object) -> int:
    if (
        isinstance(value, bool | np.bool_)
        or not isinstance(value, int | np.integer)
        or not 0 <= int(value) <= 2
    ):
        raise ValueError("derivative_order must be an integer from zero through two")
    return int(value)


def family_label(family: object) -> str:
    """Return the short display name of ``family``: ``_label`` when set, else its class name."""
    return getattr(family, "_label", type(family).__name__)


def _validated_parameter_matrix(
    value: NDArray,
    *,
    n_observations: int | None,
    parameters: tuple[ParameterSpec, ...],
    family_name: str,
) -> NDArray[np.float64]:
    try:
        theta = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{family_name} theta must be a finite parameter matrix") from exc
    expected_rows = theta.shape[0] if n_observations is None and theta.ndim == 2 else n_observations
    expected = (expected_rows, len(parameters))
    if theta.ndim != 2 or theta.shape != expected or theta.shape[0] == 0:
        raise ValueError(f"{family_name} theta must have shape {expected}; got {theta.shape}")
    for index, parameter in enumerate(parameters):
        if not np.all(parameter.support.contains(theta[:, index])):
            raise ValueError(
                f"{family_name} parameter {parameter.name!r} is outside its finite support"
            )
    return theta


validated_derivative_order = _validated_derivative_order
validated_parameter_matrix = _validated_parameter_matrix


def validate_family(family: DistributionalFamily) -> tuple[ParameterSpec, ...]:
    """Validate static family metadata and return its ordered parameters."""
    if not isinstance(family, DistributionalFamily):
        raise TypeError("family does not implement DistributionalFamily")
    parameters = family.parameters
    if not isinstance(parameters, tuple) or not parameters:
        raise ValueError("family parameters must be a non-empty tuple")
    if not all(isinstance(parameter, ParameterSpec) for parameter in parameters):
        raise TypeError("family parameters must contain only ParameterSpec values")
    names = tuple(parameter.name for parameter in parameters)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate family parameter name: {', '.join(duplicates)}")
    return parameters
