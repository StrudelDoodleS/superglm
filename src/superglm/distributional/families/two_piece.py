"""Epsilon-skew two-piece families: log-normal on ``y > 0`` and normal on the line."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._base import (
    array_digest,
    immutable,
    link_derivative_columns,
    natural_curvature_direction,
    natural_curvature_second_direction,
    readonly,
    scalar_response_row_count,
    second_direction_arrays,
    typed_plan,
    validated_float_response,
    validated_observation_response,
)
from superglm.distributional.families._compiled_rows import (
    CompiledRows,
    LawRows,
    multiplied_rows,
)
from superglm.distributional.families._links import BoundedLogitLink
from superglm.distributional.families._predictors import (
    LocationPredictor,
    MeanPredictor,
    ScalePredictor,
    SkewPredictor,
)
from superglm.distributional.families._response_bounds import (
    bind_observation,
    bounded_channels,
    log_window_values,
    refuse_bounded,
)
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.family import (
    _MEAN_DESCRIPTION,
    FamilyCapabilities,
    FamilyLikelihoodPlan,
    InitialParameterState,
    NaturalLikelihoodEvaluation,
    ObservationContract,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    _validated_derivative_order,
    _validated_parameter_matrix,
)
from superglm.distributional.kernels._mean_excess import (
    finite_amounts,
    on_positive_support,
    two_piece_log_normal_mean_excess,
    two_piece_normal_mean_excess,
)
from superglm.distributional.kernels._two_piece_windows import (
    mean_coordinate_jets,
    two_piece_narrow_rows,
    two_piece_normalized_jets,
    two_piece_window_jets,
)
from superglm.distributional.kernels.two_piece import (
    JOIN_REACH,
    initialize_two_piece,
    join_certificate,
    join_crossing_rows,
    location_expected_information,
    location_hessian_direction,
    location_join_jumps,
    location_of_mean,
    location_rows,
    location_third_fourth,
    log_mean_loading,
    log_normal_variance,
    mean_expected_information,
    mean_hessian_direction,
    mean_join_jumps,
    mean_of_location,
    mean_rows,
    mean_third_fourth,
    real_line_mean,
    real_line_variance,
    two_piece_cdf,
    two_piece_quantile,
)
from superglm.distributional.kernels.two_piece import (
    TwoPieceDomainError as TwoPieceDomainError,
)
from superglm.distributional.likelihood_identity import (
    LOG_ERROR_UNITS,
    CarrierRounding,
    carrier_rounding_scale,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import IdentityLink, Link, LogLink

Parametrisation = Literal["mean", "location"]


def _refuse_join_crossing(
    variate: NDArray,
    location: NDArray,
    scale: NDArray,
    skew: NDArray,
    moved: NDArray,
) -> None:
    """Refuse the analytic direction when it can move a row's location off the join.

    There the Hessian has only one-sided derivatives, so the caller
    differences instead. ``moved`` is ``v_mu`` in the location form (location
    linear in the predictor) and any nonzero direction in the mean form.
    """
    crossing = join_crossing_rows(variate, location, scale, skew, moved)
    if np.any(crossing):
        row = int(np.flatnonzero(crossing)[0])
        raise UnsupportedLikelihoodContractError(
            f"two-piece curvature has no derivative across its join at row {row}"
        )


def _moved_by(natural: NDArray, columns: slice) -> NDArray:
    """Rows where a direction, ``(n, K)`` or stacked ``(m, n, K)``, moves the given natural columns."""
    axes = (*range(natural.ndim - 2), natural.ndim - 1)
    return np.any(natural[..., columns] != 0.0, axis=axes).astype(np.float64)


def _moved_by_pair(natural_a: NDArray, natural_b: NDArray, columns: slice) -> NDArray:
    """Rows where some stacked pair's direction moves the given natural columns."""
    moved = np.any(natural_a[..., columns] != 0.0, axis=(0, 2)) | np.any(
        natural_b[..., columns] != 0.0, axis=(0, 2)
    )
    return moved.astype(np.float64)


def _certified_second_direction(
    family,
    variate: NDArray,
    response: NDArray,
    eta: NDArray,
    direction_a: NDArray,
    direction_b: NDArray,
    links: Sequence[Link],
    plan: FamilyLikelihoodPlan,
    multiplier: NDArray,
    *,
    mean_form: bool,
    reach: float = JOIN_REACH,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The second curvature direction with its trust signal near the join.

    Analytic values (join rows refused); the certificate is
    ``join_certificate`` on rows a step of ``reach`` would carry across the
    join, scaled by the curvature's jump there.
    """
    values = family.predictor_curvature_second_directional_derivative(
        response, eta, direction_a, direction_b, links, plan
    )
    single = np.ndim(direction_a) == 2
    predictors, first, second = second_direction_arrays(response, eta, direction_a, direction_b, 3)
    theta, g1, g2, g3 = link_derivative_columns(predictors, tuple(links), 3)
    hessian = np.zeros((theta.shape[0], 3, 3), dtype=np.float64)
    if mean_form:
        logk, k_s, k_e, k_ss, k_se, k_ee = log_mean_loading(theta[:, 1], theta[:, 2])
        location = np.log(theta[:, 0]) - logk
        jumps = mean_join_jumps(theta[:, 0], theta[:, 1], theta[:, 2], multiplier)
        gradient = np.column_stack(
            (
                g1[:, 0] / theta[:, 0],
                -k_s * g1[:, 1],
                -k_e * g1[:, 2],
            )
        )
        # d^2 mu / d eta^2 for mu = log theta_0 - log K(theta_1, theta_2), each theta its own link.
        hessian[:, 0, 0] = (g2[:, 0] - g1[:, 0] ** 2 / theta[:, 0]) / theta[:, 0]
        hessian[:, 1, 1] = -k_ss * g1[:, 1] ** 2 - k_s * g2[:, 1]
        hessian[:, 2, 2] = -k_ee * g1[:, 2] ** 2 - k_e * g2[:, 2]
        hessian[:, 1, 2] = hessian[:, 2, 1] = -k_se * g1[:, 1] * g1[:, 2]
    else:
        location = theta[:, 0]
        jumps = location_join_jumps(theta[:, 1], theta[:, 2], multiplier)
        zero = np.zeros_like(location)
        gradient = np.column_stack((g1[:, 0], zero, zero))
        hessian[:, 0, 0] = g2[:, 0]
    with np.errstate(over="ignore", invalid="ignore"):
        certificate = join_certificate(
            np.abs(variate - location),
            gradient,
            jumps,
            (g1, g2, g3),
            first,
            second,
            reach=reach,
            location_hessian=hessian,
        )
    if not np.all(np.isfinite(certificate)):
        raise ValueError("the two-piece join certificate is not representable at this state")
    return values, readonly(certificate[0] if single else certificate)


TwoPieceRowLaw = Literal[
    "unit-prior-explicitly-equals-frequency/v1",
    "two-piece-epsilon-skew-literal-replication/v1",
    "two-piece-epsilon-skew-case-weighted/v1",
]
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
# The location curvature jumps at the join (``location_join_jumps``).
_CAPABILITIES = FamilyCapabilities(
    max_derivative_order=2,
    expected_information=True,
    cdf=True,
    quantile=True,
    random=False,
    response_mean=True,
    censored_response=True,
    continuous_curvature=False,
)


def _validated_scale_floor(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError("scale_floor must be a finite non-negative number")
    return float(value)


def _validated_skew_bound(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 < value < 1.0
    ):
        raise ValueError("skew_bound must be a finite number strictly inside (0, 1)")
    return float(value)


@dataclass(frozen=True)
class TwoPieceLikelihoodPlan:
    """One two-piece observation law and immutable response/carriers, for either family."""

    weights: ResolvedLikelihoodWeights
    row_law: TwoPieceRowLaw
    family_name: str
    family_config: tuple[str, ...]
    observation: ObservationContract
    exact_response: NDArray[np.float64]
    response_digest: str
    parameter_independent_carrier: NDArray[np.float64]
    carrier_digest: str

    @classmethod
    def _from_prepared(
        cls,
        *,
        weights: ResolvedLikelihoodWeights,
        row_law: TwoPieceRowLaw,
        family_name: str,
        family_config: tuple[str, ...],
        observation: ObservationContract,
        exact_response: NDArray,
        carrier: NDArray,
    ) -> TwoPieceLikelihoodPlan:
        response = immutable(exact_response)
        immutable_carrier = immutable(carrier)
        domain = f"{family_name}/response/v1\0".encode()
        carrier_domain = f"{family_name}/carrier/v1\0".encode()
        return cls(
            weights=weights,
            row_law=row_law,
            family_name=family_name,
            family_config=family_config,
            observation=observation,
            exact_response=response,
            response_digest=array_digest(domain, response),
            parameter_independent_carrier=immutable_carrier,
            carrier_digest=array_digest(carrier_domain, immutable_carrier),
        )

    @property
    def plan_identifier(self) -> str:
        version = "v2" if self.observation.is_complete else "bounded/v1"
        bounds = self.observation.bounds
        payload = "\0".join(
            (
                f"{self.family_name}/{version}",
                self.row_law,
                *self.family_config,
                self.observation.kind,
                str(self.observation.schema_version),
                self.weights.digest,
                self.response_digest,
                *((bounds.digest,) if bounds is not None else ()),
            )
        ).encode("utf-8")
        return f"{self.family_name}/{version}:{hashlib.sha256(payload).hexdigest()}"

    @property
    def legacy_identifier_tag(self) -> str:
        return f"{self.family_name}/v1"

    def carrier_rounding(self) -> CarrierRounding:
        """The carrier ``-m (log y + 0.5 log 2 pi)``, or ``-m 0.5 log 2 pi``, varies by platform."""
        carrier = self.parameter_independent_carrier
        if not self.observation.is_complete:
            return CarrierRounding(carrier, np.zeros_like(carrier), 0)
        multiplier = (
            self.weights.values if self.weights.provenance.contract.semantics != "prior" else 1.0
        )
        scale = carrier_rounding_scale(carrier, multiplier, 2.0 * abs(_HALF_LOG_TWO_PI))
        return CarrierRounding(carrier, scale, LOG_ERROR_UNITS)

    def take(self, indices: NDArray[np.integer]) -> TwoPieceLikelihoodPlan:
        return TwoPieceLikelihoodPlan._from_prepared(
            weights=self.weights.take(indices),
            row_law=self.row_law,
            family_name=self.family_name,
            family_config=self.family_config,
            observation=self.observation.take(indices),
            exact_response=self.exact_response[indices],
            carrier=self.parameter_independent_carrier[indices],
        )

    @property
    def multiplier(self) -> NDArray[np.float64]:
        """The log-likelihood multiplier per row: weights under frequency or case, ones under unit prior."""
        if self.row_law != "unit-prior-explicitly-equals-frequency/v1":
            return self.weights.values
        return np.ones_like(self.weights.values)


def _resolved_multiplier(
    family_name: str,
    weights: ResolvedLikelihoodWeights,
    n_rows: int,
) -> tuple[TwoPieceRowLaw, NDArray[np.float64]]:
    if not isinstance(weights, ResolvedLikelihoodWeights):
        raise UnsupportedLikelihoodContractError(
            f"{family_name} requires resolved likelihood weights"
        )
    if len(weights.values) != n_rows:
        raise UnsupportedLikelihoodContractError(
            f"{family_name} response rows do not match resolved likelihood-weight rows"
        )
    semantics = weights.provenance.contract.semantics
    if semantics == "prior":
        if not weights.provenance.all_unit:
            raise UnsupportedLikelihoodContractError(
                f"{family_name} is not closed under arithmetic averaging (not a reproductive "
                "family), so non-unit prior weights have no likelihood law; fit "
                "observation-level rows, carry scaling through offsets, use "
                "weight_semantics='case' for fractional observation weights, or use "
                "weight_semantics='frequency' for integer replication"
            )
        return "unit-prior-explicitly-equals-frequency/v1", np.ones_like(weights.values)
    if semantics == "frequency":
        return "two-piece-epsilon-skew-literal-replication/v1", weights.values
    if semantics == "case":
        return "two-piece-epsilon-skew-case-weighted/v1", weights.values
    raise UnsupportedLikelihoodContractError(  # pragma: no cover - resolution owns this branch
        f"{family_name} does not support the resolved likelihood-weight contract"
    )


def _observation_response(family, y, observation, positions=None):
    bounds = getattr(observation, "bounds", None)
    return validated_observation_response(
        y,
        censored=None if bounds is None else bounds.side != 0,
        exact_validator=family._validated_response,
        input_positions=positions,
    )


def _censored_recession(bounds):
    """The log-concave location law has monotone likelihood ratios.

    A shift moves every conditional window probability toward its limiting
    supremum on the censoring side, even under truncation. In mean coordinates
    log(mean) is that shift at fixed scale/skew. No scale/skew direction is
    asserted here; their behavior also depends on the parameterization.
    """
    return np.column_stack((bounds.side != 0, np.zeros((bounds.n_rows, 2), dtype=bool)))


def _bounded_start(family, response, plan, transform, parametrisation):
    """Exact-row moments where informative; otherwise finite threshold representatives.

    Representatives enter only the initializer. The likelihood always retains
    the original thresholds and evaluates their probability windows.
    """
    bounds = plan.observation.bounds
    exact = bounds.side == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        variate = np.log(response) if transform == "log" else response.copy()
        lo = np.log(np.maximum(bounds.lower, 0)) if transform == "log" else bounds.lower
        hi = np.log(bounds.upper) if transform == "log" else bounds.upper
    if np.count_nonzero(exact) >= 3 and np.ptp(variate[exact]) > 0:
        selected, mass = variate[exact], plan.multiplier[exact]
    else:
        finite = np.isfinite(variate)
        center = float(np.median(variate[finite])) if finite.any() else 0.0
        spread = max(float(np.std(variate[finite])) if finite.any() else 1.0, 1.0)
        representative = np.where(finite, variate, center)
        right, left = bounds.side > 0, bounds.side < 0
        representative = np.where(
            right,
            np.where(np.isfinite(hi), 0.5 * representative + 0.5 * hi, representative + spread),
            representative,
        )
        representative = np.where(
            left,
            np.where(np.isfinite(lo), 0.5 * representative + 0.5 * lo, representative - spread),
            representative,
        )
        selected, mass = representative, plan.multiplier
    theta = initialize_two_piece(
        selected,
        mass,
        parametrisation=parametrisation,
        scale_floor=family.scale_floor,
        skew_bound=family.skew_bound,
    )
    return InitialParameterState(theta=np.broadcast_to(theta[0], (len(response), 3)))


def _bounded_evaluation(response, theta, plan, order, transform, parametrisation):
    n = len(response)
    optimizing = np.zeros(n)
    score = np.zeros((n, 3)) if order >= 1 else None
    hessian = np.zeros((n, 6)) if order == 2 else None
    valid = np.ones(n, dtype=bool)
    bounds = plan.observation.bounds
    narrow = two_piece_narrow_rows(
        bounds.lower,
        bounds.upper,
        theta,
        response_transform=transform,
        parametrisation=parametrisation,
    )
    support = 0.0 if transform == "log" else -np.inf
    same_event = (
        (bounds.side > 0) & (np.maximum(response, support) == np.maximum(bounds.lower, support))
    ) | ((bounds.side < 0) & (response == bounds.upper))
    normalized_rows = narrow | same_event
    exact = np.flatnonzero((bounds.side == 0) & ~normalized_rows)
    if len(exact):
        t = theta[exact]
        y = response[exact]
        if parametrisation == "mean":
            loading = log_mean_loading(t[:, 1], t[:, 2])
            evaluated = location_rows(
                np.log(y),
                np.log(t[:, 0]) - loading[0],
                t[:, 1],
                t[:, 2],
                np.ones(len(exact)),
                derivative_order=order,
            )
            jet = (evaluated.optimizing_log_likelihood,)
            if order >= 1:
                assert evaluated.score is not None
                jet += (evaluated.score,)
            if order == 2:
                assert evaluated.hessian_packed is not None
                jet += (evaluated.hessian_packed,)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                jet = mean_coordinate_jets(jet, t, loading)
        else:
            variate = np.log(y) if transform == "log" else y
            evaluated = location_rows(
                variate, t[:, 0], t[:, 1], t[:, 2], np.ones(len(exact)), derivative_order=order
            )
            jet = (evaluated.optimizing_log_likelihood, evaluated.score, evaluated.hessian_packed)
        full = jet[0] - _HALF_LOG_TWO_PI
        if transform == "log":
            full = full - np.log(y)
        optimizing[exact] = plan.multiplier[exact] * full
        if score is not None:
            score[exact] = plan.multiplier[exact, None] * jet[1]
        if hessian is not None:
            hessian[exact] = plan.multiplier[exact, None] * jet[2]
        valid[exact] = evaluated.valid

    subtraction_scale = np.abs(optimizing)

    def window(lo, hi, rows):
        jet = two_piece_window_jets(
            lo,
            hi,
            theta[rows],
            order=order,
            response_transform=transform,
            parametrisation=parametrisation,
        )
        subtraction_scale[rows] += plan.multiplier[rows] * np.abs(jet[0])
        return jet[0], jet[1] if order >= 1 else None, jet[2] if order == 2 else None

    def normalized(rows, requested_order):
        jet = (np.zeros(len(rows)),) + tuple(
            np.zeros((len(rows), k)) for k in (3, 6)[:requested_order]
        )
        selected = ~same_event[rows]
        sub = rows[selected]
        if len(sub):
            result = two_piece_normalized_jets(
                response[sub],
                bounds.lower[sub],
                bounds.upper[sub],
                bounds.side[sub],
                theta[sub],
                order=requested_order,
                response_transform=transform,
                parametrisation=parametrisation,
            )
            for target, source in zip(jet, result, strict=True):
                target[selected] = source
        return (
            jet[0],
            jet[1] if requested_order >= 1 else None,
            jet[2] if requested_order == 2 else None,
        )

    optimizing, score, hessian, valid = bounded_channels(
        optimizing,
        score,
        hessian,
        valid,
        response=response,
        bounds=bounds,
        multiplier=plan.multiplier,
        window=window,
        derivative_order=order,
        normalized_rows=normalized_rows,
        normalized=normalized,
        carrier=plan.parameter_independent_carrier,
    )
    # Beyond the centered short-window route, two individually rounded log
    # tails/densities may not resolve a conditional remainder. Decline that
    # trial instead of publishing a finite but wrong full contribution. The
    # test is row-relative in log-likelihood units, not a parameter cutoff.
    u = np.finfo(np.float64).eps / 2.0
    resolved = 16.0 * u * subtraction_scale <= np.sqrt(u) * np.maximum(
        plan.multiplier, np.abs(optimizing)
    )
    invalid = ~normalized_rows & ~resolved
    valid[invalid] = False
    for channel in (optimizing, score, hessian):
        if channel is not None:
            channel[invalid] = 0.0
    return NaturalLikelihoodEvaluation(
        optimizing_log_likelihood=optimizing,
        parameter_independent_carrier=plan.parameter_independent_carrier,
        score=score,
        hessian_packed=hessian,
        valid=valid,
    )


def _window_probability(family, lower, upper, theta, weights, transform, parametrisation):
    if weights is not None and not np.all(np.asarray(weights, dtype=np.float64) == 1.0):
        raise UnsupportedLikelihoodContractError(
            "two-piece windows have no non-unit prior-weighted law"
        )
    values = family._theta(theta, None)

    def window(lo, hi, rows):
        jet = two_piece_window_jets(
            lo,
            hi,
            values[rows],
            order=0,
            response_transform=transform,
            parametrisation=parametrisation,
        )
        if not np.all(np.isfinite(jet[0])):
            raise TwoPieceDomainError(
                "two-piece window probability is not resolved in float64 at this state"
            )
        return jet[0], None, None

    return readonly(
        log_window_values(
            lower, upper, len(values), window, support_lower=0.0 if transform == "log" else -np.inf
        )
    )


def _scale_and_skew_specs(scale_floor: float, skew_bound: float) -> tuple[ParameterSpec, ...]:
    return (
        ParameterSpec(
            "scale",
            LowerBoundedLogLink(scale_floor),
            "scale",
            ParameterSupport(lower=scale_floor),
            "observed",
            label="Scale",
            description="Scale (σ): how widely the two pieces spread around the location.",
            raising="widens",
        ),
        ParameterSpec(
            "skew",
            BoundedLogitLink(-skew_bound, skew_bound),
            "shape",
            ParameterSupport(lower=-skew_bound, upper=skew_bound),
            "observed",
            label="Skew",
            description="Skew: above zero the right piece is the wider, a heavier right tail.",
            raising="neither",
        ),
    )


@dataclass(frozen=True)
class TwoPieceLogNormalLSS(
    CompiledRows, MeanPredictor, LocationPredictor, ScalePredictor, SkewPredictor
):
    """Two-piece log-normal with natural parameters ``(mean | location, scale, skew)``.

    ``log Y = mu + sigma W`` with ``W`` epsilon-skew two-piece standard normal;
    the right piece is the wide one, so a positive ``skew`` predictor means a
    heavier right tail on the log scale.  The default mean form puts ``E[Y]``
    first under a log link, so its relativities multiply the mean.

    Parameters
    ----------
    parametrisation : {"mean", "location"}, default="mean"
        Choose ``family.mean(...)`` for the conditional response mean or
        ``family.location(...)`` for the location in the log-response law.
        Declare ``family.scale(...)`` and ``family.skew(...)`` in either form.
    scale_floor : float, default=0.01
        Nonnegative lower bound on scale. Its default link is
        ``log(scale - scale_floor)``.
    skew_bound : float, default=0.9
        Positive bound, less than one, on the magnitude of epsilon. The
        default bounded link keeps skew strictly inside these limits.

    Notes
    -----
    Fit the positive response directly. Location and scale are parameters
    of the two-piece log-response law; they need not be its mean and standard
    deviation. ``skew`` is epsilon, not the standardized third moment.
    ``predict`` returns the response mean in either parametrization.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
    # The response is strictly positive.
    response_support: ClassVar[ParameterSupport] = ParameterSupport(lower=0.0)
    # NEON: Every moment of this law is finite, so an infinite one is float64 overflow.
    finite_moments: ClassVar[bool] = True

    parametrisation: Parametrisation = "mean"
    scale_floor: float = 0.01
    skew_bound: float = 0.9

    def __post_init__(self) -> None:
        if self.parametrisation not in ("mean", "location"):
            raise ValueError("parametrisation must be 'mean' or 'location'")
        object.__setattr__(self, "scale_floor", _validated_scale_floor(self.scale_floor))
        object.__setattr__(self, "skew_bound", _validated_skew_bound(self.skew_bound))

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        first = (
            ParameterSpec(
                "mean",
                LogLink(),
                "mean",
                ParameterSupport(lower=0.0),
                "observed",
                label="Mean",
                description=_MEAN_DESCRIPTION,
            )
            if self.parametrisation == "mean"
            else ParameterSpec(
                "location",
                IdentityLink(),
                "location",
                ParameterSupport(),
                "observed",
                label="Location",
                description="Location (μ): where the log response is centred.",
            )
        )
        return (first, *_scale_and_skew_specs(self.scale_floor, self.skew_bound))

    @property
    def default_prediction_name(self) -> str:
        return "conditional_mean"

    @property
    def mean_parameter(self) -> str | None:
        return "mean" if self.parametrisation == "mean" else None

    @property
    def capabilities(self) -> FamilyCapabilities:
        return _CAPABILITIES

    def censored_recession(self, bounds) -> NDArray[np.bool_]:
        """Disclose one-sided nonfinite location/mean estimates to the existing scan."""
        return _censored_recession(bounds)

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "TwoPieceLogNormalLSS",
            "parametrisation": self.parametrisation,
            "scale_floor": self.scale_floor,
            "skew_bound": self.skew_bound,
        }

    @property
    def _family_config(self) -> tuple[str, ...]:
        return (
            "TwoPieceLogNormalLSS/v1",
            f"epsilon-skew-{self.parametrisation}/v1",
            f"scale_floor={self.scale_floor!r}",
            f"skew_bound={self.skew_bound!r}",
        )

    def _validated_response(self, y: NDArray) -> NDArray[np.float64]:
        return validated_float_response(
            y,
            message="y must be a non-empty finite strictly positive vector",
            lower=0.0,
            lower_inclusive=False,
        )

    def bind_likelihood(
        self, y: NDArray, weights: ResolvedLikelihoodWeights, observation: ObservationContract
    ) -> TwoPieceLikelihoodPlan:
        response = _observation_response(
            self, y, observation, getattr(weights, "input_positions", None)
        )
        row_law, multiplier = _resolved_multiplier("TwoPieceLogNormalLSS", weights, len(response))
        observation = bind_observation(
            observation, response, weights, support_lower=0.0, family_name="TwoPieceLogNormalLSS"
        )
        carrier = np.zeros(len(response))
        if observation.is_complete:
            with np.errstate(over="ignore", invalid="ignore"):
                carrier = -multiplier * (np.log(response) + _HALF_LOG_TWO_PI)
        if not np.all(np.isfinite(carrier)):
            raise UnsupportedLikelihoodContractError(
                "two-piece log-normal response carrier is not finite and representable"
            )
        return TwoPieceLikelihoodPlan._from_prepared(
            weights=weights,
            row_law=row_law,
            family_name="TwoPieceLogNormalLSS",
            family_config=self._family_config,
            observation=observation,
            exact_response=response,
            carrier=carrier,
        )

    def _plan(self, plan: FamilyLikelihoodPlan, n_observations: int) -> TwoPieceLikelihoodPlan:
        candidate = typed_plan(
            plan, TwoPieceLikelihoodPlan, n_observations, family_name="TwoPieceLogNormalLSS"
        )
        if candidate.family_config != self._family_config:
            raise UnsupportedLikelihoodContractError(
                "TwoPieceLogNormalLSS likelihood was prepared for another configuration"
            )
        return candidate

    def validate_likelihood_plan(
        self, y: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        candidate = self._plan(plan, scalar_response_row_count(y))
        response = _observation_response(
            self, y, candidate.observation, candidate.weights.input_positions
        )
        bind_observation(
            candidate.observation,
            response,
            candidate.weights,
            support_lower=0.0,
            family_name="TwoPieceLogNormalLSS",
        )
        bound = candidate.exact_response
        if (
            bound.dtype != np.float64
            or bound.shape != response.shape
            or bound.flags.writeable
            or not np.all(np.isfinite(bound))
        ):
            raise UnsupportedLikelihoodContractError(
                "TwoPieceLogNormalLSS likelihood owns an invalid bound response"
            )
        if response.tobytes(order="C") != bound.tobytes(order="C"):
            raise UnsupportedLikelihoodContractError(
                "TwoPieceLogNormalLSS likelihood response does not match the fitted response"
            )
        return bound

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        bound = self._plan(plan, scalar_response_row_count(y))
        response = _observation_response(self, y, bound.observation)
        if not bound.observation.is_complete:
            return _bounded_start(self, response, bound, "log", self.parametrisation)
        theta = initialize_two_piece(
            np.log(response),  # the location parameter lives on the log scale
            bound.multiplier,
            parametrisation=self.parametrisation,
            scale_floor=self.scale_floor,
            skew_bound=self.skew_bound,
        )
        return InitialParameterState(theta=theta)

    def _theta(self, theta: NDArray, n_observations: int | None) -> NDArray[np.float64]:
        return _validated_parameter_matrix(
            theta,
            n_observations=n_observations,
            parameters=self.parameters,
            family_name="TwoPieceLogNormalLSS",
        )

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows:
        bound = self._plan(plan, len(y))
        if self.parametrisation == "mean":
            return multiplied_rows("two_piece_mean", y, bound)
        return multiplied_rows("two_piece_location", np.log(y), bound)

    def evaluate_natural(
        self,
        y: NDArray,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
        *,
        derivative_order: int = 2,
    ) -> NaturalLikelihoodEvaluation:
        order = _validated_derivative_order(derivative_order)
        bound = self._plan(plan, scalar_response_row_count(y))
        response = _observation_response(self, y, bound.observation)
        values = self._theta(theta, len(response))
        if not bound.observation.is_complete:
            return _bounded_evaluation(response, values, bound, order, "log", self.parametrisation)
        if self.parametrisation == "mean":
            evaluated = mean_rows(
                response,
                values[:, 0],
                values[:, 1],
                values[:, 2],
                bound.multiplier,
                derivative_order=order,
            )
        else:
            evaluated = location_rows(
                np.log(response),
                values[:, 0],
                values[:, 1],
                values[:, 2],
                bound.multiplier,
                derivative_order=order,
            )
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=evaluated.optimizing_log_likelihood,
            parameter_independent_carrier=bound.parameter_independent_carrier,
            score=evaluated.score,
            hessian_packed=evaluated.hessian_packed,
            valid=evaluated.valid,
        )

    def predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature along one predictor path."""

        refuse_bounded(
            self._plan(plan, scalar_response_row_count(y)).observation,
            "two-piece analytic curvature direction",
        )
        response = self._validated_response(y)
        bound = self._plan(plan, len(response))

        def hessian_direction(theta: NDArray, natural: NDArray) -> NDArray[np.float64]:
            if self.parametrisation == "mean":
                # mu = log m - log K(sigma, eps) is not linear in the predictors, so
                # any nonzero direction can move a join row's mu at second order.
                logk = log_mean_loading(theta[:, 1], theta[:, 2])[0]
                _refuse_join_crossing(
                    np.log(response),
                    np.log(theta[:, 0]) - logk,
                    theta[:, 1],
                    theta[:, 2],
                    _moved_by(natural, slice(0, 3)),
                )
                return mean_hessian_direction(
                    response, theta[:, 0], theta[:, 1], theta[:, 2], natural, bound.multiplier
                )
            _refuse_join_crossing(
                np.log(response),
                theta[:, 0],
                theta[:, 1],
                theta[:, 2],
                _moved_by(natural, slice(0, 1)),
            )
            return location_hessian_direction(
                np.log(response), theta[:, 0], theta[:, 1], theta[:, 2], natural, bound.multiplier
            )

        return natural_curvature_direction(
            self, response, eta, eta_direction, links, plan, hessian_direction
        )

    def predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature twice, along ``a`` then ``b``.

        Refused, as the first direction is, on a join row the pair can move.
        """

        refuse_bounded(
            self._plan(plan, scalar_response_row_count(y)).observation,
            "two-piece analytic second curvature direction",
        )
        response = self._validated_response(y)
        bound = self._plan(plan, len(response))

        def natural_derivatives(theta: NDArray, natural_a: NDArray, natural_b: NDArray):
            if self.parametrisation == "mean":
                logk = log_mean_loading(theta[:, 1], theta[:, 2])[0]
                _refuse_join_crossing(
                    np.log(response),
                    np.log(theta[:, 0]) - logk,
                    theta[:, 1],
                    theta[:, 2],
                    _moved_by_pair(natural_a, natural_b, slice(0, 3)),
                )
                return mean_third_fourth(
                    response, theta[:, 0], theta[:, 1], theta[:, 2], bound.multiplier
                )
            _refuse_join_crossing(
                np.log(response),
                theta[:, 0],
                theta[:, 1],
                theta[:, 2],
                _moved_by_pair(natural_a, natural_b, slice(0, 1)),
            )
            return location_third_fourth(
                np.log(response), theta[:, 0], theta[:, 1], theta[:, 2], bound.multiplier
            )

        return natural_curvature_second_direction(
            self, response, eta, direction_a, direction_b, links, plan, natural_derivatives
        )

    def certified_predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
        *,
        step: float = JOIN_REACH,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The second curvature direction and its certificate on rows within ``step`` of the join."""

        refuse_bounded(
            self._plan(plan, scalar_response_row_count(y)).observation,
            "two-piece certified curvature direction",
        )
        response = self._validated_response(y)
        bound = self._plan(plan, len(response))
        return _certified_second_direction(
            self,
            np.log(response),
            response,
            eta,
            direction_a,
            direction_b,
            links,
            plan,
            bound.multiplier,
            mean_form=self.parametrisation == "mean",
            reach=step,
        )

    def expected_information_natural(
        self, theta: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        bound = self._plan(plan, len(values))
        refuse_bounded(bound.observation, "two-piece expected information")
        if self.parametrisation == "mean":
            return mean_expected_information(
                values[:, 0], values[:, 1], values[:, 2], bound.multiplier
            )
        return location_expected_information(values[:, 1], values[:, 2], bound.multiplier)

    def _location_coordinates(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.parametrisation == "mean":
            return location_of_mean(values[:, 0], values[:, 1], values[:, 2])
        return values[:, 0]

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        if self.parametrisation == "mean":
            return readonly(values[:, 0])
        return mean_of_location(values[:, 0], values[:, 1], values[:, 2])

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """NEON: Return ``Var(Y)`` per row."""
        values = self._theta(theta, None)
        return log_normal_variance(self.default_prediction(values), values[:, 1], values[:, 2])

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        if not np.all(np.isfinite(response)):
            raise TwoPieceDomainError("two-piece variate must be a non-empty finite vector")
        out = np.zeros_like(response)
        interior = response > 0.0
        if np.any(interior):
            inside_values = values[interior]
            out[interior] = two_piece_cdf(
                np.log(response[interior]),
                self._location_coordinates(inside_values),
                inside_values[:, 1],
                inside_values[:, 2],
            )
        return readonly(out)

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y - v | Y > v]`` per row in either natural parametrisation."""
        values = self._theta(theta, None)
        amount = finite_amounts(v, len(values))
        location = self._location_coordinates(values)
        return on_positive_support(
            amount,
            lambda rows: self.default_prediction(values[rows]),
            lambda rows: two_piece_log_normal_mean_excess(
                amount[rows], location[rows], values[rows, 1], values[rows, 2]
            ),
        )

    def log_window_probability(
        self, lower: NDArray, upper: NDArray, theta: NDArray, weights: NDArray | None = None
    ) -> NDArray[np.float64]:
        """Unit-mass window probability under the parent, untruncated law."""
        return _window_probability(self, lower, upper, theta, weights, "log", self.parametrisation)

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        variate = two_piece_quantile(
            probabilities, self._location_coordinates(values), values[:, 1], values[:, 2]
        )
        with np.errstate(over="ignore"):
            return readonly(np.exp(variate))


@dataclass(frozen=True)
class TwoPieceNormalLSS(CompiledRows, LocationPredictor, ScalePredictor, SkewPredictor):
    """Epsilon-skew two-piece normal on the real line, ``(location, scale, skew)``.

    The same kernel as ``TwoPieceLogNormalLSS`` with the identity variate and
    no mean loading: ``E[Y] = location + 2 skew * scale * sqrt(2/pi)`` is a
    functional rather than a natural parameter, so this family has no mean
    form.

    Declare ``family.location(...)``, ``family.scale(...)`` and
    ``family.skew(...)``. Results use those three names in that order.
    Location uses an identity link; the other parameters use links that
    respect their configured bounds.

    Parameters
    ----------
    scale_floor : float, default=0.01
        Nonnegative lower bound on scale, in response units. Its default
        link is ``log(scale - scale_floor)``.
    skew_bound : float, default=0.9
        Positive bound, less than one, on the magnitude of epsilon. Positive
        skew makes the right piece wider.

    Notes
    -----
    Scale need not equal the response standard deviation, and ``skew`` is
    epsilon rather than the standardized third moment. ``predict`` returns
    the response mean, including the location adjustment given above.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
    # The response is any finite number.
    response_support: ClassVar[ParameterSupport] = ParameterSupport()
    # NEON: Every moment of this law is finite, so an infinite one is float64 overflow.
    finite_moments: ClassVar[bool] = True

    scale_floor: float = 0.01
    skew_bound: float = 0.9

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale_floor", _validated_scale_floor(self.scale_floor))
        object.__setattr__(self, "skew_bound", _validated_skew_bound(self.skew_bound))

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        return (
            ParameterSpec(
                "location",
                IdentityLink(),
                "location",
                ParameterSupport(),
                "observed",
                label="Location",
                description="Location: where the response is centred.",
            ),
            *_scale_and_skew_specs(self.scale_floor, self.skew_bound),
        )

    @property
    def default_prediction_name(self) -> str:
        return "conditional_mean"

    @property
    def capabilities(self) -> FamilyCapabilities:
        return _CAPABILITIES

    def censored_recession(self, bounds) -> NDArray[np.bool_]:
        """Disclose one-sided nonfinite location estimates to the existing scan."""
        return _censored_recession(bounds)

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "TwoPieceNormalLSS",
            "scale_floor": self.scale_floor,
            "skew_bound": self.skew_bound,
        }

    @property
    def _family_config(self) -> tuple[str, ...]:
        return (
            "TwoPieceNormalLSS/v1",
            "epsilon-skew-location/v1",
            f"scale_floor={self.scale_floor!r}",
            f"skew_bound={self.skew_bound!r}",
        )

    def _validated_response(self, y: NDArray) -> NDArray[np.float64]:
        return validated_float_response(y, message="y must be a non-empty finite vector")

    def bind_likelihood(
        self, y: NDArray, weights: ResolvedLikelihoodWeights, observation: ObservationContract
    ) -> TwoPieceLikelihoodPlan:
        response = _observation_response(
            self, y, observation, getattr(weights, "input_positions", None)
        )
        row_law, multiplier = _resolved_multiplier("TwoPieceNormalLSS", weights, len(response))
        observation = bind_observation(
            observation, response, weights, support_lower=-np.inf, family_name="TwoPieceNormalLSS"
        )
        carrier = (
            -multiplier * _HALF_LOG_TWO_PI if observation.is_complete else np.zeros(len(response))
        )
        return TwoPieceLikelihoodPlan._from_prepared(
            weights=weights,
            row_law=row_law,
            family_name="TwoPieceNormalLSS",
            family_config=self._family_config,
            observation=observation,
            exact_response=response,
            carrier=carrier,
        )

    def _plan(self, plan: FamilyLikelihoodPlan, n_observations: int) -> TwoPieceLikelihoodPlan:
        candidate = typed_plan(
            plan, TwoPieceLikelihoodPlan, n_observations, family_name="TwoPieceNormalLSS"
        )
        if candidate.family_config != self._family_config:
            raise UnsupportedLikelihoodContractError(
                "TwoPieceNormalLSS likelihood was prepared for another configuration"
            )
        return candidate

    def validate_likelihood_plan(
        self, y: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        candidate = self._plan(plan, scalar_response_row_count(y))
        response = _observation_response(
            self, y, candidate.observation, candidate.weights.input_positions
        )
        bind_observation(
            candidate.observation,
            response,
            candidate.weights,
            support_lower=-np.inf,
            family_name="TwoPieceNormalLSS",
        )
        bound = candidate.exact_response
        if (
            bound.dtype != np.float64
            or bound.shape != response.shape
            or bound.flags.writeable
            or not np.all(np.isfinite(bound))
        ):
            raise UnsupportedLikelihoodContractError(
                "TwoPieceNormalLSS likelihood owns an invalid bound response"
            )
        if response.tobytes(order="C") != bound.tobytes(order="C"):
            raise UnsupportedLikelihoodContractError(
                "TwoPieceNormalLSS likelihood response does not match the fitted response"
            )
        return bound

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        bound = self._plan(plan, scalar_response_row_count(y))
        response = _observation_response(self, y, bound.observation)
        if not bound.observation.is_complete:
            return _bounded_start(self, response, bound, "identity", "location")
        theta = initialize_two_piece(
            response,
            bound.multiplier,
            parametrisation="location",
            scale_floor=self.scale_floor,
            skew_bound=self.skew_bound,
        )
        return InitialParameterState(theta=theta)

    def _theta(self, theta: NDArray, n_observations: int | None) -> NDArray[np.float64]:
        return _validated_parameter_matrix(
            theta,
            n_observations=n_observations,
            parameters=self.parameters,
            family_name="TwoPieceNormalLSS",
        )

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows:
        return multiplied_rows("two_piece_location", y, self._plan(plan, len(y)))

    def evaluate_natural(
        self,
        y: NDArray,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
        *,
        derivative_order: int = 2,
    ) -> NaturalLikelihoodEvaluation:
        order = _validated_derivative_order(derivative_order)
        bound = self._plan(plan, scalar_response_row_count(y))
        response = _observation_response(self, y, bound.observation)
        values = self._theta(theta, len(response))
        if not bound.observation.is_complete:
            return _bounded_evaluation(response, values, bound, order, "identity", "location")
        evaluated = location_rows(
            response,
            values[:, 0],
            values[:, 1],
            values[:, 2],
            bound.multiplier,
            derivative_order=order,
        )
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=evaluated.optimizing_log_likelihood,
            parameter_independent_carrier=bound.parameter_independent_carrier,
            score=evaluated.score,
            hessian_packed=evaluated.hessian_packed,
            valid=evaluated.valid,
        )

    def predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature along one predictor path."""

        refuse_bounded(
            self._plan(plan, scalar_response_row_count(y)).observation,
            "two-piece analytic curvature direction",
        )
        response = self._validated_response(y)
        bound = self._plan(plan, len(response))

        def hessian_direction(theta: NDArray, natural: NDArray) -> NDArray[np.float64]:
            _refuse_join_crossing(
                response, theta[:, 0], theta[:, 1], theta[:, 2], _moved_by(natural, slice(0, 1))
            )
            return location_hessian_direction(
                response, theta[:, 0], theta[:, 1], theta[:, 2], natural, bound.multiplier
            )

        return natural_curvature_direction(
            self, response, eta, eta_direction, links, plan, hessian_direction
        )

    def predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature twice, along ``a`` then ``b``."""

        refuse_bounded(
            self._plan(plan, scalar_response_row_count(y)).observation,
            "two-piece analytic second curvature direction",
        )
        response = self._validated_response(y)
        bound = self._plan(plan, len(response))

        def natural_derivatives(theta: NDArray, natural_a: NDArray, natural_b: NDArray):
            _refuse_join_crossing(
                response,
                theta[:, 0],
                theta[:, 1],
                theta[:, 2],
                _moved_by_pair(natural_a, natural_b, slice(0, 1)),
            )
            return location_third_fourth(
                response, theta[:, 0], theta[:, 1], theta[:, 2], bound.multiplier
            )

        return natural_curvature_second_direction(
            self, response, eta, direction_a, direction_b, links, plan, natural_derivatives
        )

    def certified_predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
        *,
        step: float = JOIN_REACH,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The second curvature direction and its certificate on rows within ``step`` of the join."""

        refuse_bounded(
            self._plan(plan, scalar_response_row_count(y)).observation,
            "two-piece certified curvature direction",
        )
        response = self._validated_response(y)
        bound = self._plan(plan, len(response))
        return _certified_second_direction(
            self,
            response,
            response,
            eta,
            direction_a,
            direction_b,
            links,
            plan,
            bound.multiplier,
            mean_form=False,
            reach=step,
        )

    def expected_information_natural(
        self, theta: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        bound = self._plan(plan, len(values))
        refuse_bounded(bound.observation, "two-piece expected information")
        return location_expected_information(values[:, 1], values[:, 2], bound.multiplier)

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        return real_line_mean(values[:, 0], values[:, 1], values[:, 2])

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """NEON: Return ``Var(Y)`` per row."""
        values = self._theta(theta, None)
        return real_line_variance(values[:, 1], values[:, 2])

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        return two_piece_cdf(response, values[:, 0], values[:, 1], values[:, 2])

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y - v | Y > v]`` per row from ``(location, scale, skew)``."""
        values = self._theta(theta, None)
        amount = finite_amounts(v, len(values))
        return readonly(
            two_piece_normal_mean_excess(amount, values[:, 0], values[:, 1], values[:, 2])
        )

    def log_window_probability(
        self, lower: NDArray, upper: NDArray, theta: NDArray, weights: NDArray | None = None
    ) -> NDArray[np.float64]:
        """Unit-mass window probability under the parent, untruncated law."""
        return _window_probability(self, lower, upper, theta, weights, "identity", "location")

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return two_piece_quantile(probabilities, values[:, 0], values[:, 1], values[:, 2])


__all__ = [
    "TwoPieceDomainError",
    "TwoPieceLikelihoodPlan",
    "TwoPieceLogNormalLSS",
    "TwoPieceNormalLSS",
]


_register_likelihood_reuse_contract(
    TwoPieceLogNormalLSS,
    TwoPieceLikelihoodPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink, BoundedLogitLink),
)


_register_likelihood_reuse_contract(
    TwoPieceNormalLSS,
    TwoPieceLikelihoodPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink, BoundedLogitLink),
)
