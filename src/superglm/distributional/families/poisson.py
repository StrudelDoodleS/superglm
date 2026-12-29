"""Poisson count family with a single log-linked mean predictor."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from superglm._count_lattice import _not_a_whole_number
from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredDistributionMixin,
    DeclaredInformationMixin,
    DeclaredPredictionMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
)
from superglm.distributional.families._predictors import MeanPredictor
from superglm.distributional.family import (
    _MEAN_DESCRIPTION,
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
)
from superglm.distributional.likelihood_identity import LGAMMA_ERROR_UNITS
from superglm.links import LogLink

_SPEC = DeclaredScalarSpec(
    law_key="poisson/mean/v1",
    schema_version=1,
    kernel_module="superglm.distributional.kernels.poisson",
    parameters=(
        ParameterSpec(
            "mean",
            LogLink(),
            "mean",
            ParameterSupport(lower=0.0),
            "observed",
            label="Mean",
            description=_MEAN_DESCRIPTION,
        ),
    ),
    response_lower=0.0,
    response_lower_inclusive=True,
    capabilities=FamilyCapabilities(2, True, True, True, False, True),
    default_prediction_name="conditional_mean",
    carrier_rounding_parameters=(LGAMMA_ERROR_UNITS, 1.0),  # Carrier is -m * lgamma(y + 1).
    supported_operations=(
        "cdf",
        "quantile",
        "default_prediction",
        "variance",
        "expected_information_natural",
        "predictor_curvature_directional_derivative",
        "predictor_curvature_second_directional_derivative",
    ),
)


@dataclass(frozen=True)
class PoissonLS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredInformationMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    MeanPredictor,
):
    """Poisson count distribution for ``SuperLSS`` with a single log-linked ``mean`` predictor.

    Models non-negative integer counts with variance equal to the mean. Used
    as the count component inside :func:`ZIP` or as the base of :class:`Hurdle`,
    and also fits standalone Poisson models through ``SuperLSS``. Non-unit
    prior weights are refused; pass whole counts with a log offset on ``mean``,
    or use ``weight_semantics="case"`` or ``"frequency"``.

    See Also
    --------
    NegativeBinomialLS : Count family with a separate overdispersion (``theta``) predictor.
    ZIP : Zero-inflated Poisson family, with an ``extra_zero`` predictor or ``tied=True``.
    Hurdle : Pair a zero-probability predictor with a zero-truncated count or positive law.
    """

    spec: ClassVar[DeclaredScalarSpec] = _SPEC
    prior_weight_refusal: ClassVar[str] = (
        "does not support non-unit prior weights. Pass whole counts with a log offset on "
        "mean, or use weight_semantics='case' or 'frequency'."
    )
    count_response: ClassVar[bool] = True
    default_prediction_parameters: ClassVar[tuple[str, ...]] = ("mean",)
    mean_parameter: ClassVar[str] = "mean"
    # All-zero levels leave the coefficient step once their mean approaches zero (``solver._seen``).
    vanishes_at_walls: ClassVar[tuple[int, ...]] = (0,)

    def _response(self, y, observation=None, weights=None):
        response = super()._response(y, observation, weights)
        broken = _not_a_whole_number(response)
        if np.any(broken):
            raise ValueError(
                f"Expected whole counts, got y = {response[broken][0]!r}. Pass raw whole counts "
                "with a log offset on mean rather than rates."
            )
        return response

    def _law_rows(self, y, plan):
        return multiplied_rows("poisson", y, self._plan(plan, len(y)))

    def initialize(self, y, plan):
        mean = np.average(self.validate_likelihood_plan(y, plan), weights=plan.multiplier)
        return InitialParameterState(np.full((len(y), 1), max(mean, 0.1 / len(y))))

    def response_boundaries(self, links):
        return (("zero",) if isinstance(links[0], LogLink) else (),)

    def survival(self, y, theta, weights=None):
        return self._kernel.tail(y, self._theta(theta), above=True)

    def cdf_left_limit(self, y, theta, weights=None):
        return self.cdf(np.nextafter(y, -np.inf), theta)


_register_likelihood_reuse_contract(
    PoissonLS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
)
