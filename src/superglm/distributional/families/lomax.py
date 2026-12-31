"""Lomax severity with positive scale and unrestricted positive tail exponent."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredDistributionMixin,
    DeclaredInformationMixin,
    DeclaredPredictionMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
    positive_endpoint_start,
)
from superglm.distributional.families._predictors import ScalePredictor, ShapePredictor
from superglm.distributional.family import (
    FamilyCapabilities,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
)
from superglm.distributional.kernels._mean_excess import (
    finite_amounts,
    lomax_mean_excess,
    on_positive_support,
)
from superglm.links import LogLink

_SPEC = DeclaredScalarSpec(
    law_key="lomax/scale-tail/v1",
    schema_version=1,
    kernel_module="superglm.distributional.kernels.lomax",
    parameters=tuple(
        ParameterSpec(
            name,
            LogLink(),
            name,
            ParameterSupport(lower=0.0),
            "observed",
            label=name.capitalize(),
            description=description,
            raising=raising,
        )
        for name, description, raising in (
            ("scale", "Scale: stretches every response by the same factor.", None),
            ("shape", "Shape: the larger it is, the lighter the tail.", "narrows"),
        )
    ),
    response_lower=0.0,
    response_lower_inclusive=True,
    capabilities=FamilyCapabilities(2, True, True, True, False, True, censored_response=True),
    default_prediction_name="conditional_mean",
    carrier_rounding_parameters=(0, 0.0),  # identically zero, no transcendental error
    supported_operations=(
        "censored_recession",
        "log_window_probability",
        "predictor_curvature_directional_derivative",
        "predictor_curvature_second_directional_derivative",
        "cdf",
        "quantile",
        "default_prediction",
        "variance",
        "expected_information_natural",
        "expected_shortfall",
    ),
)


def initialize_parameters(y, plan):
    return positive_endpoint_start(y, plan, scale_factor=1 / (np.sqrt(2) - 1))


@dataclass(frozen=True)
class LomaxLSS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredInformationMixin,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    ScalePredictor,
    ShapePredictor,
):
    """Lomax (Pareto Type II) severity model on ``y >= 0`` with scale and shape predictors.

    Declare ``family.scale(...)`` and ``family.shape(...)``. Both use log
    links; ``scale`` stretches the response proportionally and ``shape`` is the
    tail exponent (larger ``shape`` means a lighter tail). The mean
    ``scale / (shape - 1)`` is finite for ``shape > 1`` and the variance is
    finite for ``shape > 2``.
    """

    spec: ClassVar[DeclaredScalarSpec] = _SPEC
    #: Predictor indices of ``(scale, shape)``, which diverge together towards the
    #: exponential limit (``link_predictors.draw_the_tail_index``).
    tail_pair: ClassVar[tuple[int, int]] = (0, 1)

    def limit_disclosure(self, names, **fitted) -> str:
        """Return the fit warning when shape coefficients ``names`` diverge to the exponential limit."""
        listed = ", ".join(repr(name) for name in names)
        return (
            "SuperLSS LomaxLSS fit: the responses have no heavier tail than an exponential "
            f"distribution, so the tail shape has no finite estimate for {listed} and its "
            "standard error is blank; the standard error of scale on those rows takes the "
            "shape as fitted. Predictions and simulated totals are unaffected (draws hold "
            "the shape at its fitted value); use GammaLS(), which includes the exponential "
            "distribution, to estimate the scale with finite standard errors."
        )

    def _law_rows(self, y, plan):
        return multiplied_rows("lomax", y, self._plan(plan, len(y)))

    def initialize(self, y, plan):
        response = self.validate_likelihood_plan(y, plan)
        return initialize_parameters(response, plan)

    def mean_excess(self, v, theta):
        """``E[Y - v | Y > v] = (scale + v)/(shape - 1)`` per row, ``inf`` for ``shape <= 1``."""
        values = self._theta(theta)
        amount = finite_amounts(v, len(values))
        return on_positive_support(
            amount,
            lambda rows: self.default_prediction(values[rows]),
            lambda rows: lomax_mean_excess(amount[rows], values[rows, 0], values[rows, 1]),
        )

    def censored_recession(self, bounds):
        """One-sided censored levels escape in scale, including after truncation.

        At fixed shape a, d² log f/(dy ds) = (a+1)/(s+y)² > 0.
        Thus the conditional law on any fixed truncation interval has a
        strict monotone likelihood ratio in s: right-tail probabilities rise
        and left-tail probabilities fall. Their suprema occur only at a scale
        endpoint. The existing scan owns link-endpoint and warn/error policy.
        Shape flags are not asserted: their direction is opposite to the
        built-in scan's convention for partially open links.
        """
        return np.column_stack((bounds.side != 0, np.zeros(bounds.n_rows, dtype=bool)))


_register_likelihood_reuse_contract(
    LomaxLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
)
