"""Log-logistic severity with scale/median and positive tail exponent."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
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
    log_logistic_mean_excess,
    on_positive_support,
)
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.links import LogLink

_SPEC = DeclaredScalarSpec(
    law_key="log-logistic/scale-tail/v1",
    schema_version=1,
    kernel_module="superglm.distributional.kernels.log_logistic",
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
            ("scale", "Scale: the median of the response.", None),
            (
                "shape",
                "Shape: the larger it is, the tighter the response around its median.",
                "narrows",
            ),
        )
    ),
    response_lower=0.0,
    response_lower_inclusive=False,
    capabilities=FamilyCapabilities(2, False, True, True, False, True, censored_response=True),
    default_prediction_name="conditional_mean",
    carrier_rounding_parameters=(LOG_ERROR_UNITS, 0.0),  # -mass*log(y), no constant term
    supported_operations=(
        "censored_recession",
        "cdf",
        "quantile",
        "default_prediction",
        "variance",
        "log_window_probability",
        "predictor_curvature_directional_derivative",
        "predictor_curvature_second_directional_derivative",
    ),
)


def initialize_parameters(y, plan):
    return positive_endpoint_start(y, plan, scale_factor=1.0)


@dataclass(frozen=True)
class LogLogisticLSS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredWindowMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    ScalePredictor,
    ShapePredictor,
):
    """Log-logistic (Fisk) severity model on ``y > 0`` with scale and shape predictors.

    Declare ``family.scale(...)`` and ``family.shape(...)``. Both use log
    links; ``scale`` is the median and ``shape`` controls concentration around
    the median (larger ``shape`` means a tighter distribution and lighter
    tail). Mean and variance are finite for ``shape > 1`` and ``shape > 2``
    respectively. Does not supply expected information or expected shortfall.
    """

    spec: ClassVar[DeclaredScalarSpec] = _SPEC
    # On the log-response scale, spread is 1 / shape (read by ``layout.is_spread``).
    spread: ClassVar[str] = "shape"
    # Start REML with stronger smoothing than the 0.1 default for families without expected
    # information, matching GB2LSS so shape smooths stay bounded beside sparse levels on the
    # first inner fit.
    starting_lambda: ClassVar[float] = 10.0
    # Keep the 0.1 default when any row is truncated, where starting at 10.0 can prevent
    # convergence or require substantially more passes.
    truncated_start: ClassVar[float] = 0.1

    def _law_rows(self, y, plan):
        return multiplied_rows("log_logistic", y, self._plan(plan, len(y)))

    def initialize(self, y, plan):
        return initialize_parameters(self.validate_likelihood_plan(y, plan), plan)

    def mean_excess(self, v, theta):
        """``E[Y - v | Y > v]`` per row, ``inf`` for ``shape <= 1``."""
        values = self._theta(theta)
        amount = finite_amounts(v, len(values))
        return on_positive_support(
            amount,
            lambda rows: self.default_prediction(values[rows]),
            lambda rows: log_logistic_mean_excess(amount[rows], values[rows, 0], values[rows, 1]),
        )

    def censored_recession(self, bounds):
        """Censored probabilities are strictly monotone in the scale.

        With F(y)=expit(a log(y/s)), d² log f/(dy ds) =
        2 a² F(y)(1-F(y))/(s y) > 0. This monotone likelihood ratio
        survives conditioning on any fixed truncation interval, so a level
        censored on one side has no finite scale optimum. Shape's direction
        depends on y/s, so it is not declared. The scan checks the actual link.
        """
        return np.column_stack((bounds.side != 0, np.zeros(bounds.n_rows, dtype=bool)))


_register_likelihood_reuse_contract(
    LogLogisticLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
)
