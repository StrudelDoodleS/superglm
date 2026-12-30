"""Generalised beta of the second kind distributional family (``GB2LSS``).

Entry points: :class:`GB2LSS`, parametrised either by its conditional mean or by
Prentice's log-scale location, with ``scale``, ``shape`` and ``tail`` (``tail > 0``;
``tail = 0`` is the generalised gamma).

Not here: compiled row derivatives and tail integrals
(:mod:`superglm.distributional.kernels._gb2_rows`), distribution functions and moments
(:mod:`superglm.distributional.kernels.gb2`).

Method: McDonald (1984, *Econometrica* 52(3), 647–663); Prentice (1975, *Biometrika*
62(3), 607–614) for the ``(mu, sigma, Q, P)`` coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
)
from superglm.distributional.families._predictors import (
    LocationPredictor,
    MeanPredictor,
    ScalePredictor,
    ShapePredictor,
    TailPredictor,
)
from superglm.distributional.families._response_bounds import ResponseBounds
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.families.generalized_gamma import (
    GeneralizedGammaLSS,
    Parametrisation,
    _validated_scale_floor,
)
from superglm.distributional.family import (
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
)
from superglm.distributional.kernels.gb2 import (
    GB2DomainError,
    GB2Law,
    constant_start,
    with_mean,
)
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.links import LogLink

# Maximum number of rows read by the constant-parameter starting fit.
_START_ROWS = 5000
# Threshold separating a tail without an estimate that moved towards 0 from one that grew large.
_TOWARDS_ZERO = 1.0


@lru_cache(maxsize=64)
def _spec(parametrisation: Parametrisation, scale_floor: float) -> DeclaredScalarSpec:
    # The first three parameters match GeneralizedGammaLSS.
    first = GeneralizedGammaLSS(parametrisation, scale_floor).parameters
    return DeclaredScalarSpec(
        law_key=f"gb2/prentice-{parametrisation}/v1",
        schema_version=1,
        kernel_module="superglm.distributional.kernels.gb2",
        parameters=(
            *first[:2],
            replace(
                first[2],
                description=(
                    "Shape (Q): which side of the log response is longer; "
                    "0 is symmetric, and negative values lengthen the upper tail."
                ),
            ),
            ParameterSpec(
                "tail",
                LogLink(),
                "tail",
                ParameterSupport(lower=0.0),
                label="Tail",
                description=(
                    "Tail (P): how much heavier both tails are than the generalised gamma "
                    "(0 is the generalised gamma)."
                ),
                raising="widens",
            ),
        ),
        response_lower=0.0,
        response_lower_inclusive=False,
        capabilities=FamilyCapabilities(2, False, True, True, False, True, censored_response=True),
        default_prediction_name="conditional_mean",
        # Carrier term: -multiplier * (log(y) + log(2 pi) / 2).
        carrier_rounding_parameters=(LOG_ERROR_UNITS, float(np.log(2.0 * np.pi))),
        supported_operations=(
            "censored_recession",
            "variance",
            "mean_excess",
            "expected_shortfall",
        ),
    )


@dataclass(frozen=True)
class GB2LSS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    MeanPredictor,
    LocationPredictor,
    ScalePredictor,
    ShapePredictor,
    TailPredictor,
):
    """Generalised beta of the second kind for strictly positive responses (``y > 0``).

    Models positive amounts with natural parameters ``(mean | location, scale, shape, tail)``
    in Prentice's (1975) ``(mu, sigma, Q, P)`` coordinates of McDonald's (1984) GB2 (also
    known as the transformed beta or generalised F). At ``tail = 0`` it reduces to the
    generalised gamma (nesting the gamma, Weibull and log-normal); above ``0`` both tails
    decay as powers, nesting the Burr XII (Singh–Maddala), Dagum (Burr III), log-logistic
    (``shape = 0, tail = 1``) and beta-prime.

    The default mean form requires a finite mean:
    ``scale * (sqrt(shape**2 + 2 * tail) - shape) < 2``. The location form admits infinite
    means. :meth:`~superglm.SuperLSS.predict` returns the conditional mean in both forms
    (``inf`` where the location form has no finite mean).

    Parameters
    ----------
    parametrisation : {"mean", "location"}, default="mean"
        Choose ``family.mean(...)`` for the conditional response mean or
        ``family.location(...)`` for Prentice's log-scale location. Declare
        ``family.scale(...)``, ``family.shape(...)`` and ``family.tail(...)`` in either form.
    scale_floor : float, default=0.01
        Nonnegative lower bound on ``scale``. Its default link is
        ``log(scale - scale_floor)``.

    See Also
    --------
    GeneralizedGammaLSS : Boundary law at ``tail = 0``, for responses with no heavier tail.
    LogLogisticLSS : Special case with ``shape = 0`` and ``tail = 1`` held fixed.
    """

    # Compiled row kernels run on the worker pool, so chunk streaming stays on one thread.
    pools_rows: ClassVar[bool] = True
    # Start REML with stronger smoothing than the 0.1 default for families without expected
    # information, preventing shape and tail smooths from running to extremes on the first inner fit.
    starting_lambda: ClassVar[float] = 10.0

    parametrisation: Parametrisation = "mean"
    scale_floor: float = 0.01

    def __post_init__(self) -> None:
        if self.parametrisation not in ("mean", "location"):
            raise ValueError("parametrisation must be 'mean' or 'location'")
        object.__setattr__(self, "scale_floor", _validated_scale_floor(self.scale_floor))
        super().__post_init__()

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by its form
        return _spec(self.parametrisation, self.scale_floor)

    @property
    def _kernel(self) -> Any:
        return GB2Law(self.parametrisation == "mean")

    @property
    def mean_parameter(self) -> str | None:
        return "mean" if self.parametrisation == "mean" else None

    def to_config(self) -> dict[str, Any]:
        own = {"parametrisation": self.parametrisation, "scale_floor": self.scale_floor}
        return {**super().to_config(), **own}

    def _law_rows(self, y: NDArray, plan: Any):
        return multiplied_rows(f"gb2_{self.parametrisation}", y, self._plan(plan, len(y)))

    # -- where a row has a law -----------------------------------------------------------------------

    def has_law(self, theta: NDArray) -> NDArray[np.bool_]:
        """Return per row whether ``theta`` defines a valid GB2 law.

        Always ``True`` in the location form; in the mean form, ``True`` where the mean is finite.
        """
        return self._kernel.has_law(self._theta(theta))

    def with_law(self, theta: NDArray) -> NDArray[np.float64]:
        """Return ``theta`` replaced by a log-normal stand-in (scale 1, shape 0, tail ``1e-8``).

        Used on rows where :meth:`has_law` is ``False`` so downstream evaluators receive valid parameters.
        """
        values = np.array(self._theta(theta))
        values[:, 1:] = 1.0, 0.0, 1e-8
        return values

    @property
    def mean_needs_law(self) -> bool:
        return self.parametrisation == "mean"

    #: Explanation appended to the prediction warning for rows where ``has_law`` is False.
    no_law_reason = (
        "On those rows scale * (sqrt(shape^2 + 2 * tail) - shape) >= 2, so the upper tail is "
        "too heavy for a finite mean to exist. Use GB2LSS(parametrisation='location'), which "
        "defines a distribution on every row, or use simpler terms for scale, shape and tail."
    )

    # -- fitting -------------------------------------------------------------------------------------

    def initialize(self, y: NDArray, plan: Any) -> InitialParameterState:
        """Return constant starting parameters fitted by maximum likelihood on up to ``_START_ROWS`` rows.

        Includes any censoring or truncation bounds in ``plan``; in the mean form, pulls heavy
        starts inside the finite-mean region before converting location to mean.
        """
        response, count = self.validate_likelihood_plan(y, plan), len(y)
        if count > _START_ROWS:
            rows = np.random.default_rng(0).choice(count, _START_ROWS, replace=False)
            response, plan = response[rows], plan.take(rows)
        own = GB2LSS("location", 0.0)
        bound = own.bind_likelihood(response, plan.weights, plan.observation)

        def evaluate(theta: NDArray) -> tuple:
            rows = np.tile(theta, (len(response), 1))
            found = own.evaluate_natural(response, rows, bound, derivative_order=1)
            return found.optimizing_log_likelihood, found.score

        logs = np.log(self._density_response(response, plan.observation))
        start = constant_start(evaluate, logs, plan.multiplier)[None]
        start[0, 1] = max(start[0, 1], 1.05 * self.scale_floor)
        if self.parametrisation == "mean":
            start = with_mean(start, 1.3)
            start[0, 0] = GB2Law(False).mean(start)[0]
        return InitialParameterState(np.tile(start, (count, 1)))

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]:
        """Flag censored rows whose likelihood escapes along ``mean`` or ``location``; never the other three.

        Because ``log Y = mu + sigma * W`` has a log-concave ``W``, the family has a monotone
        likelihood ratio in ``mu`` (and in ``log mean`` at fixed shape parameters), including
        inside any truncation window.
        """
        return np.column_stack((bounds.side != 0, np.zeros((bounds.n_rows, 3), dtype=bool)))

    def limit_disclosure(
        self, names, *, parameter: str, values: NDArray, whole: bool, wrapper: str = "", **_
    ) -> str | None:
        """Return the fit warning when training rows do not separate ``tail`` coefficients ``names`` from 0.

        ``values`` holds the fitted ``parameter`` per row, ``whole`` marks whether ``names`` covers
        every unpenalised coefficient of ``parameter``, and ``wrapper`` names an enclosing wrapper
        such as ``"Hurdle"``. Returns ``None`` for other parameters or when fitted tails are not near 0.
        """
        if parameter != "tail" or np.min(values) >= _TOWARDS_ZERO:
            return None
        form = "" if self.parametrisation == "mean" else "parametrisation='location'"
        label, simpler = (
            f"{wrapper}({name})" if wrapper else name
            for name in ("GB2LSS", f"GeneralizedGammaLSS({form})")
        )
        if whole and np.max(values) < _TOWARDS_ZERO:
            where = "the responses show no heavier tail than a generalised gamma; tail is"
            advice = f"Use {simpler} instead."
        else:
            where = "for part of the data, tail is"
            advice = "Use a simpler tail term, such as merged levels or a constant tail."
        return (
            f"SuperLSS {label} fit: {where} at 0 (or too close to 0 for the data to distinguish), "
            f"so there is no finite estimate for {', '.join(map(repr, names))}. The standard error "
            "is blank, along with intervals that depend on the tail (quantiles, expected "
            f"shortfall); point predictions are unaffected. {advice}"
        )

    def diagnose_repeated_curvature_failure(self, y: NDArray, weights: Any) -> Exception | None:
        """Return a domain diagnosis when a mean-form fit stalls against the infinite-mean boundary."""
        del y, weights
        if self.parametrisation != "mean":
            return None
        return GB2DomainError(
            "The GB2LSS mean-form fit did not converge. A likely cause is rows pressing against "
            "the infinite-mean boundary, where scale * (sqrt(shape^2 + 2 * tail) - shape) "
            "approaches 2 and no finite mean exists. Fit GB2LSS(parametrisation='location') when "
            "the upper tail may have no finite mean."
        )

    # -- functionals ---------------------------------------------------------------------------------

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y - v | Y > v]`` per row, or ``inf`` where the location form has no finite mean."""
        return self._kernel.mean_excess(v, self._theta(theta))


_register_likelihood_reuse_contract(
    GB2LSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink,),
)

__all__ = ["GB2LSS"]
