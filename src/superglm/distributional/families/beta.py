"""Beta distributional family (``BetaLSS``) for shares in ``(0, 1)``, with optional point masses at 0 and 1.

The sole entry point is :class:`BetaLSS`, parametrised by ``mean`` and ``precision`` on
the interior ``(0, 1)`` plus ``zero_odds`` (when ``zeros=True``) and ``one_odds`` (when
``ones=True``).

Not here: compiled row-likelihood derivatives, incomplete-beta tails and quantiles live
in ``superglm.distributional.kernels.beta``; closed-form CRPS lives in
``superglm.distributional.checks.scores``.

Method: Mean-and-precision beta regression follows Ferrari and Cribari-Neto (2004,
doi:10.1080/0266476042000214501). Point masses at 0 and 1 and the factorisation into
separate discrete and beta likelihoods follow Ospina and Ferrari (2010,
arXiv:0705.0700; 2012, arXiv:1103.2372). Modelling both masses as a baseline-category
multinomial with ``(0, 1)`` as the reference follows Kosmidis and Zeileis (2025,
arXiv:2409.07233, sections 1.2 and 4.7).
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar, NamedTuple

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.families._base import immutable, readonly, validated_response
from superglm.distributional.families._compiled_rows import (
    LawRows,
    NaturalDerivatives,
    multiplied_rows,
)
from superglm.distributional.families._declared import (
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
)
from superglm.distributional.families._links import BoundedLogitLink
from superglm.distributional.families._predictors import BetaPredictors, MeanPredictor
from superglm.distributional.family import (
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    family_label,
)
from superglm.distributional.kernels._common import whole_rows
from superglm.distributional.kernels._declared_adapter import ScalarJetResult
from superglm.distributional.kernels._mean_excess import finite_amounts
from superglm.distributional.kernels.beta import (
    beta_quantile,
    log_beta_tail,
    log_beta_window,
    natural_derivatives,
    row_jets,
    shapes,
    share_table,
)
from superglm.distributional.kernels.multinomial import evaluate_multinomial_rows
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.links import Link, LogLink, between_walls

_POSITIVE = ParameterSupport(lower=0.0)


def _odds(name: str, amount: int) -> ParameterSpec:
    return ParameterSpec(
        name,
        LogLink(),
        "mean",
        _POSITIVE,
        "fisher",
        label=f"Odds of exactly {amount}",
        description=f"Odds of an exact {amount} against a value strictly between 0 and 1.",
        raising="neither",
    )


@lru_cache(maxsize=4)
def _spec(zeros: bool, ones: bool) -> DeclaredScalarSpec:
    mean = "Mean of the values strictly between 0 and 1." if zeros or ones else None
    return DeclaredScalarSpec(
        law_key=f"beta/mean-precision/{'zeros' * zeros}{'ones' * ones}/v1",
        schema_version=1,
        kernel_module="superglm.distributional.kernels.beta",
        parameters=(
            ParameterSpec(
                "mean",
                BoundedLogitLink(0.0, 1.0),
                "mean",
                # Closed: the link can round onto 0 or 1; ``_theta`` moves boundary values strictly inside.
                ParameterSupport(0.0, 1.0, lower_inclusive=True, upper_inclusive=True),
                "fisher",
                label="Mean between 0 and 1" if zeros or ones else "Mean",
                description=mean or "The mean: the expected value of the response.",
                raising="neither" if zeros or ones else None,
            ),
            ParameterSpec(
                "precision",
                LogLink(),
                "precision",
                _POSITIVE,
                "fisher",
                label="Precision",
                description=(
                    "Precision: larger values narrow the spread; between 0 and 1, "
                    "variance = mean * (1 - mean) / (1 + precision)."
                ),
                raising="narrows",
            ),
            *([_odds("zero_odds", 0)] * zeros),
            *([_odds("one_odds", 1)] * ones),
        ),
        response_lower=0.0,
        response_lower_inclusive=zeros,
        capabilities=FamilyCapabilities(2, True, True, True, False, True),
        default_prediction_name="conditional_mean",
        carrier_rounding_parameters=(LOG_ERROR_UNITS, 0.0),  # -mass (log y + log(1 - y))
    )


class _Law(NamedTuple):
    """Per-row beta parameters on ``(0, 1)`` and probabilities of 0, ``(0, 1)`` and 1."""

    mean: NDArray[np.float64]
    precision: NDArray[np.float64]
    zero: NDArray[np.float64]
    inside: NDArray[np.float64]
    one: NDArray[np.float64]


@dataclass(frozen=True)
class BetaLSS(NaturalDerivatives, DeclaredScalarFamily, MeanPredictor, BetaPredictors):
    """Beta distributional family for shares in ``(0, 1)``, with optional point masses at 0 and 1.

    Models continuous shares strictly between 0 and 1 with a beta distribution
    parametrised by ``mean`` (logit link) and ``precision`` (log link, where larger
    values narrow the spread and the interior variance is
    ``mean * (1 - mean) / (1 + precision)``). Setting ``zeros=True`` or ``ones=True``
    adds point-mass odds predictors ``zero_odds`` and ``one_odds`` (log link), defined
    as ``P(Y = 0) / P(0 < Y < 1)`` and ``P(Y = 1) / P(0 < Y < 1)``.

    :meth:`SuperLSS.predict` returns the overall expected value including any point
    masses, ``(one_odds + mean) / (1 + zero_odds + one_odds)`` (omitting absent odds),
    and :meth:`SuperLSS.predict_zero` returns the boundary probabilities (``zero``, plus
    ``one`` when ``ones=True``). The boundary masses are separate processes from the
    interior beta law; where 0 or 1 is only the end of one continuous scale, such as a
    capped test score, a censored law is more natural.

    Parameters
    ----------
    zeros : bool, default=False
        Allow exact 0 responses and add the ``zero_odds`` predictor.
    ones : bool, default=False
        Allow exact 1 responses and add the ``one_odds`` predictor.

    See Also
    --------
    DirichletLSS : Three or more strictly positive shares that sum to 1.
    Hurdle : A point mass at 0 beside a positive response law.
    """

    zeros: bool = False
    ones: bool = False

    stacked_curvature_directions: ClassVar[bool] = True
    diagnoses_any_curvature_fallback: ClassVar[bool] = True
    default_prediction_name: ClassVar[str] = "conditional_mean"

    def __post_init__(self) -> None:
        for name in ("zeros", "ones"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be True or False.")
        object.__setattr__(self, "_parameters", deepcopy(self.spec.parameters))

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by its masses
        return _spec(self.zeros, self.ones)

    @property
    def point_masses(self) -> tuple[float, ...]:
        """Response values that carry a point mass: 0, 1, both or none."""
        return (0.0,) * self.zeros + (1.0,) * self.ones

    @property
    def class_predictors(self) -> slice | None:
        """Slice of odds predictors scanned jointly for separation against ``(0, 1)``, or ``None``."""
        return slice(2, None) if self.zeros and self.ones else None

    @property
    def response_support(self) -> ParameterSupport:
        return ParameterSupport(0.0, 1.0, lower_inclusive=self.zeros, upper_inclusive=self.ones)

    @property
    def mean_parameter(self) -> str | None:
        return None if self.point_masses else "mean"

    def to_config(self) -> dict[str, Any]:
        return {**super().to_config(), "zeros": self.zeros, "ones": self.ones}

    @property
    def rating_notes(self) -> tuple[str, ...]:
        """Return rating-table notes explaining how the overall mean combines with point masses."""
        if not self.point_masses:
            return ()
        top = "(one_odds + mean)" if self.ones else "mean"
        below = " + ".join(["1"] + ["zero_odds"] * self.zeros + ["one_odds"] * self.ones)
        return (
            "mean and precision apply to values strictly between 0 and 1. "
            f"The overall expected share is {top} / ({below}); read mean with "
            "predict_parameters() where it has no table.",
        )

    # -- the response ----------------------------------------------------------------------------

    def _response(self, y, observation=None, weights=None) -> NDArray[np.float64]:
        message = "BetaLSS needs a finite number in every row"
        with contextlib.suppress(TypeError, ValueError):
            missing = np.count_nonzero(~np.isfinite(np.asarray(y, dtype=np.float64)))
            message += f" ({missing} of {np.size(y)} non-finite); drop or fill those rows"
        response = validated_response(y, observation, weights, message=message)
        zero, one = response == 0.0, response == 1.0
        outside, n = (response < 0.0) | (response > 1.0), len(response)
        positions = np.arange(n) if weights is None else weights.input_positions
        if outside.any():
            low, high = response.min(), response.max()
            percent = " If these are percentages, divide them by 100." * bool(
                low >= 0.0 and 2.0 < high <= 100.0
            )
            raise ValueError(
                f"BetaLSS models shares between 0 and 1; found {outside.sum()} of {n} outside "
                f"[0, 1] (smallest {low:g}, largest {high:g}; first at input row "
                f"{positions[np.argmax(outside)]}).{percent} Rescale values from another range "
                "to [0, 1], or choose another family."
            )
        found = [
            f"{at.sum()} of {n} at exactly {end} (first at input row {positions[np.argmax(at)]})"
            for end, at, taken in ((0, zero, self.zeros), (1, one, self.ones))
            if at.any() and not taken
        ]
        if found:
            needed = BetaLSS(bool(self.zeros or zero.any()), bool(self.ones or one.any()))
            raise ValueError(
                f"Found {' and '.join(found)}, which a beta law on (0, 1) cannot generate "
                f"without a point mass there. Use {needed!r}."
            )
        return response

    def __repr__(self) -> str:
        return f"BetaLSS({', '.join(f'{name}=True' for name in ('zeros', 'ones') if getattr(self, name))})"

    @property
    def _kernel(self) -> Any:
        return self

    @staticmethod
    def carrier(y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
        """Return ``-multiplier * (log y + log(1 - y))`` on ``(0, 1)``, and 0 on a point mass."""
        return -multiplier * share_table(y, False, False).sum(axis=0)

    def _theta(self, theta, n_observations=None) -> NDArray[np.float64]:
        """Return validated natural parameters, nudging any ``mean`` rounded onto 0 or 1 strictly inside ``(0, 1)``."""
        values = np.array(super()._theta(theta, n_observations))
        values[:, 0] = between_walls(values[:, 0], 0.0, 1.0)
        return values

    # -- the likelihood --------------------------------------------------------------------------

    def _table(self, y: NDArray) -> NDArray[np.float64]:
        return share_table(y, self.zeros, self.ones)

    def density_jets(self, y, theta, multiplier, *, order: int) -> ScalarJetResult:
        """Return natural-coordinate row log-likelihoods and derivatives up to ``order`` (at most 2)."""
        jets = row_jets(self._table(y), theta, multiplier, order)
        valid = np.isfinite(jets[0])
        for jet in jets[1:]:
            valid &= whole_rows(np.isfinite(jet))
        return ScalarJetResult(jets, np.zeros(len(y)), valid)

    def _law_rows(self, y: NDArray[np.float64], plan) -> LawRows:
        return multiplied_rows("beta", self._table(y), self._plan(plan, len(y)))

    def _natural_derivatives(self, theta: NDArray, plan, order: int) -> NDArray[np.float64]:
        return natural_derivatives(self._table(plan.exact_response), theta, plan.multiplier, order)

    def expected_information_natural(self, theta: NDArray, plan) -> NDArray[np.float64]:
        """Return closed-form expected Fisher information per row in natural coordinates (Ospina and Ferrari 2010, arXiv:0705.0700, eq. 5).

        Because the natural Hessian is linear in ``log y``, ``log(1 - y)`` and the boundary
        indicators, evaluating the negated row kernel Hessian at their expectations —
        ``psi(a) - psi(p)`` and ``psi(b) - psi(p)`` inside, weighted by ``P(0 < Y < 1)``,
        and the three probabilities for the discrete part — gives the closed form directly.
        """
        values = self._theta(theta)
        plan, law, k = self._plan(plan, len(values)), self._law(values), values.shape[1]
        a, b = shapes(law.mean, law.precision)
        logs = np.array([special.digamma(a), special.digamma(b)]) - special.digamma(law.precision)
        result = np.zeros((len(values), k * (k + 1) // 2))
        result[:, [0, 1, k]] = -row_jets(logs, values[:, :2], plan.multiplier * law.inside, 2)[2]
        if k > 2:
            chances = np.column_stack(
                [(law.zero, law.one)[int(at)] for at in self.point_masses] + [law.inside]
            )
            masses = evaluate_multinomial_rows(chances, values[:, 2:], plan.multiplier)[2]
            result[:, -masses.shape[1] :] = -masses
        return immutable(result)

    def initialize(self, y: NDArray, plan) -> InitialParameterState:
        response = self.validate_likelihood_plan(y, plan)
        mass, zero, one = plan.multiplier, response == 0.0, response == 1.0
        inside = ~(zero | one)
        if not inside.any():
            raise ValueError(
                "Every response is 0 or 1, leaving no interior shares for BetaLSS to fit. "
                "Use SuperGLM(family=Binomial()) for binary outcomes."
            )
        own, amounts = mass[inside], response[inside]
        mean = np.clip(np.average(amounts, weights=own), 2.0**-52, 1.0 - 2.0**-52)
        variance = np.average((amounts - mean) ** 2, weights=own)
        precision = max(mean * (1.0 - mean) / variance - 1.0, 0.1) if variance > 0.0 else 1e4
        seen, least = own.sum(), 0.5 * mass.min()
        odds = [
            max(mass @ at, least) / seen for at, on in ((zero, self.zeros), (one, self.ones)) if on
        ]
        return InitialParameterState(
            np.tile([mean, min(precision, 1e4), *odds], (len(response), 1))
        )

    # -- levels without a mass or without an inside value ----------------------------------------

    def response_boundaries(self, links: Sequence[Link]) -> tuple[tuple[str, ...], ...]:
        """Return per-predictor separation boundaries reachable only at infinite linear predictor.

        When a point mass is enabled, ``mean`` and ``precision`` separate where no row lies
        strictly between 0 and 1, while each log-link odds predictor separates both where its
        boundary value is absent (odds to 0) and where no interior value occurs (odds to infinity).
        """
        if not self.point_masses:
            return ((),) * len(links)
        odds = [("zero", "one") if isinstance(link, LogLink) else () for link in links[2:]]
        return (("zero",), ("zero",), *odds)

    def predictor_responses(self, y: NDArray) -> NDArray[np.float64]:
        """Return one separation-scan response column per predictor.

        ``mean`` and ``precision`` observe only interior rows (``NaN`` on masses); each odds
        predictor observes 1 on its own mass, 0 on interior rows and ``NaN`` on the other mass.
        """
        y = np.asarray(y, dtype=np.float64)
        inside = (y > 0.0) & (y < 1.0)
        own = np.where(inside, 0.5, np.nan)
        odds = [np.where(y == at, 1.0, np.where(inside, 0.0, np.nan)) for at in self.point_masses]
        return np.column_stack((own, own, *odds))

    @property
    def separation_note(self) -> str:
        """Explain what ``'all 0'`` and ``'all 1'`` mean in a separation warning for ``BetaLSS``."""
        return (
            "For BetaLSS, 'all 0' on mean or precision means no training row there lies strictly "
            "between 0 and 1; on zero_odds or one_odds, 'all 0' means no row there is exactly 0 "
            "(or 1), and 'all 1' means none lies strictly between 0 and 1. A level listed under "
            "both holds only the other boundary value."
        ) * bool(self.point_masses)

    @property
    def run_to(self) -> dict[int, tuple[float, ...]]:
        """Return boundary values each predictor can approach at the limit: 0 for each odds predictor."""
        return {index: (0.0,) for index in range(2, len(self.parameters))}

    def limit_notes(
        self, theta: NDArray, y: NDArray, plan, log_likelihood: float
    ) -> tuple[str, ...]:
        """Return fit warnings for enabled point masses absent from ``y`` whose fitted odds vanished."""
        del plan, log_likelihood
        absent = [
            at
            for at, odds in zip(self.point_masses, theta[:, 2:].T, strict=True)
            if not (y == at).any() and odds.sum() < 0.01
        ]
        return tuple(
            f"SuperLSS {family_label(self)} fit: none of the {len(y)} values is exactly {at:g}, "
            "so its odds approached 0 with no finite estimate. Omit "
            f"{'ones' if at else 'zeros'}=True if that boundary cannot occur."
            for at in absent
        )

    # -- the law's functions ---------------------------------------------------------------------

    def _law(self, theta: NDArray) -> _Law:
        values = self._theta(theta)
        odds = np.zeros((len(values), 2))
        odds[:, [int(at) for at in self.point_masses]] = values[:, 2:]
        whole = 1.0 + odds.sum(axis=1)
        return _Law(values[:, 0], values[:, 1], odds[:, 0] / whole, 1.0 / whole, odds[:, 1] / whole)

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        law = self._law(theta)
        return readonly(law.one + law.inside * law.mean)

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """Return ``Var(Y | theta)`` per row via the law of total variance across 0, ``(0, 1)`` and 1 without subtraction."""
        zero, inside, one = (law := self._law(theta)).zero, law.inside, law.one
        m, n = law.mean, 1.0 - law.mean
        between = zero * inside * m * m + inside * one * n * n + zero * one
        return readonly(inside * m * n / (1.0 + law.precision) + between)

    def zero_chances(self, theta: NDArray) -> dict[str, NDArray[np.float64]]:
        """Return boundary probabilities per row: ``"zero"`` for ``P(Y = 0)``, plus ``"one"`` for ``P(Y = 1)`` when ``ones=True``."""
        law = self._law(theta)
        return {"zero": law.zero, **({"one": law.one} if self.ones else {})}

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``P(Y <= y)`` per row."""
        law = self._law(theta)
        y = np.broadcast_to(np.asarray(y, dtype=np.float64), law.mean.shape)
        below = special.betainc(*shapes(law.mean, law.precision), np.clip(y, 0.0, 1.0))
        chance = np.minimum(law.zero + law.inside * below, 1.0)
        return readonly(np.where(y < 0.0, 0.0, np.where(y >= 1.0, 1.0, chance)))

    def cdf_left_limit(self, y, theta: NDArray, weights=None) -> NDArray[np.float64]:
        """Return ``P(Y < y)`` per row."""
        law = self._law(theta)
        y = np.broadcast_to(np.asarray(y, dtype=np.float64), law.mean.shape)
        below = np.where(y == 1.0, law.zero + law.inside, self.cdf(y, theta))
        return readonly(np.where(y <= 0.0, 0.0, below))

    def log_window_probability(self, lower, upper, theta: NDArray, weights=None):
        """Return ``log P(lower < Y <= upper)`` per row using log-scale tail evaluation.

        Refuses non-unit prior ``weights`` because an average of beta shares is not beta.
        """
        if weights is not None and not np.all(np.asarray(weights) == 1.0):
            raise UnsupportedLikelihoodContractError(
                f"{family_label(self)} {self.prior_weight_refusal}"
            )
        law = self._law(theta)
        low, high = (
            np.broadcast_to(np.asarray(v, dtype=float), law.mean.shape) for v in (lower, upper)
        )
        inside = log_beta_window(np.clip(low, 0.0, 1.0), np.clip(high, 0.0, 1.0), *shapes(*law[:2]))
        with np.errstate(divide="ignore"):
            result = np.log(law.inside) + inside
            for at, chance in ((0.0, law.zero), (1.0, law.one)):
                held = np.where((low < at) & (at <= high), chance, 0.0)
                result = np.logaddexp(result, np.log(held))
        return readonly(np.minimum(result, 0.0))

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return the smallest ``y`` with ``P(Y <= y) >= p`` per row for ``p`` strictly inside ``(0, 1)``.

        Returns 0 up to ``P(Y = 0)``, 1 above ``1 - P(Y = 1)`` and the interior beta quantile in between.
        """
        law = self._law(theta)
        p = np.broadcast_to(np.asarray(p, dtype=np.float64), law.mean.shape)
        if not np.all((p > 0.0) & (p < 1.0)):
            raise ValueError("quantile probabilities must lie strictly inside (0, 1)")
        below, above = (p - law.zero) / law.inside, ((1.0 - p) - law.one) / law.inside
        parts = np.clip(below, 0.0, 1.0), np.clip(above, 0.0, 1.0)
        found = beta_quantile(*parts, *shapes(*law[:2]))
        found = np.where(self.ones & (above < 0.0), 1.0, found)
        return readonly(np.where(self.zeros & (below <= 0.0), 0.0, found))

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y - v | Y > v]`` per row, or ``NaN`` for ``v >= 1`` where no response lies above ``v``.

        Evaluates ``(1 - v) - E[1 - Y | Y > v]`` to avoid cancellation near 1, using
        ``E[1 - Y; Y > v] = (1 - mean) P(Y' > v)`` on ``(0, 1)`` with ``Y' ~ Beta(a, b + 1)``.
        """
        law = self._law(theta)
        v = finite_amounts(v, len(law.mean))
        at = np.clip(v, 0.0, np.nextafter(1.0, 0.0))
        a, b = shapes(*law[:2])
        with np.errstate(divide="ignore"):
            inside, one = np.log(law.inside), np.log(law.one)
        above = np.logaddexp(inside + log_beta_tail(at, a, b, upper=True), one)
        short = inside + log_beta_tail(at, a, b + 1.0, upper=True) - above
        excess = np.maximum((1.0 - at) - (1.0 - law.mean) * np.exp(short), 0.0)
        below = law.one + law.inside * law.mean - v
        return readonly(np.where(v < 0.0, below, np.where(v >= 1.0, np.nan, excess)))

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return the tail average of quantiles above ``p`` per row, equal to ``E[Y | Y > q_p]`` where ``q_p`` carries no mass."""
        q = self.quantile(p, theta)
        above = np.exp(self.log_window_probability(q, np.inf, theta))
        # Clamp P(Y > q_p) / (1 - p) to 1: a quantile rounded below 1 can leave more than 1 - p above it.
        over = np.minimum(above / (1.0 - np.asarray(p, dtype=np.float64)), 1.0)
        with np.errstate(invalid="ignore"):
            return readonly(np.where(q >= 1.0, 1.0, q + over * self.mean_excess(q, theta)))


_register_likelihood_reuse_contract(
    BetaLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(BoundedLogitLink,),
)

__all__ = ["BetaLSS"]
