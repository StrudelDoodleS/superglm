"""Two-component gamma mixture distributional family (``GammaMixtureLSS``) parametrised by its overall mean.

Each positive response comes from one of two unobserved gamma groups, with either a shared
coefficient of variation (``scale``) or separate ones (``low_scale`` and ``high_scale``).
Per-group distribution functions delegate to :class:`~superglm.GammaLS`.

Not here: generated row-law derivatives (``tools/generate_severity_families.py``), and group
splitting, posterior group probabilities, quantile root finding and starting heuristics
(``superglm.distributional.kernels.gamma_mixture``).
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from math import comb
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._base import readonly
from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
)
from superglm.distributional.families._links import BoundedLogitLink
from superglm.distributional.families._predictors import (
    MeanPredictor,
    MixturePredictors,
    ScalePredictor,
)
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.family import (
    _MEAN_DESCRIPTION,
    COMPLETE_OBSERVATION,
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    family_label,
)
from superglm.distributional.kernels._declared_adapter import ScalarJetResult
from superglm.distributional.kernels._mean_excess import finite_amounts
from superglm.distributional.kernels.gamma_mixture import (
    high_chance,
    log_scale_density,
    quantile_between,
    split_groups,
    two_group_start,
    varying_share_start,
)
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.distributional.response import validated_response_array
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.links import LogLink, between_walls

_GAMMA = GammaLS()
_TOP = np.array(np.inf)
_POSITIVE = ParameterSupport(lower=0.0)
# Default scale_floor when each group has its own CV and none is passed.
_SEPARATE_FLOOR = 0.05
# Maximum rows sampled when building the varying-share start.
_START_ROWS = 5000
# Unfloored CV threshold below which a fitted group scale counts as collapsing towards zero.
_RUNAWAY_CV = 1e-3
# Narrow-CV cutoff below which a floor-bound group counts its nearby responses.
_NARROW_CV = 0.2
# Threshold in CVs for reporting close group means: with one CV, high_share survives only
# through the third moment, which scales with the cube of this separation.
_CLOSE_MEANS = 0.5


def _scale(name: str, link: Any, support: ParameterSupport, group: str) -> ParameterSpec:
    return ParameterSpec(
        name,
        link,
        "scale",
        support,
        label="CV" if name == "scale" else name.capitalize().replace("_scale", " CV"),
        description=f"Coefficient of variation (CV): standard deviation ÷ mean inside {group}.",
        raising="widens",
    )


@lru_cache(maxsize=64)
def _spec(shared_scale: bool, floor: float) -> DeclaredScalarSpec:
    above = (
        (LowerBoundedLogLink(floor), ParameterSupport(floor, lower_inclusive=True))
        if floor
        else (LogLink(), _POSITIVE)
    )
    scales = (
        (_scale("scale", *above, "each group (shared)"),)
        if shared_scale
        else (
            _scale("low_scale", *above, "the smaller group"),
            _scale("high_scale", *above, "the larger group"),
        )
    )
    return DeclaredScalarSpec(
        law_key="gamma-mixture/overall-mean/v1",
        schema_version=1,
        kernel_module="superglm.distributional.kernels.gamma_mixture",
        parameters=(
            ParameterSpec(
                "mean", LogLink(), "mean", _POSITIVE, label="Mean", description=_MEAN_DESCRIPTION
            ),
            ParameterSpec(
                "high_share",
                BoundedLogitLink(0.0, 1.0),
                "share",
                # Closed: the link can round onto 0 or 1; _theta pulls boundary values strictly inside.
                ParameterSupport(0.0, 1.0, lower_inclusive=True, upper_inclusive=True),
                label="Chance of the larger group",
                description="Probability that a response comes from the group with the larger mean.",
                raising="neither",
            ),
            ParameterSpec(
                "mean_ratio",
                LowerBoundedLogLink(1.0),
                "ratio",
                # Closed: 1 + exp(eta) can round to 1, where both groups share one mean.
                ParameterSupport(lower=1.0, lower_inclusive=True),
                label="Mean ratio",
                description="Ratio of the larger group's mean to the smaller group's mean.",
                # With separate CVs, raising mean_ratio can narrow the spread when the smaller group is wider.
                raising="widens" if shared_scale else "neither",
            ),
            *scales,
        ),
        response_lower=0.0,
        response_lower_inclusive=False,
        capabilities=FamilyCapabilities(2, False, True, True, False, True),
        default_prediction_name="conditional_mean",
        carrier_rounding_parameters=(LOG_ERROR_UNITS, 0.0),  # -mass log(y), no constant term
    )


@dataclass(frozen=True)
class GammaMixtureLSS(
    CompiledThirdRows,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    MeanPredictor,
    MixturePredictors,
    ScalePredictor,
):
    """Two-component gamma mixture for positive responses from two unobserved groups.

    Each response comes from one of two gamma distributions whose group label is unobserved.
    The family models ``mean`` (overall ``E[Y]``, log link), ``high_share`` (probability of
    belonging to the group with the larger mean, logit link), ``mean_ratio`` (larger group's
    mean divided by smaller group's mean, ``log(value - 1)`` link) and ``scale`` (CV inside
    each group, log link). With ``shared_scale=False``, ``low_scale`` and ``high_scale``
    replace ``scale``. :meth:`SuperLSS.predict` returns ``mean``; use :meth:`groups` for each
    group's mean, share of total expected response and posterior group probability.

    Parameters
    ----------
    shared_scale : bool, default=True
        If ``True``, both groups share one CV predictor (``scale``). If ``False``, each group
        has its own CV predictor (``low_scale`` and ``high_scale``).
    scale_floor : float, optional
        Strictly positive lower bound on each group's CV, enforced by the link
        ``log(value - scale_floor)``. Defaults to ``None`` (no floor, plain log link) when
        ``shared_scale=True``, and ``0.05`` when ``shared_scale=False``. Separate CVs require
        a positive floor because the likelihood is otherwise unbounded when a group shrinks
        onto one value (He and Chen 2020). A shared CV with covariate terms also needs a
        floor or levels with several distinct values.

    See Also
    --------
    GammaLS : Positive responses from a single gamma distribution.
    Hurdle : Combine ``Hurdle(GammaMixtureLSS())`` to add a probability of zero.
    """

    mean_parameter: ClassVar[str] = "mean"
    default_prediction_name: ClassVar[str] = "conditional_mean"
    # limit_notes() reports CVs sitting at scale_floor itself.
    floor_note: ClassVar[bool] = False

    shared_scale: bool = True
    scale_floor: float | None = None

    def __post_init__(self) -> None:
        if self.scale_floor is not None and not 0.0 < self.scale_floor < np.inf:
            raise ValueError("scale_floor must be a finite number strictly above 0, or None.")
        object.__setattr__(self, "_parameters", deepcopy(self.spec.parameters))

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by its CVs
        return _spec(self.shared_scale, self._floor)

    @property
    def _floor(self) -> float:
        """Return the active CV lower bound, or ``0.0`` when no floor is set."""
        return self.scale_floor or (0.0 if self.shared_scale else _SEPARATE_FLOOR)

    def to_config(self) -> dict[str, Any]:
        own = {"shared_scale": self.shared_scale, "scale_floor": self.scale_floor}
        return {**super().to_config(), **own}

    def _theta(self, theta, n_observations=None) -> NDArray[np.float64]:
        """Validate natural parameters and pull any rounded 0 or 1 ``high_share`` strictly inside ``(0, 1)``."""
        values = np.array(super()._theta(theta, n_observations))
        values[:, 1] = between_walls(values[:, 1], 0.0, 1.0)
        return values

    def _law_rows(self, y, plan):
        law = "gamma_mixture" if self.shared_scale else "gamma_mixture_scales"
        return multiplied_rows(law, y, self._plan(plan, len(y)))

    @property
    def start_law(self) -> _MeanAlone | None:
        """Return the mean-only exponential start law supplying per-row means for :meth:`starts_at`."""
        return _MeanAlone(self.shared_scale, self.scale_floor)

    def initialize(self, y, plan) -> InitialParameterState:
        response = self.validate_likelihood_plan(y, plan)
        mean = np.full((len(response), 1), np.average(response, weights=plan.multiplier))
        return self.starts_at(response, plan, mean)[0]

    def starts_at(
        self,
        y: NDArray,
        plan,
        theta: NDArray,
        design: Callable[[int, NDArray], tuple | None] = lambda *_: None,
    ) -> tuple[InitialParameterState, ...]:
        """Build candidate starting states from ``theta``'s per-row means and two-group EM on ``y / mean``.

        ``design(index, rows)`` returns ``(columns, penalty, block_indices, offset, link)`` for
        predictor ``index`` at ``rows``, or ``None`` when that predictor has no terms or exceeds
        the width limit. With ``shared_scale=False``, constant starts are built from both
        shared-CV and separate-CV EM fits. When ``high_share`` has terms, a varying-share start
        is built first alongside the last constant start.
        """
        # Keep the starting CV strictly above scale_floor inside the shifted log link.
        shape = (1.5 * self._floor) ** -2 if self._floor else np.inf
        mean, z, mass = theta[:, 0], y / theta[:, 0], plan.multiplier
        # Random subsample so periodic row orderings do not bias the start.
        if len(y) > _START_ROWS:
            rows = np.sort(np.random.default_rng(0).choice(len(y), _START_ROWS, replace=False))
        else:
            rows = np.arange(len(y))
        starts, forms = [], (True,) if self.shared_scale else (True, False)
        if (terms := design(1, rows)) is not None:
            own = {"shared_scale": self.shared_scale, "largest_shape": shape}
            if (found := varying_share_start(z[rows], mass[rows], *terms, **own)) is not None:
                beta, level, ratio, scales = found
                hints = (None, beta, *(None for _ in self.parameters[2:]))
                start = self._constant(level * mean, 0.5, ratio, *scales)
                starts, forms = [replace(start, coefficient_hints=hints)], forms[-1:]
        for shared in forms:
            share, ratio, *scales = two_group_start(
                z, mass, shared_scale=shared, largest_shape=shape
            )
            starts.append(self._constant(mean, share, max(ratio, 1.05), *scales))
        return tuple(starts)

    def _constant(self, mean: NDArray, *rest: float) -> InitialParameterState:
        own = np.tile(rest[: len(self.parameters) - 1], (len(mean), 1))
        return InitialParameterState(np.column_stack((mean, own)))

    # -- per-group distribution functions --------------------------------------------------------

    def _mix(self, theta: NDArray, read: Callable[[NDArray], NDArray]) -> NDArray[np.float64]:
        """Return the mixture-weighted average of per-group ``GammaLS`` values from ``read``."""
        return readonly(sum(weight * read(own) for weight, own in split_groups(self._theta(theta))))

    def _log_mix(self, theta: NDArray, read: Callable[[NDArray], NDArray]) -> NDArray[np.float64]:
        """Return the log mixture value from per-group log ``GammaLS`` values returned by ``read``."""
        parts = [np.log(weight) + read(own) for weight, own in split_groups(self._theta(theta))]
        return readonly(np.logaddexp(*parts))

    def groups(self, theta: NDArray, y: NDArray | None = None) -> dict[str, NDArray[np.float64]]:
        """Return each group's mean and the larger group's share of the total expected response.

        Parameters
        ----------
        theta : array-like of shape (n, k)
            Natural parameters per row, as returned by ``model.predict_parameters(X)``.
        y : array-like of shape (n,) or (n, 1), optional
            Observed responses (a one-column DataFrame is accepted). When given, adds
            ``"high_chance"``: each row's chance of belonging to the larger group after
            seeing its response (``NaN`` where ``y <= 0``).

        Returns
        -------
        dict[str, NDArray[np.float64]]
            Mapping with keys ``"low_mean"``, ``"high_mean"``, ``"high_share_of_total"``,
            and (when ``y`` is supplied) ``"high_chance"``.
        """
        parts = (_, low), (share, high) = split_groups(self._theta(theta))
        mean = np.asarray(theta, dtype=np.float64)[:, 0]
        part = share * high[:, 0] / mean
        read = {"low_mean": low[:, 0], "high_mean": high[:, 0], "high_share_of_total": part}
        if y is not None:
            y = np.squeeze(y, axis=1) if np.shape(y)[1:] == (1,) else y
            y = validated_response_array(y, family=self, n_rows=len(mean))
            read["high_chance"] = high_chance(y, parts)
        return read

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        return readonly(self._theta(theta)[:, 0])

    def _spreads(self, theta: NDArray) -> tuple[NDArray, NDArray]:
        """Return within-group and between-group variance components over the squared overall mean."""
        unit = np.array(self._theta(theta))
        unit[:, 0] = 1.0
        (low_share, low), (high_share, high) = split_groups(unit)
        between = low_share * high_share * (high[:, 0] - low[:, 0]) ** 2
        return self._mix(unit, _GAMMA.variance), between

    def coefficient_of_variation(self, theta: NDArray) -> NDArray[np.float64]:
        """Return the overall CV combining within-group and between-group spread."""
        return readonly(np.sqrt(np.add(*self._spreads(theta))))

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        return readonly(
            (self.default_prediction(theta) * self.coefficient_of_variation(theta)) ** 2
        )

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``P(Y <= y)`` per row."""
        return self._mix(theta, lambda own: _GAMMA.cdf(y, own))

    def log_window_probability(
        self, lower: NDArray, upper: NDArray, theta: NDArray, weights: NDArray | None = None
    ) -> NDArray[np.float64]:
        """Return ``log P(lower < Y <= upper)`` per row, in log-sum-exp form for tail accuracy.

        ``weights`` must be ``None`` or all ones; non-unit prior weights are refused because an
        average of responses does not follow a two-component gamma mixture.
        """
        if weights is not None and not np.all(np.asarray(weights) == 1.0):
            raise UnsupportedLikelihoodContractError(
                f"{family_label(self)} {self.prior_weight_refusal}"
            )
        return self._log_mix(theta, lambda own: _GAMMA.log_window_probability(lower, upper, own))

    def survival(
        self, y: NDArray, theta: NDArray, weights: NDArray | None = None
    ) -> NDArray[np.float64]:
        """Return ``P(Y > y)`` per row; refuses non-unit prior ``weights``."""
        return readonly(np.exp(self.log_window_probability(y, _TOP, theta, weights)))

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return the ``p``-quantile per row for ``0 < p < 1``, solved between the two groups' quantiles."""
        values = self._theta(theta)
        p = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        groups, above = split_groups(values), p > 0.5
        ends = [_GAMMA.quantile(p, own) for _, own in groups]
        low, high = np.minimum(*ends), np.maximum(*ends)
        # Bracketed start assuming the other group puts zero mass below (p <= 0.5) or above (p > 0.5).
        start = np.where(above, low, high)
        for weight, own in groups:
            level = np.where(above, 1.0 - (1.0 - p) / weight, p / weight)
            rows = np.flatnonzero((level > 0.0) & (level < 1.0))
            if not len(rows):
                continue
            end, old = _GAMMA.quantile(level[rows], own[rows]), start[rows]
            start[rows] = np.where(above[rows], np.maximum(old, end), np.minimum(old, end))
        density = log_scale_density(groups)

        def read(log_y: NDArray, rows: NDArray) -> tuple[NDArray, NDArray]:
            # Evaluate cdf(y) - p using each group's smaller tail to avoid cancellation near 0 or 1.
            y, total, held = np.exp(log_y), np.zeros(len(rows)), np.zeros((2, len(rows)))
            for index, (weight, own) in enumerate(groups):
                tail, upper = _smaller_tail(y, own[rows])
                total += weight[rows] * tail
                held[index] = np.where(upper, weight[rows], 0.0)
            level = np.where(held.all(axis=0), 1.0, held.sum(axis=0)) - p[rows]
            return total + level, density(log_y, rows)

        return readonly(quantile_between(start, low, high, read))

    def draw(self, u: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return one simulated response per row from independent uniform draws ``u`` in ``(0, 1)``.

        Uses ``u`` to pick the group and the remaining uniform probability to invert that group's
        gamma quantile; faster than :meth:`quantile` but not monotone in ``u``.
        """
        (below, low), (share, high) = split_groups(self._theta(theta))
        larger = u > below
        level = np.where(larger, u - below, u) / np.where(larger, share, below)
        own = np.where(larger[:, None], high, low)
        return _GAMMA.quantile(np.clip(level, 2.0**-53, 1.0 - 2.0**-53), own)

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y - v | Y > v]`` per row as the survival-weighted average of the two groups' mean excesses."""
        values = self._theta(theta)
        v = finite_amounts(v, len(values))
        above = [
            np.log(weight) + _GAMMA.log_window_probability(np.maximum(v, 0.0), _TOP, own)
            for weight, own in split_groups(values)
        ]
        low, high = (np.exp(part - np.logaddexp(*above)) for part in above)
        one, other = (_GAMMA.mean_excess(v, own) for _, own in split_groups(values))
        return readonly(low * one + high * other)

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y | Y > q_p]`` per row."""
        level = self.quantile(p, theta)
        return readonly(level + self.mean_excess(level, theta))

    # -- identifiability and boundary disclosures ------------------------------------------------

    def walls(self) -> tuple[int, float, float]:
        """Return ``high_share``'s parameter index and bounds ``(1, 0.0, 1.0)`` for ``WallDisclosingFamily``."""
        return 1, 0.0, 1.0

    @staticmethod
    def counted_rows(y: NDArray, plan) -> NDArray[np.float64]:
        """Return each row's warning count: frequency weight under frequency semantics, else 1 (0 where ``y <= 0``)."""
        frequency = plan.weights.provenance.contract.semantics == "frequency"
        return np.where(y > 0.0, plan.multiplier if frequency else 1.0, 0.0)

    def wall_disclosure(
        self,
        pressed,
        clipped,
        n_rows: int,
        *,
        unresolved=False,
        lost=(0, 0),
        settled=True,
        hurdle=False,
    ) -> str | None:
        """Return a warning when the data push ``high_share`` to 0 or 1, or ``None``.

        Clipped rows count only when included in ``lost`` (where the fit lost curvature on
        those rows), so extreme predictions along a well-estimated slope are not flagged.
        """
        del unresolved, clipped
        found = np.add(pressed, lost)
        if not found.any():
            return None
        rows, one, _ = _named(hurdle)
        ends = " or ".join(end for end, count in zip("01", found) if count)
        where = f"in {found.sum()} of {n_rows} {rows}"
        if not settled:
            return (
                f"high_share was still moving towards {ends} {where} when the fit stopped. "
                "Because the fit did not converge, whether the data show one group there is "
                "not settled; check the convergence message before interpreting the group split."
            )
        same = " (with a shared CV, 0 and 1 give the same distribution)" * self.shared_scale
        remedy = "Merge the affected level or remove the term from high_share."
        return (
            f"high_share went to {ends} {where}: the data show only one group there{same}. "
            "Fitted means remain valid, but the high_share coefficients behind these rows have "
            "no finite estimate and their standard errors are unreliable. "
            + (f"Fit {one} instead." if found.sum() == n_rows else remedy)
        )

    def limit_notes(
        self, theta: NDArray, y: NDArray, plan, log_likelihood: float, *, hurdle: bool = False
    ) -> tuple[str, ...]:
        """Return fit warnings when the two groups collapse towards one or a group CV hits its limit.

        ``log_likelihood`` is the fitted log-likelihood on the supplied rows; ``hurdle=True``
        labels counts as positive rows inside a ``Hurdle``.
        """
        rows, one, _ = _named(hurdle)
        counts, share, ratio = self.counted_rows(y, plan), theta[:, 1], theta[:, 2]
        n = counts.sum()
        same = np.column_stack((theta[:, 0], self.coefficient_of_variation(theta)))
        alone = _GAMMA.bind_likelihood(y, plan.weights, COMPLETE_OBSERVATION)
        found = _GAMMA.evaluate_natural(y, same, alone, derivative_order=0)
        # Scale to per-row likelihood units so rescaling case weights leaves the check unchanged.
        gain = (log_likelihood - found.reported_log_likelihood.sum()) * n / plan.multiplier.sum()
        # BIC identifies the number of groups as n grows; AIC tends to retain an extra group.
        extra = theta.shape[1] - 2
        asked = 0.5 * extra * np.log(n)
        notes = [self._narrow_note(at, theta, y, counts, hurdle) for at in range(3, 3 + extra - 1)]
        close = ratio - 1.0 <= _CLOSE_MEANS * theta[:, 3:].max(axis=1)
        if gain < asked:
            notes.append(
                f"Two groups cannot be told apart from one gamma in {n:.0f} {rows}: "
                f"log-likelihood difference {gain:+.2g} against one gamma with each row's fitted "
                f"mean and CV (not a refitted {one}), below the BIC threshold of {asked:.2g} for "
                f"the {extra} extra distribution parameters (term coefficients not counted; "
                f"mean_ratio up to {ratio.max():.4g}, high_share up to {share.max():.4g}). "
                "Fitted means remain valid, but the group split is poorly determined. "
                f"Compare with {one} on held-out responses before interpreting the other parameters."
            )
        elif close.any():
            low, high = np.median(theta[close][:, [3, -1]], axis=0)
            notes.append(
                f"The two groups' means are within {_CLOSE_MEANS:g} CV of each other in "
                f"{counts[close].sum():.0f} of {n:.0f} {rows} "
                f"(mean_ratio {ratio[close].min():.4g} to {ratio[close].max():.4g}). "
                + (
                    "Fitted means remain valid, but high_share and mean_ratio cannot be read "
                    "there; compare with a single-gamma model on held-out responses."
                    if self.shared_scale
                    else f"The groups still differ in CV there (low_scale {low:.3g}, high_scale "
                    f"{high:.3g}), so read high_share as the chance of the group with high_scale "
                    "rather than of larger responses."
                )
            )
        return tuple(note for note in notes if note)

    def _narrow_note(
        self, index: int, theta: NDArray, y: NDArray, counts: NDArray, hurdle: bool
    ) -> str | None:
        """Return a warning when a CV lies within 1% of ``scale_floor`` or collapses towards 0."""
        limit, own_cv = 1.01 * self._floor or _RUNAWAY_CV, theta[:, index]
        at_limit = own_cv <= limit
        if not at_limit.any():
            return None
        rows, _, shared = _named(hurdle)
        text = (
            f"{self.parameters[index].name} is {np.median(own_cv[at_limit]):.3g}, "
            f"{f'within 1% of scale_floor={self._floor:g}' if self._floor else 'going to 0'}, in "
            f"{counts[at_limit].sum():.0f} of {counts.sum():.0f} {rows}"
        )
        if limit < _NARROW_CV:
            groups = split_groups(theta[at_limit])
            groups = groups if self.shared_scale else groups[index - 3 : index - 2]
            away = [np.abs(y[at_limit] / own[:, 0] - 1.0) for _, own in groups]
            near = np.min(away, axis=0) <= 2.0 * limit
            amounts, at = np.unique(y[at_limit][near], return_inverse=True)
            repeats = np.bincount(at, weights=counts[at_limit][near])
            text += (
                f": a group there is very narrow, with {repeats.sum():.0f} responses within "
                f"{200.0 * limit:.3g}% of its mean"
            )
            if len(amounts):
                text += (
                    f" ({repeats.max():.0f} of them are exactly {amounts[np.argmax(repeats)]:.6g})"
                    if repeats.max() > 1
                    else f" (around {np.median(amounts):.4g}, none repeated)"
                )
        if self._floor:
            remedy = (
                "Lower scale_floor and refit: if this CV stays put, it reflects the data "
                "rather than the floor."
            )
            remedy += f" Compare with a shared CV using {shared}." * (not self.shared_scale)
        else:
            remedy = (
                "When responses take only one or two distinct values, or a level has one row, "
                "the likelihood has no finite maximum and scale standard errors are unreliable; "
                "set scale_floor"
            )
            remedy += ", merge the level or remove the term from scale." if np.ptp(own_cv) else "."
        return f"{text}. {remedy}"


def _named(hurdle: bool) -> tuple[str, str, str]:
    """Return warning labels ``(row_unit, single_gamma, shared_cv)`` for standalone or hurdle fits."""
    if hurdle:
        return "rows above zero", "Hurdle(GammaLS())", "Hurdle(GammaMixtureLSS())"
    return "rows", "GammaLS()", "GammaMixtureLSS()"


def _smaller_tail(y: NDArray, own: NDArray) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return a gamma's ``cdf(y)``, or ``-survival(y)`` where ``cdf(y) > 0.5``, with the upper-tail mask."""
    tail = np.array(_GAMMA.cdf(y, own))
    upper = tail > 0.5
    tail[upper] -= 1.0  # Exact by Sterbenz's lemma for tail in (0.5, 1].
    deep = np.flatnonzero(upper & (tail > -1e-3))
    if len(deep):
        tail[deep] = -np.exp(_GAMMA.log_window_probability(y[deep], _TOP, own[deep]))
    return tail, upper


@dataclass(frozen=True)
class _MeanAlone(GammaMixtureLSS):
    """Exponential start law in ``mean`` whose mode matches ``GammaLS`` with constant CV.

    Other parameters do not enter the likelihood, so their predictors stay at their
    initial values during the short start fit.
    """

    start_law: ClassVar[None] = None

    def initialize(self, y, plan) -> InitialParameterState:
        mean = np.average(y, weights=plan.multiplier)
        cv = 1.0 + self._floor
        return self._constant(np.full(len(y), mean), 0.5, 2.0, cv, cv)

    def predictor_rows(self, y, plan, links, shared_last) -> None:
        return None

    @property
    def _kernel(self) -> Any:
        return self

    @staticmethod
    def carrier(y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
        return np.zeros(len(y))

    @staticmethod
    def density_jets(y, theta, multiplier, *, order: int) -> ScalarJetResult:
        mean, k = theta[:, 0], theta.shape[1]
        own = (-np.log(mean) - y / mean, (y - mean) / mean**2, (mean - 2.0 * y) / mean**3)
        jets = [np.zeros((len(y), comb(k + level - 1, level))) for level in range(order + 1)]
        for jet, first in zip(jets, own):
            jet[:, 0] = multiplier * first
        return ScalarJetResult((jets[0][:, 0], *jets[1:]), np.zeros(len(y)), np.isfinite(own[0]))


_register_likelihood_reuse_contract(
    GammaMixtureLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(BoundedLogitLink, LowerBoundedLogLink),
)

__all__ = ["GammaMixtureLSS"]
