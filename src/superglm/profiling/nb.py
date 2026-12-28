"""NB2 size theta: the profile-score root, alternating with the mean fit.

Given a fitted mean, the NB2 log-likelihood in theta has a closed-form score
(Lawless 1987). Under ordinary fits, theta is its bracketed root, alternating
with a warm-started mean refit until theta settles (Venables & Ripley 2002,
ch. 7.4; MASS ``glm.nb``). Under REML fits, ``solve_theta`` and
``NBProfileResult`` subtract the REML log-determinant derivative so theta
optimises the REML criterion alongside the smoothing parameters (Wood, Pya
& Säfken 2016, §3.3). A fixed-start Newton step can ascend the negative
log-likelihood where profile information turns negative, so the root is
bracketed. The interval inverts the likelihood-ratio test on the fixed-mean
profile.

References
----------
- Venables & Ripley (2002): Modern Applied Statistics with S, Ch 7.4.
- Lawless (1987): Negative binomial and mixed Poisson regression,
  Canadian Journal of Statistics 15(3), 209-225.
- Wood, Pya & Säfken (2016): Smoothing parameter and model selection for
  general smooth models, JASA 111(516), 1548-1563.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import chdtri, digamma

from superglm._roundoff import EPS
from superglm.distributions import NegativeBinomial, clip_mu, weighted_log_likelihood
from superglm.model.base import model_has_lambda1_targets, resolve_selection_penalty_for_fit
from superglm.model.fit_ops import (
    _reject_monotone_fit_conflicts,
    _solve_coefficients,
    _uses_direct_solver,
)
from superglm.model.fit_state import configured_family, configured_lambda2, configured_penalty
from superglm.model.reml_setup import collect_reml_groups, initialize_component_lambdas
from superglm.profiling._scalar import (
    Interval,
    RecordedObjective,
    censoring_warnings,
    likelihood_ratio_interval,
    profile_plot,
    warn_caller,
)
from superglm.reml.penalty_algebra import build_penalty_context
from superglm.solvers.dispersion import (
    FREQUENCY_WEIGHTS,
    PRIOR_WEIGHTS,
    dispersion_likelihood_size,
    model_weight_semantics,
)
from superglm.solvers.mode_score import linear_predictor

#: Default search range for the NB2 shape parameter: wide numerical guard rails for the
#: bracketed solve, not a statistical prior. Heavy overdispersion sits below 0.1 and
#: near-Poisson data pushes the profile optimum far above 50.
_THETA_DEFAULT_BOUNDS: tuple[float, float] = (1e-8, 1e8)
#: Geometric step used to bracket a sign change of the profile score.
_THETA_BRACKET_FACTOR = 10.0
#: The root is located to 1e-8 relative, far below the six significant digits
#: theta_hat is published at.
_THETA_ROOT_RTOL = 1e-8
#: The interval searches at least this range, widened to hold theta_hat.
_CI_RANGE = (0.01, 500.0)
#: theta_hat is published to six significant digits, a rounding of up to 5e-6
#: relative; roots to 1e-6 in log theta place each endpoint five times finer
#: than that at every scale the ten-decade range admits.
_CI_LOG_XTOL = 1e-6
# Maximum REML refits per endpoint; each secant step may at most double the log-distance from theta_hat.
_REFITS_A_SIDE = 8
#: Direct-route mean fits stop at this relative objective change; at the model default 1e-6
#: the unrounded theta moves 4e-6 to 9e-6 relative, a unit in the sixth published digit.
_DIRECT_MEAN_FIT_TOL = 1e-8


class NBThetaBoundWarning(UserWarning):
    """The NB2 theta estimate sits on an active search bound.

    The reported ``theta_hat`` is the constrained boundary value, not an
    interior maximum-likelihood estimate, and the accompanying result carries
    ``converged=False``. At the default bounds, an active upper bound means the
    data are no more dispersed than Poisson at the fitted mean (the profile
    likelihood increases toward the Poisson limit ``theta -> inf``), and an
    active lower bound means overdispersion beyond the searchable range. At a
    narrower caller-supplied bound, the warning states only that the search
    stopped at that bound.
    """


#: Above this psi argument the profile score switches to its large-argument expansion. It is
#: compared against ``a = theta`` (frequency contract) or ``a = w * theta`` (prior), since the
#: series is in the psi argument. The naive form cancels O(theta^-1) terms to an O(theta^-2)
#: score, so float64 loses the sign near theta ~ 1e7-1e8, the near-Poisson regime. The
#: expansion drops ``1/(120 a^4)``, 6.7e-17 relative at ``a = 1e5``, and agrees with the
#: naive form to ~1e-9 across the switch.
_THETA_SCORE_ASYMPTOTIC_MIN = 1e5


def _count_digamma(y: NDArray, theta: float) -> NDArray:
    """Return ``digamma(y + theta)``, looking up integer counts once each when ``y`` holds small whole numbers."""
    counts = y.astype(np.intp)
    top = int(counts.max(initial=0))
    if top >= y.size or not np.array_equal(counts, y):
        return digamma(y + theta)
    return digamma(np.arange(top + 1.0) + theta)[counts]


def theta_score(
    y: NDArray,
    mu: NDArray,
    weights: NDArray,
    theta: float,
    *,
    weight_semantics: str,
) -> float:
    """Closed-form NB2 profile score dl/dtheta at fixed mu (Lawless 1987).

    Under the prior contract ``w Y ~ NB2(w mu, w theta)``, only the digamma pair changes, to
    ``psi(w(y+theta)) - psi(w theta)``; the other terms cancel exactly, and at ``w == 1`` the two
    arms coincide. For large theta the direct expression cancels catastrophically (three O(theta^-1)
    terms summing to O(theta^-2)), so above the switch point the score uses the asymptotic psi series
    (Abramowitz and Stegun 6.3.18):

        score_i = [log1p(x) - x] + y/(2 theta (theta+y)) + (1/theta^2 - 1/(theta+y)^2)/12,
        x = (y - mu)/(theta + mu),

    each term O(theta^-2) with no cancellation.
    """
    prior = weight_semantics == PRIOR_WEIGHTS
    if prior:
        # A zero prior weight is a row observed with infinite variance, so it
        # leaves the likelihood rather than contributing zero to it.  Both
        # digamma arguments would land on the psi pole and ``0 * (-inf + inf)``
        # is ``nan``, so the row has to go before the score is formed rather
        # than be multiplied out after.  ``nb_nll`` already satisfies this
        # row-deletion identity by construction; the score is the arm that did
        # not.  The frequency arm needs no subset -- a zero replication count
        # multiplies a finite row contribution -- and keeping its summation
        # verbatim is what stops shipped numbers drifting.
        carried = weights > 0.0
        if not np.all(carried):
            y, mu, weights = y[carried], mu[carried], weights[carried]
        if weights.size == 0:
            return 0.0
    # The prior contract scales every psi argument by the row weight. The
    # frequency arm's scale is 1.0, and x * 1.0 and x / 1.0 are exact, so its
    # score is unchanged bit for bit.
    psi_scale = weights if prior else 1.0
    # At large theta, evaluate each row with the asymptotic expansion only when its own psi
    # argument is in regime so one small weight does not force all rows onto the cancelling form.
    # Light rows keep their exact digamma difference, which is 0 when y == 0.
    lightest = float(np.min(weights)) if prior else 1.0
    if theta * max(lightest, 1.0) >= _THETA_SCORE_ASYMPTOTIC_MIN:
        shifted = theta + y
        x = (y - mu) / (theta + mu)
        # psi(w a) - psi(w b) carries 1/w on the first correction and 1/w**2
        # on the second; the leading log term is scale-free.
        psi_tail = (
            0.5 * y / (theta * shifted) / psi_scale
            + (1.0 / theta**2 - 1.0 / shifted**2) / 12.0 / psi_scale**2
        )
        if theta * lightest < _THETA_SCORE_ASYMPTOTIC_MIN:
            light = theta * weights < _THETA_SCORE_ASYMPTOTIC_MIN
            w = weights[light]
            pair = digamma(w * shifted[light]) - digamma(w * theta)
            psi_tail[light] = pair - np.log1p(y[light] / theta)
        return float(np.sum(weights * (np.log1p(x) - x + psi_tail)))
    return float(
        np.sum(
            weights
            * (
                (digamma(psi_scale * (y + theta)) if prior else _count_digamma(y, theta))
                - digamma(psi_scale * theta)
                + np.log(theta)
                + 1.0
                - np.log(theta + mu)
                - (y + theta) / (mu + theta)
            )
        )
    )


def determinant_slope(mu: NDArray, weights: NDArray, theta: float) -> float:
    """Return ``sum(w * (mu / (theta + mu)) ** 2)``, the theta-derivative of the log-link total Fisher working weight."""
    return float(np.sum(weights * (mu / (theta + mu)) ** 2))


def size_row_derivatives(y, mu, weights, theta, slope, curvature) -> tuple[NDArray, NDArray]:
    """Return ``(dW/dtheta, d(dl/deta)/dtheta)`` per row at fixed ``eta`` for an NB2 model.

    ``weights`` are the observation ``sample_weight``, ``slope`` is ``dmu/deta``,
    and ``curvature`` is ``d2mu/deta2``. Working weights ``W`` are observed
    (``-d2l/deta2``) when ``curvature`` is given, or Fisher expected working
    weights when ``curvature`` is ``None``. Both expressions are differentiated
    directly from ``dl/deta = w * (y - mu) * mu' * theta / (mu * (mu + theta))``
    without cancelling differences in ``theta``.
    """
    shrink = 1.0 / (theta + mu)
    pull = weights * (y - mu) * shrink**2
    weight = weights * (slope * shrink) ** 2
    if curvature is not None:
        weight = weight + pull * (2.0 * slope**2 * shrink - curvature)
    return weight, pull * slope


def _theta_moment_start(
    y: NDArray, mu: NDArray, weights: NDArray, *, weight_semantics: str
) -> float:
    """Moment estimate of theta at a fitted mean; ``inf`` when there is no excess dispersion.

    Frequency counts replicate rows with Var(Y) = mu + mu^2 / theta, so
    sum(w ((y - mu)^2 - mu)) = sum(w mu^2) / theta. Under prior weights
    Var(Y) = (mu + mu^2 / theta) / w, so sum(w (y - mu)^2 - mu) = sum(mu^2) / theta
    over the rows that carry information. A start only: the bracketed root
    decides theta, and ``inf`` starts it at the upper bound, as does a ratio
    that is not a number.
    """
    if weight_semantics == PRIOR_WEIGHTS:
        carried = weights > 0.0
        y, mu, weights = y[carried], mu[carried], weights[carried]
        numerator, denominator = np.sum(mu * mu), np.sum(weights * (y - mu) ** 2 - mu)
    else:
        # The ratio is free of the counts' common scale, so the sums take w / max w
        # and stay finite where the counts' products overflow.
        weights = weights / np.max(weights)
        numerator, denominator = np.sum(weights * mu * mu), np.sum(weights * ((y - mu) ** 2 - mu))
    with np.errstate(invalid="ignore"):
        start = float(numerator / denominator) if denominator > 0.0 else math.inf
    return math.inf if math.isnan(start) else start


@dataclass(frozen=True)
class ThetaSolve:
    """The fixed-mean score root, or the bound the score never changed sign before."""

    theta: float
    at_lower: bool
    at_upper: bool

    @property
    def at_bound(self) -> bool:
        return self.at_lower or self.at_upper

    @property
    def side(self) -> str | None:
        """The bound the solve stopped on, or None at an interior root."""
        return "lower" if self.at_lower else "upper" if self.at_upper else None


def solve_theta(
    y: NDArray,
    mu: NDArray,
    weights: NDArray,
    theta_start: float,
    *,
    weight_semantics: str,
    bounds: tuple[float, float],
    half_leverage: float = 0.0,
) -> ThetaSolve:
    """Return the bracketed score root in theta at fixed ``mu`` (MASS ``theta.ml``).

    With ``half_leverage=0``, solves the fixed-mean NB2 profile score; with a
    non-zero ``half_leverage`` (from a REML fit), subtracts the REML
    log-determinant slope so the root solves the REML criterion's theta
    derivative.

    The walk steps by decades in the direction the objective improves, so every
    bracket end lies on the ascending side and the root is the profile maximum.
    A score that keeps its sign up to a bound puts the maximum at or past it;
    that bound is returned and flagged.
    """
    lower, upper = bounds

    # Cache evaluations because brentq re-evaluates the bracket endpoints.
    @cache
    def score(theta: float) -> float:
        value = theta_score(y, mu, weights, theta, weight_semantics=weight_semantics)
        if half_leverage:
            value -= half_leverage * determinant_slope(mu, weights, theta)
        return value

    start = min(max(theta_start, lower), upper)
    start_score = score(start)
    if start_score == 0.0:
        return ThetaSolve(start, start <= lower, start >= upper)
    direction = 1.0 if start_score > 0.0 else -1.0
    bound = upper if direction > 0.0 else lower
    near, far, far_score = start, start, start_score
    while far_score * direction > 0.0:
        if far == bound:
            return ThetaSolve(bound, direction < 0.0, direction > 0.0)
        near, far = far, min(max(far * _THETA_BRACKET_FACTOR**direction, lower), upper)
        far_score = score(far)
    root = brentq(
        score,
        min(near, far),
        max(near, far),
        xtol=np.finfo(np.float64).tiny,
        rtol=_THETA_ROOT_RTOL,
        maxiter=100,
    )
    return ThetaSolve(float(root), False, False)


def nb_nll(
    y: NDArray, mu: NDArray, weights: NDArray, theta: float, *, weight_semantics: str
) -> float:
    """Mean negative NB2 log-likelihood per unit of the contract's size, from the family density."""
    log_likelihood = weighted_log_likelihood(
        NegativeBinomial(theta), y, mu, weights, weight_semantics=weight_semantics
    )
    return -log_likelihood / dispersion_likelihood_size(weights, weight_semantics=weight_semantics)


class _MeanFit:
    """Warm-started NB2 mean solver on one design for successive values of theta.

    With ``reml=True`` on a direct-IRLS model with REML-eligible groups, builds
    the penalty components, expands term-keyed smoothing parameters and applies
    fixed policies just as ``fit_reml`` starts, retaining ``working`` state for
    the determinant slope. Otherwise matches ``fit``.
    """

    def __init__(self, model, X, y, sample_weight, offset, *, reml: bool):
        if model._splines is not None and not model._specs:
            model._auto_detect_features(X, sample_weight)
        # The design does not depend on theta, and the family may still read
        # "auto": build it under a numeric placeholder, then restore the family.
        family = configured_family(model)
        model.family = NegativeBinomial(theta=1.0)
        try:
            self.y, self.w, offset = model._build_design_matrix(X, y, sample_weight, offset)
        finally:
            model.family = family
        self.model = model
        self.offset = np.zeros_like(self.y) if offset is None else offset
        self._read_penalty()
        self.has_lambda1_targets = model_has_lambda1_targets(model)
        # Refused here, before the alternation, not by the publication refit after it.
        _reject_monotone_fit_conflicts(model, self.penalty, self.has_lambda1_targets)
        direct = _uses_direct_solver(model, self.penalty, self.has_lambda1_targets)
        self.tol = min(model._tol, _DIRECT_MEAN_FIT_TOL) if direct else model._tol
        self.lambda2 = configured_lambda2(model)
        self.reml_penalties = None
        # Last direct-solver factor and centring state, retained only for REML starts.
        self.working: dict | None = None
        # Build REML penalty components once per design; ordinary fit() passes none.
        if (
            reml
            and direct
            and (groups := collect_reml_groups(model._groups, model._dm.group_matrices))
        ):
            self.reml_penalties = build_penalty_context(model._dm.group_matrices, groups)[0]
            self.lambda2, _ = initialize_component_lambdas(self.reml_penalties, self.lambda2)
            self.working = {}
        self.warm_beta = self.warm_intercept = None

    def _read_penalty(self) -> None:
        """Resolve the selection penalty at the current ``theta`` so ``"auto"`` tracks it."""
        self.penalty = copy.copy(configured_penalty(self.model))
        resolve_selection_penalty_for_fit(self.model, self.penalty, self.y, self.w, self.offset)

    def fit(self, theta: float) -> NDArray:
        model = self.model
        model._distribution = NegativeBinomial(theta)
        self._read_penalty()
        result = _solve_coefficients(
            model,
            self.y,
            self.w,
            self.offset,
            penalty=self.penalty,
            lambda2=self.lambda2,
            has_lambda1_targets=self.has_lambda1_targets,
            max_iter=model._max_iter,
            tol=self.tol,
            record_diagnostics=False,
            convergence=model._convergence,
            beta_init=self.warm_beta,
            intercept_init=self.warm_intercept,
            reml_penalties=self.reml_penalties,
            # Only the mean is read; the published fit computes its own.
            compute_rank_info=False,
            working=self.working,
        )
        self.result = result
        self.warm_beta, self.warm_intercept = result.beta, result.intercept
        from superglm.solvers.irls_state import working_eta

        eta = working_eta(
            model._distribution,
            model._link,
            linear_predictor(model._dm, result, self.offset),
            self.w,
        )
        return clip_mu(model._link.inverse(eta), model._distribution)

    def half_leverage(self) -> float:
        """Return ``NBProfileResult._half_leverage`` at the last mean fit using retained ``working`` state."""
        from superglm.model.reml_finalize import nb_half_leverage

        return nb_half_leverage(
            self.model, self.y, self.w, self.offset, self.result, None, self.working
        )


def estimate_nb_theta(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    theta_bounds: tuple[float, float] = _THETA_DEFAULT_BOUNDS,
    xatol: float = 1e-2,
    maxiter: int = 30,
    on_evaluation: Callable[[dict], None] | None = None,
    announce: bool = True,
) -> NBProfileResult:
    """Alternate the mean fit with the score root until theta moves by at most ``xatol`` relative.

    The caller has validated the inputs, the family and the bounds. The first
    root starts from a moment estimate at the first mean and later ones from
    the previous theta; the lower bound floors the relative step's scale.
    ``on_evaluation`` receives each step as ``{"theta", "nll"}`` while the
    alternation runs. With ``announce=False``, convergence and search-bound
    messages are recorded on ``result.warnings`` without emitting warnings; this
    path starts ``fit_reml``'s joint search, so when the model has REML-eligible
    penalised groups each step solves the REML criterion's theta derivative at
    the last mean rather than the fixed-mean profile score.
    """
    mean = _MeanFit(model, X, y, sample_weight, offset, reml=not announce)
    semantics = model_weight_semantics(model)
    theta, rows, settled, half_leverage = 1.0, [], False, 0.0
    for _ in range(maxiter):
        mu = mean.fit(theta)
        if mean.working is not None:
            half_leverage = mean.half_leverage()
        start = (
            theta if rows else _theta_moment_start(mean.y, mu, mean.w, weight_semantics=semantics)
        )
        solve = solve_theta(
            mean.y,
            mu,
            mean.w,
            start,
            weight_semantics=semantics,
            bounds=theta_bounds,
            half_leverage=half_leverage,
        )
        nll = nb_nll(mean.y, mu, mean.w, solve.theta, weight_semantics=semantics)
        rows.append({"theta": solve.theta, "nll": nll})
        if on_evaluation is not None:
            on_evaluation(dict(rows[-1]))
        settled = abs(solve.theta - theta) <= xatol * max(solve.theta, theta_bounds[0])
        theta = solve.theta
        if settled:
            break
    # Published to six significant digits, the precision the family reports.
    theta_hat = float(f"{theta:.6g}")
    # An unsettled theta_hat is the last iterate, not the fixed-mean optimum:
    # the interval inverts the profile from that optimum instead, and says so.
    # A bound is censored instead.
    caution = (
        None
        if settled or solve.at_bound
        else (
            f"theta_hat={theta_hat:g} is the alternation's last iterate after {maxiter} mean "
            "fits, not the optimum at the published mean; the theta interval is inverted from "
            "that optimum."
        )
    )
    messages = [_bound_message(solve, theta_bounds, theta_hat)] if solve.at_bound else []
    if not settled:
        # MASS glm.nb warns when its alternation limit is reached; an unsettled
        # theta_hat is the last iterate, not the fixed point.
        messages.append(
            f"NB2 theta alternation did not settle in {maxiter} mean fits; "
            f"theta_hat={theta_hat:g} is the last iterate and the result reports converged=False."
        )
    result = NBProfileResult(
        theta_hat=theta_hat,
        nll=nb_nll(mean.y, mu, mean.w, theta_hat, weight_semantics=semantics),
        converged=settled and not solve.at_bound,
        evaluations=pd.DataFrame(rows, columns=["theta", "nll"]),
        warnings=messages,
        _y=mean.y,
        _mu=mu,
        _weights=mean.w,
        _weight_semantics=semantics,
        _bound_side=solve.side,
        _caution=caution,
        _half_leverage=half_leverage,
    )
    if announce:
        warn_unsettled(result)
    return result


def warn_unsettled(result: NBProfileResult) -> None:
    """Emit the search-bound and convergence messages recorded on ``result.warnings``.

    Expects a fresh ``estimate_nb_theta`` result, where any search-bound message
    sits first in ``result.warnings`` and is emitted as ``NBThetaBoundWarning``.
    """
    for place, message in enumerate(result.warnings):
        on_bound = place == 0 and result._bound_side is not None
        warn_caller(message, NBThetaBoundWarning if on_bound else UserWarning)


def bound_meaning(solve: ThetaSolve) -> str:
    """Return the clause explaining why a theta estimate stopped on a search bound.

    Only bounds at or beyond ``_THETA_DEFAULT_BOUNDS`` are interpreted as
    statements about the data (extreme overdispersion or the Poisson limit).
    Any narrower bound set by the caller reports only where the search stopped.
    """
    lowest, highest = _THETA_DEFAULT_BOUNDS
    if lowest < solve.theta < highest:
        side = "below" if solve.at_lower else "above"
        return f"the search stopped at the given bound, and the best size is {side} it"
    if solve.at_lower:
        return "the data show overdispersion beyond the searchable range"
    return (
        "the profile likelihood increases toward the Poisson limit"
        " (the data are at most Poisson-dispersed at the fitted mean)"
    )


def _bound_message(solve: ThetaSolve, bounds: tuple[float, float], theta_hat: float) -> str:
    side, bound = ("lower", bounds[0]) if solve.at_lower else ("upper", bounds[1])
    return (
        f"NB2 theta estimate hit the {side} search bound {bound:g}: "
        f"{bound_meaning(solve)}. theta_hat={theta_hat:g} is a constrained "
        "boundary value, not an interior optimum, and the result reports "
        "converged=False. Widen theta_bounds to search further, or "
        "reconsider the family."
    )


@dataclass
class NBProfileResult:
    """Profile-likelihood estimate of the NB2 shape theta.

    ``nll`` is the mean negative log-likelihood at ``theta_hat`` and the
    published fitted mean, which the interval and the plot measure against.
    ``evaluations`` lists each alternation step's theta and NLL in order.
    """

    theta_hat: float
    nll: float
    converged: bool
    evaluations: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["theta", "nll"])
    )
    warnings: list[str] = field(default_factory=list)
    _y: NDArray | None = field(default=None, repr=False)
    _mu: NDArray | None = field(default=None, repr=False)
    _weights: NDArray | None = field(default=None, repr=False)
    _weight_semantics: str = field(default=FREQUENCY_WEIGHTS, repr=False)
    # The estimation bound theta_hat sits on ("lower"/"upper"), or None when interior.
    _bound_side: str | None = field(default=None, repr=False)
    _ci_cache: dict[float, Interval] = field(default_factory=dict, repr=False)
    # Why theta_hat is not the published mean's profile optimum, which the
    # interval is inverted from regardless.
    _caution: str | None = field(default=None, repr=False)
    # (theta, NLL, whether theta is the end of the interval's range) at that
    # optimum, solved once per published mean.
    _optimum_point: tuple[float, float, bool] | None = field(default=None, repr=False)
    # After a REML fit, d(log|H| / 2)/dtheta divided by determinant_slope at
    # the fit; 0.0 when no REML fit ran. _profile_nll adds this times
    # sum(w * mu * theta / (theta + mu)) / _size for the REML determinant term.
    _half_leverage: float = field(default=0.0, repr=False)
    # Shared REML refit handle from a joint search; without it, the fixed-mean interval stands.
    _refits: Any = field(default=None, repr=False)
    # Fit-time warning emitted when thin levels make the fixed-mean interval too narrow.
    _traded: str | None = field(default=None, repr=False)
    # Cautions about one interval: theta_hat outside it, or a higher optimum it found.
    _ci_cautions: dict[float, list[str]] = field(default_factory=dict, repr=False)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle; a result saved by superglm 0.35.0 is restated in this layout.

        One path for a result pickled on its own (what ``estimate_theta``
        returns) and for one inside a saved model (`_restate_v0_35`).
        """
        if "n_evaluations" in state:
            state = _restate_v0_35(state)
        self.__dict__.update(state)

    def _at_mean(self, y: NDArray, mu: NDArray, weights: NDArray) -> NBProfileResult:
        """The estimate restated at a fitted mean, whose NLL and interval it then describes."""
        y = np.array(y, dtype=np.float64)
        # The interval re-reads the response long after the caller's array may
        # have changed.
        y.setflags(write=False)
        return replace(
            self,
            nll=nb_nll(y, mu, weights, self.theta_hat, weight_semantics=self._weight_semantics),
            warnings=list(self.warnings),
            _y=y,
            _mu=mu,
            _weights=weights,
            _ci_cache={},
            _optimum_point=None,
            _ci_cautions={},
        )

    def _profile_nll(self, theta: float) -> float:
        nll = nb_nll(
            self._y, self._mu, self._weights, theta, weight_semantics=self._weight_semantics
        )
        if self._half_leverage:
            weight = float(np.sum(self._weights * self._mu * (theta / (theta + self._mu))))
            nll += self._half_leverage * weight / self._size
        return nll

    @property
    def _size(self) -> float:
        return dispersion_likelihood_size(self._weights, weight_semantics=self._weight_semantics)

    def interval(self, alpha: float = 0.05) -> Interval:
        """Likelihood-ratio interval for theta on its profile, with censoring flags.

        After ``fit_reml()``, profiles the REML criterion by re-selecting smoothing
        at each endpoint (typically two to seven REML refits, cached per ``alpha``);
        otherwise, and in summaries before ``interval()`` or ``ci()`` has run, uses
        the fixed-mean profile.
        A censored side, and a theta_hat that is not the fixed-mean optimum, is
        recorded in ``warnings`` when first computed and warned about on every
        call; the interval is then inverted from that optimum.
        """
        quick, exact, alpha = self._interval(alpha), None, float(alpha)
        messages = [] if self._caution is None else [self._caution]
        if self._refits is not None:
            found = self._refits.intervals
            if alpha not in found:
                found[alpha] = self._refitted(quick, alpha)
            exact = found[alpha]
            if exact is None:
                messages.append(
                    f"The {100.0 * (1.0 - alpha):g}% interval could not be profiled because the "
                    "training rows were not retained or changed, or a refit at another size did "
                    "not converge. Returning the approximate interval that treats fitted means as "
                    "known, which may be too narrow; refit with retain_fit_state=True and "
                    "unmodified inputs to profile it."
                )
        messages += self._interval_warnings(alpha, exact)
        self.warnings.extend(message for message in messages if message not in self.warnings)
        for message in messages:
            warn_caller(message)
        return exact or quick

    def _interval_warnings(self, alpha: float, exact: Interval | None = None) -> list[str]:
        """Return censoring and mismatch warnings for ``exact`` (if profiled) or the fixed-mean interval."""
        alpha = float(alpha)
        censored = censoring_warnings(
            exact or self._ci_cache[alpha], alpha, "theta", lambda _: "where its search stopped"
        )
        return censored if exact else self._ci_cautions[alpha] + censored

    def _optimum(self) -> tuple[float, float]:
        """Return ``(theta, nll)`` of the fixed-mean profile maximum that the interval inverts from.

        Found as the bracketed score root at the published mean (including the REML
        determinant term when ``_half_leverage`` is non-zero). ``theta_hat`` sits
        there within the search tolerance unless an alternation or joint search
        stopped short.
        """
        if self._optimum_point is None:
            low, high = self._log_search_range()
            root = solve_theta(
                self._y,
                self._mu,
                self._weights,
                self.theta_hat,
                weight_semantics=self._weight_semantics,
                bounds=(math.exp(low), math.exp(high)),
                half_leverage=self._half_leverage,
            )
            at_end = root.at_lower or root.at_upper
            self._optimum_point = (root.theta, self._profile_nll(root.theta), at_end)
        return self._optimum_point[:2]

    def _interval(self, alpha: float) -> Interval:
        """The interval, computed once and recorded; reports read it without a warning."""
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self._caution is not None and self._caution not in self.warnings:
            self.warnings.append(self._caution)
        if alpha not in self._ci_cache:
            optimum, optimum_nll = self._optimum()
            # A recorded value sums n row log-densities, each evaluated without
            # cancellation, so it errs by round-off only: recursive summation by
            # at most (n - 1) u sum|w l_i| (Higham 2002, section 4.2), where
            # sum|w l_i| = size * nll since no row's log-probability is positive.
            # eps = 2u leaves each row its own rounding.
            roundoff = self._y.size * EPS * abs(optimum_nll)
            # Rooted in log theta: the range spans up to eighteen decades, and
            # an endpoint's own magnitude is its only yardstick.
            found, log_centre, centre_nll = likelihood_ratio_interval(
                RecordedObjective(lambda log_theta: self._profile_nll(math.exp(log_theta))),
                math.log(optimum),
                optimum_nll,
                self._log_search_range(),
                alpha=alpha,
                scale=self._size,
                xtol=_CI_LOG_XTOL,
                error=lambda _: roundoff,
            )
            interval = Interval(
                math.exp(found.lower),
                math.exp(found.upper),
                found.lower_censored,
                found.upper_censored,
            )
            self._ci_cache[alpha] = interval
            level = f"{100.0 * (1.0 - alpha):g}%"
            cautions = []
            if log_centre != math.log(optimum):
                # The profile evaluated there, at exactly this float, is the new optimum.
                self._optimum_point = (math.exp(log_centre), centre_nll, False)
                cautions.append(
                    f"the {level} interval's search found theta={math.exp(log_centre):.6g} "
                    f"above the published mean's score root theta={optimum:.6g} on its profile "
                    "likelihood; the interval is inverted from that higher point."
                )
            if not interval.lower <= self.theta_hat <= interval.upper:
                centre, _, at_end = self._optimum_point
                where = (
                    f"at or beyond theta={centre:.6g}, where the interval's range ends"
                    if at_end
                    else f"theta={centre:.6g}"
                )
                cautions.append(
                    f"theta_hat={self.theta_hat:g} lies outside its {level} interval "
                    f"[{interval.lower:.4g}, {interval.upper:.4g}], which is inverted from the "
                    f"published mean's profile optimum, {where}; theta_hat was estimated at a "
                    "different mean, or before its alternation settled."
                )
            self._ci_cautions[alpha] = cautions
            # Near-Poisson data leave the upper side censored: the statistic
            # stays under its cutoff all the way to the searched range's end.
            self.warnings.extend(self._interval_warnings(alpha))
        return self._ci_cache[alpha]

    def _refitted(self, interval: Interval, alpha: float) -> Interval | None:
        """Return ``interval`` profiled on the REML criterion, or ``None`` if any refit fails.

        Re-selecting smoothing cannot raise the REML criterion, so each finite endpoint moves
        outward from the fixed-mean ``interval`` and censored sides stay censored. Because the
        square root of twice the rise is nearly linear in log theta (Bates et al. 2015, section
        5.1), secant steps (each at most doubling the log-distance) stop once the move is within
        5% of the distance.
        """
        if (rise := self._refits.rises()) is None:
            return None
        cut, centre = math.sqrt(chdtri(1, alpha)), math.log(self.theta_hat)
        quick = (interval.lower, interval.lower_censored), (interval.upper, interval.upper_censored)
        ends: list[tuple[float, bool]] = []
        for (end, censored), bound in zip(quick, self._log_search_range(), strict=True):
            side, reach = math.copysign(1.0, bound - centre), abs(bound - centre)
            away, last, last_root = abs(math.log(end) - centre), 0.0, 0.0
            for _ in range(0 if censored else _REFITS_A_SIDE):
                root = math.sqrt(2.0 * max(rise(math.exp(centre + side * away)), 0.0))
                if math.isnan(root):
                    return None
                slope = (root - last_root) / (away - last)
                # Without a rise since the last point, look twice as far.
                step = min((cut - root) / slope, away) if slope > 0.0 else away
                censored = away == reach and step > 0.0
                last, last_root = away, root
                away = min(away + max(step, -0.5 * away), reach)
                if censored or abs(away - last) <= away / 20.0:
                    break
            ends.append((math.exp(centre + side * away), censored))
        (lower, lower_censored), (upper, upper_censored) = ends
        return Interval(lower, upper, lower_censored, upper_censored)

    def _log_search_range(self) -> tuple[float, float]:
        """Where each side of the interval may look, in log theta.

        A side whose estimation bound held theta_hat stops there, censored: the
        estimate established no optimum beyond it.
        """
        log_hat = math.log(self.theta_hat)
        lower = math.log(min(_CI_RANGE[0], self.theta_hat / 100.0))
        upper = math.log(max(_CI_RANGE[1], self.theta_hat * 100.0))
        return (
            log_hat if self._bound_side == "lower" else lower,
            log_hat if self._bound_side == "upper" else upper,
        )

    def ci(self, alpha: float = 0.05) -> tuple[float, float]:
        """``(lower, upper)`` of :meth:`interval`; a censored side is where its search stopped."""
        interval = self.interval(alpha)
        return interval.lower, interval.upper

    def profile_plot(self, alpha: float = 0.05, ax=None):
        """Plot the likelihood-ratio statistic around the interval (40 fixed-mean points, or 12 REML refits after ``fit_reml()``)."""
        interval = self.interval(alpha)
        # The statistic is measured from the optimum the interval was inverted
        # from, evaluated at that same float, so it is exactly zero there.
        optimum, optimum_nll = self._optimum()
        nll, points = self._profile_nll, 40
        refits = self._refits
        if refits and refits.intervals[float(alpha)] and (rise := refits.rises()):
            optimum = self.theta_hat
            nll, points = lambda theta: optimum_nll + rise(theta) / self._size, 12
        # The grid reaches 30% of the interval's log width past either end for context.
        low, high = math.log(interval.lower), math.log(interval.upper)
        margin = 0.3 * (high - low)
        grid = np.exp(np.linspace(low - margin, high + margin, points))
        values = {float(theta): nll(float(theta)) for theta in grid} | {optimum: optimum_nll}
        ax = profile_plot(
            values,
            optimum,
            optimum_nll,
            scale=self._size,
            alpha=alpha,
            interval=interval,
            label="theta",
            ax=ax,
        )
        if self._caution is not None or self._ci_cautions[float(alpha)]:
            # theta_hat, where it is not the optimum the statistic is measured from.
            ax.axvline(self.theta_hat, c="k", lw=1, ls=":")
        ax.set_xscale("log")
        return ax


def _restate_v0_35(saved: dict[str, Any]) -> dict[str, Any]:
    """The fields of an ``NBProfileResult`` unpickled from superglm 0.35.0, in this layout.

    v0.35.0 kept intervals as ``(lower, upper)`` tuples in ``_ci_cache`` with no endpoint
    status; a side that never reached its cutoff returned the end of its search range
    (``_CI_RANGE``: ``min(0.01, theta_hat / 100)`` below, ``max(500, theta_hat * 100)`` above),
    so a side at that end is censored. Its ``cache`` iterates (theta to six significant digits,
    then NLL) become ``evaluations``. The saved response, mean and weights are kept, so another
    level's interval inverts the same fixed-mean profile, its search range not stopped at an
    estimation bound.
    """
    theta_hat = float(saved["theta_hat"])
    ends = (min(_CI_RANGE[0], theta_hat / 100.0), max(_CI_RANGE[1], theta_hat * 100.0))
    intervals = {
        float(alpha): Interval(
            float(lower), float(upper), float(lower) == ends[0], float(upper) == ends[1]
        )
        for alpha, (lower, upper) in (saved.get("_ci_cache") or {}).items()
    }
    iterates = saved.get("cache") or {}
    restated = NBProfileResult(
        theta_hat=theta_hat,
        nll=float(saved["nll"]),
        converged=bool(saved["converged"]),
        evaluations=pd.DataFrame(
            {"theta": list(map(float, iterates)), "nll": list(map(float, iterates.values()))},
            columns=["theta", "nll"],
        ),
        _y=saved.get("_y"),
        _mu=saved.get("_mu"),
        _weights=saved.get("_weights"),
        _weight_semantics=saved.get("_weight_semantics", FREQUENCY_WEIGHTS),
        _ci_cache=intervals,
        _ci_cautions={alpha: [] for alpha in intervals},
    )
    for alpha in intervals:
        restated.warnings.extend(restated._interval_warnings(alpha))
    return vars(restated)
