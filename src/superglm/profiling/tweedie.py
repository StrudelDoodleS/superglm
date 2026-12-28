"""Profile estimation of the Tweedie power ``p`` and dispersion ``phi``.

Entry points: ``search_power``, ``profile_phi_at``, ``TweedieProfileResult``
and ``restate_v0_35_profile_result``.

Method: Under an ordinary fit, each candidate ``p`` refits the mean
(warm-started) and profiles ``phi`` at that mean via ``solve_log_phi``;
bounded Brent minimises the mean negative log-likelihood (Dunn & Smyth 2005).
Under REML, each candidate starts cold and is ranked by the REML criterion with
``phi`` profiled inside it (Wood, Pya & Säfken 2016, section 3.3), accounting
for fitted degrees of freedom; ``_search_at_held_means`` locates the minimum in
a few fits and falls back to bounded Brent when needed. Confidence intervals
invert the same curve.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._tweedie import (
    NearPoissonDispersionError,
    PhiSolve,
    TweedieRows,
    solve_log_phi,
    weighted_deviance,
)
from superglm.distributions import Tweedie, clip_mu
from superglm.model.base import (
    model_build_design_matrix,
    model_has_lambda1_targets,
    resolve_selection_penalty_for_fit,
)
from superglm.model.change_point_ops import always_waits
from superglm.model.fit_ops import (
    _reject_lambda_policy_fit,
    _reject_monotone_fit_conflicts,
    _reject_random_effect_selection_fit,
    _solve_coefficients,
    _uses_direct_solver,
)
from superglm.model.fit_state import configured_family, configured_lambda2, configured_penalty
from superglm.profiling._scalar import (
    Interval,
    RecordedObjective,
    censoring_warnings,
    credible_lower_point,
    likelihood_ratio_interval,
    minimize_profile,
    profile_plot,
    refitted_interval,
    warn_caller,
)
from superglm.reml.observed_geometry import (
    ObservedModeNotCertifiedError,
    ObservedModeNotConvergedError,
)
from superglm.solvers.mode_score import linear_predictor

# Candidate REML fits only rank powers; the published refit at p_hat runs at the
# tight publication default.
_SEARCH_REML_TOL = 1e-6
# Their outer-iteration budget, and the search's own refits': a ranking fit's
# cost, kept apart from the publication default ``fit_reml`` resolves.
_SEARCH_MAX_REML_ITER = 20
# Error per unit of fit certificate (_Candidate.error) for proximal,
# shape-constrained and legacy likelihood-ranked REML candidates (calibrated by
# benchmarks/tweedie_candidate_noise.py). A criterion-ranked REML fit certifies
# its own objective directly (ratio 1). Too low lets fit noise move an
# interval's centre; too high triggers extra refits
# (`TweedieProfileResult._refined_value`).
_CANDIDATE_ERROR_RATIO = 8.0
# A fit without a REML objective certifies its penalized objective's relative
# change; the NLL's error ratio follows the solver's rate: fast for Fisher
# scoring (Osborne 1992), linear for proximal block descent (Tseng & Yun 2009),
# so selection-penalty and shape-constrained routes keep _CANDIDATE_ERROR_RATIO.
_SCORING_ERROR_RATIO = 2e-3
# The interval may reach past the default search bounds (1.05, 1.95); the series
# is exact from p = 1.001 to 1.99.
_CI_BOUNDS = (1.02, 1.98)
# Endpoints are reported to three decimals.
_CI_XTOL = 1e-4
# The tightest tolerance a refit telling two recorded powers apart runs at
# (`credible_lower_point`); the discrete REML engine floors reml_tol there too.
_REFIT_TOL_FLOOR = 1e-12


def profile_phi_at(
    y: NDArray, mu: NDArray, weights: NDArray, p: float, *, grouping: Any = True
) -> PhiSolve:
    """Maximum-likelihood phi at a fitted mean: Q with M = 0.

    ``grouping`` is TweedieRows.profile_grouping(y, weights), which a search
    computes once for all its powers; True computes it here.
    """
    rows = TweedieRows.profile(y, weights, p, grouping=grouping)
    return solve_log_phi(rows, weighted_deviance(y, mu, p, weights))


@dataclass(frozen=True)
class _Candidate:
    phi: float
    pirls_converged: bool
    # A REML candidate also needs its smoothing-parameter iterations to settle.
    reml_converged: bool = True
    # Bound on the recorded mean NLL's error: the fit's certificate in mean-NLL
    # units times its calibrated ratio (_CANDIDATE_ERROR_RATIO, _SCORING_ERROR_RATIO);
    # an infeasible power has none.
    error: float = math.nan

    @property
    def fit_converged(self) -> bool:
        return self.pirls_converged and self.reml_converged


_INFEASIBLE_CANDIDATE = _Candidate(math.nan, False)


class _PowerProfile:
    """Profile objective at a candidate Tweedie power, per row.

    Ordinary fits return the mean negative log-likelihood at the refitted mean
    and profiled ``phi``; REML fits return the REML criterion divided by row
    count (unless ``by_criterion`` is ``False`` on a legacy saved result).
    ``mu`` holds the latest criterion-ranked REML mean, or ``None``.
    """

    by_criterion = False
    mu: NDArray | None = None

    def __init__(self, model, X, y, sample_weight, offset, fit_mode: str):
        X, y, sample_weight, offset = _snapshot_profile_inputs(X, y, sample_weight, offset)
        self.clone = _clone_profile_model(model, X, sample_weight)
        self.candidates: dict[float, _Candidate] = {}
        self.infeasible: dict[float, str] = {}
        self.on_evaluation: Callable[[dict], None] | None = None
        self.anchors_by_power: dict[float, dict] = {}
        self.by_criterion = True
        if fit_mode == "fit_reml":
            self._prepare_reml(X, y, sample_weight, offset)
        else:
            self._prepare_ml(X, y, sample_weight, offset)
        self.n = float(self.y.size)
        # Which rows repeat does not depend on p: sort once for the whole search.
        self.grouping = TweedieRows.profile_grouping(self.y, self.w)

    def __call__(self, p: float) -> float:
        try:
            nll, candidate = self._profiled(p, self._fit(p))
        except (ObservedModeNotCertifiedError, NearPoissonDispersionError) as exc:
            # A REML candidate whose penalized mode cannot be differentiated
            # through, or a power too close to 1 to profile phi globally, has no
            # objective to report, so the power is scored infeasible and the
            # search routes around it instead of failing on a point it did not need.
            self.infeasible[p] = str(exc).partition("\n")[0]
            return math.inf
        self.candidates[p] = candidate
        if self.on_evaluation is not None:
            self.on_evaluation(
                {"p": p, "nll": nll, "phi": candidate.phi, "fit_converged": candidate.fit_converged}
            )
        return nll

    @property
    def tolerance(self) -> float:
        """Return the tolerance governing candidate error bounds.

        Uses ``_SEARCH_REML_TOL`` when the latest REML fit produced a criterion,
        and the model's ``_tol`` otherwise (ordinary fits or shape-constrained
        fits with fixed smoothing).
        """
        if self._fit == self._fit_reml and getattr(self.clone, "_reml_result", None) is not None:
            return _SEARCH_REML_TOL
        return self.clone._tol

    @property
    def ml_advice(self) -> str:
        """Return the ML-search advice sentence, or an empty string when ``fit()`` refuses this model."""
        try:
            _reject_random_effect_selection_fit(self.clone, "fit")
            _reject_lambda_policy_fit(self.clone)
        except NotImplementedError:
            return ""
        return " Set search_fit_mode='fit' to search p under ML."

    def refit(self, p: float, tol: float) -> tuple[float, float]:
        """The profile at p refitted from cold at ``tol``, and the bound on its error.

        Neither the recorded curve nor the next candidate's warm start sees it.
        A fit that did not settle, or has no objective, bounds nothing (inf).
        """
        try:
            nll, candidate = self._profiled(p, self._fit(p, tol), tol)
        except (ObservedModeNotCertifiedError, NearPoissonDispersionError):
            return math.nan, math.inf
        return nll, candidate.error if candidate.fit_converged else math.inf

    def _profiled(self, p, fitted, tol=None) -> tuple[float, _Candidate]:
        """Mean NLL at a fitted mean and its candidate record; ``tol`` is the fit's
        own, None for a search candidate's."""
        mu, pirls_converged, reml = fitted
        if reml is not None and self.by_criterion:
            value, phi, ratio = reml.objective, self.clone._result.phi_likelihood, 1.0
        else:
            solved = self._at_mean(mu, p)
            value, phi = solved.criterion, solved.phi
            ratio = self._pirls_ratio() if reml is None else _CANDIDATE_ERROR_RATIO
        # A fit's tolerance certifies its objective to tol (1 + |objective|): the
        # REML objective, or for a fit without one the likelihood itself, n nll.
        if tol is None:
            tol = self.clone._tol if reml is None else _SEARCH_REML_TOL
        error = ratio * tol * (1.0 + abs(value if reml is None else reml.objective))
        candidate = _Candidate(
            phi, pirls_converged, reml is None or bool(reml.converged), error / self.n
        )
        return value / self.n, candidate

    def _at_mean(self, mu, p) -> PhiSolve:
        """Return the dispersion solve profiled at a fixed fitted mean on the fit's active rows."""
        # The fit's weights are 0 on the rows it left out.
        weights = self.clone.__dict__.get("_profile_design_cache", {}).get("sample_weight", self.w)
        return profile_phi_at(self.y, mu, weights, p, grouping=self.grouping)

    def near(self, objective: RecordedObjective) -> RecordedObjective | None:
        """Return a surrogate REML profile between fitted powers without refitting, or ``None``.

        Evaluates the fixed-mean likelihood profile at the latest fitted mean
        ``self.mu`` (one row pass) and adds a polynomial interpolating the
        criterion-minus-likelihood gap across up to the three lowest fitted
        powers. Mean and power are Fisher-orthogonal (Cox & Reid 1987), so the
        gap varies smoothly across ``p``.
        """

        def held(p: float) -> float:
            try:
                return self._at_mean(self.mu, p).criterion / self.n
            except NearPoissonDispersionError:
                return math.inf

        if self.mu is None:
            return None
        known = sorted(objective.values, key=objective.values.__getitem__)[:3]
        gaps = np.array([objective(p) - held(p) for p in known])
        if not np.isfinite(gaps).all():
            return None
        gap = np.polyfit(np.array(known) - known[0], gaps, len(known) - 1)
        return RecordedObjective(lambda p: held(p) + float(np.polyval(gap, p - known[0])))

    def _pirls_ratio(self) -> float:
        """The error ratio of the route a fit without a REML objective took."""
        shaped = any(group.constraints is not None for group in self.clone._groups)
        return _CANDIDATE_ERROR_RATIO if shaped or self.selecting else _SCORING_ERROR_RATIO

    def _prepare_ml(self, X, y, sample_weight, offset) -> None:
        clone = self.clone
        # The design does not depend on p: build it once for every candidate.
        self.y, self.w, offset = model_build_design_matrix(clone, X, y, sample_weight, offset)
        self.penalty = configured_penalty(clone)
        resolve_selection_penalty_for_fit(clone, self.penalty, self.y, self.w, offset)
        self.has_lambda1_targets = model_has_lambda1_targets(clone)
        _reject_monotone_fit_conflicts(clone, self.penalty, self.has_lambda1_targets)
        self.offset = np.zeros_like(self.y) if offset is None else offset
        self.warm_beta = self.warm_intercept = None
        # An active selection penalty sends every fit down the proximal route.
        self.selecting = not _uses_direct_solver(clone, self.penalty, self.has_lambda1_targets)
        self._fit = self._fit_ml

    def _fit_ml(self, p: float, tol: float | None = None) -> tuple[NDArray, bool, None]:
        """A search candidate at the model's tol, warm-started from the previous
        candidate; given ``tol``, a cold refit at it."""
        clone = self.clone
        warm = tol is None
        clone._distribution = Tweedie(p)
        result = _solve_coefficients(
            clone,
            self.y,
            self.w,
            self.offset,
            penalty=self.penalty,
            lambda2=configured_lambda2(clone),
            has_lambda1_targets=self.has_lambda1_targets,
            max_iter=clone._max_iter,
            tol=clone._tol if warm else tol,
            record_diagnostics=False,
            convergence=clone._convergence,
            beta_init=self.warm_beta if warm else None,
            intercept_init=self.warm_intercept if warm else None,
        )
        if warm:
            self.warm_beta, self.warm_intercept = result.beta, result.intercept
        from superglm.solvers.irls_state import working_eta

        eta = linear_predictor(clone._dm, result, self.offset)
        mu = clip_mu(
            clone._link.inverse(working_eta(clone._distribution, clone._link, eta, self.w)),
            clone._distribution,
        )
        return mu, bool(result.converged), None

    def _prepare_reml(self, X, y, sample_weight, offset) -> None:
        clone = self.clone
        # Candidate fits are ranked and discarded: skip the reporting tables,
        # and share one design build across candidates
        # (fit_ops._fetch_or_build_design) since the design does not depend on p.
        clone._suppress_reporting_support = True
        # Nor their rank metadata, a data-subspace TSQR read only by
        # retained-fit inference (``reml_finalize``).
        clone._discard_rank_info = True
        clone._profile_design_cache = {}
        # estimate_p checked the rows' random-effect nesting once at its entry
        clone._random_effect_nesting_checked = True
        # Each candidate's REML convergence is recorded in the search result
        # (``reml_converged``), so a candidate does not warn on its own.
        clone._suppress_convergence_warning = True
        # Nor does it take the cached-W pre-solve: a changed start would move the
        # selected power.
        clone._in_power_search = True
        # Nor does it search for a change point: the power is chosen without those rules.
        clone._change_points_wait = always_waits
        # It is ranked and discarded: it makes no separation statement of its
        # own, and names each design finding within the search's call
        # (``capture_fit_state``, ``disclosure_scope``).
        clone._discarded_fit = True
        self.X, self.y, self.w, self.offset = X, y, sample_weight, offset
        # fit_reml refuses a selection penalty.
        self.selecting = False
        self._fit = self._fit_reml

    def _fit_reml(self, p: float, tol: float | None = None) -> tuple[NDArray, bool, Any]:
        """A search candidate at the search's reml_tol; given ``tol``, a refit with its
        REML stop and its inner fits at it, or at the model's tighter tol."""
        clone = self.clone
        clone.family = Tweedie(p)
        clone._profile_level_anchors = self.anchors_by_power.setdefault(p, {})
        reml_tol, pirls_tol = (
            (_SEARCH_REML_TOL, None) if tol is None else (tol, min(clone._tol, tol))
        )
        # Start every candidate cold, as the published fit does: smoothing
        # inherited from a collapsed term can trap another power in a flat optimum.
        clone.fit_reml(
            self.X,
            self.y,
            sample_weight=self.w,
            offset=self.offset,
            reml_tol=reml_tol,
            pirls_tol=pirls_tol,
            max_reml_iter=_SEARCH_MAX_REML_ITER,
        )
        if "constraint_kkt_incomplete" in (
            clone.result.termination_reason,
            getattr(clone._reml_result, "terminal_refit_termination", None),
        ):
            # Published as not converged to a user, but a candidate whose
            # constrained mode is not certified optimal has no objective to
            # rank this power by.
            raise ObservedModeNotConvergedError(
                "terminal constrained REML refit ended without a complete inner-QP KKT certificate"
            )
        # The clone follows the model's retain_fit_state; a released fit keeps
        # its coefficients but not its fitted mean.
        if clone._retain_fit_state:
            mu = clone._fit_mu
        else:
            from superglm.model import base

            # predict's values without its user-facing warning
            mu = base.predict_exact(clone, self.X, self.offset, warn=False)
        if tol is None and clone._reml_result is not None and self.by_criterion:
            self.mu = mu
        # ``_reml_result`` is None when a shape-constrained fit has no estimated smoothing.
        return mu, bool(clone._solver_pirls_result().converged), clone._reml_result


def _search_at_held_means(objective, start, bounds, *, xatol, maxiter) -> bool | None:
    """Minimise a REML profile via surrogate fits; return convergence or ``None`` to fall back.

    Starts at ``start`` clamped to ``bounds``, fitting at each minimum of
    ``_PowerProfile.near``. Evaluates any unvisited bound before stopping, and
    returns ``True`` once the proposal is within ``xatol`` of the best fitted
    power with a nearby fit confirming the local gap slope. Returns ``None`` on
    an infeasible fit, missing surrogate, or a proposal repeating a worse fitted
    power, signalling bounded-Brent fallback.
    """
    aside = min(0.01, 0.5 * (bounds[1] - bounds[0]))
    p = min(max(start, bounds[0]), bounds[1])
    for _ in range(maxiter):
        if (
            not math.isfinite(objective(p))
            or (near := objective._objective.near(objective)) is None
        ):
            return None
        minimize_profile(near, bounds, xatol=xatol, maxiter=maxiter)
        p, best, fitted = near.best()[0], objective.best()[0], objective.values
        if p in bounds and p not in fitted:
            continue
        if abs(p - best) <= xatol:
            if any(0.0 < abs(q - best) <= 2.0 * aside for q in fitted):
                return True
            p = best + (aside if best + aside <= bounds[1] else -aside)
        elif min(abs(p - q) for q in fitted) <= xatol:
            return None
    return False


def _clone_profile_model(model, X, sample_weight):
    """Clone configured profile state and resolve shorthand only on the clone."""
    profile_model = model._clone_without_features(
        set(),
        lambda2=copy.deepcopy(configured_lambda2(model)),
    )
    profile_model._interaction_specs = copy.deepcopy(model._interaction_specs)
    profile_model._interaction_order = list(model._interaction_order)
    profile_model._pending_interactions = copy.deepcopy(model._pending_interactions)
    if model._splines is not None and not model._specs:
        # clone_without_features() normally clones resolved specs. Preserve
        # unresolved shorthand metadata and resolve it only on the scratch model.
        profile_model._splines = copy.deepcopy(model._splines)
        profile_model._n_knots = copy.deepcopy(model._n_knots)
        profile_model._degree = model._degree
        profile_model._categorical_base = model._categorical_base
        profile_model._auto_detect_features(X, sample_weight)
    # Fit attempts rematerialize constructor intent, so snapshot the runtime
    # copies above, or a resolved custom interaction falls back to its shorthand.
    profile_model._config = type(profile_model._config).capture(profile_model)
    profile_model._config_revision += 1
    return profile_model


def _snapshot_profile_inputs(X, y, sample_weight, offset):
    """Own the inputs the result's lazy interval evaluations keep refitting."""
    return (
        copy.deepcopy(X),
        np.array(y, dtype=np.float64, copy=True),
        np.array(sample_weight, dtype=np.float64, copy=True),
        None if offset is None else np.array(offset, dtype=np.float64, copy=True),
    )


def search_power(
    model,
    X,
    y,
    sample_weight,
    offset,
    *,
    fit_mode: str,
    p_bounds: tuple[float, float] = (1.05, 1.95),
    xatol: float = 1e-3,
    maxiter: int = 30,
    on_evaluation: Callable[[dict], None] | None = None,
) -> TweedieProfileResult:
    """Search ``p_bounds`` for the minimum of the Tweedie power profile.

    Ordinary searches run bounded Brent on the mean negative log-likelihood,
    refitting the mean at each candidate. REML searches minimise the REML
    criterion per row, trying ``_search_at_held_means`` from the model's
    configured ``p`` before falling back to bounded Brent. ``fit_mode`` is
    ``"fit"`` or ``"fit_reml"``. Inputs are validated by ``estimate_p``.
    ``on_evaluation`` receives each feasible candidate as
    ``{"p", "nll", "phi", "fit_converged"}``.
    """
    profile = _PowerProfile(model, X, y, sample_weight, offset, fit_mode)
    objective = RecordedObjective(profile)
    profile.on_evaluation = on_evaluation
    limits = {"xatol": xatol, "maxiter": maxiter}
    search_converged = None
    if fit_mode == "fit_reml":
        start = configured_family(model).p
        search_converged = _search_at_held_means(objective, start, p_bounds, **limits)
        if profile.mu is None and not profile.infeasible:
            # Fits without a REML criterion are ordinary fits; discard the
            # probe and search and report them under ``"fit"``.
            objective.values.clear()
            fit_mode = "fit"
    if search_converged is None:
        search_converged = minimize_profile(objective, p_bounds, **limits)
    # The interval evaluates the same profile later, after the caller's
    # progress display has finished with the search.
    profile.on_evaluation = None
    if not profile.candidates:
        power, reason = next(iter(profile.infeasible.items()))
        # A REML mode that cannot be certified, or a power too close to 1 to
        # profile phi, under either fit mode.
        raise RuntimeError(
            f"No evaluated power in [{p_bounds[0]:.10g}, {p_bounds[1]:.10g}] was feasible; "
            f"the first refusal, at p={power:.10g}: {reason}"
        )
    return _searched_result(profile, objective, fit_mode, p_bounds, search_converged)


def _searched_result(profile, objective, fit_mode, p_bounds, search_converged):
    """The search's estimate, its evaluations in search order and its warnings."""
    p_hat, nll_hat = objective.best()
    best = profile.candidates[p_hat]
    candidates = [profile.candidates.get(p, _INFEASIBLE_CANDIDATE) for p in objective.values]
    evaluations = pd.DataFrame(
        {
            "p": list(objective.values),
            "nll": list(objective.values.values()),
            "phi": [candidate.phi for candidate in candidates],
            "fit_converged": [candidate.fit_converged for candidate in candidates],
        }
    )
    skipped, cautions = _search_warnings(objective.values, profile.infeasible, p_hat, p_bounds)
    winner_caution = _winner_caution(best, p_hat, profile.ml_advice)
    if winner_caution is not None:
        # Disclosed with the estimate, not only once an interval is asked for.
        cautions.append(winner_caution)
    if not search_converged:
        # Brent ran out of steps: p_hat is the best power evaluated, not a located minimum.
        cautions.append(
            f"The power search stopped at its iteration limit; p_hat={p_hat:.6g} is the best "
            "evaluated power and the result reports converged=False."
        )
    # A caution about p_hat is raised as well as recorded: a record alone is
    # easily missed, and an unraised warning is no warning.
    for caution in cautions:
        warn_caller(caution)
    return TweedieProfileResult(
        p_hat=p_hat,
        phi_hat=best.phi,
        nll=nll_hat,
        converged=search_converged and best.fit_converged,
        _caution=winner_caution,
        fit_mode=fit_mode,
        search_fit_mode=fit_mode,
        evaluations=evaluations,
        warnings=skipped + cautions,
        search_nll=nll_hat,
        _objective=objective,
        _candidates=profile.candidates,
        _ll_scale=profile.n,
        _ci_bounds=_interval_bounds(p_hat, p_bounds),
    )


def _winner_caution(best: _Candidate, p_hat: float, ml_advice: str) -> str | None:
    """What the interval rests on when the winner's fit did not settle, per cause.

    The interval inverts the searched curve from its value at p_hat; a fit that
    stopped short can leave that value short of the optimum. Imperfect
    convergence is disclosed, never a reason to withhold the interval.
    """
    if not best.pirls_converged:
        return (
            f"p_hat={p_hat:.6g} rests on a coefficient fit that stopped at its iteration "
            "limit, and so does its interval; raise max_iter for a settled profile value there."
        )
    if not best.reml_converged:
        return (
            f"p_hat={p_hat:.6g} and its interval rest on a candidate REML fit whose "
            f"smoothing parameters did not converge.{ml_advice}"
        )
    return None


def _search_warnings(
    values: dict[float, float], infeasible: dict[float, str], p_hat: float, p_bounds: tuple
) -> tuple[list[str], list[str]]:
    """Skipped powers, and cautions for every edge p_hat touches with nothing beyond it.

    An infeasible power next to p_hat leaves the profile beyond it unknown as well.
    """
    skipped = [f"p={p:.6g} skipped as infeasible: {reason}" for p, reason in infeasible.items()]
    cautions = []
    ordered = sorted(values)
    index = ordered.index(p_hat)
    if p_hat in p_bounds:
        # Rounded responses can make the likelihood rise as p -> 1 (Dunn &
        # Smyth 2005): only an estimate on the lower bound can be that artefact.
        artefact = (
            " (a maximum as p -> 1 can be an artefact of rounded responses, Dunn & Smyth 2005)"
            if p_hat == p_bounds[0]
            else ""
        )
        cautions.append(
            f"p_hat={p_hat:.6g} is at a search bound; the optimum may lie beyond it{artefact}."
        )
    cautions.extend(
        f"p_hat={p_hat:.6g} is next to p={p:.6g}, where the fit was infeasible; the optimum "
        "may lie beyond it, so p_hat is a censored estimate."
        for p in ordered[max(index - 1, 0) : index + 2]
        if math.isinf(values[p])
    )
    return skipped, cautions


def _interval_bounds(p_hat: float, p_bounds: tuple[float, float]) -> tuple[float, float]:
    """Where the interval may look for its endpoints.

    Past the search bounds, except on a side where p_hat sits on the bound:
    the profile beyond it was never searched, so that side is censored there.
    """
    lower = p_bounds[0] if p_hat == p_bounds[0] else min(_CI_BOUNDS[0], p_bounds[0])
    upper = p_bounds[1] if p_hat == p_bounds[1] else max(_CI_BOUNDS[1], p_bounds[1])
    return lower, upper


@dataclass
class TweedieProfileResult:
    """Profile estimate of the Tweedie power ``p`` and dispersion ``phi``.

    ``nll`` is the mean negative log-likelihood of the published fit and
    ``search_nll`` is the searched profile's value at ``p_hat``, which the
    interval and plot measure against. For a REML search, ``search_nll`` and
    each ``nll`` and ``phi`` in ``evaluations`` hold the REML criterion divided
    by the number of rows and its profiled dispersion. ``evaluations`` lists
    every searched power in order, with ``nll = inf`` for infeasible powers.
    ``fit_mode`` is the published fit's regime and ``search_fit_mode`` is the
    searched profile's, which ``search_nll``, the interval and the plot
    describe. The interval is inverted from the lowest point on that curve —
    ``p_hat`` unless interval evaluations find a lower point beyond fit
    tolerances or confirmed by cold refits (``_refined_value``), in which case
    a caution says so.
    """

    p_hat: float
    phi_hat: float
    nll: float
    converged: bool
    fit_mode: str
    evaluations: pd.DataFrame
    warnings: list[str]
    search_nll: float
    _objective: Any = field(repr=False)
    _ll_scale: float = field(repr=False)
    _ci_bounds: tuple[float, float] = field(repr=False)
    _ci_cache: dict[float, Interval] = field(default_factory=dict, repr=False)
    search_fit_mode: str | None = None
    _caution: str | None = field(default=None, repr=False)
    # Each searched power's fit, including those an interval evaluates later.
    _candidates: dict[float, _Candidate] = field(default_factory=dict, repr=False)
    # Cautions about one interval: what its own evaluations found.
    _ci_cautions: dict[float, list[str]] = field(default_factory=dict, repr=False)
    # The point and value each interval is inverted from, which its plot measures from.
    _ci_centres: dict[float, tuple[float, float]] = field(default_factory=dict, repr=False)
    # Powers refitted from cold to tell two recorded values apart: (tol, nll, error).
    _refits: dict[float, tuple[float, float, float]] = field(default_factory=dict, repr=False)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle; a result saved by superglm 0.35.0 is restated in this layout.

        One path for a result pickled on its own (what ``estimate_p`` returns)
        and for one inside a saved model (`restate_v0_35_profile_result`). A
        result saved before intervals recorded their centres has none.
        """
        if "search_trace" in state:
            restated = restate_v0_35_profile_result(state)
            self.__class__ = type(restated)
            state = vars(restated)
        self.__dict__.update({"_ci_centres": {}, "_refits": {}} | state)

    def interval(self, alpha: float = 0.05) -> Interval:
        """Likelihood-ratio interval for p on the searched curve, with censoring flags.

        A censored side, a winner whose fit did not settle, and what the
        interval's own evaluations found (a fit that did not settle, a power
        below p_hat's value, or one its fits cannot tell from p_hat) are
        recorded in ``warnings`` when first computed and warned about on every
        call.
        """
        interval = self._interval(alpha)
        for message in [self._caution] * (self._caution is not None) + self._interval_warnings(
            alpha
        ):
            warn_caller(message)
        return interval

    def _interval_warnings(self, alpha: float) -> list[str]:
        """What one computed interval adds to the estimate's own cautions."""
        alpha = float(alpha)
        censored = censoring_warnings(self._ci_cache[alpha], alpha, "p", self._stopped_at)
        return self._ci_cautions[alpha] + censored

    def _interval(self, alpha: float) -> Interval:
        """The interval, computed once and recorded; reports read it without a warning."""
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self._caution is not None and self._caution not in self.warnings:
            self.warnings.append(self._caution)
        if alpha not in self._ci_cache:
            searched = set(self._objective.values)
            centre, centre_nll = self._centre()
            interval = self._refitted(alpha, centre, centre_nll)
            if interval is None:
                interval, centre, centre_nll = likelihood_ratio_interval(
                    self._objective,
                    centre,
                    centre_nll,
                    self._ci_bounds,
                    alpha=alpha,
                    scale=self._ll_scale,
                    xtol=_CI_XTOL,
                    error=self._evaluation_error,
                    refine=self._refiner(),
                )
            self._ci_cache[alpha] = interval
            self._ci_centres[alpha] = (centre, centre_nll)
            self._ci_cautions[alpha] = self._evaluation_cautions(
                alpha, [p for p in self._objective.values if p not in searched], centre, centre_nll
            )
            self.warnings.extend(self._interval_warnings(alpha))
        return self._ci_cache[alpha]

    def _refitted(self, alpha: float, centre: float, centre_nll: float) -> Interval | None:
        """Return a REML interval by refitting surrogate endpoints, or ``None`` to fall back.

        Inverts ``_PowerProfile.near`` first and refits each closed endpoint
        with ``refitted_interval``; returns ``None`` if no surrogate exists,
        either surrogate end is censored, or any refit is non-finite.
        """
        profile = self._objective._objective
        near = profile.near(self._objective) if hasattr(profile, "near") else None
        if near is None:
            return None
        quick, *_ = likelihood_ratio_interval(
            near,
            centre,
            near(centre),
            self._ci_bounds,
            alpha=alpha,
            scale=self._ll_scale,
            xtol=_CI_XTOL,
            error=lambda _: math.inf,
        )
        if quick.lower_censored or quick.upper_censored:
            return None
        return refitted_interval(
            lambda p: self._ll_scale * (self._objective(p) - centre_nll),
            *(centre, quick, self._ci_bounds, alpha),
        )

    def _evaluation_error(self, p: float) -> float:
        """Bound on the error of the value recorded at p, from its fit's own certificate;
        a fit that did not settle certifies nothing (inf)."""
        candidate = self._candidates[p]
        return candidate.error if candidate.fit_converged else math.inf

    def _refiner(self) -> Callable[[float, float], tuple[float, float]] | None:
        """`_refined_value`, where the searched profile can still fit a power."""
        return self._refined_value if hasattr(self._objective._objective, "refit") else None

    def _refined_value(self, p: float, target: float) -> tuple[float, float]:
        """The profile at p to within ``target`` in mean NLL, and the bound on its error.

        The recorded value where its fit settled and its bound meets the target;
        otherwise a refit from cold at the loosest tolerance that does, a
        certificate being linear in its fit's tolerance, never looser than the
        candidate's own nor tighter than ``_REFIT_TOL_FLOOR``. Settled refits
        are kept, so a comparison asked again is decided again by the same
        values; one that failed is tried again when next asked.
        """
        profile = self._objective._objective
        candidate = self._candidates[p]
        tol = profile.tolerance
        wanted = max(_REFIT_TOL_FLOOR, tol * target / candidate.error)
        if wanted >= tol and candidate.fit_converged:
            return self._objective.values[p], candidate.error
        wanted = min(wanted, tol)
        known = self._refits.get(p)
        if known is None or known[0] > wanted:
            known = (wanted, *profile.refit(p, wanted))
            if math.isfinite(known[2]):
                self._refits[p] = known
        return known[1], known[2]

    def _centre(self, refine: bool = True) -> tuple[float, float]:
        """Where an interval starts: p_hat, or a recorded power below it by more than the
        fits resolve or confirmed by refits (``refine``)."""
        below = credible_lower_point(
            self._objective,
            self.p_hat,
            self.search_nll,
            self._evaluation_error,
            self._refiner() if refine else None,
        )
        if below is None or not below.resolved:
            return self.p_hat, self.search_nll
        return below.x, below.nll

    def _evaluation_cautions(self, alpha, evaluated, centre, centre_nll) -> list[str]:
        """What an interval's own evaluations found: a lower power, or fits that did not settle."""
        level = f"{100.0 * (1.0 - alpha):g}%"
        cautions = []
        if centre != self.p_hat:
            drop = 2.0 * self._ll_scale * (self.search_nll - centre_nll)
            cautions.append(
                f"the {level} interval's search found p={centre:.6g} below p_hat={self.p_hat:.6g} "
                f"on the searched curve, by {drop:.3g} in the likelihood-ratio statistic, more "
                "than its fits resolve: p_hat is a local minimum there, and the interval is "
                "inverted from that lower power."
            )
        # The interval's last comparison, asked again: its settled refits are kept.
        lower = credible_lower_point(
            self._objective, centre, centre_nll, self._evaluation_error, self._refiner()
        )
        if lower is not None and lower.resolved:
            cautions.append(
                f"the {level} interval stopped re-centring with p={lower.x:.6g} still below "
                f"p={centre:.6g} by more than its fits resolve; it is inverted from p={centre:.6g}, "
                "not from the lowest power found."
            )
        elif lower is not None:
            name = "p_hat" if centre == self.p_hat else "p"
            floor = min(_REFIT_TOL_FLOOR, self._objective._objective.tolerance)
            drop = 2.0 * self._ll_scale * (centre_nll - lower.nll)
            caution = (
                f"the {level} interval's search found p={lower.x:.6g} below {name}={centre:.6g} "
                f"on the searched curve, by {drop:.3g} in the likelihood-ratio statistic, "
            )
            if lower.settled:
                caution += (
                    f"which fits of both powers at tol={floor:g} cannot resolve: the fits cannot "
                    f"confirm that {name} is not the minimum, so the interval is inverted from "
                    f"{name}={centre:.6g}."
                )
            else:
                caution += (
                    f"and a refit at tol={floor:g} to tell the two apart did not converge, so "
                    f"the interval is inverted from {name}={centre:.6g}, which may not be the "
                    "minimum; raise max_iter for refits that converge."
                )
            cautions.append(caution)
        # An infeasible power has no fit to report on.
        fits = {p: self._candidates[p] for p in evaluated if p in self._candidates}
        by_cause = (
            (
                [p for p, fit in fits.items() if not fit.pirls_converged],
                "coefficient fits at p={} that stopped at their iteration limit; raise "
                "max_iter for settled profile values there.",
            ),
            (
                [p for p, fit in fits.items() if fit.pirls_converged and not fit.reml_converged],
                "candidate REML fits at p={} whose smoothing parameters did not converge."
                + getattr(self._objective._objective, "ml_advice", ""),
            ),
        )
        for powers, cause in by_cause:
            if powers:
                listed = ", ".join(f"{p:.6g}" for p in sorted(powers))
                cautions.append(f"the {level} interval rests on " + cause.format(listed))
        return cautions

    def _stopped_at(self, end: float) -> str:
        return "a search bound" if end in self._ci_bounds else "next to an infeasible power"

    def ci(self, alpha: float = 0.05) -> tuple[float, float]:
        """``(lower, upper)`` of :meth:`interval`; a censored side is where its search stopped."""
        interval = self.interval(alpha)
        return interval.lower, interval.upper

    def profile_plot(self, alpha: float = 0.05, ax=None):
        """Likelihood-ratio statistic over every evaluated power, with any computed interval."""
        # Measured from the point the shaded interval is inverted from; one saved
        # before intervals recorded it was inverted by the fits' bounds alone, and
        # without an interval, from where one would start.
        alpha = float(alpha)
        if alpha in self._ci_centres:
            centre, centre_nll = self._ci_centres[alpha]
        else:
            centre, centre_nll = self._centre(refine=alpha not in self._ci_cache)
        ax = profile_plot(
            self._objective.values,
            centre,
            centre_nll,
            scale=self._ll_scale,
            alpha=alpha,
            interval=self._ci_cache.get(alpha),
            label="p",
            ax=ax,
        )
        if centre != self.p_hat:
            ax.axvline(self.p_hat, c="k", lw=1, ls=":")
        return ax


@dataclass
class SavedTweedieProfileResult(TweedieProfileResult):
    """A Tweedie power estimate saved by superglm v0.35.0, restated in the current layout.

    It keeps what v0.35.0 reported: ``p_hat``, ``phi_hat``, ``nll``, the
    searched powers (``evaluations``) and every interval computed before it
    was saved.  The profile search that would evaluate new powers was
    retired with v0.35.0's code, so an interval at another ``alpha`` needs a
    new ``estimate_p``; a value from the current engine is never mixed into
    v0.35.0's curve.
    """

    def _interval(self, alpha: float) -> Interval:
        alpha = float(alpha)
        if alpha not in self._ci_cache:
            raise RuntimeError(
                f"This Tweedie power estimate was saved by superglm 0.35.0, which computed "
                f"its interval only at alpha in {sorted(self._ci_cache)}; its profile search "
                "has been retired, so call estimate_p again to compute an interval at "
                f"alpha={alpha:g}."
            )
        return super()._interval(alpha)

    def _centre(self, refine: bool = True) -> tuple[float, float]:
        return self.p_hat, self.search_nll


def _retired_v0_35_search(p: float) -> float:
    """The objective of a restated v0.35.0 profile: its search cannot evaluate new powers."""
    raise RuntimeError(
        f"The profile search saved by superglm 0.35.0 has been retired; p={p:g} cannot be "
        "evaluated on it, so call estimate_p again."
    )


def restate_v0_35_profile_result(fields_: dict[str, Any]) -> SavedTweedieProfileResult:
    """The current layout of a ``TweedieProfileResult`` unpickled from v0.35.0.

    ``fields_`` is the pickled state.  v0.35.0 recorded the searched powers in
    ``search_trace``, each interval as a ``(lower, upper)`` tuple in
    ``_ci_cache`` and its endpoints' status in ``_ci_details_cache`` (now inert
    stand-ins, ``__getattr__`` below).  An endpoint is censored unless its
    status was ``"root_found"``, the only one v0.35.0 located as a
    likelihood-ratio crossing.
    """
    trace = fields_["search_trace"]
    values = dict(zip(trace["p"].astype(float), trace["nll"].astype(float), strict=True))
    objective = RecordedObjective(_retired_v0_35_search)
    objective.values.update(values)
    intervals: dict[float, Interval] = {}
    cautions: dict[float, list[str]] = {}
    details_cache = fields_.get("_ci_details_cache") or {}
    for alpha, bounds in (fields_.get("_ci_cache") or {}).items():
        details = getattr(details_cache.get(alpha), "_retired_state", None)
        if not isinstance(details, dict):
            continue
        status = [getattr(details[side], "_retired_state", {}) for side in ("lower", "upper")]
        intervals[float(alpha)] = Interval(
            float(bounds[0]),
            float(bounds[1]),
            status[0].get("status") != "root_found",
            status[1].get("status") != "root_found",
        )
        cautions[float(alpha)] = [str(message) for message in details.get("warnings", ())]
    search_nll = fields_.get("search_nll")
    ci_lower, ci_upper = fields_["_ci_p_range"]
    return SavedTweedieProfileResult(
        p_hat=float(fields_["p_hat"]),
        phi_hat=float(fields_["phi_hat"]),
        nll=float(fields_["nll"]),
        converged=bool(fields_["converged"]),
        fit_mode=str(fields_["fit_mode"]),
        search_fit_mode=fields_.get("search_fit_mode"),
        evaluations=pd.DataFrame(
            {
                "p": trace["p"].astype(float).to_numpy(),
                "nll": trace["nll"].astype(float).to_numpy(),
                "phi": trace["phi"].astype(float).to_numpy(),
                "fit_converged": trace["fit_converged"].astype(bool).to_numpy(),
            }
        ),
        warnings=list(fields_.get("warnings") or ()),
        search_nll=float(fields_["nll"] if search_nll is None else search_nll),
        _objective=objective,
        _ll_scale=float(fields_["_ll_scale"]),
        _ci_bounds=(float(ci_lower), float(ci_upper)),
        _ci_cache=intervals,
        _ci_cautions=cautions,
    )


# v0.35.0's profile search, density and interval classes, which a model saved
# after estimate_p pickles (its TweedieProfileResult binds the search's
# methods).  The names stay importable as inert stand-ins (PEP 562) so such a
# result loads, on its own or in a model; ``TweedieProfileResult.__setstate__``
# restates it (``restate_v0_35_profile_result``).
_RETIRED_V0_35 = frozenset(
    {
        "TweedieProfileCIDensityProvenance",
        "TweedieProfileCIDetails",
        "TweedieProfileCIEndpoint",
        "TweedieProfileCIEvaluation",
        "_CIDensityAggregate",
        "_CPGRNG",
        "_DensitySummary",
        "_ExactPhiNewtonOutcome",
        "_PhiBoundedResult",
        "_PhiBranchMask",
        "_PhiCandidate",
        "_PhiEvaluationCache",
        "_PhiProfilePoint",
        "_PhiProfileResult",
        "_PhiScoreSearchResult",
        "_PreparedTweedieDensity",
        "_ProfileContext",
        "_ProfileContextREML",
        "_ProfileEvaluation",
        "_TweedieDensityEvaluation",
        "_TweedieLogpdfDiagnostics",
    }
)


def __getattr__(name: str):
    if name in _RETIRED_V0_35:
        from superglm.solvers._structured.retired import RetiredSearchState, retired_class

        return retired_class(__name__, name, RetiredSearchState)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
