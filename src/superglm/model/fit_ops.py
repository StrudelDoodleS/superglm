"""Fitting logic: fit(), fit_path(), fit_reml(), and REML helpers."""

from __future__ import annotations

import contextlib
import copy
import itertools
import logging
import math
import os
import time
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm._group_matrix._lookup_tables import release_lookup_plan
from superglm._utils import _explained_deviance, warn_exposure_twice, weighted_row_sum
from superglm._warn import quiet_warnings, warn_caller
from superglm.diagnostics.convergence import initial_precision_advisory
from superglm.diagnostics.separation import refuse_published_separation, refuses_on_publication
from superglm.distributions import (
    Binomial,
    Distribution,
    Gaussian,
    NegativeBinomial,
    Poisson,
    Tweedie,
    _zero_dispersion_floor,
    clip_mu,
    no_spread,
    nothing_claimed,
    resolve_distribution,
    scale_is_known,
    weighted_log_likelihood,
)
from superglm.features._change_point_rows import change_points_of, stretches_to_find
from superglm.features.change_point import Placement, Placements
from superglm.features.free_levels import check_free_level_selector
from superglm.features.interaction import declared_group_names
from superglm.features.missing import naming_blanks, record_claims
from superglm.features.points import finds_points, note_stretches, to_find
from superglm.links import Link, stabilize_eta
from superglm.model import change_point_ops, path_ops, runtime_canonicalize
from superglm.model.cluster_ops import (
    clusters_of,
    publish_shared_noise,
    refuse_unsupported,
    require_cluster_column,
    warn_shared_noise,
)
from superglm.model.cluster_rows import Rows, adopted, start_of
from superglm.model.cluster_search import settle
from superglm.model.fit_state import (
    _install_fit_state,
    capture_fit_state,
    configured_family,
    configured_lambda2,
    configured_link,
    configured_penalty,
)
from superglm.model.fit_workspace import FitWorkspace
from superglm.model.free_levels import _INTENTIONAL_FREE_LEVELS, fit_free_levels
from superglm.model.input_validation import rows_of, validate_fit_input
from superglm.model.reml_execute import (
    NEWTON_MAX_REML_ITER_DEFAULT,
    NEWTON_REML_TOL_DEFAULT,
    optimize_reml_best,
    record_reml_terminal,
    resolve_max_reml_iter,
    run_fixed_monotone_reml,
)
from superglm.model.reml_finalize import (
    _build_reml_reporting_support_state,
    disclose_held_weak_identification,
    finalize_reml_fit,
    has_group_spread,
)
from superglm.model.reml_ops import model_optimize_direct_reml
from superglm.model.reml_setup import (
    collect_reml_groups,
    constraint_engine_flags,
    initialize_component_lambdas,
    live_reml_lambdas,
    restore_qp_constraints,
    strip_qp_constraints,
    warm_start_lambdas,
)
from superglm.offset_input import OFFSET, model_reads_offset, offset_frame
from superglm.solvers.clip_rows import (
    HeldRows,
    held_likelihood_rows,
    likelihood_null_eta,
    on_likelihood_rows,
    unheld_weights,
    weighted_deviance_sum,
)
from superglm.solvers.dispersion import (
    FREQUENCY_WEIGHTS,
    model_weight_semantics,
    observation_count,
)
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import linear_predictor
from superglm.solvers.pirls import fit_pirls
from superglm.solvers.working_rows import pearson_chi2, score_dispersion
from superglm.types import FitStats

if TYPE_CHECKING:
    from superglm.profiling.nb import ThetaSolve

logger = logging.getLogger(__name__)

_VALID_REML_INTERACTION_MODES = {"full", "fast_candidate"}
_FAST_CANDIDATE_REML_ITER_CAP = 5
# Screening candidates are ranked, never published; under the 5-iteration cap
# the tight publication default cannot buy determination -- it only burns an
# extra Newton iteration and flips converged flags in screening logs.
_FAST_CANDIDATE_REML_TOL = 1e-6

__all__ = [
    "PathResult",
    "fit",
    "fit_path",
    "fit_reml",
    "model_optimize_direct_reml",
]


def _immutable_path_array(values, *, dtype) -> NDArray:
    """Return a contiguous array whose immutable bytes backing cannot be reopened."""
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    # A bytes owner is intentional: write=False alone can be reversed with
    # setflags(write=True), while a bytes-backed view cannot be reopened.
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class PathResult:
    """Immutable container for regularization path results.

    ``coef_path`` and ``intercept_path`` are each point's public coefficients
    and raw intercept, and ``deviance_path`` its fitted deviance.  Rebuilding
    a point's predictor as ``X @ coef_path[i] + intercept_path[i]`` cancels
    each numeric column's offset ``c`` against the raw intercept, so a row
    errs by about ``2u |c' beta|`` (``u = 2**-53``), or ``2u c / s`` of the
    term's effect for a column of spread ``s``.  The ratio ``c / s`` decides
    it, not the units: a year (``c / s`` near 300) or an epoch time in seconds
    over months stays near ``1e-13`` of the effect, while an offset many orders
    of magnitude above the spread (a raw ID, or a timestamp over a spread of
    seconds or less) loses visible digits.  The fitted model predicts at the
    last point with the centred predictor; to predict at point ``i``, refit at
    ``selection_penalty=lambda_seq[i]``, which reproduces the point to the
    solver's ``tol``.  ``separation_path`` holds each point's runtime
    separation finding, ``None`` where its solve had none; ``fit_path`` warns
    once naming the points that have one, or refuses under
    ``separation="error"``.
    """

    lambda_seq: NDArray  # shape (n_lambda,)
    coef_path: NDArray  # shape (n_lambda, p)
    intercept_path: NDArray  # shape (n_lambda,)
    deviance_path: NDArray  # shape (n_lambda,)
    n_iter_path: NDArray  # shape (n_lambda,) — PIRLS iters per lambda
    converged_path: NDArray  # shape (n_lambda,) — bool
    edf_path: NDArray | None = None  # shape (n_lambda,) — effective df
    separation_path: tuple[str | None, ...] | None = None  # per point, or None

    def __post_init__(self) -> None:
        normalized = {
            "lambda_seq": _immutable_path_array(self.lambda_seq, dtype=np.float64),
            "coef_path": _immutable_path_array(self.coef_path, dtype=np.float64),
            "intercept_path": _immutable_path_array(self.intercept_path, dtype=np.float64),
            "deviance_path": _immutable_path_array(self.deviance_path, dtype=np.float64),
            "n_iter_path": _immutable_path_array(self.n_iter_path, dtype=np.int64),
            "converged_path": _immutable_path_array(self.converged_path, dtype=np.bool_),
            "edf_path": (
                None
                if self.edf_path is None
                else _immutable_path_array(self.edf_path, dtype=np.float64)
            ),
            "separation_path": (
                None if self.separation_path is None else tuple(self.separation_path)
            ),
        }
        for name, value in normalized.items():
            object.__setattr__(self, name, value)

    def __reduce__(self):
        """Route pickle restoration through the immutable constructor boundary."""
        return (
            type(self),
            (
                self.lambda_seq,
                self.coef_path,
                self.intercept_path,
                self.deviance_path,
                self.n_iter_path,
                self.converged_path,
                self.edf_path,
                self.separation_path,
            ),
        )

    def to_frame(self):
        """Return path telemetry as a pandas DataFrame."""
        import pandas as pd

        data = {
            "step": np.arange(len(self.lambda_seq), dtype=int),
            "lambda": np.asarray(self.lambda_seq, dtype=np.float64),
            "deviance": np.asarray(self.deviance_path, dtype=np.float64),
            "n_iter": np.asarray(self.n_iter_path, dtype=int),
            "converged": np.asarray(self.converged_path, dtype=bool),
        }
        if self.edf_path is not None:
            data["edf"] = np.asarray(self.edf_path, dtype=np.float64)
        return pd.DataFrame(data)

    def to_telemetry(self) -> dict[str, list]:
        """Return path telemetry as JSON-serializable lists."""
        telemetry = {
            "lambda_seq": np.asarray(self.lambda_seq, dtype=np.float64).tolist(),
            "deviance_path": np.asarray(self.deviance_path, dtype=np.float64).tolist(),
            "n_iter_path": np.asarray(self.n_iter_path, dtype=int).tolist(),
            "converged_path": [bool(v) for v in self.converged_path],
            "intercept_path": np.asarray(self.intercept_path, dtype=np.float64).tolist(),
        }
        if self.edf_path is not None:
            telemetry["edf_path"] = np.asarray(self.edf_path, dtype=np.float64).tolist()
        return telemetry


def _reject_lambda_policy_fit(model, method: str = "fit") -> None:
    """lambda_policy is read by fit_reml() and fit_ncv() only; reject fit() and fit_path().

    An ``OrderedCategorical`` carries its policy on its spline basis.
    """
    from superglm.features.ordered_categorical import OrderedCategorical

    for name, spec in model._specs.items():
        smooth = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        if getattr(smooth, "_lambda_policy", None) is not None:
            raise NotImplementedError(
                f"lambda_policy on feature '{name}' is only supported with "
                f"fit_reml() and fit_ncv(), not {method}(). Use fit_reml() or fit_ncv(), "
                f"or remove lambda_policy."
            )


def _reject_random_effect_selection_fit(model, method: str) -> None:
    """Keep structured variance components out of selection-penalty fit paths."""
    from superglm.features.factor_smooth import FactorSmooth
    from superglm.features.random_effect import RandomEffect

    random_effect_names = [
        name for name, spec in model._specs.items() if isinstance(spec, RandomEffect)
    ]
    factor_smooth_names = [
        name for name, spec in model._interaction_specs.items() if isinstance(spec, FactorSmooth)
    ]
    if random_effect_names:
        joined = ", ".join(repr(name) for name in random_effect_names)
        raise NotImplementedError(
            f"RandomEffect feature(s) {joined} are only supported with fit_reml(), not {method}()."
        )
    if factor_smooth_names:
        joined = ", ".join(repr(name) for name in factor_smooth_names)
        raise NotImplementedError(
            f"FactorSmooth interaction(s) {joined} are only supported with "
            f"fit_reml(), not {method}()."
        )


def _check_random_effect_nesting(model, X) -> None:
    """Validate declared nesting and name near-nested pairs on the training rows.

    Runs once per REML entry point. A row that breaks ``RandomEffect(nested_in=)``
    is an error; an undeclared pair that nests on all but a few rows is named
    once, in a warning that never changes the fit.
    """
    import warnings

    from superglm.features.random_effect import near_nesting_notes, validate_declared_nesting

    validate_declared_nesting(model._specs, X.column_array)
    for note in near_nesting_notes(model._specs, X.column_array):
        warnings.warn(note, UserWarning, stacklevel=4)


# The null fit's limit on bracket expansions and on Brent's iterations.
_NULL_MAX_ITER = 100


def _null_bracket(
    deviance, points: NDArray, *, values: NDArray | None = None
) -> tuple[float, float, float] | None:
    """A bracket ``(lo, best, hi)`` holding a minimum of ``deviance``, from the best of ``points``.

    ``best`` is the lowest point and ``lo``, ``hi`` its neighbours. A lowest
    point at an end is walked outward with doubling steps until the deviance
    stops falling, or is not finite; None after ``_NULL_MAX_ITER`` steps that
    all fell. When ``values`` is provided for already-unique sorted ``points``
    of length >= 2, those deviances are reused without re-evaluating ``deviance``.
    """
    if values is not None and points.size >= 2 and len(values) == points.size:
        xs = points
        fs = values
    else:
        xs = np.unique(points)
        if xs.size == 1:
            step0 = max(1.0, abs(float(xs[0])) * 1e-3)
            xs = xs[0] + np.array([-step0, 0.0, step0])
        fs = [deviance(x) for x in xs]
    i = int(np.argmin(fs))
    if not np.isfinite(fs[i]):
        return None
    if 0 < i < xs.size - 1:
        return float(xs[i - 1]), float(xs[i]), float(xs[i + 1])
    end, inner = (0, 1) if i == 0 else (-1, -2)
    x, f, step = xs[end], fs[end], 2.0 * (xs[end] - xs[inner])
    for _ in range(_NULL_MAX_ITER):
        trial = x + step
        f_trial = deviance(trial)
        if not f_trial < f:
            ends = sorted((float(trial), float(x - step / 2)))
            return ends[0], float(x), ends[1]
        x, f, step = trial, f_trial, 2.0 * step
    return None


def _weighted_median_canonical(values: NDArray, weights: NDArray) -> float:
    """Row-order-invariant weighted median via exact per-value ``math.fsum`` aggregation."""
    w_arr = np.asarray(weights, dtype=np.float64)
    w_max = float(np.max(w_arr)) if w_arr.size else 0.0
    if math.isfinite(w_max) and w_max > 0.0:
        w_arr = np.ldexp(w_arr, -math.frexp(w_max)[1])
    order = np.lexsort((w_arr, values))
    s_vals = values[order]
    s_w = w_arr[order]
    uniq, starts = np.unique(s_vals, return_index=True)
    ends = np.append(starts[1:], s_vals.size)
    u_w = [
        float(s_w[int(s)]) if e - s == 1 else math.fsum(s_w[int(s) : int(e)])
        for s, e in zip(starts, ends, strict=True)
    ]
    cw = np.cumsum(np.asarray(u_w, dtype=np.float64))
    half = 0.5 * math.fsum(u_w)
    idx = int(np.searchsorted(cw, half))
    return float(uniq[min(idx, uniq.size - 1)])


def _null_brent(deviance, bracket: tuple[float, float, float]):
    """Brent's method on ``bracket``, started from its best point.

    It runs on ``t = (b - best) / (hi - lo)``, so its absolute floor on the
    step (SciPy's ``1e-11``) is a share of the bracket, the same in any units.
    A bracket whose best point ties a neighbour, on a flat stretch of the
    deviance, is searched by the bounded method instead.
    """
    from scipy.optimize import minimize_scalar

    lo, best, hi = bracket
    if not (hi > lo and np.isfinite(lo) and np.isfinite(hi) and np.isfinite(best)):
        return best, False

    best_x = float(best)
    best_f = float(deviance(best_x))

    def eval_dev(x: float) -> float:
        nonlocal best_x, best_f
        val = float(deviance(x))
        if np.isfinite(val) and (not np.isfinite(best_f) or val < best_f):
            best_x = float(x)
            best_f = val
        return val

    # Shrink non-finite ends inward toward ``best`` so SciPy's Brent/bounded
    # interpolation never subtracts ``inf - inf`` inside the search interval.
    if not np.isfinite(eval_dev(lo)):
        bad, ok = lo, best
        for _ in range(52):
            mid = 0.5 * (bad + ok)
            if mid == bad or mid == ok:
                break
            if np.isfinite(eval_dev(mid)):
                ok = mid
            else:
                bad = mid
        lo = ok
    if not np.isfinite(eval_dev(hi)):
        ok, bad = best, hi
        for _ in range(52):
            mid = 0.5 * (ok + bad)
            if mid == ok or mid == bad:
                break
            if np.isfinite(eval_dev(mid)):
                ok = mid
            else:
                bad = mid
        hi = ok
    width = hi - lo
    if not (width > 0.0 and np.isfinite(width)):
        return best_x, np.isfinite(best_f)

    origin = best_x if lo < best_x < hi else best

    def scaled(t: float) -> float:
        return eval_dev(origin + t * width)

    if lo < origin < hi:
        try:
            found = minimize_scalar(
                scaled,
                bracket=((lo - origin) / width, 0.0, (hi - origin) / width),
                method="brent",
                options={"maxiter": _NULL_MAX_ITER},
            )
        except ValueError:
            found = minimize_scalar(
                scaled,
                bounds=((lo - origin) / width, (hi - origin) / width),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
            )
    else:
        found = minimize_scalar(
            scaled,
            bounds=((lo - origin) / width, (hi - origin) / width),
            method="bounded",
            options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
        )
    eval_dev(origin + float(found.x) * width)
    success = bool(found.success)
    # Polish in a narrow centered bracket around best_x on wide brackets where
    # Brent's default sqrt(eps) * width tolerance leaves macroscopic error.
    if lo < best_x < hi and width > 1e3:
        cur_w = width
        for _ in range(3):
            if not (lo < best_x < hi):
                break
            step_p = max(1e-6 * cur_w, 1e-12 * max(1.0, abs(best_x)))
            p_lo = max(lo, best_x - step_p)
            p_hi = min(hi, best_x + step_p)
            p_w = p_hi - p_lo
            if not (0.0 < p_w < 0.1 * cur_w and p_lo < best_x < p_hi):
                break
            p_origin = best_x
            prev_f = best_f
            try:
                p_found = minimize_scalar(
                    lambda t, _o=p_origin, _w=p_w: eval_dev(_o + t * _w),
                    bounds=((p_lo - p_origin) / p_w, (p_hi - p_origin) / p_w),
                    method="bounded",
                    options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
                )
                eval_dev(p_origin + float(p_found.x) * p_w)
                success = success or bool(p_found.success)
            except ValueError:
                break
            cur_w = p_w
            if cur_w <= 1e-6 * max(1.0, abs(best_x)) and best_f >= prev_f:
                break

    # Preserve relative resolution when the best point sits near one end of a
    # wide bracket (for example, near a lower power-link boundary at ~1e-12).
    if np.isfinite(best_x) and np.isfinite(best_f):
        if lo >= 0.0:
            r_lo = max(lo, best_x / 16.0) if best_x > 0.0 else lo
            r_hi = min(hi, max(best_x * 16.0, lo + 1e-11))
        else:
            local_span = 16.0 * max(abs(best_x), 1e-12)
            r_lo = max(lo, best_x - local_span)
            r_hi = min(hi, best_x + local_span)
        r_width = r_hi - r_lo
        if r_width > 0.0 and np.isfinite(r_width) and r_width < 0.5 * width:

            def local_scaled(t: float) -> float:
                return eval_dev(r_lo + t * r_width)

            refined = minimize_scalar(
                local_scaled,
                bounds=(0.0, 1.0),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
            )
            eval_dev(r_lo + float(refined.x) * r_width)
            success = success or bool(refined.success)

    return best_x, success


def _log_power_null_intercept(y, weights, offset, distribution, link) -> float | None:
    """The closed-form null intercept under the log link with variance ``mu**p``.

    The score ``exp((1-p) b) (A - B exp(b))``, with ``A = sum(w y exp((1-p) o))``
    and ``B = sum(w exp((2-p) o))``, has the one root ``log(A) - log(B)``,
    formed here as two log-sum-exp reductions. None for another family or
    link, or a response with no positive mass.
    """
    from scipy.special import logsumexp

    from superglm._family_link import pair_of
    from superglm.distributions import Gamma, Poisson, Tweedie
    from superglm.links import LogLink

    # The built-in mapping only: subclasses and instance overrides take the general path.
    if not pair_of(distribution, link).link_is_shipped or type(link) is not LogLink:
        return None
    if isinstance(distribution, Poisson):
        power = 1.0
    elif isinstance(distribution, Gamma):
        power = 2.0
    elif isinstance(distribution, Tweedie):
        power = float(distribution.p)
    else:
        return None
    carried = weights > 0.0
    o, w, response = offset[carried], weights[carried], y[carried]
    if not np.any(w * response > 0.0):
        return None
    root = logsumexp((1.0 - power) * o, b=w * response) - logsumexp((2.0 - power) * o, b=w)
    return float(root) if np.isfinite(root) else None


def _null_curvature_kind(distribution, link) -> str | None:
    """How the deviance curves in ``eta``: ``"canonical"`` (convex, observed information is
    Fisher's), ``"convex"`` (the log link of a power-variance or NB2 family), or None."""
    from superglm.distributions import Binomial, Gamma, Gaussian, NegativeBinomial, Poisson, Tweedie
    from superglm.links import IdentityLink, InverseLink, LogitLink, LogLink

    canonical = (
        (Binomial, LogitLink),
        (Poisson, LogLink),
        (Gamma, InverseLink),
        (Gaussian, IdentityLink),
    )
    # Built-in mappings only, as for the closed form: a subclass takes Brent's method.
    if any(isinstance(distribution, d) and type(link) is k for d, k in canonical):
        return "canonical"
    if isinstance(distribution, (Gamma, Tweedie, NegativeBinomial)) and type(link) is LogLink:
        return "convex"
    return None


def _convex_null_intercept(b, y, weights, offset, distribution, link, kind) -> float | None:
    """The null intercept by safeguarded Newton steps, where the deviance is convex in it.

    Each step divides the score by the observed information (the Fisher information
    under a canonical link). The score's signs bracket the root, and a step leaving the
    bracket is bisected (Numerical Recipes, 2nd ed., 9.4). Convexity means a step that
    keeps the score's sign lowered the deviance, so the deviance is evaluated only after
    a step that crossed the root, and bisected back if it rose by more than glm.fit's
    relative 1e-8. None when the information is not positive, or after
    ``_NULL_MAX_ITER`` points: Brent's method then takes over.
    """
    from superglm._family_link import pair_of, working_mean
    from superglm.links import declared_eta_domain, interior_eta, outside_eta_domain
    from superglm.solvers.irls_state import working_eta

    violates = pair_of(distribution, link).predictor_violation
    outside = outside_eta_domain(link)
    carried = np.asarray(weights, dtype=np.float64) > 0.0

    def means(b):
        raw = b + offset
        if violates is not None and violates(raw, weights):
            return raw, None
        eta = working_eta(distribution, link, raw, weights)
        if outside is not None:
            bad = outside(raw)
            if np.any(bad & carried):
                return eta, None
            if np.any(bad):
                eta = np.where(bad, interior_eta(link), eta)
        return eta, working_mean(distribution, link, eta)

    def deviance(mu):
        if mu is None:
            return np.inf
        value = weighted_row_sum(weights, distribution.deviance_unit, y, mu)
        return value if np.isfinite(value) else np.inf

    below, above = -np.inf, np.inf
    accepted = accepted_sign = accepted_deviance = None
    for _ in range(_NULL_MAX_ITER):
        eta, mu = means(b)
        if mu is None:
            if accepted is None:
                return None
            b = 0.5 * (accepted + b)
            continue
        dmu = link.deriv_inverse(eta)
        V = distribution.variance(mu)
        residual = weights * (y - mu)
        score = float(np.sum(residual * dmu / V))
        if score > 0.0:
            below = b
        else:
            above = b
        candidate_deviance = None
        if accepted is not None and (score > 0.0) != accepted_sign:
            if accepted_deviance is None:
                accepted_deviance = deviance(means(accepted)[1])
            candidate_deviance = deviance(mu)
            if not candidate_deviance - accepted_deviance < 1e-8 * (0.1 + abs(candidate_deviance)):
                b = 0.5 * (accepted + b)
                continue
        accepted, accepted_sign, accepted_deviance = b, score > 0.0, candidate_deviance
        information = float(np.sum(weights * dmu**2 / V))
        if kind != "canonical":
            curvature = (
                link.deriv2_inverse(eta) / V - dmu**2 * distribution.variance_derivative(mu) / V**2
            )
            information -= float(np.sum(residual * curvature))
        if not information > 0.0:
            return None
        step = score / information
        # The step's change in the means, relative to their size: unit-free
        # under every link.
        if abs(step) * float(np.sum(weights * np.abs(dmu))) <= 1e-8 * float(
            np.sum(weights * np.abs(mu))
        ):
            if outside is not None and means(b + step)[1] is None:
                dom = declared_eta_domain(link)
                carried_off = offset[carried]
                if dom is not None and carried_off.size:
                    wall: float | None = None
                    if step < 0.0 and math.isfinite(dom[0]):
                        wall = float(
                            np.nextafter(float(dom[0]) - float(np.min(carried_off)), np.inf)
                        )
                    elif step > 0.0 and math.isfinite(dom[1]):
                        wall = float(
                            np.nextafter(float(dom[1]) - float(np.max(carried_off)), -np.inf)
                        )
                    if wall is not None:
                        wall_mu = means(wall)[1]
                        if wall_mu is not None and deviance(wall_mu) < deviance(mu):
                            return wall
                half = b + 0.5 * step
                half_mu = means(half)[1]
                if half_mu is not None and deviance(half_mu) < deviance(mu):
                    b = half
                    continue
                return b
            return b + step
        b += step
        if np.isfinite(below) and np.isfinite(above) and not below < b < above:
            b = 0.5 * (below + above)
    return None


def _compute_null_mu(
    y: NDArray,
    weights: NDArray,
    offset: NDArray | None,
    distribution: Distribution,
    link: Link,
    *,
    weight_semantics: str,
) -> NDArray:
    """Null model prediction: intercept-only MLE, offset-aware.

    The intercept minimises the weighted deviance: in closed form under a log link with
    variance ``mu**p`` where no clip acts, by safeguarded Newton steps where the deviance
    is convex in it, and otherwise by Brent's method (1973, ch. 5) on a bracket grown
    from the best offset-quantile start. A response on the family's edge takes its
    limit. Under extreme offsets (logit beyond about +-24, log beyond about +-71) or a
    non-convex link (sqrt, cauchit) the minimisation may stop above the true minimum.
    Where the link has no predictor for the mean response (Gaussian log link, mean at or
    below 0) the null means are NaN, with a warning. ``weight_semantics`` is unused.
    """
    from superglm._family_link import clip_working_mu, pair_of, working_mean
    from superglm.distributions import Gaussian, clip_mu, mean_domain
    from superglm.links import SqrtLink
    from superglm.solvers.mode_score import compensated_weighted_mean

    pair = pair_of(distribution, link)
    violates = pair.predictor_violation
    carried_mask = np.asarray(weights, dtype=np.float64) > 0.0
    const_offset_val = 0.0
    if offset is None or offset.size == 0:
        offset_is_const = True
    else:
        carried_off = np.asarray(offset, dtype=np.float64)[carried_mask]
        if carried_off.size == 0:
            offset_is_const = True
        elif bool(np.all(np.isfinite(carried_off))) and float(np.min(carried_off)) == float(
            np.max(carried_off)
        ):
            offset_is_const = True
            const_offset_val = float(carried_off[0])
        else:
            offset_is_const = False
    has_offset = not offset_is_const
    if has_offset:
        assert offset is not None
        closed = _log_power_null_intercept(y, weights, offset, distribution, link)
        if closed is not None:
            eta = closed + offset
            mu = np.exp(eta)
            # The root minimises the clipped deviance only where no clip or domain rule acts.
            if (
                np.array_equal(stabilize_eta(eta, link), eta)
                and np.array_equal(clip_mu(mu, distribution), mu)
                and (violates is None or not violates(eta, weights))
            ):
                return mu
    # Without a varying offset the weighted mean is the null mean, to the rounding of
    # its own value (np.average alone sat 1.5 ulp off on two adjacent-float
    # levels, inflating the null deviance 5x); with one it only starts the search.
    y_bar = (
        compensated_weighted_mean(y, weights) if offset_is_const else np.average(y, weights=weights)
    )
    domain = mean_domain(distribution)
    if y_bar == 0.0 and domain.positive and not domain.bounded_above:
        # An all-zero response of a positive family has no positive mean in
        # any units; it keeps the stand-in it always had.
        y_bar = 1e-10
    else:
        # The family's working clip, as the fitted means get: the weighted mean in
        # whatever units the response has, however small.
        y_bar = float(clip_working_mu(np.asarray(y_bar), distribution, link))

    if not has_offset:
        from superglm.links import outside_eta_domain as _outside_eta_domain

        _outside = _outside_eta_domain(link)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            eta_arr = np.asarray(link.link(np.atleast_1d(y_bar)), dtype=np.float64)
            eta_null = float(eta_arr[0])
            if const_offset_val != 0.0 and math.isfinite(eta_null):
                eta_reached = (eta_null - const_offset_val) + const_offset_val
                eta_arr = np.array([eta_reached], dtype=np.float64)
            else:
                eta_reached = eta_null
            eta_vec = np.full(len(y), eta_reached, dtype=np.float64)
        if (
            np.isfinite(eta_reached)
            and (violates is None or not violates(eta_vec, weights))
            and (_outside is None or not bool(np.any(_outside(eta_arr))))
        ):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
                stable_eta = stabilize_eta(eta_arr, link)
                stable_ok = np.array_equal(stable_eta, eta_arr)
                roundtrip = (
                    float(working_mean(distribution, link, stable_eta)[0]) if stable_ok else np.nan
                )
            if (
                stable_ok
                and np.isfinite(roundtrip)
                and math.isclose(roundtrip, y_bar, rel_tol=1e-7, abs_tol=1e-12)
            ):
                mu_out = y_bar if const_offset_val == 0.0 else roundtrip
                return np.full(len(y), mu_out)
        if offset is None:
            offset = np.zeros(len(y), dtype=np.float64)

    assert offset is not None

    from superglm.links import interior_eta, outside_eta_domain
    from superglm.solvers.irls_state import (
        _gaussian_sqrt_stationary_u,
        interior_start_intercept,
        working_eta,
    )

    outside = outside_eta_domain(link)
    carried_mask = np.asarray(weights, dtype=np.float64) > 0.0

    def means(b: float) -> NDArray:
        raw = b + offset
        if violates is not None and violates(raw, weights):
            return np.full(len(y), np.nan, dtype=np.float64)
        eta = working_eta(distribution, link, raw, weights)
        if outside is not None:
            bad = outside(raw)
            if np.any(bad & carried_mask):
                return np.full(len(y), np.nan, dtype=np.float64)
            if np.any(bad):
                eta = np.where(bad, interior_eta(link), eta)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            return working_mean(distribution, link, eta)

    def deviance(b: float) -> float:
        mu = means(b)
        if not np.all(np.isfinite(mu[carried_mask])):
            return np.inf
        value = weighted_row_sum(weights, distribution.deviance_unit, y, mu)
        return value if np.isfinite(value) else np.inf

    carried = offset[carried_mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        eta_bar = float(link.link(np.atleast_1d(y_bar))[0])
    if not np.isfinite(eta_bar):
        from superglm.diagnostics.convergence import warn_null_model_unavailable

        warn_null_model_unavailable(type(link).__name__, y_bar)
        return np.full(len(y), np.nan)
    from superglm._family_link import _inverse_owner
    from superglm.links import PowerLink, declared_eta_domain

    bounds = pair.bounded_eta_range
    dom = declared_eta_domain(link)
    is_sqrt_link = _inverse_owner(link) is SqrtLink
    w_c_all = np.asarray(weights[carried_mask], dtype=np.float64)
    w_med_carried = _weighted_median_canonical(carried, w_c_all) if carried.size else 0.0
    if carried.size:
        eff_lo = -np.inf
        eff_hi = np.inf
        if bounds is not None:
            eff_lo = max(eff_lo, float(bounds[0]))
            eff_hi = min(eff_hi, float(bounds[1]))
        if dom is not None:
            eff_lo = max(eff_lo, float(dom[0]))
            eff_hi = min(eff_hi, float(dom[1]))
        lo_fin = math.isfinite(eff_lo)
        hi_fin = math.isfinite(eff_hi)
        if is_sqrt_link and domain.bounded_above:
            offset_ref = float(np.min(carried))
        elif lo_fin or hi_fin:
            with np.errstate(over="ignore"):
                ptp_c = float(np.max(carried)) - float(np.min(carried))
            d_lo = abs(eff_lo) if lo_fin else math.inf
            d_hi = abs(eff_hi) if hi_fin else math.inf
            min_c = float(np.min(carried))
            max_c = float(np.max(carried))
            if (
                lo_fin
                and d_lo <= d_hi
                and (
                    (math.isfinite(ptp_c) and d_lo < 1e-3 * ptp_c)
                    or abs(w_med_carried - min_c) <= 1.0
                )
            ):
                offset_ref = min_c
            elif (
                hi_fin
                and d_hi < d_lo
                and (
                    (math.isfinite(ptp_c) and d_hi < 1e-3 * ptp_c)
                    or abs(max_c - w_med_carried) <= 1.0
                )
            ):
                offset_ref = max_c
            else:
                offset_ref = w_med_carried
        else:
            offset_ref = w_med_carried
    else:
        offset_ref = 0.0
    rel_offset = offset - offset_ref
    rel_carried = rel_offset[carried_mask]

    best_cubic_mu: NDArray | None = None
    best_cubic_dev = np.inf
    best_cubic_unclipped = False
    if isinstance(distribution, Gaussian) and is_sqrt_link and carried.size:
        rel_med_sq = offset - w_med_carried
        for u_rt in _gaussian_sqrt_stationary_u(rel_med_sq, y, weights):
            raw_rt = u_rt + rel_med_sq
            if violates is not None and violates(raw_rt, weights):
                continue
            eta_rt = working_eta(distribution, link, raw_rt, weights)
            if outside is not None:
                bad_rt = outside(raw_rt)
                if np.any(bad_rt & carried_mask):
                    continue
                if np.any(bad_rt):
                    eta_rt = np.where(bad_rt, interior_eta(link), eta_rt)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                mu_rt = working_mean(distribution, link, eta_rt)
                mu_raw_rt = np.asarray(link.inverse(eta_rt), dtype=np.float64)
            if not np.all(np.isfinite(mu_rt[carried_mask])):
                continue
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                d_rt = weighted_row_sum(weights, distribution.deviance_unit, y, mu_rt)
            if math.isfinite(d_rt) and d_rt < best_cubic_dev:
                best_cubic_dev = d_rt
                best_cubic_mu = mu_rt
                best_cubic_unclipped = np.array_equal(
                    eta_rt[carried_mask], raw_rt[carried_mask]
                ) and np.array_equal(mu_rt[carried_mask], mu_raw_rt[carried_mask])

    def means_u(u: float) -> NDArray:
        raw = u + rel_offset
        if violates is not None and violates(raw, weights):
            return np.full(len(y), np.nan, dtype=np.float64)
        eta = working_eta(distribution, link, raw, weights)
        if outside is not None:
            bad = outside(raw)
            if np.any(bad & carried_mask):
                return np.full(len(y), np.nan, dtype=np.float64)
            if np.any(bad):
                eta = np.where(bad, interior_eta(link), eta)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            return working_mean(distribution, link, eta)

    def dev_u(u: float) -> float:
        mu = means_u(u)
        if not np.all(np.isfinite(mu[carried_mask])):
            return np.inf
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            value = weighted_row_sum(weights, distribution.deviance_unit, y, mu)
        return value if np.isfinite(value) else np.inf

    def score_u(u: float) -> float:
        raw = u + rel_offset
        if violates is not None and violates(raw, weights):
            return np.nan
        eta = working_eta(distribution, link, raw, weights)
        if outside is not None:
            bad = outside(raw)
            if np.any(bad & carried_mask):
                return np.nan
            if np.any(bad):
                eta = np.where(bad, interior_eta(link), eta)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            mu = working_mean(distribution, link, eta)
            if not np.all(np.isfinite(mu[carried_mask])):
                return np.nan
            dmu = np.asarray(link.deriv_inverse(eta), dtype=np.float64)
            var = np.asarray(distribution.variance(mu), dtype=np.float64)
            val = float(
                np.sum(
                    weights[carried_mask]
                    * (y[carried_mask] - mu[carried_mask])
                    * dmu[carried_mask]
                    / var[carried_mask]
                )
            )
        return val if np.isfinite(val) else np.nan

    _power_ladder_m = (1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.3, 8.0)

    if is_sqrt_link and (domain.bounded_above or dom is not None) and carried.size:
        s_lo = -np.inf
        s_hi = np.inf
        if domain.bounded_above:
            limit = 1.0 if domain.upper == 1.0 else math.sqrt(float(domain.upper))
            s_lo = max(s_lo, -limit - float(np.min(rel_carried)))
            s_hi = min(s_hi, limit - float(np.max(rel_carried)))
        if dom is not None:
            s_lo = max(s_lo, float(dom[0]) - float(np.min(rel_carried)))
            s_hi = min(s_hi, float(dom[1]) - float(np.max(rel_carried)))
        if not (s_lo < s_hi):
            from superglm.diagnostics.convergence import warn_null_model_infeasible

            warn_null_model_infeasible(type(link).__name__, float(np.ptp(carried)))
            return np.full(len(y), np.nan, dtype=np.float64)
        if math.isfinite(s_lo) and math.isfinite(s_hi):
            from scipy.optimize import minimize_scalar

            s_lo_in = float(np.nextafter(s_lo, np.inf))
            s_hi_in = float(np.nextafter(s_hi, -np.inf))
            if not (s_lo < s_lo_in < s_hi):
                from superglm.diagnostics.convergence import warn_null_model_infeasible

                warn_null_model_infeasible(type(link).__name__, float(np.ptp(carried)))
                return np.full(len(y), np.nan, dtype=np.float64)
            zero_forbidden = violates is not None and bool(
                violates(np.array([0.0], dtype=np.float64), np.ones(1, dtype=np.float64))
            )
            cuts = np.unique(-rel_carried)
            cuts = cuts[(cuts > s_lo) & (cuts < s_hi)]
            edges = np.concatenate(([s_lo], cuts, [s_hi]))
            n_sub = edges.size - 1
            with np.errstate(over="ignore"):
                widths = np.diff(edges)
            rel_m = float(np.average(rel_offset, weights=weights))
            rel_q = np.quantile(rel_carried, np.linspace(0.0, 1.0, 5))
            rel_med = float(np.median(rel_carried))
            w_c_sq = np.asarray(weights[carried_mask], dtype=np.float64)
            rel_wmed = _weighted_median_canonical(rel_carried, w_c_sq)

            with np.errstate(over="ignore"):
                sq_w = s_hi - s_lo
            sq_cands_list: list[float] = [
                s_lo_in,
                s_hi_in,
                0.5 * s_lo + 0.5 * s_hi,
                0.5 * s_lo_in + 0.5 * s_hi_in,
            ]
            if s_lo_in < s_hi_in:
                with np.errstate(over="ignore"):
                    span_in = s_hi_in - s_lo_in
                if math.isfinite(span_in):
                    sq_cands_list.extend(float(x) for x in np.linspace(s_lo_in, s_hi_in, 256))
                else:
                    for k in range(-12, 156, 2):
                        v_k = 10.0**k
                        if s_lo < v_k < s_hi:
                            sq_cands_list.append(v_k)
                        if s_lo < -v_k < s_hi:
                            sq_cands_list.append(-v_k)
            wide_idx = (
                list(range(n_sub)) if n_sub <= 64 else [int(i) for i in np.argsort(widths)[-32:]]
            )
            for idx_w in wide_idx:
                mid_w = 0.5 * float(edges[idx_w]) + 0.5 * float(edges[idx_w + 1])
                if math.isfinite(mid_w) and s_lo < mid_w < s_hi:
                    sq_cands_list.append(mid_w)
            for pt in (0.0, -rel_m, -rel_wmed, eta_bar - rel_m, -eta_bar - rel_m, -rel_med):
                if np.isfinite(pt) and s_lo < pt < s_hi:
                    sq_cands_list.append(float(pt))
            for q_pt in np.concatenate((eta_bar - rel_q, -eta_bar - rel_q)):
                qf = float(q_pt)
                if np.isfinite(qf) and s_lo < qf < s_hi:
                    sq_cands_list.append(qf)
            # Keep cut evaluation O(1) in row count and strictly permutation-invariant:
            # aggregate weight by unique cut value and break ties deterministically by value.
            if cuts.size <= 32:
                sampled_cuts = cuts
            else:
                cut_vals: list[float] = []
                for idx_w in wide_idx[-16:]:
                    for e_pt in (float(edges[idx_w]), float(edges[idx_w + 1])):
                        if s_lo < e_pt < s_hi:
                            cut_vals.append(e_pt)
                order_c = np.lexsort((w_c_sq, -rel_carried))
                sorted_cuts = -rel_carried[order_c]
                sorted_w = w_c_sq[order_c]
                uniq_cuts, starts = np.unique(sorted_cuts, return_index=True)
                ends = np.append(starts[1:], sorted_cuts.size)
                cut_weights = np.array(
                    [
                        float(sorted_w[int(s)])
                        if e - s == 1
                        else math.fsum(sorted_w[int(s) : int(e)])
                        for s, e in zip(starts, ends, strict=True)
                    ],
                    dtype=np.float64,
                )
                in_bounds = (uniq_cuts > s_lo) & (uniq_cuts < s_hi)
                if np.any(in_bounds):
                    v_cuts = uniq_cuts[in_bounds]
                    v_weights = cut_weights[in_bounds]
                    top_order = np.lexsort((v_cuts, -v_weights))[:16]
                    cut_vals.extend(float(v_cuts[idx_c]) for idx_c in top_order)
                    # Also include evenly spaced quantile cuts and the cut nearest
                    # the weighted median so tied-weight clusters never starve the interior.
                    q_idx = np.linspace(0, v_cuts.size - 1, min(9, v_cuts.size), dtype=np.intp)
                    cut_vals.extend(float(v_cuts[int(qi)]) for qi in q_idx)
                    near_med = int(np.argmin(np.abs(v_cuts - (-rel_wmed))))
                    cut_vals.append(float(v_cuts[near_med]))
                sampled_cuts = np.unique(np.array(cut_vals, dtype=np.float64))
            for c_pt in sampled_cuts:
                cf = float(c_pt)
                if not zero_forbidden:
                    sq_cands_list.append(cf)
                else:
                    for nudged in (
                        float(np.nextafter(cf, -np.inf)),
                        float(np.nextafter(cf, np.inf)),
                    ):
                        if s_lo < nudged < s_hi:
                            sq_cands_list.append(nudged)
            if not math.isfinite(sq_w) or sq_w > 1e4:
                max_k = (
                    300
                    if not math.isfinite(sq_w)
                    else min(300, max(12, int(math.ceil(math.log10(sq_w)))))
                )
                for k in range(-12, max_k + 1):
                    step_k = 10.0**k
                    if math.isfinite(sq_w) and step_k >= sq_w:
                        break
                    for mult in (1.0, 2.0, 5.0):
                        d_k = mult * step_k
                        if not math.isfinite(d_k) or (math.isfinite(sq_w) and d_k >= sq_w):
                            break
                        pt_l = s_lo + d_k
                        pt_r = s_hi - d_k
                        if math.isfinite(pt_l) and s_lo < pt_l < s_hi:
                            sq_cands_list.append(pt_l)
                        if math.isfinite(pt_r) and s_lo < pt_r < s_hi:
                            sq_cands_list.append(pt_r)

            sq_pts = np.unique(
                np.array(
                    [pt for pt in sq_cands_list if math.isfinite(pt) and s_lo < pt < s_hi],
                    dtype=np.float64,
                )
            )
            sq_devs = np.array([dev_u(float(pt)) for pt in sq_pts], dtype=np.float64)
            if zero_forbidden and sq_pts.size:
                bad_grid = ~np.isfinite(sq_devs)
                if np.any(bad_grid):
                    nudged_pts: list[float] = []
                    for pt in sq_pts[bad_grid]:
                        for nb in (
                            float(np.nextafter(pt, -np.inf)),
                            float(np.nextafter(pt, np.inf)),
                        ):
                            if s_lo < nb < s_hi:
                                nudged_pts.append(nb)
                    if nudged_pts:
                        new_pts = np.unique(np.array(nudged_pts, dtype=np.float64))
                        new_pts = new_pts[~np.isin(new_pts, sq_pts)]
                        if new_pts.size:
                            new_devs = np.array(
                                [dev_u(float(pt)) for pt in new_pts], dtype=np.float64
                            )
                            all_pts = np.concatenate((sq_pts, new_pts))
                            all_devs = np.concatenate((sq_devs, new_devs))
                            order = np.argsort(all_pts)
                            sq_pts = all_pts[order]
                            sq_devs = all_devs[order]

            best_sq_u: float | None = None
            best_sq_dev = np.inf
            if sq_pts.size and np.any(np.isfinite(sq_devs)):
                best_i = int(np.argmin(sq_devs))
                best_sq_u = float(sq_pts[best_i])
                best_sq_dev = float(sq_devs[best_i])
                sq_brackets: list[tuple[float, float]] = []
                if s_lo_in < s_hi_in and sq_pts.size >= 2:
                    l0 = best_i
                    while l0 > 0 and sq_devs[l0 - 1] == sq_devs[best_i]:
                        l0 -= 1
                    r0 = best_i
                    while r0 + 1 < sq_pts.size and sq_devs[r0 + 1] == sq_devs[best_i]:
                        r0 += 1
                    sq_brackets.append(
                        (
                            float(sq_pts[l0 - 1]) if l0 > 0 else s_lo_in,
                            float(sq_pts[r0 + 1]) if r0 + 1 < sq_pts.size else s_hi_in,
                        )
                    )
                    local_mins: list[tuple[float, float, float]] = []
                    n_sq = sq_pts.size
                    i_run = 0
                    while i_run < n_sq:
                        j_run = i_run
                        while j_run + 1 < n_sq and sq_devs[j_run + 1] == sq_devs[i_run]:
                            j_run += 1
                        if (
                            np.isfinite(sq_devs[i_run])
                            and not (i_run <= best_i <= j_run)
                            and (i_run == 0 or sq_devs[i_run] < sq_devs[i_run - 1])
                            and (j_run == n_sq - 1 or sq_devs[j_run] < sq_devs[j_run + 1])
                        ):
                            br_l = float(sq_pts[i_run - 1]) if i_run > 0 else s_lo_in
                            br_r = float(sq_pts[j_run + 1]) if j_run + 1 < n_sq else s_hi_in
                            local_mins.append((float(sq_devs[i_run]), br_l, br_r))
                        i_run = j_run + 1
                    local_mins.sort(key=lambda item: item[0])
                    chosen_brs = list(sq_brackets)
                    for _, br_l, br_r in local_mins:
                        if len(chosen_brs) >= 16:
                            break
                        if not any(br_l >= cl and br_r <= cr for cl, cr in chosen_brs):
                            chosen_brs.append((br_l, br_r))
                    for br_lo, br_hi in chosen_brs:
                        br_span = br_hi - br_lo
                        if br_span > 0.0 and np.isfinite(br_span):
                            res_sq = minimize_scalar(
                                lambda t, _lo=br_lo, _w=br_span: dev_u(_lo + t * _w),
                                bounds=(0.0, 1.0),
                                method="bounded",
                                options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
                            )
                            if res_sq.success:
                                cand_sq = br_lo + float(res_sq.x) * br_span
                                d_sq = dev_u(cand_sq)
                                if d_sq < best_sq_dev:
                                    best_sq_dev = d_sq
                                    best_sq_u = cand_sq
                sq_master_pts = np.concatenate(
                    (
                        np.array([eta_bar - rel_m, -eta_bar - rel_m], dtype=np.float64),
                        eta_bar - rel_q,
                        -eta_bar - rel_q,
                    )
                )
                sq_master_pts = np.unique(
                    sq_master_pts[
                        np.isfinite(sq_master_pts) & (sq_master_pts > s_lo) & (sq_master_pts < s_hi)
                    ]
                )
                if sq_master_pts.size:
                    sq_master_br = _null_bracket(dev_u, sq_master_pts)
                    if sq_master_br is not None:
                        u_mb, _ = _null_brent(dev_u, sq_master_br)
                        if s_lo < u_mb < s_hi:
                            d_mb = dev_u(u_mb)
                            if d_mb < best_sq_dev:
                                best_sq_dev = d_mb
                                best_sq_u = u_mb
            if best_cubic_mu is not None and best_cubic_dev <= best_sq_dev:
                return best_cubic_mu
            if best_sq_u is not None and np.isfinite(best_sq_dev):
                mu_null = means_u(best_sq_u)
                if np.all(np.isfinite(mu_null[carried_mask])):
                    return mu_null
            from superglm.diagnostics.convergence import warn_null_model_infeasible

            warn_null_model_infeasible(type(link).__name__, float(np.ptp(carried)))
            return np.full(len(y), np.nan, dtype=np.float64)

    if bounds is not None and carried.size:
        u_lo = float(bounds[0]) - float(np.min(rel_carried))
        u_hi = float(bounds[1]) - float(np.max(rel_carried))
        if not (u_lo < u_hi):
            from superglm.diagnostics.convergence import warn_null_model_infeasible

            warn_null_model_infeasible(type(link).__name__, float(np.ptp(carried)))
            return np.full(len(y), np.nan, dtype=np.float64)
        from scipy.optimize import minimize_scalar

        with np.errstate(over="ignore"):
            width = u_hi - u_lo
        u_lo_eps = float(np.nextafter(u_lo, np.inf))
        u_hi_eps = float(np.nextafter(u_hi, -np.inf))
        margin_lo = (
            min(max(1e-12 * abs(u_lo), 1e-15), 0.25 * width)
            if math.isfinite(width)
            else max(1e-12 * abs(u_lo), 1e-15)
        )
        margin_hi = (
            min(max(1e-12 * abs(u_hi), 1e-15), 0.25 * width)
            if math.isfinite(width)
            else max(1e-12 * abs(u_hi), 1e-15)
        )
        u_lo_in = max(u_lo_eps, u_lo + margin_lo)
        u_hi_in = min(u_hi_eps, u_hi - margin_hi)

        u_start = eta_bar - float(np.average(rel_offset, weights=weights))
        cand_list: list[float] = [0.5 * u_lo + 0.5 * u_hi]
        if u_lo < u_lo_eps < u_hi:
            cand_list.append(u_lo_eps)
        if u_lo < u_hi_eps < u_hi:
            cand_list.append(u_hi_eps)
        if u_lo_in < u_hi_in:
            cand_list.extend([u_lo_in, u_hi_in])
            if math.isfinite(width):
                for frac in (*(10.0 ** (-k) for k in range(1, 13)), 0.25):
                    cand_list.append(u_lo + frac * width)
                    cand_list.append(u_hi - frac * width)
        if isinstance(link, PowerLink) and link.power != 1.0:
            max_exp = min(300, max(12, int(math.ceil(math.log10(max(1.0, abs(u_hi))))) + 1))
            for k in range(-12, max_exp + 1):
                scale_k = 10.0**k
                for mult in _power_ladder_m:
                    pt = mult * scale_k
                    if u_lo < pt < u_hi:
                        cand_list.append(pt)
            if 0.0 < abs(link.power) < 0.5:
                local_eta_b = eta_bar if (np.isfinite(eta_bar) and eta_bar > 0.0) else np.nan
                if not np.isfinite(local_eta_b):
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        rms_null_b = math.sqrt(
                            float(np.average(np.asarray(y, dtype=np.float64) ** 2, weights=weights))
                        )
                        if np.isfinite(rms_null_b) and rms_null_b > 0.0:
                            local_eta_b = float(link.link(np.atleast_1d(rms_null_b))[0])
                if np.isfinite(local_eta_b) and local_eta_b > 0.0:
                    local_scale = max(1e-12, local_eta_b)
                    center_b = min(max(local_scale, u_lo), u_hi) if u_hi > 0.0 else local_scale
                    for pt in np.geomspace(0.25 * center_b, 4.0 * center_b, 81):
                        pf = float(pt)
                        if u_lo < pf < u_hi:
                            cand_list.append(pf)
                    if local_scale > u_hi > 0.0:
                        for frac_hi in np.geomspace(1e-6, 0.5, 49):
                            pf = float(u_hi * (1.0 - frac_hi))
                            if u_lo < pf < u_hi:
                                cand_list.append(pf)
                    if local_scale < u_lo and u_lo > 0.0:
                        for frac_lo in np.geomspace(1e-6, 0.5, 49):
                            pf = float(u_lo * (1.0 + frac_lo))
                            if u_lo < pf < u_hi:
                                cand_list.append(pf)
        if np.isfinite(u_start):
            if u_lo < u_start < u_hi:
                cand_list.append(u_start)
            elif u_lo_in <= u_hi_in:
                cand_list.append(float(np.clip(u_start, u_lo_in, u_hi_in)))
        rel_q = np.quantile(rel_carried, np.linspace(0.0, 1.0, 5))
        for q_pt in eta_bar - rel_q:
            qf = float(q_pt)
            if u_lo < qf < u_hi:
                cand_list.append(qf)
        cand_filtered = [c for c in cand_list if u_lo < c < u_hi]
        cand_arr = np.unique(np.array(cand_filtered, dtype=np.float64))
        cand_devs = np.array([dev_u(float(c)) for c in cand_arr], dtype=np.float64)
        kind = _null_curvature_kind(distribution, link)
        if kind is not None and cand_arr.size:
            seed_idx = int(np.argmin(cand_devs))
            if np.isfinite(cand_devs[seed_idx]):
                u_cvx = _convex_null_intercept(
                    float(cand_arr[seed_idx]),
                    y,
                    weights,
                    rel_offset,
                    distribution,
                    link,
                    kind,
                )
                if u_cvx is not None and u_lo < u_cvx < u_hi:
                    cand_arr = np.unique(np.append(cand_arr, u_cvx))
                    cand_devs = np.array([dev_u(float(c)) for c in cand_arr], dtype=np.float64)
        if not cand_arr.size or not np.any(np.isfinite(cand_devs)):
            from superglm.diagnostics.convergence import warn_null_model_infeasible

            warn_null_model_infeasible(type(link).__name__, float(np.ptp(carried)))
            return np.full(len(y), np.nan, dtype=np.float64)
        best_idx = int(np.argmin(cand_devs))
        best_u = float(cand_arr[best_idx])
        best_dev = float(cand_devs[best_idx])
        if u_lo_eps < u_hi_eps and cand_arr.size >= 2:
            left0 = best_idx
            while left0 > 0 and cand_devs[left0 - 1] == cand_devs[best_idx]:
                left0 -= 1
            right0 = best_idx
            while right0 + 1 < cand_arr.size and cand_devs[right0 + 1] == cand_devs[best_idx]:
                right0 += 1
            refine_brackets: list[tuple[float, float]] = [
                (
                    float(cand_arr[left0 - 1]) if left0 > 0 else u_lo_eps,
                    float(cand_arr[right0 + 1]) if right0 + 1 < cand_arr.size else u_hi_eps,
                )
            ]
            if isinstance(link, PowerLink) and link.power != 1.0:
                plateau_mins: list[tuple[float, int, int]] = []
                i_run = 0
                n_cand = cand_arr.size
                while i_run < n_cand:
                    j_run = i_run
                    while j_run + 1 < n_cand and cand_devs[j_run + 1] == cand_devs[i_run]:
                        j_run += 1
                    if (
                        i_run > 0
                        and j_run < n_cand - 1
                        and np.isfinite(cand_devs[i_run])
                        and cand_devs[i_run] < cand_devs[i_run - 1]
                        and cand_devs[j_run] < cand_devs[j_run + 1]
                        and not (i_run <= best_idx <= j_run)
                    ):
                        plateau_mins.append((float(cand_devs[i_run]), i_run, j_run))
                    i_run = j_run + 1
                plateau_mins.sort(key=lambda item: item[0])
                for _, r_lo_i, r_hi_i in plateau_mins[:6]:
                    refine_brackets.append(
                        (float(cand_arr[r_lo_i - 1]), float(cand_arr[r_hi_i + 1]))
                    )
                cand_scores = [
                    score_u(float(c)) if np.isfinite(d) else np.nan
                    for c, d in zip(cand_arr, cand_devs, strict=True)
                ]
                seen_br = set(refine_brackets)
                for k in range(n_cand - 1):
                    if cand_scores[k] > 0.0 and cand_scores[k + 1] < 0.0:
                        pair_br = (float(cand_arr[k]), float(cand_arr[k + 1]))
                        if pair_br not in seen_br:
                            seen_br.add(pair_br)
                            refine_brackets.append(pair_br)
            for br_lo, br_hi in refine_brackets:
                with np.errstate(over="ignore"):
                    br_w = br_hi - br_lo
                if br_lo < br_hi and math.isfinite(br_w):
                    res = minimize_scalar(
                        lambda t, _lo=br_lo, _w=br_w: dev_u(_lo + t * _w),
                        bounds=(0.0, 1.0),
                        method="bounded",
                        options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
                    )
                    if res.success:
                        cand_u = br_lo + float(res.x) * br_w
                        cand_dev = dev_u(cand_u)
                        if cand_dev < best_dev:
                            best_u = cand_u
                            best_dev = cand_dev
            if isinstance(link, PowerLink) and link.power != 1.0:
                b_raw_pts = np.concatenate(
                    (
                        np.array([u_start, best_u, 0.5 * u_lo + 0.5 * u_hi], dtype=np.float64),
                        eta_bar - rel_q,
                    )
                )
                b_raw_pts = b_raw_pts[np.isfinite(b_raw_pts)]
                if u_lo_in <= u_hi_in and b_raw_pts.size:
                    b_raw_pts = np.clip(b_raw_pts, u_lo_in, u_hi_in)
                b_master_pts = np.unique(b_raw_pts[(b_raw_pts > u_lo) & (b_raw_pts < u_hi)])
                if b_master_pts.size:
                    b_master_br = _null_bracket(dev_u, b_master_pts)
                    if b_master_br is not None:
                        u_bm, _ = _null_brent(dev_u, b_master_br)
                        if u_lo < u_bm < u_hi:
                            d_bm = dev_u(u_bm)
                            if d_bm < best_dev:
                                best_u = u_bm
                                best_dev = d_bm
        mu_null = means_u(best_u)
        if np.all(np.isfinite(mu_null[carried_mask])):
            return mu_null
    if (
        best_cubic_mu is not None
        and best_cubic_unclipped
        and type(link) is SqrtLink
        and "clip_eta" not in getattr(link, "__dict__", ())
        and not domain.bounded_above
        and dom is None
    ):
        # The continuous cubic assumes every carried offset moves smoothly with u.
        # When an extreme offset can absorb candidate intercepts in float64 addition,
        # compare centered candidates and let the full search refine any better point.
        centres_chk = (eta_bar, -eta_bar)
        q_chk = np.quantile(rel_carried, np.linspace(0.0, 1.0, 5))
        rel_mean_chk = float(np.average(rel_offset, weights=weights))
        probe_pts = np.unique(
            np.concatenate(
                [np.array([eta_bar - rel_mean_chk, -eta_bar - rel_mean_chk], dtype=np.float64)]
                + [c - q_chk for c in centres_chk]
            )
        )
        probe_pts = probe_pts[np.isfinite(probe_pts)]
        better_probe = any(dev_u(float(pt)) < best_cubic_dev for pt in probe_pts)
        max_off_mag = float(np.max(np.abs(carried))) if carried.size else 0.0
        ref_scales = [abs(x) for x in (eta_bar, rel_mean_chk) if math.isfinite(x) and x != 0.0]
        min_ref = min(ref_scales) if ref_scales else 1.0
        if not better_probe and max_off_mag <= 2.0**35 * max(min_ref, 1e-300):
            return best_cubic_mu
    rel_mean = float(np.average(rel_offset, weights=weights))
    start = eta_bar - rel_mean
    if violates is not None and violates(start + rel_offset, weights):
        start = interior_start_intercept(
            distribution,
            link,
            start + rel_offset,
            weights,
            start,
            level=eta_bar,
            y=y,
            base_eta=rel_offset,
        )
    kind = _null_curvature_kind(distribution, link)
    if kind is not None:
        u_sol = _convex_null_intercept(start, y, weights, rel_offset, distribution, link, kind)
        if u_sol is not None:
            return means_u(u_sol)
    centres = (eta_bar, -eta_bar) if isinstance(link, SqrtLink) else (eta_bar,)
    quantiles = np.quantile(rel_carried, np.linspace(0.0, 1.0, 5))
    extra_pts: list[NDArray] = [np.array([start], dtype=np.float64)]
    with np.errstate(all="ignore"):
        eta_bar_stable = float(stabilize_eta(np.array([eta_bar]), link)[0])
    if np.isfinite(eta_bar_stable) and eta_bar_stable != eta_bar:
        extra_pts.append(np.array([eta_bar_stable - rel_mean], dtype=np.float64))
    if isinstance(link, PowerLink) and link.power != 1.0 and rel_carried.size:
        min_rel = float(np.min(rel_carried))
        max_rel = float(np.max(rel_carried))
        max_exp = min(300, max(12, int(math.ceil(math.log10(max(1.0, abs(max_rel))))) + 2))
        ladder = np.array(
            [
                mult * (10.0**k) - min_rel
                for k in range(-12, max_exp + 1)
                for mult in _power_ladder_m
            ],
            dtype=np.float64,
        )
        extra_pts.append(ladder)
        if 0.0 < abs(link.power) < 0.5:
            local_eta = eta_bar if (np.isfinite(eta_bar) and eta_bar > 0.0) else np.nan
            if not np.isfinite(local_eta):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    rms_null = math.sqrt(
                        float(np.average(np.asarray(y, dtype=np.float64) ** 2, weights=weights))
                    )
                    if np.isfinite(rms_null) and rms_null > 0.0:
                        local_eta = float(link.link(np.atleast_1d(rms_null))[0])
            if np.isfinite(local_eta) and local_eta > 0.0:
                local_scale = max(1e-12, local_eta)
                extra_pts.append(np.geomspace(0.25 * local_scale, 4.0 * local_scale, 41) - min_rel)
        if eta_bar_stable != eta_bar or y_bar <= 0.0:
            extra_pts.append(np.array([1e12 - max_rel], dtype=np.float64))
    if bounds is not None and rel_carried.size:
        extra_pts.append(
            np.array(
                [
                    0.5 * (bounds[0] + bounds[1])
                    - 0.5 * (float(np.min(rel_carried)) + float(np.max(rel_carried)))
                ]
            )
        )
    points = np.concatenate(extra_pts + [centre - quantiles for centre in centres])
    point_vals = np.unique(points[np.isfinite(points)])
    point_devs = np.array([dev_u(float(x)) for x in point_vals], dtype=np.float64)
    best_pt_idx = int(np.argmin(point_devs)) if point_vals.size else -1
    best_pt_u = float(point_vals[best_pt_idx]) if best_pt_idx >= 0 else start
    best_pt_dev = float(point_devs[best_pt_idx]) if best_pt_idx >= 0 else np.inf
    bracket = _null_bracket(dev_u, point_vals, values=point_devs)
    alt_brackets: list[tuple[float, float, float]] = []
    score_brackets: list[tuple[float, float]] = []
    if isinstance(link, PowerLink) and link.power != 1.0 and point_vals.size >= 3:
        plateau_mins_u: list[tuple[float, int, int, int]] = []
        i_run = 0
        n_pts = point_vals.size
        while i_run < n_pts:
            j_run = i_run
            while j_run + 1 < n_pts and point_devs[j_run + 1] == point_devs[i_run]:
                j_run += 1
            if (
                i_run > 0
                and j_run < n_pts - 1
                and np.isfinite(point_devs[i_run])
                and point_devs[i_run] < point_devs[i_run - 1]
                and point_devs[j_run] < point_devs[j_run + 1]
                and not (i_run <= best_pt_idx <= j_run)
            ):
                plateau_mins_u.append(
                    (float(point_devs[i_run]), i_run, (i_run + j_run) // 2, j_run)
                )
            i_run = j_run + 1
        plateau_mins_u.sort(key=lambda item: item[0])
        chosen_runs = plateau_mins_u[:6]
        for _, r_lo_i, r_mid_i, r_hi_i in chosen_runs:
            alt_brackets.append(
                (
                    float(point_vals[r_lo_i - 1]),
                    float(point_vals[r_mid_i]),
                    float(point_vals[r_hi_i + 1]),
                )
            )
        if np.isfinite(start):
            s_idx = int(np.argmin(np.abs(point_vals - start)))
            if (
                abs(s_idx - best_pt_idx) > 1
                and not any(r_lo_i <= s_idx <= r_hi_i for _, r_lo_i, _, r_hi_i in chosen_runs)
                and 0 < s_idx < n_pts - 1
                and np.isfinite(point_devs[s_idx])
            ):
                alt_brackets.append(
                    (
                        float(point_vals[s_idx - 1]),
                        float(point_vals[s_idx]),
                        float(point_vals[s_idx + 1]),
                    )
                )
        pt_scores = [
            score_u(float(x)) if np.isfinite(d) else np.nan
            for x, d in zip(point_vals, point_devs, strict=True)
        ]
        for k in range(n_pts - 1):
            if pt_scores[k] > 0.0 and pt_scores[k + 1] < 0.0:
                score_brackets.append((float(point_vals[k]), float(point_vals[k + 1])))
        master_pts = np.concatenate(
            [np.array([start], dtype=np.float64)] + [centre - quantiles for centre in centres]
        )
        master_pts = np.unique(master_pts[np.isfinite(master_pts)])
        if master_pts.size:
            dev_map = dict(zip(point_vals.tolist(), point_devs.tolist(), strict=True))
            master_vals = (
                np.array(
                    [
                        dev_map[float(x)] if float(x) in dev_map else dev_u(float(x))
                        for x in master_pts
                    ],
                    dtype=np.float64,
                )
                if master_pts.size >= 2
                else None
            )
            master_br = _null_bracket(dev_u, master_pts, values=master_vals)
            if master_br is not None:
                if bracket is None:
                    bracket = master_br
                elif not (bracket[0] <= master_br[1] <= bracket[2]):
                    alt_brackets.append(master_br)
    if bracket is not None:
        seen_brackets: set[tuple[float, float, float]] = {bracket}
        u_b, converged = _null_brent(dev_u, bracket)
        best_u = u_b
        best_dev = dev_u(u_b)
        converged_mins: list[float] = [u_b] if converged else []
        if best_dev > best_pt_dev:
            best_u = best_pt_u
            best_dev = best_pt_dev
        for alt_br in alt_brackets:
            if alt_br in seen_brackets:
                continue
            seen_brackets.add(alt_br)
            u_alt, conv_alt = _null_brent(dev_u, alt_br)
            if conv_alt:
                converged_mins.append(u_alt)
            d_alt = dev_u(u_alt)
            if d_alt < best_dev:
                best_u = u_alt
                best_dev = d_alt
                converged = converged or conv_alt
        if score_brackets:
            from scipy.optimize import minimize_scalar

            for sc_lo, sc_hi in score_brackets:
                if any(sc_lo <= u_done <= sc_hi for u_done in converged_mins):
                    continue
                sc_w = sc_hi - sc_lo
                if sc_w > 0.0 and np.isfinite(sc_w):
                    res_sc = minimize_scalar(
                        lambda t, _lo=sc_lo, _w=sc_w: dev_u(_lo + t * _w),
                        bounds=(0.0, 1.0),
                        method="bounded",
                        options={"xatol": 1e-12, "maxiter": _NULL_MAX_ITER},
                    )
                    cand_sc = sc_lo + float(res_sc.x) * sc_w
                    d_sc = dev_u(cand_sc)
                    if d_sc < best_dev:
                        best_u = cand_sc
                        best_dev = d_sc
                        converged = converged or bool(res_sc.success)
        if converged:
            if best_cubic_mu is not None and best_cubic_dev <= best_dev:
                return best_cubic_mu
            mu_null = means_u(best_u)
            if np.all(np.isfinite(mu_null[carried_mask])):
                return mu_null
        u_b = best_u
    else:
        if best_cubic_mu is not None and best_cubic_dev <= best_pt_dev:
            return best_cubic_mu
        if not np.isfinite(best_pt_dev):
            from superglm.diagnostics.convergence import warn_null_model_infeasible

            warn_null_model_infeasible(type(link).__name__, float(np.ptp(carried)))
            return np.full(len(y), np.nan, dtype=np.float64)
        u_b = best_pt_u
    if best_cubic_mu is not None and best_cubic_dev <= min(dev_u(u_b), best_pt_dev):
        return best_cubic_mu
    if dev_u(u_b) > best_pt_dev:
        u_b = best_pt_u

    from superglm.diagnostics.convergence import warn_null_model_nonconvergence

    warn_null_model_nonconvergence(float(np.ptp(carried)))
    return means_u(u_b)


def _null_state(
    y: NDArray,
    weights: NDArray,
    offset: NDArray | None,
    distribution: Distribution,
    link: Link,
    *,
    weight_semantics: str,
    likelihood_rows: bool,
) -> tuple[NDArray, HeldRows | None]:
    """The null model's means, and its held rows where it is read on the likelihood's.

    The null model of a fit on the likelihood's rows (``clip_rows.on_likelihood_rows``)
    is the same likelihood's: its intercept maximises the likelihood in the
    unclipped predictor (``clip_rows.likelihood_null_eta``), and the rows the
    clip holds at it are read there.  Every other fit, and such a fit whose
    null model has no finite intercept, keeps ``_compute_null_mu``.
    """
    from superglm._family_link import pair_of
    from superglm.links import declared_eta_domain

    pair = pair_of(distribution, link)
    dom = declared_eta_domain(link)
    if likelihood_rows or (pair.tail_rows and dom is not None):
        from superglm.solvers.irls_state import working_eta

        carried = np.asarray(weights, dtype=np.float64) > 0.0
        offset_arr = (
            np.zeros(len(y), dtype=np.float64)
            if offset is None
            else np.asarray(offset, dtype=np.float64)
        )
        if np.any(carried):
            off_c = offset_arr[carried]
            with np.errstate(over="ignore"):
                ptp_off = float(np.max(off_c)) - float(np.min(off_c))
            lo_dom_fin = dom is not None and np.isfinite(dom[0])
            hi_dom_fin = dom is not None and np.isfinite(dom[1])
            if (lo_dom_fin or hi_dom_fin) and math.isfinite(ptp_off) and ptp_off <= 1e6:
                if lo_dom_fin and not hi_dom_fin:
                    offset_shift = float(np.min(off_c))
                elif hi_dom_fin and not lo_dom_fin:
                    offset_shift = float(np.max(off_c))
                else:
                    offset_shift = float(np.median(off_c))
            elif lo_dom_fin or hi_dom_fin:
                assert dom is not None
                d_lo = abs(float(dom[0])) if lo_dom_fin else math.inf
                d_hi = abs(float(dom[1])) if hi_dom_fin else math.inf
                if hi_dom_fin and d_hi <= d_lo and math.isfinite(ptp_off) and d_hi < 1e-3 * ptp_off:
                    offset_shift = float(np.max(off_c))
                elif (
                    lo_dom_fin and d_lo < d_hi and math.isfinite(ptp_off) and d_lo < 1e-3 * ptp_off
                ):
                    offset_shift = float(np.min(off_c))
                else:
                    offset_shift = float(np.sort(off_c)[off_c.size // 2])
            elif math.isfinite(ptp_off) and ptp_off <= 1e6:
                offset_shift = float(np.median(off_c))
            else:
                offset_shift = float(np.sort(off_c)[off_c.size // 2])
        else:
            offset_shift = 0.0
        violates = pair.predictor_violation
        active_idx = np.flatnonzero(carried)

        def _solve_for_shift(shift: float) -> tuple[NDArray | None, bool]:
            rel_off: NDArray | None = offset_arr - shift if np.any(carried) else offset
            cand = likelihood_null_eta(distribution, link, y, weights, rel_off)
            if cand is not None and (violates is None or not violates(cand, weights)):
                return cand, False
            if pair.tail_rows and dom is not None and violates is not None and np.any(carried):
                assert rel_off is not None
                rel_c = rel_off[carried]
                rel_min_c = float(np.min(rel_c))
                rel_max_c = float(np.max(rel_c))
                u_lo = float(dom[0]) - rel_min_c
                u_hi = float(dom[1]) - rel_max_c
                if not (u_lo < u_hi):
                    return None, True
                lo_jump = (
                    u_lo + 0.5 * float(np.spacing(max(abs(float(dom[0])), abs(rel_min_c))))
                    if np.isfinite(u_lo)
                    else math.nan
                )
                hi_jump = (
                    u_hi - 0.5 * float(np.spacing(max(abs(float(dom[1])), abs(rel_max_c))))
                    if np.isfinite(u_hi)
                    else math.nan
                )
                from superglm.solvers.clip_rows import tail_rows

                def _tighten_hi(wall: float, *, ok_seed: float | None = None) -> float | None:
                    cand_0 = float(np.nextafter(wall, -np.inf))
                    if not violates(cand_0 + rel_off, weights):
                        return cand_0
                    bad = cand_0
                    ok: float | None = None
                    step_in = max(float(np.spacing(max(1.0, abs(wall)))), 1e-15)
                    for _ in range(1100):
                        trial = bad - step_in
                        if not np.isfinite(trial) or (np.isfinite(u_lo) and trial <= u_lo):
                            break
                        if not violates(trial + rel_off, weights):
                            ok = trial
                            break
                        step_in *= 2.0
                    if ok is None and ok_seed is not None and ok_seed < wall:
                        if not violates(ok_seed + rel_off, weights):
                            ok = ok_seed
                    if ok is None and np.isfinite(u_lo):
                        with np.errstate(over="ignore"):
                            w_gap = wall - u_lo
                        fallback_hi: list[float] = [
                            hi_jump,
                            float(np.nextafter(hi_jump, -np.inf))
                            if math.isfinite(hi_jump)
                            else math.nan,
                            lo_jump,
                            float(np.nextafter(lo_jump, np.inf))
                            if math.isfinite(lo_jump)
                            else math.nan,
                            float(np.nextafter(u_lo, np.inf)),
                            0.5 * u_lo + 0.5 * wall,
                        ]
                        if math.isfinite(w_gap) and w_gap > 0.0:
                            for frac in (0.25, 0.125, 0.0625, 1e-3, 1e-6, 1e-12):
                                fallback_hi.append(u_lo + frac * w_gap)
                        for probe in fallback_hi:
                            if u_lo < probe < wall and not violates(probe + rel_off, weights):
                                ok = probe
                                break
                    if ok is None:
                        return None
                    for _ in range(60):
                        mid = 0.5 * ok + 0.5 * bad
                        if mid == ok or mid == bad:
                            break
                        if violates(mid + rel_off, weights):
                            bad = mid
                        else:
                            ok = mid
                    return ok

                def _tighten_lo(wall: float, *, ok_seed: float | None = None) -> float | None:
                    cand_0 = float(np.nextafter(wall, np.inf))
                    if not violates(cand_0 + rel_off, weights):
                        return cand_0
                    bad = cand_0
                    ok: float | None = None
                    step_in = max(float(np.spacing(max(1.0, abs(wall)))), 1e-15)
                    for _ in range(1100):
                        trial = bad + step_in
                        if not np.isfinite(trial) or (np.isfinite(u_hi) and trial >= u_hi):
                            break
                        if not violates(trial + rel_off, weights):
                            ok = trial
                            break
                        step_in *= 2.0
                    if ok is None and ok_seed is not None and wall < ok_seed:
                        if not violates(ok_seed + rel_off, weights):
                            ok = ok_seed
                    if ok is None and np.isfinite(u_hi):
                        with np.errstate(over="ignore"):
                            w_gap = u_hi - wall
                        fallback_lo: list[float] = [
                            lo_jump,
                            float(np.nextafter(lo_jump, np.inf))
                            if math.isfinite(lo_jump)
                            else math.nan,
                            hi_jump,
                            float(np.nextafter(hi_jump, -np.inf))
                            if math.isfinite(hi_jump)
                            else math.nan,
                            float(np.nextafter(u_hi, -np.inf)),
                            0.5 * wall + 0.5 * u_hi,
                        ]
                        if math.isfinite(w_gap) and w_gap > 0.0:
                            for frac in (0.25, 0.125, 0.0625, 1e-3, 1e-6, 1e-12):
                                fallback_lo.append(u_hi - frac * w_gap)
                        for probe in fallback_lo:
                            if wall < probe < u_hi and not violates(probe + rel_off, weights):
                                ok = probe
                                break
                    if ok is None:
                        return None
                    for _ in range(60):
                        mid = 0.5 * bad + 0.5 * ok
                        if mid == bad or mid == ok:
                            break
                        if violates(mid + rel_off, weights):
                            bad = mid
                        else:
                            ok = mid
                    return ok

                u_lo_in: float | None = _tighten_lo(u_lo) if np.isfinite(u_lo) else None
                u_hi_in: float | None = (
                    _tighten_hi(u_hi, ok_seed=u_lo_in) if np.isfinite(u_hi) else None
                )
                if u_lo_in is None and np.isfinite(u_lo) and u_hi_in is not None:
                    u_lo_in = _tighten_lo(u_lo, ok_seed=u_hi_in)
                if (np.isfinite(u_lo) and u_lo_in is None) or (
                    np.isfinite(u_hi) and u_hi_in is None
                ):
                    return None, True
                if u_lo_in is not None and u_hi_in is not None and u_lo_in > u_hi_in:
                    return None, True

                u_opt: float | None = None
                if cand is not None:
                    best_active = int(active_idx[int(np.argmin(np.abs(rel_c)))])
                    u_star = float(cand[best_active] - rel_off[best_active])
                    if u_lo_in is not None and u_star <= u_lo_in:
                        u_opt = u_lo_in
                    elif u_hi_in is not None and u_star >= u_hi_in:
                        u_opt = u_hi_in
                if u_opt is None:
                    from scipy.optimize import brentq

                    w_c = weights[carried]
                    y_c = y[carried]

                    def _tail_score(u_val: float) -> float:
                        return float(np.sum(w_c * tail_rows(link, y_c, u_val + rel_c)[1]))

                    def _monotone_brentq(a: float, b: float) -> float:
                        # Strictly decreasing score: _tail_score(a) >= 0 >= _tail_score(b).
                        for _ in range(32):
                            scale = max(1.0, min(abs(a), abs(b)))
                            if not (b - a > 1e6 * scale):
                                break
                            if a < 0.0 < b:
                                mid = 0.0
                            elif abs(a) > abs(b):
                                mid = math.copysign(
                                    math.sqrt(abs(a)) * math.sqrt(max(1.0, abs(b))), a
                                )
                            else:
                                mid = math.copysign(
                                    math.sqrt(abs(b)) * math.sqrt(max(1.0, abs(a))), b
                                )
                            if not (a < mid < b):
                                break
                            s_mid = _tail_score(mid)
                            if s_mid == 0.0:
                                return mid
                            if s_mid > 0.0:
                                a = mid
                            else:
                                b = mid
                        return float(brentq(_tail_score, a, b, xtol=1e-12, rtol=1e-12, maxiter=500))

                    eff_lo = u_lo_in if u_lo_in is not None else u_lo
                    eff_hi = u_hi_in if u_hi_in is not None else u_hi
                    anchor_list: list[float] = [0.0]
                    for exp in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256):
                        probe = 10.0**exp
                        anchor_list.append(probe)
                        anchor_list.append(-probe)
                    if u_lo_in is not None:
                        anchor_list.append(u_lo_in)
                    if u_hi_in is not None:
                        anchor_list.append(u_hi_in)
                    if u_lo_in is not None and u_hi_in is not None:
                        anchor_list.append(0.5 * (u_lo_in + u_hi_in))
                    elif u_lo_in is not None:
                        anchor_list.append(u_lo_in + 1.0)
                    elif u_hi_in is not None:
                        anchor_list.append(u_hi_in - 1.0)
                    neg_rel = -rel_c
                    if neg_rel.size <= 64:
                        anchor_list.extend(float(v) for v in np.unique(neg_rel))
                    else:
                        anchor_list.extend(
                            float(v) for v in np.quantile(neg_rel, np.linspace(0.0, 1.0, 33))
                        )
                        anchor_list.append(float(np.median(neg_rel)))
                    anchors = np.unique(
                        np.array(
                            [a for a in anchor_list if np.isfinite(a) and eff_lo <= a <= eff_hi],
                            dtype=np.float64,
                        )
                    )
                    if anchors.size:
                        scores = [_tail_score(float(a)) for a in anchors]
                        for a_val, s_val in zip(anchors, scores, strict=True):
                            if s_val == 0.0:
                                u_opt = float(a_val)
                                break
                        if u_opt is None:
                            for idx in range(anchors.size - 1):
                                if scores[idx] > 0.0 and scores[idx + 1] < 0.0:
                                    u_opt = _monotone_brentq(
                                        float(anchors[idx]), float(anchors[idx + 1])
                                    )
                                    break
                        if u_opt is None:
                            if scores[-1] > 0.0:
                                if u_hi_in is not None:
                                    u_opt = u_hi_in
                                else:
                                    lo_e = float(anchors[-1])
                                    step_e = max(1.0, abs(lo_e))
                                    for _ in range(80):
                                        hi_e = lo_e + step_e
                                        if not np.isfinite(hi_e):
                                            break
                                        if _tail_score(hi_e) <= 0.0:
                                            u_opt = _monotone_brentq(lo_e, hi_e)
                                            break
                                        lo_e = hi_e
                                        step_e *= 2.0
                            elif scores[0] < 0.0:
                                if u_lo_in is not None:
                                    u_opt = u_lo_in
                                else:
                                    hi_e = float(anchors[0])
                                    step_e = max(1.0, abs(hi_e))
                                    for _ in range(80):
                                        lo_e = hi_e - step_e
                                        if not np.isfinite(lo_e):
                                            break
                                        if _tail_score(lo_e) >= 0.0:
                                            u_opt = _monotone_brentq(lo_e, hi_e)
                                            break
                                        hi_e = lo_e
                                        step_e *= 2.0
                if u_opt is not None:
                    cand_eta = u_opt + rel_off
                    if not violates(cand_eta, weights):
                        return cand_eta, False
            return None, False

        null_eta, infeasible = _solve_for_shift(offset_shift)
        if (infeasible or null_eta is None) and np.any(carried):
            off_c = offset_arr[carried]
            uniq_off = np.unique(off_c)
            n_u = uniq_off.size
            alt_shifts = [
                0.0,
                float(uniq_off[n_u // 2]),
                float(uniq_off[n_u // 4]),
                float(uniq_off[(3 * n_u) // 4]),
                float(np.min(off_c)),
                float(np.max(off_c)),
            ]
            for alt_s in alt_shifts:
                if not math.isfinite(alt_s) or alt_s == offset_shift:
                    continue
                cand_alt, infeas_alt = _solve_for_shift(alt_s)
                if cand_alt is not None and not infeas_alt:
                    null_eta = cand_alt
                    offset_shift = alt_s
                    infeasible = False
                    break
        if infeasible:
            from superglm.diagnostics.convergence import warn_null_model_infeasible

            warn_null_model_infeasible(type(link).__name__, float(np.ptp(offset_arr[carried])))
            return np.full(len(y), np.nan, dtype=np.float64), None
        if null_eta is not None:
            if np.any(carried) and float(np.ptp(offset_arr[carried])) > 1e6:
                off_c = offset_arr[carried]
                refined_shift = float(off_c[int(np.argmin(np.abs(null_eta[carried])))])
                if refined_shift != offset_shift:
                    cand_eta2, infeasible2 = _solve_for_shift(refined_shift)
                    if cand_eta2 is not None and not infeasible2:
                        null_eta = cand_eta2
            null_mu = clip_mu(
                link.inverse(working_eta(distribution, link, null_eta, weights)), distribution
            )
            return null_mu, held_likelihood_rows(distribution, link, y, null_eta)
    null_mu = _compute_null_mu(
        y, weights, offset, distribution, link, weight_semantics=weight_semantics
    )
    return null_mu, None


def _compute_fit_stats(
    y: NDArray,
    mu: NDArray,
    weights: NDArray,
    offset: NDArray | None,
    distribution: Distribution,
    link: Link,
    phi: float,
    null_mu: NDArray | None = None,
    *,
    weight_semantics: str,
    solver_result=None,
    likelihood_eta: NDArray | None = None,
    null_held: HeldRows | None = None,
    row_noise: bool = False,
) -> FitStats:
    """Compute scalar fit statistics from training arrays.

    When ``row_noise`` is true, also computes ``FitStats.row_noise`` in a row
    pass used only when the model has a between-level spread.
    ``likelihood_eta`` is the unclipped predictor of a fit on the likelihood's
    rows (``clip_rows.on_likelihood_rows``), else ``None``.  With it, every
    statistic reads the rows the working clip holds from the likelihood
    (``clip_rows.HeldRows``), as the fit's deviance does, and so does the null
    model: ``null_held`` with a ``null_mu`` from ``_null_state``, else formed here.
    """

    physical_weights = weights
    from superglm._weight_units import evaluation_weight_exponent

    fit_exponent = 0 if solver_result is None else solver_result.weight_exponent
    exponent = (
        0
        if solver_result is None
        else evaluation_weight_exponent(weights, solver_result, response=y, offset=offset, mean=mu)
    )
    if exponent:
        weights = np.ldexp(weights, exponent)
    held = (
        None
        if likelihood_eta is None
        else held_likelihood_rows(distribution, link, y, likelihood_eta)
    )
    if null_mu is None:
        null_mu, null_held = _null_state(
            y,
            weights,
            offset,
            distribution,
            link,
            weight_semantics=weight_semantics,
            likelihood_rows=likelihood_eta is not None,
        )

    if fit_exponent:
        from superglm._weight_units import unit_log_likelihood

        ll = unit_log_likelihood(
            distribution,
            y,
            mu,
            unheld_weights(held, physical_weights),
            solver_result,
            weight_semantics=weight_semantics,
        )
        null_ll = unit_log_likelihood(
            distribution,
            y,
            null_mu,
            unheld_weights(null_held, physical_weights),
            solver_result,
            weight_semantics=weight_semantics,
        )
    elif isinstance(distribution, Tweedie):
        from superglm._tweedie import tweedie_logpdf_pair

        # Prior weights enter the compound-Poisson density; frequency and case
        # weights multiply the unit-weight density by w. The Pearson numerator
        # scales with w under each, so only this pair moves.
        unit_law = weight_semantics in ("frequency", "case")
        fitted_logpdf, null_logpdf = tweedie_logpdf_pair(
            y,
            mu,
            null_mu,
            _zero_dispersion_floor(phi),
            distribution.p,
            weights=np.ones_like(weights) if unit_law else weights,
        )
        if unit_law:
            fitted_logpdf = weights * fitted_logpdf
            null_logpdf = weights * null_logpdf
        ll = float(np.sum(fitted_logpdf))
        null_ll = float(np.sum(null_logpdf))
    else:
        ll = weighted_log_likelihood(
            distribution,
            y,
            mu,
            unheld_weights(held, weights),
            phi,
            weight_semantics=weight_semantics,
        )
        null_ll = weighted_log_likelihood(
            distribution,
            y,
            null_mu,
            unheld_weights(null_held, weights),
            phi,
            weight_semantics=weight_semantics,
        )
    # each sum reads the held rows beside the others' (``clip_rows.unheld_weights``)
    pearson = pearson_chi2(
        distribution=distribution,
        y=y,
        mu=mu,
        sample_weight=unheld_weights(held, weights),
        variance_floor=0.0,
    )
    null_dev = weighted_deviance_sum(distribution, y, weights, null_mu, null_held)
    dev = weighted_deviance_sum(distribution, y, weights, mu, held)
    if held is not None:
        ll += held.log_likelihood_sum(physical_weights)
        pearson += held.pearson_sum(weights)
    if null_held is not None:
        null_ll += null_held.log_likelihood_sum(physical_weights)
    if nothing_claimed(distribution, y, weights):
        null_ll = null_dev = 0.0
    expl_dev = _explained_deviance(dev, null_dev, y, null_mu, weights)
    noise = None
    if row_noise and not scale_is_known(distribution):
        copies = weight_semantics == FREQUENCY_WEIGHTS
        noise = score_dispersion(
            distribution=distribution, link=link, y=y, mu=mu, sample_weight=weights, copies=copies
        )
        noise = float(np.ldexp(noise, 0 if copies else -exponent))

    return FitStats(
        log_likelihood=ll,
        null_log_likelihood=null_ll,
        null_deviance=float(np.ldexp(null_dev, -exponent)) if exponent else null_dev,
        explained_deviance=expl_dev,
        pearson_chi2=float(np.ldexp(pearson, -exponent)) if exponent else pearson,
        n_obs=len(y),
        likelihood_size=observation_count(
            physical_weights,
            weight_semantics=weight_semantics,
        ),
        weighted=bool(not np.all(physical_weights == 1.0)),
        row_noise=noise,
        nonzero=None
        if scale_is_known(distribution) or isinstance(distribution, Gaussian)
        else observation_count(physical_weights[y != 0.0], weight_semantics=weight_semantics),
    )


def _auto_detect_specs_if_needed(model, X, sample_weight) -> None:
    """Populate feature specs for spline shorthand configs before fitting."""
    if model._splines is not None and not model._specs:
        from superglm.model.base import auto_detect

        auto_detect(model, X, sample_weight)


def _required_fit_columns(model) -> tuple[str, ...]:
    """Return configured columns that must exist before feature construction."""
    config = model._config
    configured_feature_names = [name for name, _ in config.feature_templates]
    names = [*configured_feature_names, *(config.splines or ())]
    for _, interaction in config.interaction_templates:
        names.extend(interaction.parent_names)
    # An explicit feature mapping is a closed universe and keeps the interaction
    # API's more specific error; under the spline shorthand every other column
    # stays eligible for auto-detection.
    configured_features = set(configured_feature_names) if config.splines is None else set()
    for left, right in config.interactions:
        if configured_features:
            if left not in configured_features:
                raise ValueError(f"Parent feature not found: {left}")
            if right not in configured_features:
                raise ValueError(f"Parent feature not found: {right}")
        names.extend((left, right))
    return tuple(dict.fromkeys(names))


def _validate_entrypoint_input(model, X, y, sample_weight, offset, *, theta_role=None):
    from superglm.offset_input import offset_frame

    distribution = resolve_distribution(configured_family(model))
    config = model._config
    X = as_eager_frame(offset_frame(model, X, offset, fitting=True))
    if config.cluster is not None:
        require_cluster_column(X, config.cluster)
    terms = dict(config.feature_templates)
    designs = [(terms, dict(config.interaction_templates).values())]
    columns = _required_fit_columns(model)
    check_all_columns = config.splines is not None and not terms
    with naming_blanks(X, designs, X.columns if check_all_columns else columns):
        validated = validate_fit_input(
            X,
            y,
            sample_weight,
            offset,
            family=distribution,
            required_columns=columns,
            check_all_columns=check_all_columns,
            weight_semantics=model_weight_semantics(model),
            theta_role=theta_role,
            terms=terms,
        )
    if (
        not config.features_explicit
        and config.splines is None
        and not config.feature_templates
        and not config.interaction_templates
        and not config.interactions
        and validated.X.columns
    ):
        raise ValueError(
            "X has columns but no features were configured; pass features={...}, "
            "use splines=[] for legacy auto-detection, or pass features={} for "
            "an explicit intercept-only model"
        )
    if isinstance(distribution, Poisson | NegativeBinomial):
        warn_exposure_twice(validated.offset, validated.sample_weight)
    return validated.X, validated.y, validated.sample_weight, validated.offset


def _validate_pirls_iteration_limit(max_iter) -> None:
    """Preserve the public solver-control error before model-shape validation."""
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")


def _validate_reml_tol(reml_tol) -> None:
    """Refuse a smoothing-search tolerance whose float64 value is not positive and finite.

    ``None`` is the default. The value is judged as the engines read it,
    ``float(reml_tol)``, so any number type converts first.
    """
    if reml_tol is None:
        return
    try:
        value = float(reml_tol)
    except OverflowError:
        value = math.inf
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(
            f"reml_tol must be a positive number that float64 can hold, got {reml_tol!r}; "
            f"pass reml_tol=None for the default {NEWTON_REML_TOL_DEFAULT:g}."
        )


def _clear_profile_results(model) -> None:
    """Clear stale profile-estimation results from previous fits."""
    model._nb_profile_result = None
    model._tweedie_profile_result = None


def _clear_fit_inference_caches(model) -> None:
    """Drop cached post-fit inference state invalidated by a new fit."""
    model.__dict__.pop("_coef_covariance", None)
    model.__dict__.pop("_fit_active_info", None)
    model.__dict__.pop("_fit_inference_info", None)
    model.__dict__.pop("_group_edf", None)
    model.__dict__.pop("_held_weak_identification", None)
    model._shared_noise = None
    model._solver_result = None
    model._linear_system_state = None
    model._reporting_support_state = None
    model._runtime_canonical_state = None
    model._prediction_plan = None
    model._fit_mu = None
    model._fit_null_mu = None
    model._fit_X_ref = None
    model._fit_y_ref = None
    model._fit_sample_weight_ref = None
    model._fit_offset_ref = None
    model._fit_data_guard = None
    model._fit_geometry_guard = None
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None


def _clear_reml_state(model) -> None:
    """Clear stale REML state from previous fit_reml calls."""
    model._reml_lambdas = None
    model._reml_penalties = None
    model._reml_result = None
    model._reml_profile = None


def _store_fit_arrays(model, sample_weight, offset, y=None):
    """Persist training weights/offset arrays on the model and return them."""
    model._fit_weights = np.array(sample_weight)
    model._fit_offset = np.array(offset) if offset is not None else None
    model._fit_used_offset = offset is not None
    # Survives fit-state release, so consumers defaulting to the fit's weights
    # can tell an unweighted fit from one whose weights were released.
    model._fit_used_weights = bool(np.any(model._fit_weights != 1.0))
    _record_unidentified_factor_smooth_levels(model, model._fit_weights, y)
    return model._fit_weights, model._fit_offset


# _record_unidentified_factor_smooth_levels <- _store_fit_arrays <- the fit
# entry point in this module <- the public method: a fit-time warning names
# the caller of ``fit``, ``fit_reml`` or ``fit_path``.
_FIT_WARNING_STACKLEVEL = 5


def _record_unidentified_factor_smooth_levels(model, sample_weight, y=None, *, stacklevel=None):
    """Record, on each ``sz`` FactorSmooth spec, what this design identifies of its levels.

    Read from the built design, prior weights and response for every backend,
    so prediction treats the levels alike whichever solver fitted them. Levels
    whose line separates the response get a ``SeparationWarning`` unless
    ``separation="ignore"`` (never refused; the population curve leaves them
    out), and a canonically fixed population a ``UserWarning``.
    """
    import warnings

    from superglm.diagnostics.separation import (
        format_factor_smooth_canonical,
        format_factor_smooth_separation,
        response_boundaries,
        warn_separation,
    )
    from superglm.features.factor_smooth import FactorSmooth, share_group_levels
    from superglm.group_matrix import FactorSmoothGroupMatrix

    level = _FIT_WARNING_STACKLEVEL if stacklevel is None else stacklevel
    boundaries = () if y is None else response_boundaries(model._distribution, model._link)
    mode = getattr(model, "_separation", "warn")
    specs = getattr(model, "_interaction_specs", {}) or {}
    for group, matrix in zip(model._groups, model._dm.group_matrices, strict=True):
        spec = specs.get(group.name)
        if not (isinstance(spec, FactorSmooth) and isinstance(matrix, FactorSmoothGroupMatrix)):
            continue
        separated = spec._record_unidentified_levels(matrix, sample_weight, y, boundaries)
        if separated and mode != "ignore":
            labels = [spec._levels[code] for code in separated]
            warn_separation(
                format_factor_smooth_separation(group.name, labels, len(spec._levels)),
                stacklevel=level,
            )
        if spec._population_convention == "canonical":
            warnings.warn(
                format_factor_smooth_canonical(group.name, bool(spec._separated_levels)),
                UserWarning,
                stacklevel=level,
            )
    share_group_levels(specs.values())


def _refuse_aliased_level_constants(
    model, reml_penalties, lambdas, estimated_names, y, sample_weight, offset
):
    """Refuse an fs term whose fixed ``null_0`` sits below this fit's REML floor.

    SuperGLM always fits an intercept, which the levels' constants alias.
    """
    from superglm._lambda_box import glm_lambda_box
    from superglm.features.factor_smooth import check_fs_level_constants

    held = [
        component
        for component in reml_penalties
        if component.name not in estimated_names
        and component.name == f"{component.group_name}:null_0"
        and getattr(model._dm.group_matrices[component.group_index], "factor_basis", None) == "fs"
    ]
    if not held:
        return
    floor = glm_lambda_box(
        distribution=model._distribution,
        link=model._link,
        y=y,
        sample_weight=sample_weight,
        offset=offset if offset is not None else np.zeros(len(y)),
        weight_semantics=model_weight_semantics(model),
    ).floor
    for component in held:
        check_fs_level_constants(component.group_name, lambdas[component.name], floor)


def _ensure_factor_smooth_levels_recorded(model) -> None:
    """Record the ``sz`` levels of a model pickled before the record existed.

    The kept design and prior weights rebuild the record at the first
    prediction, under the current conventions; the response is not kept, so
    separated lines stay in the population. A model without them cannot be
    repaired and says so.
    """
    import warnings

    from superglm.features.factor_smooth import FactorSmooth, share_group_levels

    specs = getattr(model, "_interaction_specs", {}) or {}
    stale = [
        spec
        for spec in specs.values()
        if isinstance(spec, FactorSmooth)
        and spec.basis == "sz"
        and getattr(spec, "_free_directions", None) is None
    ]
    if not stale:
        return
    if getattr(model, "_dm", None) is not None and getattr(model, "_fit_weights", None) is not None:
        _record_unidentified_factor_smooth_levels(model, model._fit_weights)
        for spec in stale:
            # the first prediction of 0.36 to 0.40 rebuilt this record with the
            # orthogonal projector; the 0.41 conventions are a refit's
            spec._free_complement = "orthogonal"
        share_group_levels(specs.values())
        return
    for spec in stale:
        spec._unidentified_levels = ()
        spec._free_directions = ()
        spec._weightless_levels = ()
        spec._separated_levels = ()
        spec._separated_directions = ()
        spec._population_null_space = None
    warnings.warn(
        "This model was saved before superglm recorded which FactorSmooth basis='sz' levels "
        "its data identify, and it no longer holds its fit design: thin levels are predicted "
        "at the fit's coefficients as before. Refit it to predict them from what their rows "
        "identify.",
        UserWarning,
        stacklevel=4,
    )


def _make_reml_debug_recorder(
    model,
    *,
    y: NDArray,
    reml_groups,
    has_constraints: bool,
    has_qp_constraints: bool,
    max_reml_iter: int,
    reml_tol: float | None,
    pirls_tol: float,
    max_pirls_iter: int,
):
    """Create the private REML debug recorder when tracing is enabled."""
    from superglm._debug import get_debug_level
    from superglm.model.reml_debug import REMLDebugRecorder

    debug_level = get_debug_level()
    if debug_level <= 0:
        return None

    base_dir = Path(os.environ.get("SUPERGLM_DEBUG_DIR", ".superglm-debug"))
    run_id = f"fit_reml_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
    recorder = REMLDebugRecorder(debug_level, base_dir, run_id)
    recorder.write_run_metadata(
        {
            "run_id": run_id,
            "debug_level": debug_level,
            "method": "fit_reml",
            "family": type(model._distribution).__name__,
            "link": type(model._link).__name__,
            "discrete": bool(model._discrete),
            "n_obs": int(len(y)),
            "n_columns": int(model._dm.p),
            "n_groups": int(len(model._groups)),
            "reml_group_names": [group.name for _, group in reml_groups],
            "has_constraints": bool(has_constraints),
            "has_qp_constraints": bool(has_qp_constraints),
            "max_reml_iter": int(max_reml_iter),
            # None = engine default; the resolved value is an engine concern.
            "reml_tol": None if reml_tol is None else float(reml_tol),
            "pirls_tol": float(pirls_tol),
            "max_pirls_iter": int(max_pirls_iter),
        }
    )
    return recorder


def _fetch_or_build_design(model, X, y, sample_weight, offset, cache: dict):
    """Serve the profile-search design from its cache, or build and fill it.

    The design matrix depends on the frame, the feature specs, and the
    weights -- never on the family's power -- so candidate fits at different
    powers share one build. Distribution and link DO depend on the family and
    are re-resolved on every hit. A served design that fails its fixed-probe
    matvec check is rebuilt. Arrays are handed out as copies.
    """
    from superglm._blas_threads import allow_wide_design
    from superglm.distributions import resolve_distribution
    from superglm.links import resolve_link
    from superglm.model.base import model_build_design_matrix
    from superglm.model.fit_state import configured_family, configured_link
    from superglm.solvers._structured.selection import has_structured_term

    if "dm" in cache:
        dm = cache["dm"]
        if np.array_equal(dm.matvec(cache["probe"]), cache["expected_probe"]):
            distribution = resolve_distribution(configured_family(model))
            model._distribution = distribution
            model._link = resolve_link(configured_link(model), distribution)
            model._groups = cache["groups"]
            model._dm = dm
            # The build also taught the specs (levels, reparametrisations,
            # tensor geometry) and resolved pending interactions; restore them
            # with the design they describe.
            model._specs = cache["specs"]
            model._interaction_specs = cache["interaction_specs"]
            model._interaction_order = cache["interaction_order"]
            model._pending_interactions = ()
            allow_wide_design(dm.p, structured=has_structured_term(dm.group_matrices))
            return (
                cache["y"].copy(),
                cache["sample_weight"].copy(),
                None if cache["offset"] is None else cache["offset"].copy(),
            )
        cache.clear()

    y_out, w_out, off_out = model_build_design_matrix(model, X, y, sample_weight, offset)
    cache["sample_weight"] = np.array(w_out, copy=True)
    has_constrained_group, _ = constraint_engine_flags(model._groups)
    if has_constrained_group:
        # The constrained REML path mutates GroupSlice objects in place, which
        # the fixed-probe check cannot see, so every candidate builds fresh.
        return y_out, w_out, off_out
    probe = np.random.default_rng(0x5D).standard_normal(model._dm.p)
    cache.update(
        dm=model._dm,
        groups=model._groups,
        specs=model._specs,
        interaction_specs=model._interaction_specs,
        interaction_order=model._interaction_order,
        y=np.array(y_out, copy=True),
        offset=None if off_out is None else np.array(off_out, copy=True),
        probe=probe,
        expected_probe=model._dm.matvec(probe),
    )
    return y_out, w_out, off_out


def _resolve_interaction_reml_mode(model, interaction_mode: str, max_reml_iter: int) -> dict:
    """Return profile metadata and the effective REML iteration limit."""
    if interaction_mode not in _VALID_REML_INTERACTION_MODES:
        valid = ", ".join(sorted(_VALID_REML_INTERACTION_MODES))
        raise ValueError(f"interaction_mode must be one of {{{valid}}}, got {interaction_mode!r}")

    requested = int(max_reml_iter)
    interaction_order = getattr(model, "_interaction_order", ()) or ()
    pending_interactions = getattr(model, "_pending_interactions", ()) or ()
    n_interactions = len(interaction_order) if interaction_order else len(pending_interactions)
    active = interaction_mode == "fast_candidate" and n_interactions > 0
    effective = min(requested, _FAST_CANDIDATE_REML_ITER_CAP) if active else requested
    return {
        "interaction_mode": interaction_mode,
        "interaction_candidate_active": bool(active),
        "n_interactions": int(n_interactions),
        "requested_max_reml_iter": requested,
        "effective_max_reml_iter": int(effective),
    }


def _canonicalize_fitted_model(model, profile: dict) -> None:
    """Refuse a strict fit's runtime finding, then canonicalize the public state and profile it."""
    refuse_published_separation(model, model._result)
    t0 = time.perf_counter()
    runtime_canonicalize.canonicalize_fitted_model(model)
    profile["fit_runtime_canonicalize_s"] = time.perf_counter() - t0
    _warn_unresolved_rows(model)


def _warn_unresolved_rows(model) -> None:
    """Name, in plain words, the rows the fit could not certify at float64 precision.

    A direction the factorization truncated, whose rows are not at their own
    maximum (``mode_score.truncated_direction_ratio``): the fit is reported
    as not converged, and this says which rows, beside which coefficients,
    and what to check.
    """
    from superglm.reml.identified import WeakIdentificationWarning, coefficient_labels

    records = getattr(model._result, "truncated_directions", ()) or ()
    specs = {**model._specs, **model._interaction_specs}
    for record in records:
        if record.at_maximum:
            continue
        first = itertools.islice(
            (row for start, stop in record.row_ranges for row in range(start, stop)), 6
        )
        shown = ", ".join(str(row) for row in first)
        if record.row_count > 6:
            shown += f" and {record.row_count - 6} more"
        labels = ", ".join(coefficient_labels(model._groups, record.columns, specs))
        key = "boundary_rows" if record.boundary else "unresolved_rows"
        if getattr(record, "unresolved_basis", False):
            # the basis cannot show whether the direction moves rows at all
            when = "At an earlier iterate, the" if record.earlier else "The"
            along = f" (along {labels})" if labels else ""
            if record.row_count:
                message = (
                    f"{when} fit's factorization truncated a direction{along} that it computes "
                    f"too inaccurately to show whether rows {shown} move along it at all, so "
                    "the fit cannot be certified at float64 precision and is reported as not "
                    "converged. Check the weights and offsets on these rows; "
                    "diagnostics()['_model']['unresolved_rows'] lists them."
                )
            else:
                message = (
                    f"{when} fit's factorization truncated a direction{along} it could not judge "
                    "at float64 precision, and no record of which rows it moves exists, so the "
                    "fit is reported as not converged. "
                    "diagnostics()['_model']['unresolved_rows'] records the refusal."
                )
        elif record.earlier:
            # judged at an earlier iterate, not at the fit returned
            found = (
                "their likelihood rose towards probability 1 along a direction float64 "
                "cannot resolve"
                if record.boundary
                else "they could not be certified at float64 precision"
            )
            message = (
                f"At an earlier iterate, rows {shown} carried about "
                f"{record.information_ratio:.0e} times less information than the other rows "
                f"that share their coefficients ({labels}), and {found}. The fit is reported "
                "as not converged. Check the weights and offsets on these rows; "
                f"diagnostics()['_model']['{key}'] lists them."
            )
        elif record.boundary:
            message = (
                f"Rows {shown} carry about {record.information_ratio:.0e} times less "
                f"information than the other rows that share their coefficients ({labels}), "
                "and their likelihood keeps rising towards probability 1, the boundary of the "
                "model's parameter space, along a direction float64 cannot resolve. Their "
                "maximum is on that boundary rather than inside it, so the fit is reported as "
                "not converged. Check the weights and offsets on these rows; "
                "diagnostics()['_model']['boundary_rows'] lists them."
            )
        else:
            message = (
                f"Rows {shown} carry about {record.information_ratio:.0e} times less "
                f"information than the other rows that share their coefficients ({labels}), "
                "so the fit cannot be certified at float64 precision and is reported as not "
                "converged. Check the weights and offsets on these rows; "
                "diagnostics()['_model']['unresolved_rows'] lists them."
            )
        warnings.warn(message, WeakIdentificationWarning, stacklevel=4)


def warn_published_coefficient_nonconvergence(model) -> None:
    """Disclose the coefficient stop once, after an ordinary fit is published."""
    if getattr(model, "_discarded_fit", False) or getattr(
        model, "_suppress_convergence_warning", False
    ):
        return
    result = model._result
    # Other stops warn where they are found, and a boundary stop that rows rising
    # along a truncated direction decided, or a stalled score or rejected step whose
    # rows a truncated direction holds, is named with them by the unresolved-row warning.
    if result.termination_reason not in (
        "max_iter",
        "mean_space_boundary",
        "clip_held",
        "score_stagnated",
        "step_rejected",
        "constraint_infeasible",
    ):
        return
    if result.termination_reason in ("score_stagnated", "step_rejected") and any(
        not record.at_maximum for record in result.truncated_directions
    ):
        return
    if (
        result.termination_reason == "mean_space_boundary"
        and result.mean_space_boundary_unresolved
        and any(record.boundary and not record.earlier for record in result.truncated_directions)
    ):
        return
    from superglm.diagnostics.convergence import warn_coefficient_nonconvergence

    warn_coefficient_nonconvergence(result)


def _prime_fit_caches(
    model,
    *,
    X_ref,
    y_ref,
    sample_weight_ref,
    offset_ref,
    y_arr: NDArray,
    mu: NDArray | None = None,
    null_mu: NDArray | None = None,
) -> None:
    """Store fit-data caches for summary/metrics fast paths."""
    from superglm.model.fit_data_guard import FitDataGuard, FitGeometryGuard

    guard_columns = list(model._feature_order)
    for name in model._interaction_order:
        guard_columns.extend(model._interaction_specs[name].parent_names)
    # The offset is guarded as the fit offset below, not as a column of the caller's frame.
    guard_columns = [name for name in dict.fromkeys(guard_columns) if name != OFFSET]
    if model._cluster is not None and model._cluster not in guard_columns:
        guard_columns.append(model._cluster)

    if mu is None:
        from superglm._family_link import working_mean
        from superglm.solvers.irls_state import working_eta

        fit_space_result = (
            model._solver_pirls_result() if model._solver_result is not None else model.result
        )
        eta = working_eta(
            model._distribution,
            model._link,
            linear_predictor(model._dm, fit_space_result, model._fit_offset),
            model._fit_weights,
        )
        mu = working_mean(model._distribution, model._link, eta)
    if null_mu is None:
        null_mu = _compute_null_mu(
            y_arr,
            model._fit_weights,
            model._fit_offset,
            model._distribution,
            model._link,
            weight_semantics=model_weight_semantics(model),
        )
    if no_spread(model._distribution, y_arr, model._fit_weights, model._result.deviance):
        nothing = {"log_likelihood": math.nan, "null_log_likelihood": math.nan}
        model._fit_stats = replace(model._fit_stats, **nothing)
    model._fit_mu = mu
    model._fit_null_mu = null_mu
    if (prepared := getattr(model, "_prepared_rows", None)) is not None:
        prepared.record_blanks(mu)
    else:
        record_claims([(model._specs, ())], X_ref, y_arr, model._fit_weights, lambda: mu)
    nb_profile_result = getattr(model, "_nb_profile_result", None)
    if nb_profile_result is not None:
        model._nb_profile_result = nb_profile_result._at_mean(y_arr, mu, model._fit_weights)
    # A model reading its own offset keeps the frame it read, so training-column readers find it.
    if model_reads_offset(model):
        X_ref = as_eager_frame(offset_frame(model, X_ref, offset_ref)).native
    model._fit_X_ref = X_ref
    # Keep the snapped proportions the fit used when typed shares were rounded to whole counts.
    model._fit_y_ref = y_ref if np.array_equal(y_ref, y_arr) else y_arr
    if sample_weight_ref is not None and isinstance(model._distribution, Binomial):
        trials = rows_of(model, y_arr, sample_weight_ref)[1]
        if not np.array_equal(sample_weight_ref, trials):
            sample_weight_ref = trials
    model._fit_sample_weight_ref = sample_weight_ref
    if sample_weight_ref is None:
        model._fit_used_weights = False  # Weight 0 on rows left out is the fit's own.
    model._fit_offset_ref = offset_ref
    guard_frame = as_eager_frame(X_ref)
    model._fit_data_guard = (
        FitDataGuard.capture(guard_frame, y_arr, columns=tuple(guard_columns))
        if getattr(model, "_retain_fit_state", True)
        else None
    )
    model._fit_geometry_guard = FitGeometryGuard.capture(
        guard_frame,
        y_arr,
        model._fit_weights,
        (
            np.zeros(len(y_arr), dtype=np.float64)
            if model._fit_offset is None
            else model._fit_offset
        ),
        columns=tuple(guard_columns),
    )
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None
    # Every fit publishes here: the lookup-table plan served the fit's passes only.
    release_lookup_plan(getattr(model._dm, "_structured_layout_cache", None))


def _publish_fit_statistics(
    model, y, sample_weight, offset, *, X_ref, y_ref, sample_weight_ref, offset_ref
) -> None:
    """Publish the fit statistics of ``model._result`` and prime the fit-data caches."""
    from superglm._family_link import working_mean
    from superglm.solvers.irls_state import working_eta

    eta_unclipped = linear_predictor(model._dm, model._result, offset)
    eta = working_eta(model._distribution, model._link, eta_unclipped, sample_weight)
    mu = working_mean(model._distribution, model._link, eta)
    from superglm._weight_units import likelihood_scale, solver_weights
    from superglm.solvers.dispersion import (
        CASE_WEIGHTS,
        ML_AT_MEAN,
        lifted_ml_scale,
        profile_likelihood_scale,
        publish_scales,
    )

    if getattr(model._result, "phi_likelihood", None) is None:
        # fit(), fit_path() and a REML fit with nothing to smooth: no REML profile, so
        # the likelihood scale is the exact likelihood's ML at the fitted mean.
        distribution = model._distribution
        likelihood_phi = solver_likelihood_phi = None
        y_arr = np.asarray(y, dtype=np.float64)
        w_arr = np.asarray(sample_weight, dtype=np.float64)
        if scale_is_known(distribution):
            pass
        elif getattr(model._result, "solver_phi", None) is not None:
            # A lifted weight unit profiles in that unit, where its deviance is normal.
            solver_likelihood_phi = lifted_ml_scale(
                distribution,
                y_arr,
                w_arr,
                mu,
                weight_semantics=model_weight_semantics(model),
                exponent=model._result.weight_exponent,
            )
        elif (
            getattr(model._result, "weight_exponent", 0)
            and model_weight_semantics(model) == CASE_WEIGHTS
        ):
            # Case weights keep a physical scale invariant to weight lifting; profile in
            # the lifted unit so subnormal physical weights keep full precision.
            likelihood_phi = lifted_ml_scale(
                distribution,
                y_arr,
                w_arr,
                mu,
                weight_semantics=CASE_WEIGHTS,
                exponent=model._result.weight_exponent,
            )
        else:
            likelihood_phi = profile_likelihood_scale(
                distribution,
                y_arr,
                w_arr,
                weight_semantics=model_weight_semantics(model),
                deviance=model._result.deviance,
            )
        model._result = publish_scales(
            model._result,
            distribution=distribution,
            likelihood_phi=likelihood_phi,
            likelihood_method=ML_AT_MEAN,
            solver_likelihood_phi=solver_likelihood_phi,
        )

    likelihood_eta = eta_unclipped if on_likelihood_rows(model._result) else None
    null_mu, null_held = _null_state(
        y,
        solver_weights(sample_weight, model._result),
        offset,
        model._distribution,
        model._link,
        weight_semantics=model_weight_semantics(model),
        likelihood_rows=likelihood_eta is not None,
    )
    model._fit_stats = _compute_fit_stats(
        y,
        mu,
        sample_weight,
        offset,
        model._distribution,
        model._link,
        likelihood_scale(model._result).phi,
        null_mu=null_mu,
        weight_semantics=model_weight_semantics(model),
        solver_result=model._result,
        likelihood_eta=likelihood_eta,
        null_held=null_held,
        row_noise=has_group_spread(model),
    )
    model._solver_result = model._result
    _prime_fit_caches(
        model,
        X_ref=X_ref,
        y_ref=y_ref,
        sample_weight_ref=sample_weight_ref,
        offset_ref=offset_ref,
        y_arr=y,
        mu=mu,
        null_mu=null_mu,
    )


def _maybe_release_fit_state(model) -> None:
    """Optionally retain only compact post-fit inference state."""
    if getattr(model, "_retain_fit_state", True):
        return

    # Distill the fit-time design into coefficient-space inference caches before
    # releasing row-scale state. These cached_property values are then returned
    # directly without needing model._dm.
    inf = model._fit_inference_info
    from superglm.inference.coef_tables import term_test_bases

    inf["term_test_bases"] = term_test_bases(model)
    model.__dict__["_group_edf"] = dict(inf["group_edf_map"])
    from superglm.model.state_ops import recorded_coef_covariance

    model.__dict__["_coef_covariance"] = recorded_coef_covariance(model)
    inf["W"] = np.empty(0, dtype=np.float64)
    from superglm.inference.prediction_errors import keep_unclaimed

    keep_unclaimed(model)

    model.__dict__.pop("_fit_active_info", None)
    model._dm = None
    model._fit_weights = None
    model._fit_offset = None
    model._fit_mu = None
    model._fit_null_mu = None
    model._fit_X_ref = None
    model._fit_y_ref = None
    model._fit_sample_weight_ref = None
    model._fit_offset_ref = None
    model._fit_data_guard = None
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None
    sized = model._nb_profile_result
    if sized is not None and sized._refits is not None:
        sized._refits.inputs = None


def _maybe_estimate_nb_theta(model, X, y, sample_weight=None, offset=None, *, final=True) -> None:
    """Resolve auto-theta negative-binomial fits before building the design matrix.

    With ``final=False``, this supplies a starting value for REML alternation:
    search-bound and convergence warnings are recorded on ``_nb_profile_result``
    without warning the caller yet.
    """
    family = configured_family(model)
    if isinstance(family, NegativeBinomial) and family.theta == "auto":
        from superglm.profiling.nb import estimate_nb_theta

        # The trial means share this workspace but precede the published fit's
        # design and weights. Leave its one scan for the outer fit.
        with initial_precision_advisory(model, enabled=False):
            nb_result = estimate_nb_theta(
                model, X, y, sample_weight=sample_weight, offset=offset, announce=final
            )
        model.family = NegativeBinomial(theta=nb_result.theta_hat)
        model._nb_profile_result = nb_result
        logger.info(f"NB theta estimated: {nb_result.theta_hat:.4f}")


#: Maximum REML refits when alternating theta with fit_reml to the joint
#: fixed point. The alternation typically converges in 1-3 refits because
#: lambda-hat is almost theta-insensitive; 15 matches the audit probe's cap.
_NB_JOINT_MAX_REFITS = 15

#: Relative tolerance on theta for the joint theta/REML fixed point.
_NB_JOINT_RELATIVE_TOL = 1e-3

#: Fraction of the NB2 size's information that smoothing selection may absorb before the fit warns.
#: Above one third, the fixed-mean confidence interval understates the log-size width by over 1.2x.
_NB_TRADED_SHARE = 1.0 / 3.0

#: Maximum relative difference between the two interval-factor estimates for the warning to print a number.
_NB_FACTOR_AGREES = 0.05


@dataclass(eq=False)
class SizeRefits:
    """Shared REML refit handle for profiling the interval of a jointly estimated NB2 size.

    Copies of one estimate share this object: releasing retained rows (setting ``inputs`` to
    ``None``) clears them for every copy, and intervals cached in ``intervals`` by ``alpha``
    (``None`` when profiling failed) are reused by every reader.
    """

    model: Any
    inputs: tuple | None
    limits: dict[str, Any]
    least: float
    intervals: dict[float, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, model, X, limits) -> SizeRefits:
        """Capture the finished REML fit of ``model`` so size-interval refits warm-start from its smoothing."""
        limits = {name: limits[name] for name in limits if name != "level_anchors"}
        for name in ("max_reml_iter", "max_pirls_iter"):
            limits[name] = max(limits[name] or 0, 100)  # Enough iterations for refits.
        if model._reml_result is not None:
            limits["lambda2_init"] = live_reml_lambdas(model) or None
        clean = FitWorkspace.start(model, mode="nb_size_interval", validated_inputs=None).model
        guard = model._fit_data_guard
        inputs = guard, X, guard.y_snapshot, model._fit_weights, model._fit_offset
        return cls(clean, inputs, limits, _size_criterion(model))

    def rises(self) -> Callable[[float], float] | None:
        """Return a callable giving the REML criterion rise at ``theta`` via one refit, or ``None``.

        Returns ``NaN`` when a refit fails to converge and ``None`` when training rows were
        released or modified since the fit. All refits from one call reuse a single design cache.
        """
        from superglm._warn import quiet_warnings
        from superglm.model.profile_ops import _published_converged
        from superglm.reml.observed_geometry import ObservedModeNotCertifiedError

        guard, *rows = self.inputs or (None,)
        if guard is None or not guard.matches_retained_values(*rows[:2], own_frame=True):
            return None
        model = copy.copy(self.model)
        model._profile_design_cache = {}
        model._suppress_reporting_support = model._discard_rank_info = True
        model._random_effect_nesting_checked = model._discarded_fit = True

        def rise(theta: float) -> float:
            model.family = NegativeBinomial(theta)
            with quiet_warnings(), contextlib.suppress(ObservedModeNotCertifiedError):
                model.fit_reml(*rows, **self.limits)
                if _published_converged(model, True):
                    return _size_criterion(model) - self.least
            return math.nan

        return rise


def _size_criterion(model) -> float:
    """Return the REML criterion of ``model`` up to additive constants independent of ``theta``."""
    from superglm.reml.penalty_algebra import total_penalty_quadratic

    if model._reml_result is not None:
        return float(model._reml_result.objective)
    # Every strength is fixed beside a shape rule, so no search has formed it.
    fit, terms = model._result, (model._reml_lambdas, model._reml_penalties)
    quadratic = total_penalty_quadratic(fit.beta, *terms, model._dm.group_matrices)
    return 0.5 * (quadratic + fit.log_det_H) - model._fit_stats.log_likelihood


class _ThetaMoves:
    """Decide whether the theta alternation refits after a REML fit.

    A change-point search waits while this returns ``True`` (``_change_points_wait``),
    because found rules shift the mean at which theta is solved. The alternation reuses
    ``solve``, the root found within ``bounds`` at that mean.
    """

    def __init__(self, bounds: tuple[float, float]) -> None:
        self.solve: ThetaSolve | None = None
        self.refits = 0
        self.bounds = bounds

    def __call__(self, model, y, mu, weights, theta_open: bool) -> bool:
        from superglm.profiling.nb import solve_theta

        if not theta_open:
            return False
        theta = float(configured_family(model).theta)
        self.solve = solve_theta(
            y,
            mu,
            weights,
            theta,
            weight_semantics=model_weight_semantics(model),
            bounds=self.bounds,
            half_leverage=model._nb_half_leverage,
        )
        refits = self.refits < _NB_JOINT_MAX_REFITS and _theta_moves(self.solve.theta, theta)
        self.refits += refits
        return refits


def _theta_moves(to: float, theta: float) -> bool:
    return not abs(to - theta) <= _NB_JOINT_RELATIVE_TOL * max(abs(theta), 1e-12)


def _next_theta(theta: float, to: float, last: tuple[float, float] | None, bounds) -> float:
    """Return the next theta for alternation: ``to`` (the score root at ``theta``) or a secant step.

    ``last`` is the previous ``(theta, to)`` pair. Where a random effect and
    theta explain the same dispersion, plain alternation converges linearly and
    slowly. A secant step on ``1 / theta`` — where the Poisson limit is 0
    (Lawless 1987) — jumps toward their fixed point within ``bounds``. It falls
    back to ``to`` unless the two pairs close in (``moved * closed > 0``), and
    stays within a factor of four of ``to`` against noisy near-equal pairs.
    """
    if last is None:
        return to
    (at, root), (at_last, root_last) = ((1.0 / a, 1.0 / b) for a, b in ((theta, to), last))
    moved = at - at_last
    closed = moved - (root - root_last)
    meet = at + (root - at) * moved / closed if moved * closed > 0.0 else root
    meet = min(max(meet, root / 4.0, 1.0 / bounds[1]), 4.0 * root, 1.0 / bounds[0])
    return 1.0 / meet


def _size_traded_for_levels(model, theta: float, pairs, finished: bool) -> str | None:
    """Return a warning when smoothing selection absorbs too much NB2 size information, else None.

    ``pairs`` are the alternation's ``(theta, root)`` iterates. In ``1 / theta``,
    the local slope of ``root`` estimates the share of size information lost to
    re-selecting smoothing, evaluated at the final iterate from the quadratic
    through the last three pairs (or the secant of two). Omits the widening factor
    unless ``finished`` is true and the last-two-pair factor agrees within
    ``_NB_FACTOR_AGREES``.
    """
    from superglm.features.random_effect import RandomEffect

    if len(pairs) < 2:
        return None
    at, root = 1.0 / np.array(pairs[-3:]).T
    # Equal iterates or a share >= 1 yield NaN/Inf, omitting the factor without failing.
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.diff(root) / np.diff(at)
        share = slope = slopes[-1]
        if len(slopes) > 1:
            share = slope + (slope - slopes[0]) / (at[2] - at[0]) * (at[2] - at[1])
        wider, by_last_two = (1.0 - np.array([share, slope])) ** -0.5
    known = finished and abs(wider / by_last_two - 1.0) <= _NB_FACTOR_AGREES
    if not (share if known else slope) > _NB_TRADED_SHARE:
        return None
    levels = [repr(name) for name, spec in model._specs.items() if isinstance(spec, RandomEffect)]
    usable = "The fit can still be used, though the" if finished else "The"
    interval = (
        f" and should be about {wider:.1f} times as wide on the log scale"
        if known
        else ", so it is too narrow"
    )
    return (
        "The data barely separate the negative binomial size — which sets how much "
        f"counts scatter around their mean (estimated at {theta:g}) — from "
        f"{', '.join(levels) or 'the smooth terms'}, because a larger size with wider "
        f"variation in those effects fits almost as well. {usable} size and that variation "
        "are uncertain together; the interval summary() shows for the size treats those effects as "
        f"known{interval}. More rows per level would settle them."
    )


def _refine_nb_theta_to_reml_fixed_point(
    model,
    X,
    y,
    sample_weight,
    offset,
    *,
    X_ref,
    y_ref,
    sample_weight_ref,
    offset_ref,
    durable_retain_fit_state,
    debug_recorder,
    refit_kwargs,
    on_evaluation=None,
):
    """Alternate NB2 size solves and warm-started REML refits to a joint fixed point.

    Starts from the initial estimate in ``_nb_profile_result`` and solves the REML
    criterion's theta derivative (using ``_nb_half_leverage``) at each fitted mean,
    accelerating with a secant step (``_next_theta``) from the second refit.
    ``on_evaluation``, if given, receives each refit's ``{"theta", "nll"}`` dict as
    it finishes. On exit, ``family.theta`` and ``_nb_profile_result`` describe the
    final refit.
    """

    import pandas as pd

    from superglm.profiling._scalar import warn_caller
    from superglm.profiling.nb import (
        NBThetaBoundWarning,
        bound_meaning,
        nb_nll,
        solve_theta,
        warn_unsettled,
    )

    nb_seed = getattr(model, "_nb_profile_result", None)
    if nb_seed is None:
        return debug_recorder
    if getattr(model, "_nb_half_leverage", None) is None:
        # No REML-eligible or shape-constrained terms: publish the initial theta estimate as-is.
        warn_unsettled(nb_seed)
        return debug_recorder
    family = configured_family(model)
    if not isinstance(family, NegativeBinomial):
        return debug_recorder
    y_arr = nb_seed._y
    if y_arr is None:
        return debug_recorder

    theta = float(family.theta)
    # One weight contract for the score, the recorded NLLs and the published
    # result, the one the calibration estimate used.
    weight_semantics = model_weight_semantics(model)
    rows = nb_seed.evaluations.to_dict("records")
    refits = 0
    pairs: list[tuple[float, float]] = []
    bounds = model._change_points_wait.bounds
    exhausted: list[str] = []
    joint_converged = False
    while True:
        solve = model._change_points_wait.solve or solve_theta(
            y_arr,
            model._fit_mu,
            model._fit_weights,
            theta,
            weight_semantics=weight_semantics,
            bounds=bounds,
            half_leverage=model._nb_half_leverage,
        )
        pairs.append((theta, solve.theta))
        if not _theta_moves(solve.theta, theta):
            joint_converged = True
            break
        if refits >= _NB_JOINT_MAX_REFITS:
            exhausted.append(
                "NB2 theta / REML alternation did not reach a joint fixed "
                f"point in {_NB_JOINT_MAX_REFITS} refits; publishing the last "
                f"iterate theta={theta:g} with converged=False."
            )
            warn_caller(exhausted[-1])
            break
        # Round to the same six significant digits the calibration estimate
        # publishes so family.theta and theta_hat stay exactly equal.
        last = pairs[-2] if len(pairs) > 1 else None
        theta = float(f"{_next_theta(*pairs[-1], last, bounds):.6g}")
        refits += 1
        model.family = NegativeBinomial(theta=theta)
        # Fixed-lambda constrained fits leave no _reml_result to warm-start from.
        warm_lambdas = live_reml_lambdas(model) if model._reml_result is not None else None
        debug_recorder = _fit_reml_in_workspace(
            model,
            X,
            y,
            sample_weight,
            offset,
            X_ref=X_ref,
            y_ref=y_ref,
            sample_weight_ref=sample_weight_ref,
            offset_ref=offset_ref,
            lambda2_init=warm_lambdas or None,
            durable_retain_fit_state=durable_retain_fit_state,
            **refit_kwargs,
        )
        nll = nb_nll(
            y_arr, model._fit_mu, model._fit_weights, theta, weight_semantics=weight_semantics
        )
        rows.append({"theta": theta, "nll": nll})
        if on_evaluation is not None:
            on_evaluation(dict(rows[-1]))

    # Discard the initial estimate's warnings: it is only a start, and ``solve`` judges this fit.
    warned = list(exhausted)
    if solve.at_bound:
        side = "lower" if solve.at_lower else "upper"
        warned.append(
            f"NB2 theta re-estimated at the REML fit sits on the {side} "
            f"search bound: {bound_meaning(solve)}; theta_hat is a constrained boundary value "
            "and the profile result reports converged=False."
        )
        warn_caller(warned[-1], NBThetaBoundWarning)
    # Converged only at an interior joint fixed point whose published fit converged
    # (fixed-lambda constrained fits have no _reml_result and check _result instead).
    published = getattr(model, "_reml_result", None) or model._result
    converged = joint_converged and not solve.at_bound and bool(published.converged)
    traded = _size_traded_for_levels(model, theta, pairs, converged)
    if traded is not None:
        warned.append(traded)
        warn_caller(traded)
    refreshed = replace(
        nb_seed,
        theta_hat=theta,
        converged=converged,
        evaluations=pd.DataFrame(rows, columns=["theta", "nll"]),
        warnings=warned,
        _bound_side=solve.side,
        _refits=None if exhausted else SizeRefits.of(model, X, refit_kwargs),
        _traded=traded,
        _half_leverage=model._nb_half_leverage,
        # Refits that stop short leave theta_hat off the score root at the
        # published mean; the interval is inverted from that root instead.
        _caution=(
            f"theta_hat={theta:g} is where the theta / REML alternation stopped after "
            f"{_NB_JOINT_MAX_REFITS} refits, not the optimum at the published mean; the theta "
            "interval is inverted from that optimum."
            if exhausted
            else None
        ),
    )
    model._nb_profile_result = refreshed._at_mean(y_arr, model._fit_mu, model._fit_weights)
    if refits:
        logger.info(f"NB theta refined at the REML fit: {theta:.4f} after {refits} joint refit(s)")
    return debug_recorder


def open_nb_size_search(model, bounds: tuple[float, float]) -> None:
    """Configure a workspace model for the first REML fit of a joint NB2 size search.

    Defers rank metadata until ``close_nb_size_search`` publishes the final refit,
    disables the unbinned cached-weights pre-solve, and holds change-point searches
    until theta settles within ``bounds``.
    """
    # Each REML fit of the theta alternation defers its rank metadata:
    # whether a later refit replaces it is known only after its theta
    # solve, and only the published fit's is computed (``close_nb_size_search``).
    model._defer_rank_info = True
    # Skip the unbinned cached-weights pre-solve inside the joint alternation.
    model._nb_theta_search = True
    # Change-point searches run only on the final refit once theta settles.
    model._change_points_wait = _ThetaMoves(bounds)


def close_nb_size_search(model, inputs, references, **alternation):
    """Run the joint NB2 size and REML alternation, finalise rank metadata, and clean up.

    Completes the search started by ``open_nb_size_search``, installs the final refit's
    deferred rank metadata, discloses held weak identification, removes search-only
    attributes from ``model``, and returns the last REML debug recorder.
    """
    # Only the first fit in the NB2 alternation starts cold, so keep its second-search record.
    second = (model._reml_profile or {}).get("reml_second_search")
    debug_recorder = _refine_nb_theta_to_reml_fixed_point(
        model, *inputs, **references, **alternation
    )
    if second is not None:
        model._reml_profile["reml_second_search"] = second
    _install_deferred_rank_info(model)
    disclose_held_weak_identification(model)
    # These belong to the alternation, not the public model.
    for name in ("_nb_theta_search", "_nb_half_leverage", "_change_points_wait"):
        model.__dict__.pop(name, None)
    return debug_recorder


def _install_deferred_rank_info(model) -> None:
    """Compute the published fit's deferred rank metadata and attach it to its results.

    ``finalize_reml_fit`` leaves the computation with the model when
    ``_defer_rank_info`` is set; it is a pure function of the final state, so
    the solver, public and REML results share the ``RankInfo`` the fit would
    have attached inline.
    """
    model.__dict__.pop("_defer_rank_info", None)
    deferred = model.__dict__.pop("_deferred_rank_info", None)
    if deferred is None:
        return
    rank_info = deferred()
    results = (
        model._result,
        model._solver_result,
        getattr(getattr(model, "_reml_result", None), "pirls_result", None),
    )
    for result in results:
        if result is not None:
            result.rank_info = rank_info


def _disclose_data_rank_route(model) -> None:
    """Record in the REML profile which route decided the published data rank.

    ``data_rank_route`` is ``"gram"`` (the Gram certified itself),
    ``"grey_subspace"`` (the Gram plus a row factor of its ``k`` grey
    directions, ``data_rank_grey_k``; ``rank.decompose_gram_deflated``) or
    ``"row_factor"`` (a TSQR of every row).
    """
    profile = getattr(model, "_reml_profile", None)
    rank_info = getattr(getattr(model, "_result", None), "rank_info", None)
    if not isinstance(profile, dict) or rank_info is None:
        return
    data = rank_info.data
    grey = getattr(data, "grey_subspace", None)
    if grey is not None:
        profile["data_rank_route"] = "grey_subspace"
        profile["data_rank_grey_k"] = int(grey["k"])
    else:
        profile["data_rank_route"] = "row_factor" if data.method == "qr_svd" else "gram"


def _reject_monotone_fit_conflicts(model, penalty, has_lambda1_targets) -> None:
    """Refuse the monotone configurations no ordinary-fit solver honours, once the groups exist."""
    # The constrained QP solver path ignores lambda1 — reject explicitly.
    constrained = list(
        dict.fromkeys(g.feature_name for g in model._groups if g.monotone_engine is not None)
    )
    selects = penalty.lambda1 is not None and penalty.lambda1 > 0 and has_lambda1_targets
    if selects and any(map(finds_points, model._specs.values())):
        raise NotImplementedError(
            "the place of a jump, a kink or a stretch is not found with selection_penalty > 0; set "
            "selection_penalty=0, or type the place"
        )
    if selects and constrained:
        raise NotImplementedError(
            f"Fit-time constraints on {constrained} are not supported with "
            "selection_penalty > 0. Set selection_penalty=0, or drop the constraint "
            "(for a monotone smooth, fit unconstrained and call model.monotonize())."
        )


def _validate_rule_fit_conflicts(model) -> None:
    """Refuse caps, step limits and anchors a fit cannot honour and disclose what a cap leaves out.

    All three hold printed relativities, which are factors only under a log
    link (the rating-table export refuses other links for the same reason).
    A capped spline that extends linearly past its training range is capped
    on that range only, so the fit warns once per feature that its tails are
    not. Reads every main-effect and interaction spec by its rule objects; a
    spec whose rows cannot hold one of them refuses it first, before
    the link: an ordered term with special levels (``_refuse_level_rules``)
    and a spline term given a rule it cannot hold (``refuse_spline_rules``).
    """
    from superglm._warn import feature_build_messages, warn_feature
    from superglm.features._spline_subclass_ops import refuse_spline_rules
    from superglm.features.constraint import rules_of
    from superglm.features.spline import _SplineBase
    from superglm.links import is_multiplicative, resolve_link

    link = None
    for name, spec in itertools.chain(model._specs.items(), model._interaction_specs.items()):
        rules = rules_of(spec)
        if not any(rule.kind in ("cap", "max_step", "anchor") for rule in rules):
            continue
        with feature_build_messages(name):
            refuse_level_rules = getattr(spec, "_refuse_level_rules", None)
            if refuse_level_rules is not None:
                refuse_level_rules()
            if isinstance(spec, _SplineBase):
                refuse_spline_rules(spec)
            held = next(rule for rule in rules if rule.kind in ("cap", "max_step", "anchor"))
            if link is None:
                family = resolve_distribution(configured_family(model))
                link = resolve_link(configured_link(model), family)
            if not is_multiplicative(link):
                raise ValueError(
                    f"{held.describe()} bounds printed relativities, which need a log link; "
                    f"this model uses {type(link).__name__}. Fit with link='log' or drop the "
                    f"{held.kind}"
                )
            cap = next((rule for rule in rules if rule.kind == "cap"), None)
            if cap is not None and getattr(spec, "extrapolation", None) == "extend":
                warn_feature(
                    f"{cap.describe()} holds on the training range; with extrapolation='extend' "
                    "the tails beyond the training range are not capped. Use "
                    "extrapolation='clip' to keep predictions inside the cap",
                    name,
                    stacklevel=2,
                )


def _await_change_points(model, X=None, y=None, refit=None) -> None:
    """Set where each change point of this fit stands: all waiting, or None without one.

    Where jumps, kinks or interactions have places to find, ``refit`` first fits a copy of the
    model (``find_points``), the places are found at its smoothing, and the model then has them
    typed.
    """
    note_stretches(model._specs, model._interaction_specs)
    finds = any(map(finds_points, model._specs.values()))
    if finds and model._change_points is not None:
        return  # this call has looked
    points = [point for spec in model._specs.values() for point in change_points_of(spec)]
    model._change_points = Placements(points) if points else None
    waits = getattr(model, "_change_points_wait", None) is change_point_ops.always_waits
    if finds and refit is not None and not waits:
        first = copy.deepcopy(model)
        first._change_points_wait, first._retain_fit_state = change_point_ops.always_waits, True
        with quiet_warnings():
            refit(first)
        change_point_ops.find_points(model, first, X, y)


def _warn_fit_time_rules_ignored_on_path(model) -> None:
    """Disclose, once, the fit-time shape rules ``fit_path`` fits unconstrained.

    The path sweeps a selection penalty through PIRLS, which takes no constraint
    rows (the constrained QP route ignores ``lambda1``), so every term fits
    without its shape, cap and step-limit rules, as it always has, and searches for
    no change point. A flat stretch that ends at none is part of the term's basis
    and still holds. Reads every main-effect and interaction spec by its rule
    objects (spline, ordered and categorical terms alike). A post-fit shape
    applies after the fit and is not named.
    """
    from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
    from superglm.features.constraint import rule_reach, rules_of, together_with

    ignored = []
    flat = False
    reaches = rule_reach(model._specs, model._interaction_specs).reaches
    for name, spec in itertools.chain(model._specs.items(), model._interaction_specs.items()):
        fit_time = [rule for rule in rules_of(spec) if rule.mode == "fit"]
        in_basis = [rule for rule in fit_time if rule.kind == "flat" and not rule.change_points]
        flat = flat or bool(in_basis)
        held = [rule.describe() for rule in fit_time if rule not in in_basis]
        if held:
            reach = f", {together_with(reaches[name])}" if name in reaches else ""
            ignored.append(f"{name!r} ({' & '.join(held)}{reach})")
    if ignored:
        warnings.warn(
            f"fit_path() ignores the fit-time shape rules on {', '.join(ignored)} and fits "
            "these terms unconstrained: the path sweeps a selection penalty, which no "
            "constrained solver takes"
            + ("; a flat stretch is part of the basis and still holds" if flat else "")
            + ". Refit with fit() or fit_reml() to enforce them",
            ShapeConstraintIgnoredWarning,
            stacklevel=5,
        )


def _uses_direct_solver(model, penalty, has_lambda1_targets) -> bool:
    """Whether `_solve_coefficients` takes the direct IRLS route rather than BCD."""
    return any(group.constraints is not None for group in model._groups) or (
        penalty.lambda1 is not None and (penalty.lambda1 == 0 or not has_lambda1_targets)
    )


def fit_null_mean(model, penalty, y, sample_weight, offset) -> NDArray:
    """Return the fitted mean vector with every group targeted by ``penalty`` held at zero."""
    from superglm.penalties.base import penalty_targets_group

    if all(penalty_targets_group(penalty, group) for group in model._groups):
        pair, semantics = (model._distribution, model._link), model_weight_semantics(model)
        return _compute_null_mu(y, sample_weight, offset, *pair, weight_semantics=semantics)
    penalty = copy.copy(penalty)
    penalty.lambda1 = 1e100  # Exceeds every group score so the solver zeroes all targeted groups.
    offset = np.zeros_like(y) if offset is None else offset
    result = _solve_coefficients(
        model,
        y,
        sample_weight,
        offset,
        penalty=penalty,
        lambda2=configured_lambda2(model),
        has_lambda1_targets=True,
        max_iter=model._max_iter,
        tol=model._tol,
        record_diagnostics=False,
        convergence=model._convergence,
        compute_rank_info=False,
    )
    return change_point_ops._mean(model, result, offset)


def _solve_coefficients(
    model,
    y,
    sample_weight,
    offset,
    *,
    penalty,
    lambda2,
    has_lambda1_targets,
    max_iter,
    tol,
    record_diagnostics,
    convergence,
    beta_init=None,
    intercept_init=None,
    reml_penalties=None,
    compute_rank_info=True,
    _weight_unit=True,
    separation="record",
    working=None,
):
    """Apply the ordinary fit policy for selecting the coefficient solver.

    ``reml_penalties`` carries the penalty components of structured terms
    (RandomEffect, FactorSmooth) to the direct solver, whose penalty-matrix
    fallback omits them. ``compute_rank_info=False`` skips the direct
    solver's retained-fit rank metadata, for a fit that is never published.
    ``separation`` is ``"record"``, or ``"error"`` for a fit that refuses its
    finding immediately. If ``working`` is a dict, the direct route populates
    it with ``cache_out`` and stores the Hessian factor under ``"factor"``.
    """
    if _uses_direct_solver(model, penalty, has_lambda1_targets):
        result, factor = fit_irls_direct(
            X=model._dm,
            y=y,
            weights=sample_weight,
            family=model._distribution,
            link=model._link,
            groups=model._groups,
            lambda2=lambda2,
            offset=offset,
            beta_init=beta_init,
            intercept_init=intercept_init,
            max_iter=max_iter,
            tol=tol,
            record_diagnostics=record_diagnostics,
            direct_solve=model._direct_solve,
            convergence=convergence,
            separation=separation,
            weight_semantics=model_weight_semantics(model),
            reml_penalties=reml_penalties,
            compute_rank_info=compute_rank_info,
            _weight_unit=_weight_unit,
            _published=compute_rank_info,
            cache_out=working,
        )
        if working is not None:
            working["factor"] = factor
        return result

    return fit_pirls(
        X=model._dm,
        y=y,
        weights=sample_weight,
        family=model._distribution,
        link=model._link,
        groups=model._groups,
        penalty=penalty,
        offset=offset,
        beta_init=beta_init,
        intercept_init=intercept_init,
        max_iter_outer=max_iter,
        tol=tol,
        active_set=model._active_set,
        lambda2=lambda2,
        record_diagnostics=record_diagnostics,
        convergence=convergence,
        separation=separation,
        weight_semantics=model_weight_semantics(model),
    )


def fit(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    tol=None,
    max_iter=None,
    convergence=None,
    record_diagnostics=False,
    compare_free_levels=False,
    progress_callback=None,
    arguments=None,
):
    """Fit through an attempt-local workspace and publish one complete state.

    ``arguments`` records caller fit arguments that differed from their defaults.
    """
    from superglm.model import fit_method

    _validate_pirls_iteration_limit(max_iter)
    X_ref = X
    y_ref = y
    sample_weight_ref = sample_weight
    offset_ref = offset
    X, y, sample_weight, offset = _validate_entrypoint_input(model, X, y, sample_weight, offset)
    validated_inputs = (X, y, sample_weight, offset)
    workspace = FitWorkspace.start(model, mode="fit", validated_inputs=validated_inputs)
    published = not getattr(model, "_discarded_fit", False)
    if compare_free_levels is not False:
        check_free_level_selector(workspace.model._specs, compare_free_levels)
    if progress_callback is not None:
        progress_callback("primary_fit", {})
    with initial_precision_advisory(workspace.model, enabled=published) as precision:
        _fit_in_workspace(
            workspace.model,
            X,
            y,
            sample_weight,
            offset,
            X_ref=X_ref,
            y_ref=y_ref,
            sample_weight_ref=sample_weight_ref,
            offset_ref=offset_ref,
            tol=tol,
            max_iter=max_iter,
            convergence=convergence,
            record_diagnostics=record_diagnostics,
            published=published,
        )
    fit_method.annotate(workspace.model, initial_precision=precision or None, arguments=arguments)
    if compare_free_levels is not False:
        workspace.model._free_levels_model = fit_free_levels(
            workspace.model,
            model._config,
            compare_free_levels,
            (X_ref, y_ref, sample_weight_ref, offset_ref),
            fit,
            dict(
                tol=tol,
                max_iter=max_iter,
                convergence=convergence,
                record_diagnostics=record_diagnostics,
                arguments=arguments,
            ),
            progress_callback,
        )
    candidate = capture_fit_state(
        workspace,
        model,
        revision=model._fit_revision + 1,
    )
    _install_fit_state(model, candidate)
    warn_published_coefficient_nonconvergence(model)
    warn_shared_noise(model)
    return model


def _fit_in_workspace(
    model,
    X,
    y,
    sample_weight,
    offset,
    *,
    X_ref,
    y_ref,
    sample_weight_ref,
    offset_ref,
    tol=None,
    max_iter=None,
    convergence=None,
    record_diagnostics=False,
    published=True,
):
    """Build, solve, and finalize an ordinary fit on private mutable state.

    The fit of a call that returns it (``published``) refuses a runtime
    separation finding inside its solve under ``"error"``, before any
    statement about the fit is made.
    """
    given = dict(locals())
    del given["model"]
    # Resolve fit controls: explicit kwargs > constructor fallback
    tol = tol if tol is not None else model._tol
    max_iter = max_iter if max_iter is not None else model._max_iter
    convergence = convergence if convergence is not None else model._convergence
    penalty = configured_penalty(model)
    lambda2 = configured_lambda2(model)

    _reject_random_effect_selection_fit(model, "fit")
    _reject_lambda_policy_fit(model, "fit")

    _auto_detect_specs_if_needed(model, X, sample_weight_ref)
    _validate_rule_fit_conflicts(model)
    _await_change_points(model, X, y, lambda first: _fit_in_workspace(first, **given))
    _clear_profile_results(model)

    _clear_reml_state(model)

    _maybe_estimate_nb_theta(model, X, y, sample_weight=sample_weight, offset=offset)

    from superglm.model.base import (
        model_build_design_matrix,
        model_has_lambda1_targets,
        resolve_selection_penalty_for_fit,
    )

    y, sample_weight, offset = model_build_design_matrix(model, X, y, sample_weight, offset)

    sample_weight, offset = _store_fit_arrays(model, sample_weight, offset, y)

    resolve_selection_penalty_for_fit(model, penalty, y, sample_weight, offset)
    has_lambda1_targets = model_has_lambda1_targets(model)
    clusters = clusters_of(model, X, sample_weight)
    if clusters is not None:
        refuse_unsupported(model, selects=has_lambda1_targets and (penalty.lambda1 or 0.0) > 0.0)

    # Invalidate cached properties from previous fit
    _clear_fit_inference_caches(model)

    _reject_monotone_fit_conflicts(model, penalty, has_lambda1_targets)

    model._result = _solve_coefficients(
        model,
        y,
        sample_weight,
        offset,
        penalty=penalty,
        lambda2=lambda2,
        has_lambda1_targets=has_lambda1_targets,
        max_iter=max_iter,
        tol=tol,
        record_diagnostics=record_diagnostics,
        convergence=convergence,
        # With change points, the fit that is published is refused where the call publishes it.
        separation="error"
        if published and refuses_on_publication(model) and model._change_points is None
        else "record",
    )
    model._result = change_point_ops.search(
        model,
        model._result,
        y,
        sample_weight,
        offset,
        lambda2=lambda2,
        tol=tol,
        max_iter=max_iter,
        direct_solve=model._direct_solve,
        record_diagnostics=record_diagnostics,
        _weight_unit=True,
    )

    # Fix phi for known-scale families (Poisson): phi is always 1.0.
    scale_known = scale_is_known(model._distribution)
    if scale_known and model._result.phi != 1.0:
        model._result = replace(model._result, phi=1.0)

    _publish_fit_statistics(
        model,
        y,
        sample_weight,
        offset,
        X_ref=X_ref,
        y_ref=y_ref,
        sample_weight_ref=sample_weight_ref,
        offset_ref=offset_ref,
    )
    runtime_canonicalize.canonicalize_fitted_model(model)
    _warn_unresolved_rows(model)
    publish_shared_noise(model, clusters, y)

    from superglm.model import fit_method

    fit_method.record(model, "fit")
    _maybe_release_fit_state(model)
    return model


def fit_path(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    n_lambda=50,
    lambda_ratio=1e-3,
    lambda_seq=None,
):
    """Fit a regularization path and atomically publish its final solution."""
    _validate_pirls_iteration_limit(model._config.max_iter)
    lambda_seq = path_ops.validate_lambda_path_controls(
        n_lambda=n_lambda,
        lambda_ratio=lambda_ratio,
        lambda_seq=lambda_seq,
    )
    X_ref = X
    y_ref = y
    sample_weight_ref = sample_weight
    offset_ref = offset
    X, y, sample_weight, offset = _validate_entrypoint_input(model, X, y, sample_weight, offset)
    validated_inputs = (X, y, sample_weight, offset)
    workspace = FitWorkspace.start(model, mode="fit_path", validated_inputs=validated_inputs)
    path_result, statements = _fit_path_in_workspace(
        workspace.model,
        X,
        y,
        sample_weight,
        offset,
        X_ref=X_ref,
        y_ref=y_ref,
        sample_weight_ref=sample_weight_ref,
        offset_ref=offset_ref,
        n_lambda=n_lambda,
        lambda_ratio=lambda_ratio,
        lambda_seq=lambda_seq,
    )
    from superglm.diagnostics.separation import format_path_runtime_message

    candidate = capture_fit_state(
        workspace,
        model,
        revision=model._fit_revision + 1,
        separation_statement=format_path_runtime_message(path_result.lambda_seq, statements),
    )
    _install_fit_state(model, candidate)
    return path_result


def _fit_path_in_workspace(
    model,
    X,
    y,
    sample_weight,
    offset,
    *,
    X_ref,
    y_ref,
    sample_weight_ref,
    offset_ref,
    n_lambda=50,
    lambda_ratio=1e-3,
    lambda_seq=None,
):
    """Build and solve a regularization path on private mutable state.

    Returns the path and each point's runtime finding for its warning
    (``path_ops.run_lambda_path``'s ``separation_statements``).
    """
    _reject_random_effect_selection_fit(model, "fit_path")
    _reject_lambda_policy_fit(model, "fit_path")
    if model._cluster is not None:
        raise ValueError(
            "fit_path() does not support cluster= because selection-penalty paths do not yet "
            "have cluster-adjusted errors; use fit() or fit_reml(), or fit the path without "
            "cluster=."
        )
    from superglm.features.constraint import ConstraintRules, rules_of
    from superglm.model.base import (
        compute_lambda_max,
        model_build_design_matrix,
        model_has_lambda1_targets,
    )

    _auto_detect_specs_if_needed(model, X, sample_weight_ref)
    _validate_rule_fit_conflicts(model)
    _await_change_points(model)
    if ends := [repr(n) for spec in model._specs.values() for n, _ in stretches_to_find(spec)]:
        raise ValueError(
            f"fit_path() looks for no place, and {', '.join(ends)} ends at one the fit finds; "
            "type the place, or refit with fit() or fit_reml()"
        )
    for point in model._change_points or ():
        model._change_points.move(point, Placement("not_searched"))
    for spec in model._specs.values():
        if rules_of(spec).change_points:
            spec._always_level = ConstraintRules(())
    _warn_fit_time_rules_ignored_on_path(model)
    if lost := [repr(name) for name, spec in model._specs.items() if to_find(spec)]:
        warn_caller(
            f"fit_path() looks for no place, so it leaves out the jump or kink on "
            f"{', '.join(lost)}; type the place, or refit with fit() or fit_reml()"
        )
    # Estimate one NB2 size at the model's configured penalty and hold it across the whole path.
    _maybe_estimate_nb_theta(model, X, y, sample_weight=sample_weight, offset=offset)
    # A path sweeps lambda1 over a positive grid on ONE design, so the design
    # has to be the one a positive lambda1 requires, whatever the model was
    # configured with.
    y, sample_weight, offset = model_build_design_matrix(
        model, X, y, sample_weight, offset, selection_active=True, caps_enforced=False
    )
    sample_weight, offset = _store_fit_arrays(model, sample_weight, offset, y)
    _clear_fit_inference_caches(model)
    _clear_reml_state(model)

    if not model_has_lambda1_targets(model):
        raise ValueError(
            "fit_path() requires at least one group targeted by the penalty. "
            "Adjust penalty.features or use fit() / fit_reml() instead."
        )
    listed = lambda_seq is not None
    lambda_max = math.nan if listed else compute_lambda_max(model, y, sample_weight, offset)

    lambda_seq = path_ops.resolve_lambda_sequence(
        lambda_max,
        n_lambda=n_lambda,
        lambda_ratio=lambda_ratio,
        lambda_seq=lambda_seq,
    )
    path_data = path_ops.run_lambda_path(
        model,
        y=y,
        sample_weight=sample_weight,
        offset=offset,
        lambda_seq=lambda_seq,
    )
    result = path_data["result"]

    # Set model state to the last (least-regularized) fit
    model._result = result

    _publish_fit_statistics(
        model,
        y,
        sample_weight,
        offset,
        X_ref=X_ref,
        y_ref=y_ref,
        sample_weight_ref=sample_weight_ref,
        offset_ref=offset_ref,
    )
    runtime_canonicalize.canonicalize_fitted_model(model)
    from superglm.model import fit_method

    fit_method.record(model, "fit_path")
    intercept_path = runtime_canonicalize.canonicalize_intercept_path(
        model,
        path_data["coef_path"],
        path_data["intercept_path"],
    )
    intercept_path[-1] = model.result.intercept
    _maybe_release_fit_state(model)

    path_result = PathResult(
        lambda_seq=lambda_seq,
        coef_path=path_data["coef_path"],
        intercept_path=intercept_path,
        deviance_path=path_data["deviance_path"],
        n_iter_path=path_data["n_iter_path"],
        converged_path=path_data["converged_path"],
        edf_path=path_data["edf_path"],
        separation_path=tuple(path_data["separation_path"]),
    )
    return path_result, path_data["separation_statements"]


def _warn_slow_exact_reml(model, lambdas) -> None:
    """Warn before an exact smoothing search that will be slow (``SlowFitWarning``)."""
    from superglm._family_link import pair_of
    from superglm.diagnostics.fit_cost import SlowFitWarning, exact_reml_cost_message
    from superglm.solvers._structured.selection import resolve_structured_backend

    dm = model._dm
    message = exact_reml_cost_message(
        n_rows=int(dm.n),
        n_coef=int(dm.p),
        distribution=model._distribution,
        link=model._link,
    )
    if message is None:
        return
    # A structured fit eliminates its random-effect or factor-smooth block and
    # never forms the full p x p product the rule counts.  This decision reads
    # only the terms, sizes, penalties and whether the family and link bound the
    # mean, so it matches the backend the direct REML engine takes next.
    if resolve_structured_backend(
        list(dm.group_matrices),
        model._groups,
        direct_solve=getattr(model, "_direct_solve", "auto"),
        coefficient_width=dm.p,
        lambda2=lambdas,
        nesting_cache=getattr(dm, "_structured_layout_cache", None),
        wall_constrained=pair_of(model._distribution, model._link).mean_space_violation is not None,
    ).use_structured:
        return
    from superglm.profiling._scalar import warn_caller

    # Attributed to the first frame outside superglm on every path that reaches
    # here (fit_reml, the NB theta refits, profiling refits); one caller line
    # then warns once under the default filter however many refits it runs.
    warn_caller(message, SlowFitWarning)


def fit_reml(
    model,
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    max_reml_iter=None,
    reml_tol=None,
    pirls_tol=1e-6,
    max_pirls_iter=100,
    lambda2_init=None,
    interaction_mode="full",
    verbose=False,
    w_correction_order=1,
    compare_free_levels=False,
    progress_callback=None,
    arguments=None,
):
    """Fit REML in a private workspace and atomically publish success.

    ``arguments`` is recorded on the fit metadata as in ``fit``.
    """
    from superglm.model import fit_method
    from superglm.reml.w_derivatives import validate_w_correction_order

    _validate_pirls_iteration_limit(max_pirls_iter)
    _validate_reml_tol(reml_tol)
    w_correction_order = validate_w_correction_order(w_correction_order)
    X_ref = X
    y_ref = y
    sample_weight_ref = sample_weight
    offset_ref = offset
    X, y, sample_weight, offset = _validate_entrypoint_input(model, X, y, sample_weight, offset)
    if not getattr(model, "_random_effect_nesting_checked", False):
        _check_random_effect_nesting(model, X)
    validated_inputs = (X, y, sample_weight, offset)
    family_intent = configured_family(model)
    nb_auto = isinstance(family_intent, NegativeBinomial) and family_intent.theta == "auto"
    # Auto-theta refinement reads the fitted rows between refits, so the
    # workspace retains them; the durable retention intent applies at publication.
    workspace = FitWorkspace.start(
        model,
        mode="fit_reml",
        validated_inputs=validated_inputs,
        config_overrides={"retain_fit_state": True} if nb_auto else None,
    )
    durable_retain = bool(getattr(model, "_retain_fit_state", True))
    attempt_kwargs = dict(
        level_anchors=getattr(model, "_profile_level_anchors", None),
        max_reml_iter=max_reml_iter,
        reml_tol=reml_tol,
        pirls_tol=pirls_tol,
        max_pirls_iter=max_pirls_iter,
        interaction_mode=interaction_mode,
        verbose=verbose,
        w_correction_order=w_correction_order,
    )
    if nb_auto:
        from superglm.profiling.nb import _THETA_DEFAULT_BOUNDS

        open_nb_size_search(workspace.model, _THETA_DEFAULT_BOUNDS)
    if compare_free_levels is not False:
        check_free_level_selector(workspace.model._specs, compare_free_levels)
    if progress_callback is not None:
        progress_callback("primary_fit", {})
    with initial_precision_advisory(
        workspace.model, enabled=not getattr(model, "_discarded_fit", False)
    ) as precision:
        debug_recorder = _fit_reml_in_workspace(
            workspace.model,
            X,
            y,
            sample_weight,
            offset,
            X_ref=X_ref,
            y_ref=y_ref,
            sample_weight_ref=sample_weight_ref,
            offset_ref=offset_ref,
            lambda2_init=lambda2_init,
            durable_retain_fit_state=durable_retain if nb_auto else None,
            **attempt_kwargs,
        )
    if nb_auto:
        debug_recorder = close_nb_size_search(
            workspace.model,
            validated_inputs,
            dict(
                X_ref=X_ref,
                y_ref=y_ref,
                sample_weight_ref=sample_weight_ref,
                offset_ref=offset_ref,
            ),
            durable_retain_fit_state=durable_retain,
            debug_recorder=debug_recorder,
            refit_kwargs=attempt_kwargs,
        )
        if not durable_retain:
            workspace.model._retain_fit_state = False
            _maybe_release_fit_state(workspace.model)
    fit_method.annotate(workspace.model, initial_precision=precision or None, arguments=arguments)
    _disclose_data_rank_route(workspace.model)
    if compare_free_levels is not False:
        workspace.model._free_levels_model = fit_free_levels(
            workspace.model,
            model._config,
            compare_free_levels,
            (X_ref, y_ref, sample_weight_ref, offset_ref),
            fit_reml,
            dict(
                max_reml_iter=max_reml_iter,
                reml_tol=reml_tol,
                pirls_tol=pirls_tol,
                max_pirls_iter=max_pirls_iter,
                lambda2_init=lambda2_init,
                interaction_mode=interaction_mode,
                verbose=verbose,
                w_correction_order=w_correction_order,
                arguments=arguments,
            ),
            progress_callback,
        )
    candidate = capture_fit_state(
        workspace,
        model,
        revision=model._fit_revision + 1,
    )
    _install_fit_state(model, candidate)
    _record_reml_terminal_best_effort(model, debug_recorder)
    warn_published_reml_nonconvergence(model)
    warn_shared_noise(model)
    return model


def warn_published_reml_nonconvergence(model) -> None:
    """Warn once that a published fit_reml fit stopped unconverged or held at a bound.

    Called after the state it describes is public, by ``fit_reml`` and the
    REML publication refits of ``estimate_p`` and ``estimate_theta``.
    Candidate fits set ``_suppress_convergence_warning`` and disclose
    convergence in their own result. The warning names the caller's line.
    """
    if getattr(model, "_suppress_convergence_warning", False):
        return
    from superglm.diagnostics.convergence import (
        warn_coefficient_nonconvergence,
        warn_reml_bounds,
        warn_reml_nonconvergence,
    )

    reml_result = getattr(model, "_reml_result", None)
    if reml_result is not None:
        warn_reml_nonconvergence(reml_result)
        warn_reml_bounds(reml_result)
    else:
        # No REML-eligible groups: fit_reml fell back to the plain coefficient
        # fit, whose own convergence must not go unreported.
        warn_coefficient_nonconvergence(getattr(model, "_result", None))


def _record_reml_terminal_best_effort(model, debug_recorder) -> None:
    """Emit a post-install terminal without letting diagnostic I/O escape."""
    try:
        # The fit is already installed; a trace-sink failure must not make it
        # look failed.
        record_reml_terminal(model, debug_recorder)
    except Exception:
        try:
            logger.warning(
                "fit_reml completed but terminal trace emission failed",
                exc_info=True,
            )
        except Exception:
            # A custom logging handler is external I/O too. The fitted state
            # has already been installed and must remain a successful return.
            pass


def _fit_reml_in_workspace(
    model,
    X,
    y,
    sample_weight,
    offset,
    *,
    X_ref,
    y_ref,
    sample_weight_ref,
    offset_ref,
    max_reml_iter=None,
    reml_tol=None,
    pirls_tol=1e-6,
    max_pirls_iter=100,
    lambda2_init=None,
    interaction_mode="full",
    verbose=False,
    w_correction_order=1,
    durable_retain_fit_state: bool | None = None,
    level_anchors=None,
):
    """Run the complete REML attempt on private mutable model state."""
    given = dict(locals())
    del given["model"]
    from superglm.model import fit_method
    from superglm.model.base import (
        model_build_design_matrix,
        model_has_lambda1_targets,
        resolve_selection_penalty_for_reml,
    )

    penalty = configured_penalty(model)
    resolve_selection_penalty_for_reml(penalty)

    # Clear stale results from previous fit
    _clear_profile_results(model)
    model._reml_result = None
    model._reml_profile = None
    model.__dict__.pop("_deferred_rank_info", None)

    _auto_detect_specs_if_needed(model, X, sample_weight_ref)
    _validate_rule_fit_conflicts(model)
    _await_change_points(model, X, y, lambda first: _fit_reml_in_workspace(first, **given))
    _maybe_estimate_nb_theta(model, X, y, sample_weight=sample_weight, offset=offset, final=False)
    configured_smoothing = configured_lambda2(model)

    import time as _time

    _t_total_start = _time.perf_counter()
    _profile: dict = {}
    _profile.update(
        _resolve_interaction_reml_mode(
            model, interaction_mode, resolve_max_reml_iter(max_reml_iter)
        )
    )
    effective_max_reml_iter = _profile["effective_max_reml_iter"]
    if _profile["interaction_candidate_active"] and reml_tol is None:
        reml_tol = _FAST_CANDIDATE_REML_TOL

    _t0 = _time.perf_counter()
    _design_cache = getattr(model, "_profile_design_cache", None)
    prepared = getattr(model, "_prepared_rows", None)
    if prepared is not None:  # ``SuperGLM.update`` hands the fit a design on squeezed rows.
        y, sample_weight, offset = prepared.install(model)
    elif isinstance(_design_cache, dict):
        y, sample_weight, offset = _fetch_or_build_design(
            model, X, y, sample_weight, offset, _design_cache
        )
    else:
        y, sample_weight, offset = model_build_design_matrix(model, X, y, sample_weight, offset)
    _profile["dm_build_s"] = _time.perf_counter() - _t0

    sample_weight, offset = _store_fit_arrays(model, sample_weight, offset, y)
    _clear_fit_inference_caches(model)
    clusters = clusters_of(model, X, sample_weight)
    if clusters is not None:
        refuse_unsupported(model)

    reml_groups = collect_reml_groups(model._groups, model._dm.group_matrices)
    _has_monotone, _has_qp_monotone = constraint_engine_flags(model._groups)
    _profile["max_reml_iter_defaulted"] = max_reml_iter is None
    debug_recorder = _make_reml_debug_recorder(
        model,
        y=y,
        reml_groups=reml_groups,
        has_constraints=_has_monotone,
        has_qp_constraints=_has_qp_monotone,
        max_reml_iter=effective_max_reml_iter,
        reml_tol=reml_tol,
        pirls_tol=pirls_tol,
        max_pirls_iter=max_pirls_iter,
    )

    from superglm._frame import as_eager_frame
    from superglm.model.reml_level_hold import REMLLevelHold

    # A REML power search still needs the REML criterion's determinant and
    # dispersion terms when no smoothing parameter is estimated.
    if not reml_groups and not _has_monotone and not getattr(model, "_in_power_search", False):
        if not _INTENTIONAL_FREE_LEVELS.get():
            logger.warning("fit_reml: no REML-eligible groups found, falling back to fit()")
        model._result = _solve_coefficients(
            model,
            y,
            sample_weight,
            offset,
            penalty=penalty,
            lambda2=configured_smoothing,
            has_lambda1_targets=model_has_lambda1_targets(model),
            tol=pirls_tol,
            max_iter=max_pirls_iter,
            record_diagnostics=False,
            convergence=model._convergence,
            _weight_unit=False,
        )
        _publish_fit_statistics(
            model,
            y,
            sample_weight,
            offset,
            X_ref=X_ref,
            y_ref=y_ref,
            sample_weight_ref=sample_weight_ref,
            offset_ref=offset_ref,
        )
        _canonicalize_fitted_model(model, _profile)
        publish_shared_noise(model, clusters, y)
        fit_method.record(model, "fit_reml")
        _maybe_release_fit_state(model)
        return debug_recorder

    # Build penalty components and caches (eigenstructure computed once)
    from superglm.reml.penalty_algebra import build_penalty_context

    reml_penalties, penalty_caches, penalty_ranks = build_penalty_context(
        model._dm.group_matrices,
        reml_groups,
    )

    # Initialize per-component lambdas (penalty-indexed, not term-indexed)
    # Partition into fixed (policy.mode == "fixed") and estimated components.
    lam_init = lambda2_init if lambda2_init is not None else configured_smoothing
    # A mapping lambda2_init is a warm start; every component it does not
    # warm-start starts exactly as without it, since the engines read these
    # values too (the tensor bootstrap caps its first step around them).
    lambdas, estimated_names = initialize_component_lambdas(
        reml_penalties,
        configured_smoothing if isinstance(lambda2_init, Mapping) else lam_init,
    )
    if estimated_names and effective_max_reml_iter < 1:
        raise ValueError(
            "max_reml_iter must be at least 1 to estimate smoothing parameters, "
            f"got {max_reml_iter!r}. Pass max_reml_iter=None for the default "
            f"of {NEWTON_MAX_REML_ITER_DEFAULT}."
        )
    warm_lambdas = warm_start_lambdas(
        reml_penalties,
        lambda2_init,
        estimated_names,
        other_names=[
            *(group.name for group in model._groups),
            *declared_group_names(model._interaction_specs),
        ],
    )
    lambdas.update(warm_lambdas)
    _refuse_aliased_level_constants(
        model, reml_penalties, lambdas, estimated_names, y, sample_weight, offset
    )
    # The solver choice treats zero as an unpenalised term. Keep estimated starts positive.
    # The search applies its own lower limit to whatever start it is given.
    least = np.finfo(np.float64).tiny
    lambdas.update({name: max(lambdas[name], least) for name in estimated_names})

    # QP monotone with auto lambda → two-stage passthrough heuristic:
    # Stage 1: run unconstrained REML (temporarily strip QP constraints)
    # Stage 2: constrained refit at estimated lambdas
    # This is a heuristic, not exact joint REML for constrained terms.
    _qp_passthrough = _has_qp_monotone and bool(estimated_names)

    # Stage 1 setup: temporarily disable QP constraints so REML runs fully
    # unconstrained. Save the original state to restore for stage 2.
    _qp_saved_state: list[tuple[int, object, object]] = []
    _qp_stripped = False
    if _qp_passthrough:
        _qp_saved_state = strip_qp_constraints(model._groups)
        _qp_stripped = True
        _has_monotone, _has_qp_monotone = constraint_engine_flags(model._groups)

    try:
        # ``resolve_selection_penalty_for_reml`` above refused any selection
        # penalty, so every REML fit takes the direct IRLS route.
        offset_arr = offset if offset is not None else np.zeros(len(y))

        if _has_monotone and not estimated_names:
            run_fixed_monotone_reml(
                model,
                y=y,
                sample_weight=sample_weight,
                offset=offset,
                pirls_tol=pirls_tol,
                max_pirls_iter=max_pirls_iter,
                lambdas=lambdas,
                reml_penalties=reml_penalties,
                compute_fit_stats=_compute_fit_stats,
                profile=_profile,
                total_start=_t_total_start,
                debug_recorder=debug_recorder,
            )
            model._reporting_support_state = _build_reml_reporting_support_state(
                model,
                result=model._solver_result,
                y=y,
                sample_weight=sample_weight,
                offset_arr=offset_arr,
                durable_retain_fit_state=durable_retain_fit_state,
            )
            _prime_fit_caches(
                model,
                X_ref=X_ref,
                y_ref=y_ref,
                sample_weight_ref=sample_weight_ref,
                offset_ref=offset_ref,
                y_arr=y,
            )
            _canonicalize_fitted_model(model, _profile)
            logger.info(f"fit_reml (monotone, fixed lambdas): lambdas={lambdas}")
            _maybe_release_fit_state(model)
            return debug_recorder

        hold = REMLLevelHold.for_model(
            model,
            sample_weight,
            offset,
            {} if level_anchors is None else level_anchors,
            y=y,
            penalties=reml_penalties,
            frame=as_eager_frame(X),
            aside=_qp_saved_state,
        )
        if hold is not None:
            model._dm = hold.free
            offset_arr = hold.offset
        if estimated_names and not model._discrete:
            _warn_slow_exact_reml(model, lambdas)

        def finish(model, best, profile, trace_run=None):
            penalties = best.reml_penalties if best.reml_penalties is not None else reml_penalties
            return finalize_reml_fit(
                model,
                level_hold=hold,
                best=best,
                reml_groups=reml_groups,
                reml_penalties=penalties,
                y=y,
                sample_weight=sample_weight,
                offset=offset,
                offset_arr=offset_arr,
                max_pirls_iter=max_pirls_iter,
                pirls_tol=pirls_tol,
                qp_passthrough=_qp_passthrough,
                qp_saved_state=_qp_saved_state,
                profile=profile,
                total_start=_t_total_start,
                compute_fit_stats=_compute_fit_stats,
                trace_run=trace_run,
                durable_retain_fit_state=durable_retain_fit_state,
                estimated_names=estimated_names,
            )

        search_rows = y, sample_weight if hold is None else hold.weights, offset_arr
        if prepared is not None:
            search_rows = prepared.begin_search(model)
        best = optimize_reml_best(
            model,
            y=search_rows[0],
            sample_weight=search_rows[1],
            offset_arr=search_rows[2],
            reml_groups=reml_groups,
            penalty_ranks=penalty_ranks,
            lambdas=lambdas,
            max_reml_iter=effective_max_reml_iter,
            reml_tol=reml_tol,
            verbose=verbose,
            penalty_caches=penalty_caches,
            profile=_profile,
            w_correction_order=w_correction_order,
            reml_penalties=reml_penalties,
            estimated_names=estimated_names,
            pirls_tol=pirls_tol,
            max_pirls_iter=max_pirls_iter,
            model_optimize_direct_reml=model_optimize_direct_reml,
            debug_recorder=debug_recorder,
            warm_lambdas=warm_lambdas,
            level_hold=hold,
            cold_start=_profile["interaction_candidate_active"],
            # With a change point to find, finishing also chooses its placement.
            own_start=not warm_lambdas
            and not (_qp_passthrough and model._change_points is not None),
            finish=finish if _qp_passthrough else None,
        )
        if prepared is not None:
            prepared.end_search(model)
        if clusters is not None:
            rows = Rows.of(
                model,
                y,
                sample_weight if hold is None else hold.weights,
                offset_arr,
                best.reml_penalties or reml_penalties,
                reml_tol=reml_tol,
                pirls_tol=pirls_tol,
                max_pirls_iter=max_pirls_iter,
            )
            found = settle(rows, start_of(best, estimated_names), clusters)
            if found is not None:
                best = adopted(best, found, _profile)
        lambdas, n_reml_iter, converged = finish(
            model, best, _profile, getattr(debug_recorder, "trace_run", None)
        )
        fit_method.annotate(model, starts=warm_lambdas or None)
        _t0 = _time.perf_counter()
        _prime_fit_caches(
            model,
            X_ref=X_ref,
            y_ref=y_ref,
            sample_weight_ref=sample_weight_ref,
            offset_ref=offset_ref,
            y_arr=y,
        )
        _profile["fit_prime_caches_s"] = _time.perf_counter() - _t0

        _canonicalize_fitted_model(model, _profile)
        publish_shared_noise(model, clusters, y)

        logger.info(f"REML converged={converged} in {n_reml_iter} iters, lambdas={lambdas}")
        _t0 = _time.perf_counter()
        _maybe_release_fit_state(model)
        _profile["fit_release_state_s"] = _time.perf_counter() - _t0
        _profile["total_s"] = _time.perf_counter() - _t_total_start
        return debug_recorder
    finally:
        # Always restore QP constraints if stripped
        if _qp_stripped:
            restore_qp_constraints(model, _qp_saved_state)
