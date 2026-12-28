"""Immutable IRLS snapshots and atomic trial-step selection."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import (
    _intersect_intervals,
    _inverse_owner,
    _open_interval_outside,
    pair_of,
    working_mean,
    working_mean_band,
)
from superglm._family_rows import state_rows
from superglm._utils import weighted_row_sum
from superglm.distributions import Binomial, Distribution, Gaussian, clip_mu, mean_domain
from superglm.group_matrix import DesignMatrix
from superglm.links import (
    _BINOMIAL_CLIP_MU_EPS,
    SHIPPED_LINKS,
    IdentityLink,
    InverseLink,
    InverseSquaredLink,
    Link,
    LogLink,
    NegativeBinomialLink,
    PowerLink,
    SqrtLink,
    declared_eta_domain,
    interior_eta,
    outside_eta_domain,
    stabilize_eta,
)

_MAX_FLOAT64_HALVING_DEPTH = 1074


@dataclass(frozen=True)
class SolverState:
    """A complete, immutable evaluated coefficient-state snapshot."""

    beta: NDArray
    intercept: float
    eta_unclipped: NDArray
    eta: NDArray
    mu: NDArray
    deviance: float
    penalized_deviance: float | None = None
    state_id: int | None = None
    evaluation_id: int | None = None
    state_space: str = "solver"
    basis_id: int | None = None
    lambdas: tuple[tuple[str, object], ...] = ()
    dispersion: float | None = None
    # Centred intercept alpha when the solver keeps its state centred;
    # ``intercept`` is then the raw reading derived from it.
    centred_intercept: float | None = None


# Migration alias retained while direct IRLS and downstream private callers
# move onto the shared state identity contract.
_IRLSState = SolverState


@dataclass(frozen=True)
class _IRLSStepDecision:
    """The accepted fraction of a proposal, or an atomic rejection."""

    alpha: float
    step_halvings: int
    step_rejected: bool
    trials_attempted: int = 1
    # halvings refused unevaluated, outside the mean space (``mean_space_first_halving``)
    skipped: int = 0


def _immutable_array(values: NDArray) -> NDArray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _freeze_owned_array(values: NDArray) -> NDArray:
    """Freeze an array produced inside state evaluation without copying it."""
    result = np.asarray(values, dtype=float)
    result.setflags(write=False)
    return result


def working_eta(
    family: Distribution,
    link: Link,
    eta_unclipped: NDArray,
    weights: NDArray,
) -> NDArray:
    """Stabilize ``eta_unclipped`` while standing in ignored out-of-domain zero-weight rows."""
    zero_weight = np.asarray(weights, dtype=np.float64) <= 0.0
    if np.any(zero_weight):
        outside = pair_of(family, link).link_domain_rows
        bad_zero = zero_weight & (
            outside(eta_unclipped) if outside is not None else ~np.isfinite(eta_unclipped)
        )
        eta_work = (
            np.where(bad_zero, interior_eta(link), eta_unclipped)
            if np.any(bad_zero)
            else eta_unclipped
        )
    else:
        eta_work = eta_unclipped
    return stabilize_eta(eta_work, link)


def state_at(
    family: Distribution, link: Link, eta_unclipped: NDArray, y: NDArray, weights: NDArray
) -> tuple[NDArray, NDArray, float]:
    """``(eta, mu, deviance)`` at a predictor whose weighted rows all have a mean."""
    compiled = state_rows(family, link, eta_unclipped, y, weights)
    if compiled is not None:
        return compiled
    eta = working_eta(family, link, eta_unclipped, weights)
    mu = working_mean(family, link, eta)
    return eta, mu, weighted_row_sum(weights, family.deviance_unit, y, mu)


def _evaluate_irls_state(
    dm: DesignMatrix,
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    offset: NDArray,
    beta: NDArray,
    intercept: float,
    *,
    deviance: float | None = None,
    eta_unclipped: NDArray | None = None,
    penalized_deviance: float | None = None,
    state_id: int | None = None,
    evaluation_id: int | None = None,
    state_space: str = "solver",
    basis_id: int | None = None,
    lambdas: tuple[tuple[str, object], ...] = (),
    dispersion: float | None = None,
    eta_clock: Callable[[float], None] | None = None,
) -> _IRLSState:
    """Evaluate and freeze all state derived from one coefficient vector.

    ``eta_clock``, when given, is handed the seconds spent forming the state's
    eta and mean, everything but the deviance; a compiled pass (``_family_rows``)
    forms all three in the same blocks, so there it is handed the whole pass.
    """
    started = time.perf_counter() if eta_clock is not None else 0.0
    retained_beta = _immutable_array(beta)
    if eta_unclipped is None:
        eta_unclipped = dm.matvec(retained_beta) + intercept + offset
    else:
        eta_unclipped = np.asarray(eta_unclipped, dtype=float)
        if eta_unclipped.shape != (dm.n,):
            raise ValueError(f"eta_unclipped must have shape {(dm.n,)}, got {eta_unclipped.shape}")
    compiled = state_rows(family, link, eta_unclipped, y, weights, deviance)
    if compiled is not None:
        # These pairs have a mean at every predictor, so no row leaves a domain.
        eta, mu, retained_deviance = compiled
        if eta_clock is not None:
            eta_clock(time.perf_counter() - started)
    else:
        eta = working_eta(family, link, eta_unclipped, weights)
        outside_domain = outside_eta_domain(link)
        carried = np.asarray(weights, dtype=np.float64) > 0.0
        bad_domain = (
            outside_domain(eta_unclipped) & outside_domain(eta)
            if outside_domain is not None
            else None
        )
        domain_bad = (
            bad_domain is not None and bool(np.any(carried)) and bool(np.any(bad_domain & carried))
        )
        if domain_bad:
            assert bad_domain is not None
            eta = np.where(bad_domain, interior_eta(link), eta)
            mu = np.full(eta_unclipped.shape, np.nan, dtype=np.float64)
            if eta_clock is not None:
                eta_clock(time.perf_counter() - started)
            retained_deviance = math.inf if deviance is None else float(deviance)
        else:
            mu = working_mean(family, link, eta)
            if eta_clock is not None:
                eta_clock(time.perf_counter() - started)
            retained_deviance = (
                weighted_row_sum(weights, family.deviance_unit, y, mu)
                if deviance is None
                else float(deviance)
            )
    eta_unclipped = _freeze_owned_array(eta_unclipped)
    eta = _freeze_owned_array(eta)
    mu = _freeze_owned_array(mu)
    return _IRLSState(
        beta=retained_beta,
        intercept=float(intercept),
        eta_unclipped=eta_unclipped,
        eta=eta,
        mu=mu,
        deviance=retained_deviance,
        penalized_deviance=(None if penalized_deviance is None else float(penalized_deviance)),
        state_id=state_id,
        evaluation_id=evaluation_id,
        state_space=state_space,
        basis_id=basis_id,
        lambdas=lambdas,
        dispersion=dispersion,
    )


def mean_space_boundary_rows(
    family: Distribution, link: Link, eta_unclipped: NDArray, weights: NDArray
) -> int:
    """Positive-weight rows whose mean ``clip_mu`` caps at the mean-space boundary.

    Zero for a family and link whose means cannot leave the mean space
    (``FamilyLinkPair.mean_space_boundary`` is ``None``).
    """
    boundary = pair_of(family, link).mean_space_boundary
    if boundary is None:
        return 0
    return int(np.count_nonzero(boundary(np.asarray(eta_unclipped)) & (weights > 0.0)))


def mean_space_clipped_rows(
    family: Distribution, link: Link, eta_unclipped: NDArray, weights: NDArray
) -> int:
    """Positive-weight rows whose mean ``clip_mu`` replaces, for a family with a mean space.

    Zero for a family and link whose means cannot leave the mean space
    (``FamilyLinkPair.mean_space_violation`` is ``None``).  ``clip_mu`` holds a binomial mean
    inside ``[1e-7, 1 - 1e-7]``.  A row whose mean leaves that band, event or
    non-event, carries a deviance flat in ``eta`` and a score that is not the
    binomial/log score, so a stop rule read off the clipped objective there
    says nothing about the model's likelihood (``mean_space_score_rows``).
    """
    if pair_of(family, link).mean_space_violation is None:
        return 0
    with np.errstate(under="ignore"):
        mean = link.inverse(stabilize_eta(np.asarray(eta_unclipped, dtype=float), link))
    return int(np.count_nonzero((clip_mu(mean, family) != mean) & (weights > 0.0)))


def mean_space_score_rows(
    y: NDArray, weights: NDArray, eta_unclipped: NDArray
) -> tuple[NDArray, NDArray]:
    """The binomial/log row score and Fisher weight in ``eta``, from the unclipped ``eta``.

    With ``mu = exp(eta)`` and ``1 - mu = -expm1(eta)``, exact near ``eta =
    0``, the row log-likelihood ``w [y log mu + (1 - y) log(1 - mu)]`` has
    derivative ``s = w [y - (1 - y) mu / (1 - mu)]`` and Fisher weight ``w mu
    / (1 - mu)`` (``w mu'^2 / V(mu)``).  The score is the difference of two
    non-negative terms, so it cancels only where it vanishes; the textbook
    ``w (y - mu) / (1 - mu)`` loses ``y - mu`` as ``mu -> 1``.  ``clip_mu``'s
    band does not enter.  Below ``eta ~ -745`` ``exp`` underflows to the
    exact limits ``s = w y`` and weight 0.  A positive-weight row outside the
    space (``eta >= 0``) has no likelihood and gives a non-finite score; a
    zero-weight row gives 0.
    """
    eta = np.asarray(eta_unclipped, dtype=np.float64)
    response = np.asarray(y, dtype=np.float64)
    prior = np.asarray(weights, dtype=np.float64)
    with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
        odds = np.exp(eta) / -np.expm1(eta)
        odds = np.where(eta < 0.0, odds, np.inf)
        score = prior * response - prior * (1.0 - response) * odds
        fisher = prior * odds
    # a zero-weight row carries nothing, wherever its eta is
    carried = prior > 0.0
    return np.where(carried, score, 0.0), np.where(carried, fisher, 0.0)


def mean_space_newton_rows(
    y: NDArray, weights: NDArray, eta_unclipped: NDArray
) -> tuple[NDArray, NDArray] | None:
    """Newton rows for binomial/log: ``(observed curvature, score)`` in ``eta``, or ``None``.

    The row log-likelihood is concave in ``eta``, with observed information
    ``-d2l/deta2 = w (1 - y) mu / (1 - mu)^2``: never negative, and zero on
    an event row, whose log-likelihood ``w eta`` is linear.  Fisher scoring
    weights that row by ``w mu / (1 - mu)`` instead, which grows without
    bound as ``mu -> 1``; near the boundary the two informations part, and
    scoring converges linearly at a rate set by their mismatch (Osborne
    1992, Int. Stat. Rev. 60; Green 1984, JRSSB 46, sections 1.2 and 2.3).
    Newton's method on the observed information converges quadratically
    there.  The step is taken in score form, ``(X' W X + S) delta = X' u - S
    beta`` with these ``W`` and the score ``u`` of ``mean_space_score_rows``,
    so an event row's zero curvature never divides its score.  ``None`` when
    a row is not finite or no row carries curvature (every positive-weight
    row an event: the boundary supremum), and the caller keeps its rows.
    """
    eta = np.asarray(eta_unclipped, dtype=np.float64)
    prior = np.asarray(weights, dtype=np.float64)
    score, _ = mean_space_score_rows(y, weights, eta)
    with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
        complement = -np.expm1(eta)
        curvature = prior * (1.0 - np.asarray(y, dtype=np.float64)) * (np.exp(eta) / complement)
        curvature = curvature / complement
    curvature = np.where(prior > 0.0, curvature, 0.0)
    total = float(np.sum(curvature))
    finite = bool(np.all(np.isfinite(curvature)) and np.all(np.isfinite(score)))
    if not (finite and math.isfinite(total) and total > 0.0 and np.all(curvature >= 0.0)):
        return None
    return curvature, score


def mean_space_log_likelihood_rows(y: NDArray, weights: NDArray, eta_unclipped: NDArray) -> NDArray:
    """Each row's binomial/log log-likelihood ``w [y eta + (1 - y) log(1 - e^eta)]`` at the unclipped eta.

    The model's own likelihood, up to the saturated term: ``clip_mu``'s band
    does not enter, so a row below its floor still counts.  ``log(1 -
    e^eta)`` is Maechler's (2012) ``log1mexp``, ``log(-expm1(eta))`` above
    ``-log 2`` and ``log1p(-exp(eta))`` below, each branch evaluated on its
    own non-event rows only.  Zero on a zero-weight row.
    """
    eta = np.asarray(eta_unclipped, dtype=np.float64)
    response = np.asarray(y, dtype=np.float64)
    prior = np.asarray(weights, dtype=np.float64)
    rows = np.zeros_like(eta)
    carried = prior > 0.0
    near = carried & (response < 1.0) & (eta > -math.log(2.0))
    far = carried & (response < 1.0) & ~near
    complement = np.zeros_like(eta)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        complement[near] = np.log(-np.expm1(eta[near]))
        complement[far] = np.log1p(-np.exp(eta[far]))
        rows[carried] = prior[carried] * (
            response[carried] * eta[carried] + (1.0 - response[carried]) * complement[carried]
        )
    return rows


# The intercept search's bracket moves at most this many halvings or doublings
# from one unit below the mean space's edge: a maximum within 2^-60 of the
# edge is the boundary's in float64.
_INTERCEPT_BRACKET_STEPS = 60
# Brent's method reads a finite score: past this bound it keeps only its sign.
_INTERCEPT_SCORE_BOUND = 2.0**1000
_FLOAT64 = np.finfo(np.float64)


def mean_space_intercept_shift(
    y: NDArray, weights: NDArray, eta_unclipped: NDArray
) -> float | None:
    """The shift of every row's ``eta`` to the binomial/log likelihood's maximum along the intercept.

    Along ``eta + t`` each row's log-likelihood is concave, so the
    intercept's score ``s(t)``, the sum of ``mean_space_score_rows``, falls:
    from ``sum w y > 0`` as ``t -> -inf`` to ``-inf`` at the mean space's
    edge ``t_e = -max eta`` when a non-event row tops the predictor.  Its one
    root below ``t_e`` is the maximum: the intercept-only fit with ``eta`` as
    its offset, the fit R's ``glm`` makes for its null deviance.  Brent's
    method (1973, *Algorithms for Minimization without Derivatives*, ch. 4)
    finds it to ``4 eps`` relative, as ``clip_rows.likelihood_intercept``
    does for the other binomial links, in a one-sided bracket: ``t_e - h``
    from ``h = 1``, halved toward the edge until the score is negative or
    doubled away from it until it is positive.  Every trial is strictly
    inside the space, ``t < t_e``.

    ``None`` with no positive-weight event (the supremum is at ``t -> -inf``),
    a non-finite ``eta``, or a score still positive at the last trial below
    the edge, within ``2^-60`` or one float64 spacing of it: a boundary supremum.
    """
    from scipy.optimize import brentq

    carried = np.asarray(weights, dtype=np.float64) > 0.0
    eta = np.asarray(eta_unclipped, dtype=np.float64)[carried]
    response = np.asarray(y, dtype=np.float64)[carried]
    prior = np.asarray(weights, dtype=np.float64)[carried]
    if not (eta.size and np.all(np.isfinite(eta)) and np.any(response > 0.0)):
        return None
    edge = -float(np.max(eta))

    def score(shift: float) -> float:
        total = float(np.sum(mean_space_score_rows(response, prior, eta + shift)[0]))
        return min(max(total, -_INTERCEPT_SCORE_BOUND), _INTERCEPT_SCORE_BOUND)

    reach = 1.0
    value = score(edge - reach) if edge - reach < edge else math.nan
    falling = value < 0.0
    for _ in range(_INTERCEPT_BRACKET_STEPS):
        if math.isnan(value):
            return None
        if value == 0.0:
            return edge - reach
        step = 2.0 * reach if falling else 0.5 * reach
        if not edge - step < edge:
            return None
        value = score(edge - step)
        if (value > 0.0) if falling else (value < 0.0):
            lower, upper = sorted((edge - reach, edge - step))
            root = brentq(
                score, lower, upper, xtol=_FLOAT64.tiny, rtol=4.0 * _FLOAT64.eps, disp=False
            )
            return float(root)
        reach = step
    return None


def _safe_nonneg_fsum(values: NDArray) -> float:
    """Permutation-invariant sum of nonnegative float64 values without ``fsum`` OverflowError."""
    if not bool(np.all(np.isfinite(values))):
        return math.inf if bool(np.all(values >= 0.0)) else math.nan
    try:
        return math.fsum(values.tolist())
    except OverflowError:
        return math.inf


def _shewchuk_add_f64(partials: list[float], x: float) -> None:
    """Insert ``x`` into non-overlapping exact float64 expansion ``partials`` (Shewchuk 1997)."""
    if x == 0.0:
        return
    i = 0
    for y in partials:
        if abs(x) < abs(y):
            x, y = y, x
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            partials[i] = lo
            i += 1
        x = hi
    if x != 0.0:
        partials[i:] = [x]
    else:
        del partials[i:]


def _deflate_fsum_f64(partials: list[float], vals: list[float]) -> None:
    """Extract the exact float64 expansion of ``sum(vals)`` into ``partials`` via ``math.fsum``."""
    while vals:
        s = math.fsum(vals)
        if s == 0.0:
            return
        if not math.isfinite(s):
            partials[:] = [s]
            return
        _shewchuk_add_f64(partials, s)
        vals.append(-s)


def _retired_scaled_decided(retired: list[tuple[float, int]], max_rem_e: int) -> bool:
    """Whether ``retired`` already determines the correctly rounded sum above ``max_rem_e``."""
    if not retired:
        return False
    top_e = max(e for _, e in retired)
    if top_e - max_rem_e <= 120:
        return False
    floor_e = top_e - 900
    vals = [math.ldexp(m, e - top_e) for m, e in retired if e >= floor_e]
    s = math.fsum(vals)
    if s == 0.0:
        return False
    _m_s, e_s = math.frexp(s)
    if (top_e + e_s) - max_rem_e <= 120:
        return False
    vals.append(-s)
    r = math.fsum(vals)
    if r == 0.0:
        return True
    m_r, e_r = math.frexp(r)
    return not (abs(e_s - e_r) in (53, 54) and abs(m_r) == 0.5)


def _collapse_scaled_expansion(comps: list[tuple[float, int]]) -> tuple[float, int]:
    """Round an exact ``(mantissa, exp)`` expansion to one correctly rounded ``(m, e)``."""
    if not comps:
        return 0.0, 0
    comps_sorted = sorted(comps, key=lambda pair: pair[1], reverse=True)
    top_e = comps_sorted[0][1]
    floor_e = top_e - 900
    vals = [math.ldexp(m, e - top_e) for m, e in comps_sorted if e >= floor_e]
    tail = [pair for pair in comps_sorted if pair[1] < floor_e]
    if tail:
        head_s = math.fsum(vals)
        if head_s == 0.0:
            return _collapse_scaled_expansion(tail)
        _mh, de_h = math.frexp(head_s)
        if (top_e + de_h) - tail[0][1] <= 120:
            head_partials: list[float] = []
            _deflate_fsum_f64(head_partials, list(vals))
            merged = [
                (math.frexp(x)[0], top_e + math.frexp(x)[1]) for x in head_partials if x != 0.0
            ]
            merged.extend(tail)
            return _collapse_scaled_expansion(merged)
        tm, _te = _collapse_scaled_expansion(tail)
        if tm != 0.0:
            vals.append(math.copysign(math.ldexp(1.0, max(de_h - 100, -1000)), tm))
    s = math.fsum(vals)
    if s == 0.0:
        if tail:
            return _collapse_scaled_expansion(tail)
        return 0.0, 0
    m_s, de_s = math.frexp(s)
    return m_s, top_e + de_s


def _fsum_scaled_terms(vals: NDArray, exps: NDArray) -> tuple[float, int]:
    """Exact permutation-invariant ``sum(vals * 2**exps)`` as ``(mantissa, exp)`` in float64."""
    nz = vals != 0.0
    if not np.any(nz):
        return 0.0, 0
    m_in, de_in = np.frexp(vals[nz])
    e_in = exps[nz].astype(np.int32) + de_in.astype(np.int32)
    if m_in.size == 1:
        return float(m_in[0]), int(e_in[0])
    order = np.argsort(e_in)[::-1]
    m_s = m_in[order]
    e_s = e_in[order]
    n_nz = int(m_s.size)
    retired: list[tuple[float, int]] = []
    carry: list[tuple[float, int]] = []
    idx = 0
    while idx < n_nz:
        cur_e = int(e_s[idx])
        active_carry: list[tuple[float, int]] = []
        for pair in carry:
            if pair[1] > cur_e + 700:
                retired.append(pair)
            else:
                active_carry.append(pair)
        max_rem_e = max(cur_e, max((e for _, e in active_carry), default=cur_e))
        if _retired_scaled_decided(retired, max_rem_e):
            carry = active_carry
            break
        win_e = max_rem_e
        floor_e = win_e - 800
        partials: list[float] = []
        carry_below: list[tuple[float, int]] = []
        chunk: list[float] = []
        for m_c, e_c in active_carry:
            if e_c >= floor_e:
                chunk.append(math.ldexp(m_c, e_c - win_e))
            else:
                carry_below.append((m_c, e_c))
        while idx < n_nz and int(e_s[idx]) >= floor_e:
            chunk.append(math.ldexp(float(m_s[idx]), int(e_s[idx]) - win_e))
            idx += 1
        _deflate_fsum_f64(partials, chunk)
        carry = carry_below
        for x in partials:
            if x != 0.0:
                m_x, de_x = math.frexp(x)
                carry.append((m_x, win_e + de_x))
    return _collapse_scaled_expansion(retired + carry)


def _weighted_median_canonical(values: NDArray, weights: NDArray) -> float:
    """Permutation-invariant, constant-shift-equivariant weighted median."""
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    pos = w > 0.0
    if not np.any(pos):
        return float(np.median(v)) if v.size else 0.0
    v = v[pos]
    w = w[pos]
    w_max = float(np.max(w))
    if math.isfinite(w_max) and w_max > 0.0:
        w = np.ldexp(w, -math.frexp(w_max)[1])
    order = np.lexsort((w, v))
    v_s = v[order]
    w_s = w[order]
    uniq_v, starts = np.unique(v_s, return_index=True)
    if uniq_v.size == 1:
        return float(uniq_v[0])
    ends = np.append(starts[1:], v_s.size)
    uniq_w = np.array(
        [
            float(w_s[int(s)]) if e - s == 1 else math.fsum(w_s[int(s) : int(e)])
            for s, e in zip(starts, ends, strict=True)
        ],
        dtype=np.float64,
    )
    total = math.fsum(uniq_w.tolist())
    if not (math.isfinite(total) and total > 0.0):
        return float(uniq_v[uniq_v.size // 2])
    half = 0.5 * total
    cum = 0.0
    for idx_u in range(uniq_v.size):
        cum += float(uniq_w[idx_u])
        if cum >= half:
            return float(uniq_v[idx_u])
    return float(uniq_v[-1])


def _gaussian_sqrt_stationary_u(
    rel_offset: NDArray, y: NDArray, weights: NDArray
) -> tuple[float, ...]:
    """Real minimizer stationary points of ``sum_i w_i ((u + r_i)^2 - y_i)^2``.

    Computes each cubic coefficient in per-row exponent-scaled ``(mantissa, exp)``
    form so extreme inactive rows never underflow active response scales, and
    filters strict local maxima with a purely relative second-derivative check.
    """
    r = np.asarray(rel_offset, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    wv = np.asarray(weights, dtype=np.float64).ravel()
    pos = wv > 0.0
    if not np.any(pos):
        return ()
    r = r[pos]
    yv = yv[pos]
    wv = wv[pos]
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(yv)) and np.all(np.isfinite(wv))):
        return ()
    m_w, e_w_raw = np.frexp(wv)
    e_w = e_w_raw.astype(np.int32)
    m_r, e_r_raw = np.frexp(r)
    e_r = e_r_raw.astype(np.int32)
    _, e_y_raw = np.frexp(yv)
    e_y = e_y_raw.astype(np.int32)
    r_nz = r != 0.0
    y_nz = yv != 0.0
    # Per-row power-of-two scale k_i keeps r_s^2 and y_s in [-2, 2] with exact cancellation.
    k_r = np.where(r_nz, e_r, np.int32(-20_000))
    k_y = np.where(y_nz, (e_y + np.int32(1)) // np.int32(2), np.int32(-20_000))
    k_i = np.where(r_nz | y_nz, np.maximum(k_r, k_y), np.int32(0))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        r_s = np.ldexp(r, -k_i)
        y_s = np.ldexp(yv, -np.int32(2) * k_i)
        mc3, ec3 = _fsum_scaled_terms(m_w, e_w)
        if np.any(r_nz):
            mc2, ec2 = _fsum_scaled_terms(3.0 * m_w[r_nz] * m_r[r_nz], e_w[r_nz] + e_r[r_nz])
        else:
            mc2, ec2 = 0.0, 0
        t1 = m_w * (3.0 * r_s * r_s - y_s)
        mc1, ec1 = _fsum_scaled_terms(t1, e_w + np.int32(2) * k_i)
        t0 = m_w * (r_s * (r_s * r_s - y_s))
        mc0, ec0 = _fsum_scaled_terms(t0, e_w + np.int32(3) * k_i)
    if not (mc3 > 0.0 and all(math.isfinite(m) for m in (mc3, mc2, mc1, mc0))):
        return ()
    if mc2 == 0.0 and mc1 == 0.0 and mc0 == 0.0:
        return (0.0,)
    d2 = ec2 - ec3
    d1 = ec1 - ec3
    d0 = ec0 - ec3
    scales: set[int] = set()
    cauchy_terms: list[int] = []
    if mc2 != 0.0:
        cauchy_terms.append(d2)
    if mc1 != 0.0:
        cauchy_terms.append(d1 // 2)
    if mc0 != 0.0:
        cauchy_terms.append(d0 // 3)
    scales.add(max(cauchy_terms))
    if mc2 != 0.0 and mc1 != 0.0:
        scales.add(d1 - d2)
    if mc2 != 0.0 and mc0 != 0.0:
        scales.add((d0 - d2) // 2)
    if mc1 != 0.0 and mc0 != 0.0:
        scales.add(d0 - d1)

    def _scaled_ldexp(m: float, e: int) -> float:
        # Terms more than 250 binades below the dominant scale cannot affect O(1)
        # companion eigenvalues and would overflow companion-matrix normalization.
        if m == 0.0 or e < -250:
            return 0.0
        if e > 1023:
            return math.copysign(math.inf, m)
        return math.ldexp(m, e)

    def _full_cubic_accept(u_val: float) -> bool:
        """Verify residual and non-negative curvature on the unscaled original cubic."""
        if not math.isfinite(u_val):
            return False
        if u_val == 0.0:
            return mc0 == 0.0 and mc1 >= 0.0
        mu, eu = math.frexp(u_val)
        mu2 = mu * mu
        mu3 = mu2 * mu
        p_vals = np.array([mc3 * mu3, mc2 * mu2, mc1 * mu, mc0], dtype=np.float64)
        p_exps = np.array([ec3 + 3 * eu, ec2 + 2 * eu, ec1 + eu, ec0], dtype=np.int32)
        pm, pe = _fsum_scaled_terms(p_vals, p_exps)
        ps_m, ps_e = _fsum_scaled_terms(np.abs(p_vals), p_exps)
        if not (math.isfinite(pm) and math.isfinite(ps_m)):
            return False
        if ps_m > 0.0 and pm != 0.0:
            rel_e = pe - ps_e
            if rel_e > -16 or (rel_e >= -60 and abs(math.ldexp(pm, rel_e)) > 1e-5 * ps_m):
                return False
        dp_vals = np.array([3.0 * mc3 * mu2, 2.0 * mc2 * mu, mc1], dtype=np.float64)
        dp_exps = np.array([ec3 + 2 * eu, ec2 + eu, ec1], dtype=np.int32)
        dpm, dpe = _fsum_scaled_terms(dp_vals, dp_exps)
        dps_m, dps_e = _fsum_scaled_terms(np.abs(dp_vals), dp_exps)
        if not (math.isfinite(dpm) and math.isfinite(dps_m)):
            return False
        if dps_m > 0.0 and dpm < 0.0:
            rel_de = dpe - dps_e
            if rel_de > -40 or (
                rel_de >= -80 and math.ldexp(dpm, rel_de) < -64.0 * _FLOAT64.eps * dps_m
            ):
                return False
        return True

    raw_roots: list[float] = []
    if _full_cubic_accept(0.0):
        raw_roots.append(0.0)
    for s_exp in sorted(scales):
        exps_s = [
            0,
            d2 - s_exp if mc2 != 0.0 else -(10**9),
            d1 - 2 * s_exp if mc1 != 0.0 else -(10**9),
            d0 - 3 * s_exp if mc0 != 0.0 else -(10**9),
        ]
        top_pe = max(exps_s)
        p3 = _scaled_ldexp(mc3, -top_pe)
        p2 = _scaled_ldexp(mc2, d2 - s_exp - top_pe) if mc2 != 0.0 else 0.0
        p1 = _scaled_ldexp(mc1, d1 - 2 * s_exp - top_pe) if mc1 != 0.0 else 0.0
        p0 = _scaled_ldexp(mc0, d0 - 3 * s_exp - top_pe) if mc0 != 0.0 else 0.0
        if not all(math.isfinite(c) for c in (p3, p2, p1, p0)):
            continue
        coeffs = np.array([p3, p2, p1, p0], dtype=np.float64)
        nz_pos = np.flatnonzero(coeffs != 0.0)
        if nz_pos.size < 2:
            continue
        sub_coeffs = coeffs[int(nz_pos[0]) :]
        if sub_coeffs.size < 2:
            continue
        lead_exp = math.frexp(abs(float(sub_coeffs[0])))[1]
        rest_max = float(np.max(np.abs(sub_coeffs[1:])))
        if rest_max > 0.0 and math.frexp(rest_max)[1] - lead_exp > 250:
            continue
        try:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                roots = np.roots(sub_coeffs)
        except (np.linalg.LinAlgError, FloatingPointError):
            continue
        for z in roots:
            if abs(float(z.imag)) > 1e-6 * max(1.0, abs(float(z.real))):
                continue
            t = float(z.real)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                for _ in range(8):
                    p_val = ((p3 * t + p2) * t + p1) * t + p0
                    dp_val = (3.0 * p3 * t + 2.0 * p2) * t + p1
                    if not (math.isfinite(p_val) and math.isfinite(dp_val)) or dp_val == 0.0:
                        break
                    dt = p_val / dp_val
                    t_next = t - dt
                    if not math.isfinite(t_next):
                        break
                    t = t_next
                    if abs(dt) <= 4.0 * _FLOAT64.eps * max(1.0, abs(t)):
                        break
            try:
                u = math.ldexp(t, s_exp) if s_exp else t
            except OverflowError:
                continue
            if _full_cubic_accept(u):
                raw_roots.append(u)
    return tuple(sorted(set(raw_roots)))


def interior_start_intercept(
    family: Distribution,
    link: Link,
    eta_unclipped: NDArray,
    weights: NDArray,
    intercept: float,
    level: float,
    *,
    y: NDArray | None = None,
    base_eta: NDArray | None = None,
    add_offset: NDArray | None = None,
    has_features: bool = False,
) -> float:
    """An intercept that puts a starting state inside the mean space and the link's domain.

    ``intercept`` unchanged when the family and link cannot leave their mean
    space or the link inverse's domain, or every positive-weight row starts
    inside both.  A binomial/log start outside its mean space (``eta < 0``,
    ``mean_space_violation``) is lowered until the largest positive-weight
    ``eta`` is ``level``, the intercept-only start's own ``log(mean) < 0``.
    Every log-binomial solver but the augmented-Lagrangian ones needs a start
    inside the parameter space, and with an intercept the simple one is
    ``(a, 0, ..., 0)`` with ``a < 0`` (Schwendinger, Gruen & Hornik 2021,
    Comput. Stat. 36, section 4.2); an offset moves that bound to
    ``a < -max(offset)``, which the default intercept, chosen before the
    offset, ignores.  A start outside ``link_domain_violation`` (inverse,
    inverse-squared, power, square-root, negative binomial, or identity on a
    positive or bounded family) is shifted to align the offending end with
    ``level`` (the link's intercept-only start ``g(mean)``), or centred inside
    ``bounded_eta_range`` when the domain is bounded on both ends and one-sided
    alignment would overshoot the far end.  A constant offset ``c`` then starts
    at ``intercept - c``, the no-offset start shifted with the optimum.  A
    start already inside is left alone, so a fit without an offset starts
    exactly as before.
    """
    eta = np.asarray(eta_unclipped, dtype=float)
    pair = pair_of(family, link)
    violates = pair.mean_space_violation
    both_outside = pair.predictor_violation
    if both_outside is None:
        return float(intercept)
    w_arr = np.asarray(weights, dtype=np.float64)
    pos_mask = w_arr > 0.0
    if not np.any(pos_mask):
        return float(intercept)
    carried = eta[pos_mask]
    use_base = base_eta is not None
    base_arr = np.asarray(base_eta, dtype=np.float64) if base_eta is not None else eta
    add_off_arr = np.asarray(add_offset, dtype=np.float64) if add_offset is not None else None
    base_carried = (
        (base_arr + add_off_arr)[pos_mask] if add_off_arr is not None else base_arr[pos_mask]
    )
    bounds = pair.bounded_eta_range
    y_arr = np.asarray(y, dtype=np.float64) if y is not None else None

    def _cand_eta(val: float) -> NDArray:
        if use_base:
            if add_off_arr is not None:
                return (val + base_arr) + add_off_arr
            return base_arr + val
        return eta + val

    def _cand_intercept(val: float) -> float:
        return float(val) if use_base else float(intercept) + float(val)

    def _start_usable_deviance(eta_cand: NDArray) -> tuple[bool, bool, bool, float]:
        if both_outside(eta_cand, weights):
            return False, True, True, math.inf
        with np.errstate(all="ignore"):
            w_eta = working_eta(family, link, eta_cand, weights)
            mu_c = working_mean(family, link, w_eta)
            mu_raw = np.asarray(link.inverse(w_eta), dtype=np.float64)
            dmu_c = np.asarray(link.deriv_inverse(w_eta), dtype=np.float64)
            var_c = np.asarray(family.variance(mu_c), dtype=np.float64)
            w_work = w_arr * (dmu_c * dmu_c) / var_c
            ok = (
                bool(np.all(np.isfinite(mu_c[pos_mask])))
                and bool(np.all(np.isfinite(dmu_c[pos_mask])))
                and bool(np.all(np.isfinite(var_c[pos_mask])))
                and bool(np.all(var_c[pos_mask] > 0.0))
                and bool(np.all(np.isfinite(w_work[pos_mask])))
                and bool(np.all(w_work[pos_mask] >= 0.0))
                and bool(np.any(w_work[pos_mask] > 0.0))
            )
            if not ok:
                return False, True, True, math.inf
            clipped = (
                not np.array_equal(w_eta[pos_mask], eta_cand[pos_mask])
                or not bool(np.all(np.isfinite(mu_raw[pos_mask])))
                or not np.array_equal(mu_raw[pos_mask], mu_c[pos_mask])
            )
            dead_deriv = not bool(np.all(w_work[pos_mask] > 0.0))
            if y_arr is None:
                return True, clipped, dead_deriv, 0.0
            dev_u = np.asarray(
                family.deviance_unit(y_arr[pos_mask], mu_c[pos_mask]), dtype=np.float64
            )
            terms = w_arr[pos_mask] * dev_u
            if not bool(np.all(np.isfinite(terms))):
                return False, clipped, dead_deriv, math.inf
            dev_val = _safe_nonneg_fsum(terms)
            return (
                math.isfinite(dev_val),
                clipped,
                dead_deriv,
                dev_val if math.isfinite(dev_val) else math.inf,
            )

    sat_cap = math.inf
    if y_arr is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            y_scale_terms = w_arr[pos_mask] * (1.0 + y_arr[pos_mask] * y_arr[pos_mask])
            y_scale = _safe_nonneg_fsum(y_scale_terms)
        if math.isfinite(y_scale) and y_scale > 0.0:
            sat_cap = 1e12 * y_scale

    def _bounded_midpoint_cands(cur_lo: float, cur_hi: float) -> list[float]:
        assert bounds is not None
        b_lo = float(bounds[0]) - cur_lo
        b_hi = float(bounds[1]) - cur_hi
        mid = 0.5 * b_lo + 0.5 * b_hi
        out = [mid]
        for direction in (np.inf, -np.inf):
            nb = mid
            for _ in range(2):
                nb = float(np.nextafter(nb, direction))
                if nb != mid and math.isfinite(nb) and nb not in out:
                    out.append(nb)
        return out

    def _gaussian_shift_invariant_start(cur_bottom: float, cur_top: float) -> float | None:
        """Pick a constant-offset shift-invariant, usable start for Gaussian domain-guarded links."""
        assert y_arr is not None
        w_pos = w_arr[pos_mask]
        y_pos = y_arr[pos_mask]
        w_sum = _safe_nonneg_fsum(w_pos)
        with np.errstate(over="ignore", invalid="ignore"):
            abs_terms = w_pos * np.abs(y_pos)
            abs_sum = _safe_nonneg_fsum(abs_terms)
        mean_abs_y = (
            abs_sum / w_sum
            if (math.isfinite(w_sum) and w_sum > 0.0 and math.isfinite(abs_sum) and abs_sum > 0.0)
            else 0.0
        )
        target = float(level)
        raw_lvl = float(level)
        target_ok = math.isfinite(target) and not both_outside(
            np.array([target], dtype=np.float64), np.ones(1, dtype=np.float64)
        )
        # Cancellation guard: if y_bar cancels near a non-interior mu=0 boundary
        # (whether one-sided or two-sided bounded), seed from mean(|y|) without
        # calling custom forward link(0.0) or probing invalid forward values on
        # restricted identity-like subclasses where eta=0 is strictly interior.
        zero_is_interior = False
        if not both_outside(np.zeros(1, dtype=np.float64), np.ones(1, dtype=np.float64)):
            with np.errstate(all="ignore"):
                z_deriv = float(link.deriv_inverse(np.zeros(1, dtype=np.float64))[0])
                z_mu = float(working_mean(family, link, np.zeros(1, dtype=np.float64))[0])
            zero_is_interior = math.isfinite(z_deriv) and z_deriv != 0.0 and math.isfinite(z_mu)
        crushed = False
        if mean_abs_y > 0.0 and not zero_is_interior:
            if not target_ok:
                crushed = (not math.isfinite(raw_lvl)) or bool(np.any(y_pos > 0.0))
                if bounds is not None and math.isfinite(raw_lvl) and raw_lvl >= float(bounds[1]):
                    y_bar_pos = float(np.average(y_pos, weights=w_pos))
                    crushed = (not math.isfinite(y_bar_pos)) or abs(y_bar_pos) < 0.05 * mean_abs_y
            else:
                with np.errstate(all="ignore"):
                    mu_lvl = float(
                        working_mean(
                            family,
                            link,
                            working_eta(
                                family,
                                link,
                                np.array([target], dtype=np.float64),
                                np.ones(1, dtype=np.float64),
                            ),
                        )[0]
                    )
                crushed = (not math.isfinite(mu_lvl)) or abs(mu_lvl) < 0.05 * mean_abs_y
        if crushed and mean_abs_y > 0.0:
            try:
                with np.errstate(all="ignore"):
                    cand_level = float(link.link(np.atleast_1d(mean_abs_y))[0])
            except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
                cand_level = math.nan
            if math.isfinite(cand_level):
                if not both_outside(
                    np.array([cand_level], dtype=np.float64), np.ones(1, dtype=np.float64)
                ):
                    with np.errstate(all="ignore"):
                        cand_deriv = float(link.deriv_inverse(np.atleast_1d(cand_level))[0])
                    if math.isfinite(cand_deriv) and cand_deriv != 0.0:
                        target = cand_level
                        target_ok = True
                elif bounds is not None:
                    raw_lvl = cand_level
                    target_ok = False
        if not target_ok and bounds is not None:
            with np.errstate(over="ignore"):
                span_g = float(bounds[1]) - float(bounds[0])
            if math.isfinite(raw_lvl) and math.isfinite(span_g) and span_g > 0.0:
                if raw_lvl >= float(bounds[1]):
                    margin = min(1e-3 * span_g, 0.01 * max(1.0, abs(float(bounds[1]))))
                    target = float(bounds[1]) - margin
                    target_ok = not both_outside(
                        np.array([target], dtype=np.float64), np.ones(1, dtype=np.float64)
                    )
                elif raw_lvl <= float(bounds[0]):
                    margin = min(1e-3 * span_g, 0.01 * max(1.0, abs(float(bounds[0]))))
                    target = float(bounds[0]) + margin
                    target_ok = not both_outside(
                        np.array([target], dtype=np.float64), np.ones(1, dtype=np.float64)
                    )
        if not target_ok:
            return None
        # No-offset fit already sitting at target stays bitwise unchanged.
        if (
            float(np.min(carried)) == target
            and float(np.max(carried)) == target
            and not both_outside(eta, weights)
        ):
            return float(intercept)
        wmed = _weighted_median_canonical(base_carried, w_pos)
        is_sqrt = _inverse_owner(link) is SqrtLink
        # Candidate anchors are strictly invariant to adding any constant c to offset
        # and to permuting rows.
        if bounds is not None and math.isfinite(raw_lvl) and raw_lvl >= float(bounds[1]):
            core_cands: list[float] = [target - cur_top, target - wmed, target - cur_bottom]
        else:
            core_cands = [target - cur_bottom, target - wmed, target - cur_top]
        if is_sqrt:
            core_cands.extend([-target - cur_bottom, -target - wmed, -target - cur_top])
        # Overflow / wide-offset / bounded-sliver wall probes from the interior outward.
        wall_cands: list[float] = []
        if bounds is None:
            lo_wall: float | None = None
            declared = declared_eta_domain(link)
            if declared is not None and math.isfinite(declared[0]):
                lo_wall = float(declared[0])
            if target > 0.0 and both_outside(
                np.array([0.0], dtype=np.float64), np.ones(1, dtype=np.float64)
            ):
                lo_wall = 0.0 if lo_wall is None else max(lo_wall, 0.0)
            if lo_wall is not None and target > lo_wall:
                gap_lo = target - lo_wall
                for frac in (0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12):
                    wall_cands.append((lo_wall + frac * gap_lo) - cur_bottom)
            if declared is not None and math.isfinite(declared[1]) and target < float(declared[1]):
                hi_wall = float(declared[1])
                gap_hi = hi_wall - target
                for frac in (0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12):
                    wall_cands.append((hi_wall - frac * gap_hi) - cur_top)
        else:
            wall_cands.extend(_bounded_midpoint_cands(cur_bottom, cur_top))
            gap_lo = target - float(bounds[0])
            gap_hi = float(bounds[1]) - target
            with np.errstate(over="ignore"):
                span_w = float(bounds[1]) - float(bounds[0])
            for frac in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12):
                if math.isfinite(gap_lo) and gap_lo > 0.0:
                    wall_cands.append((float(bounds[0]) + frac * gap_lo) - cur_bottom)
                if math.isfinite(gap_hi) and gap_hi > 0.0:
                    wall_cands.append((float(bounds[1]) - frac * gap_hi) - cur_top)
                if is_sqrt and math.isfinite(span_w) and span_w > 0.0:
                    wall_cands.append((float(bounds[0]) + frac * span_w) - cur_bottom)
                    wall_cands.append((float(bounds[1]) - frac * span_w) - cur_top)
        if is_sqrt:
            # Evaluate exact cubic minimizers alongside core and wall starts in one
            # scale-, permutation-, and shift-invariant pool: prefer active-derivative
            # unclipped starts (avoiding zero-derivative saddle points on feature fits),
            # and pick the lowest deviance using purely relative tie-breaking.
            rel_b = base_carried - wmed
            sqrt_cands = [u_rt - wmed for u_rt in _gaussian_sqrt_stationary_u(rel_b, y_pos, w_pos)]
            best_tier = 3
            best_sq_cand: float | None = None
            best_sq_dev = math.inf
            best_sq_u = -math.inf
            for cand_val in (*sqrt_cands, *core_cands, *wall_cands):
                if not math.isfinite(cand_val):
                    continue
                usable, clipped, dead_deriv, dev_val = _start_usable_deviance(_cand_eta(cand_val))
                if not usable:
                    continue
                if not clipped and dev_val <= sat_cap:
                    tier = 0 if (not has_features or not dead_deriv) else 1
                else:
                    tier = 2
                if tier > best_tier:
                    continue
                u_cand = cand_val + wmed
                rel_eps = 1e-12 * max(best_sq_dev, dev_val) if best_sq_cand is not None else 0.0
                if (
                    tier < best_tier
                    or best_sq_cand is None
                    or dev_val < best_sq_dev - rel_eps
                    or (abs(dev_val - best_sq_dev) <= rel_eps and u_cand > best_sq_u)
                ):
                    best_tier = tier
                    best_sq_cand = cand_val
                    best_sq_dev = dev_val
                    best_sq_u = u_cand
            if best_sq_cand is not None:
                return _cand_intercept(best_sq_cand)
            return None
        best_cand: float | None = None
        best_dev = math.inf
        best_unclipped: float | None = None
        best_unclipped_dev = math.inf
        primary_cand = core_cands[0]
        primary_usable = False
        primary_clipped = True
        primary_dev = math.inf
        for idx, cand_val in enumerate(core_cands):
            if not math.isfinite(cand_val):
                continue
            usable, clipped, _dead_deriv, dev_val = _start_usable_deviance(_cand_eta(cand_val))
            if not usable:
                continue
            if idx == 0:
                primary_usable = True
                primary_clipped = clipped
                primary_dev = dev_val
            if not clipped and (
                best_unclipped is None
                or dev_val < best_unclipped_dev - 1e-12 * max(best_unclipped_dev, dev_val)
            ):
                best_unclipped_dev = dev_val
                best_unclipped = cand_val
            if best_cand is None or dev_val < best_dev - 1e-12 * max(best_dev, dev_val):
                best_dev = dev_val
                best_cand = cand_val
        if primary_usable and not primary_clipped and primary_dev <= sat_cap:
            return _cand_intercept(primary_cand)
        if best_unclipped is not None and best_unclipped_dev <= sat_cap:
            return _cand_intercept(best_unclipped)
        for cand_val in wall_cands:
            if not math.isfinite(cand_val):
                continue
            usable, clipped, _dead_deriv, dev_val = _start_usable_deviance(_cand_eta(cand_val))
            if not usable:
                continue
            if not clipped and dev_val <= sat_cap:
                return _cand_intercept(cand_val)
            if best_cand is None or dev_val < best_dev:
                best_dev = dev_val
                best_cand = cand_val
        if best_cand is not None:
            return _cand_intercept(best_cand)
        return None

    bottom = float(np.min(base_carried))
    top = float(np.max(base_carried))
    gaussian_guarded = (
        isinstance(family, Gaussian)
        and y_arr is not None
        and pair.link_domain_violation is not None
    )
    if gaussian_guarded and math.isfinite(bottom) and math.isfinite(top):
        chosen = _gaussian_shift_invariant_start(bottom, top)
        if chosen is not None:
            return chosen
    if not both_outside(eta, weights):
        cur_usable, cur_clipped, _cur_dead, cur_dev = _start_usable_deviance(eta)
        # For a constant nonzero offset on a domain-guarded link (e.g. steep
        # PowerLink on Poisson/Gamma), align the starting predictor to ``level``
        # when that yields a strictly better unclipped interior state, matching
        # the no-offset fit instead of sitting at an extreme power of ``level + c``.
        if (
            pair.link_domain_violation is not None
            and use_base
            and math.isfinite(bottom)
            and bottom == top
            and bottom != 0.0
            and math.isfinite(float(level))
        ):
            const_cand = float(level) - bottom
            if math.isfinite(const_cand) and not both_outside(_cand_eta(const_cand), weights):
                c_usable, c_clipped, _c_dead, c_dev = _start_usable_deviance(_cand_eta(const_cand))
                if (
                    c_usable
                    and not c_clipped
                    and c_dev <= sat_cap
                    and (not cur_usable or cur_clipped or c_dev < cur_dev)
                ):
                    return _cand_intercept(const_cand)
        if cur_usable and not cur_clipped and cur_dev <= sat_cap:
            return float(intercept)
    if not (math.isfinite(bottom) and math.isfinite(top)):
        return float(intercept)
    if bounds is None and violates is not None and violates(eta, weights):
        cand_v = float(level) - top
        if math.isfinite(cand_v) and not both_outside(_cand_eta(cand_v), weights):
            return _cand_intercept(cand_v)
    target_level = float(level)
    raw_level = float(level)
    span_b = math.nan
    if bounds is not None:
        with np.errstate(over="ignore"):
            span_b = float(bounds[1]) - float(bounds[0])
    if not math.isfinite(target_level) or both_outside(np.array([target_level]), np.ones(1)):
        fallback_level: float | None = None
        if bounds is None and isinstance(family, Gaussian) and y_arr is not None:
            w_sum = float(np.sum(w_arr))
            with np.errstate(over="ignore", invalid="ignore"):
                y2_sum = float(np.sum(w_arr * y_arr * y_arr, dtype=np.float64))
            rms_y = (
                math.sqrt(y2_sum / w_sum)
                if (w_sum > 0.0 and np.isfinite(y2_sum) and y2_sum > 0.0)
                else 0.0
            )
            mu_init = rms_y if rms_y > 0.0 else 1e-10
            try:
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    cand_level = float(link.link(np.atleast_1d(mu_init))[0])
            except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
                cand_level = math.nan
            if math.isfinite(cand_level) and not both_outside(np.array([cand_level]), np.ones(1)):
                fallback_level = cand_level
        if fallback_level is not None:
            target_level = fallback_level
        elif bounds is not None:
            if (
                math.isfinite(raw_level)
                and math.isfinite(span_b)
                and span_b > 0.0
                and raw_level >= float(bounds[1])
            ):
                margin = min(1e-3 * span_b, 0.01 * max(1.0, abs(float(bounds[1]))))
                target_level = float(bounds[1]) - margin
            elif (
                math.isfinite(raw_level)
                and math.isfinite(span_b)
                and span_b > 0.0
                and raw_level <= float(bounds[0])
            ):
                margin = min(1e-3 * span_b, 0.01 * max(1.0, abs(float(bounds[0]))))
                target_level = float(bounds[0]) + margin
            else:
                target_level = 0.5 * float(bounds[0]) + 0.5 * float(bounds[1])
        else:
            target_level = interior_eta(link)
    if bounds is not None:
        # Two-sided bounded domain: align near target_level on the side it came
        # from, or centre symmetrically in (low, high) without losing narrow slivers.
        mid_cands = _bounded_midpoint_cands(bottom, top)
        if math.isfinite(raw_level) and raw_level >= float(bounds[1]):
            candidates = [target_level - top]
            if math.isfinite(span_b) and span_b > 0.0:
                candidates.append((float(bounds[1]) - 0.05 * span_b) - top)
            candidates.extend([*mid_cands, target_level - bottom])
        else:
            candidates = [target_level - bottom, *mid_cands, target_level - top]
    else:
        s_lo_shift = target_level - bottom
        s_hi_shift = target_level - top
        candidates = [
            s_lo_shift,
            float(np.nextafter(s_lo_shift, np.inf)),
            s_hi_shift,
            float(np.nextafter(s_hi_shift, -np.inf)),
        ]
        if _inverse_owner(link) is SqrtLink:
            # Disconnected domain (-limit, 0) U (0, limit): search widest open
            # shift gap inside outer bounds excluding zero-crossing shifts.
            s_lo, s_hi = -np.inf, np.inf
            domain = mean_domain(family)
            if domain.bounded_above:
                limit = 1.0 if domain.upper == 1.0 else math.sqrt(domain.upper)
                s_lo, s_hi = -limit - bottom, limit - top
            declared = declared_eta_domain(link)
            if declared is not None:
                s_lo = max(s_lo, declared[0] - bottom)
                s_hi = min(s_hi, declared[1] - top)
            if math.isfinite(s_lo) and math.isfinite(s_hi) and s_lo < s_hi:
                cuts = np.unique(-base_carried)
                cuts = cuts[(cuts > s_lo) & (cuts < s_hi)]
                edges = np.concatenate(([s_lo], cuts, [s_hi]))
                best = int(np.argmax(np.diff(edges)))
                candidates.append(0.5 * float(edges[best] + edges[best + 1]))
        try:
            with np.errstate(all="ignore"):
                mid = float(link.link(np.array([0.5]))[0])
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            mid = math.nan
        if math.isfinite(mid):
            candidates.append(mid - 0.5 * (bottom + top))
    first_feasible: float | None = None
    best_clipped_cand: float | None = None
    best_clipped_dev = math.inf
    for cand_val in candidates:
        if not math.isfinite(cand_val) or both_outside(_cand_eta(cand_val), weights):
            continue
        if first_feasible is None:
            first_feasible = cand_val
        usable, clipped, _dead_deriv, dev_val = _start_usable_deviance(_cand_eta(cand_val))
        if usable:
            if not clipped and dev_val <= sat_cap:
                return _cand_intercept(cand_val)
            if dev_val < best_clipped_dev:
                best_clipped_dev = dev_val
                best_clipped_cand = cand_val
    # Overflow / saturation escape for non-Gaussian steep links: probe wall-adjacent
    # shift-invariant starts when all core candidates overflow or saturate means.
    escape_cands: list[float] = []
    if bounds is None:
        lo_wall_g: float | None = None
        declared_g = declared_eta_domain(link)
        if declared_g is not None and math.isfinite(declared_g[0]):
            lo_wall_g = float(declared_g[0])
        if target_level > 0.0 and both_outside(
            np.array([0.0], dtype=np.float64), np.ones(1, dtype=np.float64)
        ):
            lo_wall_g = 0.0 if lo_wall_g is None else max(lo_wall_g, 0.0)
        if lo_wall_g is not None and target_level > lo_wall_g:
            gap_lo_g = target_level - lo_wall_g
            for frac in (0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12):
                escape_cands.append((lo_wall_g + frac * gap_lo_g) - bottom)
        if (
            declared_g is not None
            and math.isfinite(declared_g[1])
            and target_level < float(declared_g[1])
        ):
            hi_wall_g = float(declared_g[1])
            gap_hi_g = hi_wall_g - target_level
            for frac in (0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12):
                escape_cands.append((hi_wall_g - frac * gap_hi_g) - top)
    else:
        gap_lo_g = target_level - float(bounds[0])
        gap_hi_g = float(bounds[1]) - target_level
        for frac in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12):
            if math.isfinite(gap_lo_g) and gap_lo_g > 0.0:
                escape_cands.append((float(bounds[0]) + frac * gap_lo_g) - bottom)
            if math.isfinite(gap_hi_g) and gap_hi_g > 0.0:
                escape_cands.append((float(bounds[1]) - frac * gap_hi_g) - top)
    for cand_val in escape_cands:
        if not math.isfinite(cand_val) or both_outside(_cand_eta(cand_val), weights):
            continue
        if first_feasible is None:
            first_feasible = cand_val
        usable, clipped, _dead_deriv, dev_val = _start_usable_deviance(_cand_eta(cand_val))
        if usable:
            if not clipped and dev_val <= sat_cap:
                return _cand_intercept(cand_val)
            if dev_val < best_clipped_dev:
                best_clipped_dev = dev_val
                best_clipped_cand = cand_val
    if best_clipped_cand is not None:
        return _cand_intercept(best_clipped_cand)
    if first_feasible is not None:
        return _cand_intercept(first_feasible)
    return float(intercept)


def bounded_identity_range(family: Distribution, link: Link) -> tuple[float, float] | None:
    """The finite open ``eta`` interval ``(low, high)`` when the link and family domain is bounded on both ends, else ``None``.

    Covers ``IdentityLink`` and ``PowerLink(p > 0)`` (including ``PowerLink(1.0)``)
    on a family whose means are bounded (the binomial's ``(0, 1)``), through a
    subclass's own map when it shifts the identity. An intercept puts every row
    of an offset strictly inside exactly when the offset spans less than
    ``high - low``; a one-sided domain always has one.
    """
    return pair_of(family, link).bounded_eta_range


def _lower_binomial_clip_rows(link: Link, eta_unclipped: NDArray) -> NDArray | None:
    """Rows where a one-sided binomial link reaches ``clip_mu``'s lower ``1e-7`` cap, or ``None``.

    For ``InverseLink``, ``InverseSquaredLink``, ``PowerLink(p < 0)`` and
    ``NegativeBinomialLink``, ``mean_space_boundary`` covers only the finite
    ``mu -> 1`` end; ``mu -> 0`` lies at infinite ``eta`` and is still clipped
    by ``clip_mu`` at ``_BINOMIAL_CLIP_MU_EPS``.
    """
    owner = _inverse_owner(link)
    eps = _BINOMIAL_CLIP_MU_EPS
    if owner is LogLink:
        eta = np.asarray(eta_unclipped, dtype=np.float64)
        return ~(eta > math.log(eps))
    if owner is InverseLink:
        eta = np.asarray(eta_unclipped, dtype=np.float64)
        return ~(eta < min(1e12, 1.0 / eps))
    if owner is InverseSquaredLink:
        eta = np.asarray(eta_unclipped, dtype=np.float64)
        return ~(eta < min(1e12, 1.0 / (eps * eps)))
    if owner is PowerLink and isinstance(link, PowerLink) and float(link.power) < 0.0:
        p = float(link.power)
        eta = np.asarray(eta_unclipped, dtype=np.float64)
        limit = 1e12 if p * math.log(eps) > 709.0 else min(1e12, float(eps**p))
        return ~(eta < limit)
    if owner is NegativeBinomialLink and isinstance(link, NegativeBinomialLink):
        eta = np.asarray(eta_unclipped, dtype=np.float64)
        low = max(-30.0, -math.log1p(float(link.theta) / eps))
        return ~(eta > low)
    if owner not in SHIPPED_LINKS:
        arr = np.array(eta_unclipped, dtype=np.float64, copy=True)
        declared = outside_eta_domain(link)
        safe = np.where(declared(arr), interior_eta(link), arr) if declared is not None else arr
        with np.errstate(all="ignore"):
            mean = np.asarray(link.inverse(safe), dtype=np.float64)
        lower_floor = 1e-15 if isinstance(link, LogLink) else eps
        return ~(mean > lower_floor)
    return None


def _log_one_minus_exp(log_p: NDArray) -> NDArray:
    """``log(1 - exp(log_p))`` for ``log_p < 0``, accurate across both tails (Maechler 2012)."""
    return np.where(
        log_p > -math.log(2.0),
        np.log(-np.expm1(log_p)),
        np.log1p(-np.exp(log_p)),
    )


def _unclipped_binomial_deviance_rows(
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
) -> NDArray | None:
    """Per-row unclipped Bernoulli deviance on positive-weight rows, or ``None`` if non-finite."""
    carried = np.asarray(weights, dtype=np.float64) > 0.0
    if not np.any(carried):
        return np.zeros(0, dtype=np.float64)
    e = np.asarray(eta_unclipped, dtype=np.float64)[carried]
    y_c = np.asarray(y, dtype=np.float64)[carried]
    w_c = np.asarray(weights, dtype=np.float64)[carried]
    owner = _inverse_owner(link)
    with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
        if owner is InverseLink:
            log_mu = -np.where(e < 2.0, np.log1p(e - 1.0), np.log(e))
            log_comp = np.where(e >= 2.0, np.log1p(-1.0 / e), np.log((e - 1.0) / e))
        elif owner is InverseSquaredLink:
            log_e = np.where(e < 2.0, np.log1p(e - 1.0), np.log(e))
            log_mu = -0.5 * log_e
            log_comp = _log_one_minus_exp(log_mu)
        elif owner is SqrtLink:
            ae = np.abs(e)
            log_mu = 2.0 * np.log(ae)
            log_comp = np.where(ae > 0.5, np.log((1.0 - ae) * (1.0 + ae)), np.log1p(-(ae * ae)))
        elif owner is PowerLink and isinstance(link, PowerLink) and float(link.power) != 1.0:
            p = float(link.power)
            log_e = np.where((e > 0.5) & (e < 2.0), np.log1p(e - 1.0), np.log(e))
            log_mu = log_e / p
            log_comp = _log_one_minus_exp(log_mu)
        elif owner is NegativeBinomialLink and isinstance(link, NegativeBinomialLink):
            theta = float(link.theta)
            log_q = np.log(-np.expm1(e))
            log_mu = math.log(theta) + e - log_q
            log_comp = _log_one_minus_exp(e + math.log1p(theta)) - log_q
        elif owner is IdentityLink or (
            owner is PowerLink and isinstance(link, PowerLink) and float(link.power) == 1.0
        ):
            log_mu = np.log(e)
            log_comp = np.where(e <= 0.5, np.log1p(-e), np.log(1.0 - e))
        else:
            mu = np.asarray(link.inverse(np.array(e, dtype=np.float64)), dtype=np.float64)
            log_mu = np.log(mu)
            log_comp = np.where(mu <= 0.5, np.log1p(-mu), np.log(1.0 - mu))
        event = y_c > 0.0
        non_event = y_c < 1.0
        term = np.zeros_like(y_c)
        if np.any(event):
            term[event] += y_c[event] * log_mu[event]
        if np.any(non_event):
            term[non_event] += (1.0 - y_c[non_event]) * log_comp[non_event]
        rows = -2.0 * w_c * term
    if not bool(np.all(np.isfinite(rows))):
        return None
    return rows


def unclipped_binomial_deviance_delta(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    candidate_eta: NDArray,
    base_eta: NDArray,
) -> float | None:
    """Exact unclipped binomial deviance difference when a trial or base enters ``clip_mu``'s cap.

    Returns ``None`` when the pair has no ``mean_space_boundary``, when neither
    state holds a positive-weight row in ``mean_space_boundary`` or a one-sided
    link's lower ``1e-7`` clip band (ordinary interior steps incur no extra
    work), or when either state leaves the open domain (``predictor_violation``).
    Otherwise scores both states on the true unclipped Bernoulli deviance so
    ``clip_mu``'s ``1e-7`` cap never masks an overshoot against an outcome
    during line search.
    """
    if not isinstance(family, Binomial):
        return None
    pair = pair_of(family, link)
    boundary = pair.mean_space_boundary
    if boundary is None:
        return None
    carried = np.asarray(weights, dtype=np.float64) > 0.0
    lower_cand = _lower_binomial_clip_rows(link, candidate_eta)
    lower_base = _lower_binomial_clip_rows(link, base_eta)
    if not (
        bool(np.any(boundary(candidate_eta) & carried))
        or bool(np.any(boundary(base_eta) & carried))
        or (lower_cand is not None and bool(np.any(lower_cand & carried)))
        or (lower_base is not None and bool(np.any(lower_base & carried)))
    ):
        return None
    violates = pair.predictor_violation
    if violates is not None and (violates(candidate_eta, weights) or violates(base_eta, weights)):
        return None
    if pair.mean_space_violation is not None:
        cand_rows = -2.0 * mean_space_log_likelihood_rows(y, weights, candidate_eta)
        base_rows = -2.0 * mean_space_log_likelihood_rows(y, weights, base_eta)
        if not (bool(np.all(np.isfinite(cand_rows))) and bool(np.all(np.isfinite(base_rows)))):
            return math.inf
        return math.fsum(cand_rows - base_rows)
    cand_rows = _unclipped_binomial_deviance_rows(link, y, weights, candidate_eta)
    base_rows = _unclipped_binomial_deviance_rows(link, y, weights, base_eta)
    if cand_rows is None or base_rows is None:
        return math.inf
    return math.fsum(cand_rows - base_rows)


def _near_domain_edge(
    family: Distribution,
    link: Link,
    eta_unclipped: NDArray,
    weights: NDArray,
    intercept: float,
    centred_intercept: float | None,
) -> bool:
    """Whether a positive-weight row sits close enough to a domain edge for uncentring to cross it."""
    pair = pair_of(family, link)
    carried = np.asarray(weights, dtype=np.float64) > 0.0
    if not np.any(carried):
        return False
    boundary = pair.mean_space_boundary
    if boundary is not None and bool(np.any(boundary(eta_unclipped) & carried)):
        return True
    eta_c = np.asarray(eta_unclipped, dtype=np.float64)[carried]
    scale = max(
        1.0,
        abs(float(intercept)),
        abs(float(centred_intercept)) if centred_intercept is not None else 0.0,
        float(np.max(np.abs(eta_c), initial=0.0)),
    )
    margin = 1e-8 * scale
    if pair.mean_space_violation is not None and bool(np.any(eta_c >= -margin)):
        return True
    interval = pair._link_domain_interval
    if interval is not None:
        lo, hi = interval
        if math.isfinite(lo) and bool(np.any(eta_c <= lo + margin)):
            return True
        if math.isfinite(hi) and bool(np.any(eta_c >= hi - margin)):
            return True
        return False
    return True


def published_representability_rows(
    link: Link,
    dm: DesignMatrix,
    offset: NDArray | None,
    weights: NDArray,
    beta: NDArray,
    intercept: float,
    *,
    eta_unclipped: NDArray | None = None,
    centred_intercept: float | None = None,
    factor: float = 1.0,
) -> NDArray:
    """Positive-weight rows whose published predictor sits within ``factor * 16 u * scale`` of a finite ``declared_eta_domain`` wall."""
    declared = declared_eta_domain(link)
    carried = np.asarray(weights, dtype=np.float64) > 0.0
    hit = np.zeros(carried.shape, dtype=bool)
    if declared is None or not np.any(carried):
        return hit
    lo, hi = declared
    if not (math.isfinite(lo) or math.isfinite(hi)):
        return hit
    has_linear = bool(dm.p and np.any(beta))
    if centred_intercept is not None and eta_unclipped is not None:
        published = np.asarray(eta_unclipped, dtype=np.float64)
        off = np.zeros_like(published) if offset is None else offset
        centered_linear = published - float(centred_intercept) - off
        t1 = (
            np.abs(centered_linear[carried])
            if has_linear
            else np.zeros(int(np.count_nonzero(carried)), dtype=np.float64)
        )
        t2 = abs(float(centred_intercept))
        t3 = np.abs(off[carried])
    else:
        linear = dm.matvec(beta) if has_linear else np.zeros(carried.shape, dtype=np.float64)
        off = np.zeros_like(linear) if offset is None else offset
        published = linear + float(intercept) + off
        t1 = np.abs(linear[carried])
        t2 = abs(float(intercept))
        t3 = np.abs(off[carried])
    if has_linear:
        scale = t1 + t2 + t3
    else:
        n_terms = int(t2 > 0.0) + (t3 > 0.0).astype(np.int8)
        scale = np.where(n_terms > 1, t2 + t3, 0.0)
    pub_c = published[carried]
    pad = (float(factor) * 16.0 * (2.0**-53)) * scale
    bad_c = np.zeros(pub_c.shape, dtype=bool)
    if math.isfinite(lo):
        bad_c |= ~(pub_c > lo + pad)
    if math.isfinite(hi):
        bad_c |= ~(pub_c < hi - pad)
    hit[carried] = bad_c
    return hit


def boundary_disclosure_detail(
    family: Distribution,
    link: Link,
    eta_unclipped: NDArray,
    eta: NDArray,
    weights: NDArray,
    *,
    representability: bool = False,
) -> str | None:
    """Human-readable boundary detail when a non-1e-7 clip or representability guard stopped the fit."""
    carried = np.asarray(weights, dtype=np.float64) > 0.0
    if np.any(carried):
        raw_all = np.asarray(eta_unclipped, dtype=np.float64)
        clipped_all = np.asarray(eta, dtype=np.float64)
        eta_clipped_all = carried & (raw_all != clipped_all)
        boundary = pair_of(family, link).mean_space_boundary
        active = (
            (carried & boundary(raw_all)) | eta_clipped_all if boundary is not None else carried
        )
        if np.any(active):
            raw = raw_all[active]
            clipped = clipped_all[active]
            eta_clipped = raw != clipped
            if not isinstance(family, Binomial):
                if bool(np.any(eta_clipped)):
                    edge_eta = clipped[eta_clipped]
                    with np.errstate(all="ignore"):
                        edge_mu = np.asarray(link.inverse(edge_eta), dtype=np.float64)
                    lo_mu = float(np.nanmin(edge_mu))
                    hi_mu = float(np.nanmax(edge_mu))
                    mu_desc = (
                        f"{lo_mu:.5g}"
                        if math.isclose(lo_mu, hi_mu, rel_tol=1e-9, abs_tol=1e-15)
                        else f"[{lo_mu:.5g}, {hi_mu:.5g}]"
                    )
                    return (
                        f"the {type(link).__name__} predictor clipping boundary "
                        f"(clipped mean {mu_desc})"
                    )
                if not representability:
                    return f"the {type(link).__name__} predictor clipping boundary"
            elif bool(np.any(eta_clipped)):
                edge_eta = clipped[eta_clipped]
                with np.errstate(all="ignore"):
                    edge_mu = np.asarray(link.inverse(edge_eta), dtype=np.float64)
                band = working_mean_band(family, link)
                lo_eps = band[0] if band is not None else _BINOMIAL_CLIP_MU_EPS
                hi_cap = band[1] if band is not None else 1.0 - _BINOMIAL_CLIP_MU_EPS
                interior_clip = (edge_mu > lo_eps) & (edge_mu < hi_cap)
                if bool(np.any(interior_clip)):
                    lo_mu = float(np.nanmin(edge_mu[interior_clip]))
                    hi_mu = float(np.nanmax(edge_mu[interior_clip]))
                    mu_desc = (
                        f"{lo_mu:.5g}"
                        if math.isclose(lo_mu, hi_mu, rel_tol=1e-9, abs_tol=1e-15)
                        else f"[{lo_mu:.5g}, {hi_mu:.5g}]"
                    )
                    return (
                        f"the {type(link).__name__} predictor clipping boundary "
                        f"(clipped mean {mu_desc})"
                    )
    if representability:
        return (
            f"the floating-point representability boundary of the {type(link).__name__} domain, "
            "where prediction rounding prevents stepping closer to the open-domain wall"
        )
    if isinstance(family, Binomial):
        band = working_mean_band(family, link)
        if band is not None and band[0] != _BINOMIAL_CLIP_MU_EPS:
            return f"the solver's working band [{band[0]:g}, 1 - {1.0 - band[1]:g}]"
    return None


def published_predictor_violates(
    outside: Callable[[NDArray, NDArray], bool],
    family: Distribution,
    link: Link,
    dm: DesignMatrix,
    offset: NDArray,
    weights: NDArray,
    candidate: _IRLSState,
) -> bool:
    """Check ``outside`` on the exact uncentred prediction representation near a domain edge.

    Also refuses trials whose published predictor lands within ``16 u * scale``
    of a finite ``declared_eta_domain`` endpoint so prediction summation order
    or hardware FMA (e.g. ARM64) cannot round a retained iterate onto or past
    the open-domain wall and return ``NaN`` on training rows.
    """
    if not _near_domain_edge(
        family,
        link,
        candidate.eta_unclipped,
        weights,
        candidate.intercept,
        candidate.centred_intercept,
    ):
        return False
    if candidate.centred_intercept is None:
        linear = dm.matvec(candidate.beta)
        published = linear + candidate.intercept + offset
        if outside(published, weights):
            return True
    return bool(
        np.any(
            published_representability_rows(
                link,
                dm,
                offset,
                weights,
                candidate.beta,
                candidate.intercept,
                eta_unclipped=candidate.eta_unclipped,
                centred_intercept=candidate.centred_intercept,
            )
        )
    )


# Dense entries one block of the phase-one program's rows may take while it is
# formed, before it is stored sparse.
_PHASE_ONE_BLOCK_ENTRIES = 1 << 20


def _sparse_design_rows(dm: DesignMatrix, rows: NDArray):
    """The design's ``rows`` as CSR, formed in blocks of at most ``_PHASE_ONE_BLOCK_ENTRIES`` dense entries.

    A one-hot block is built from its codes (``_sparse_row_block``), so the
    result holds the rows' nonzeros and no more than one block dense.
    """
    import scipy.sparse

    from superglm.solvers.centered_system import _sparse_row_block

    def block(part: NDArray):
        return scipy.sparse.hstack([_sparse_row_block(gm, part) for gm in dm.group_matrices])

    step = max(1, _PHASE_ONE_BLOCK_ENTRIES // dm.p)
    return scipy.sparse.vstack(
        [block(part) for part in np.split(rows, np.arange(step, rows.size, step))], format="csr"
    )


def _phase_one_interval(
    dm: DesignMatrix,
    offset: NDArray,
    carried: NDArray,
    start: NDArray,
    outside: Callable[[NDArray], NDArray],
    low: float,
    high: float,
    *,
    has_intercept: bool = True,
) -> tuple[NDArray, float] | None:
    """Phase-one LP placing ``X beta + a + offset`` strictly inside ``(low, high)``."""
    import scipy.sparse
    from scipy.optimize import linprog

    has_lo = math.isfinite(low)
    has_hi = math.isfinite(high)
    if not (has_lo or has_hi) or (has_lo and has_hi and not low < high):
        return None
    n_vars = dm.p + (2 if has_intercept else 1)
    width = dm.p + 2
    order = carried[np.argsort(start, kind="stable")]
    working = np.union1d(order[:width], order[-width:])
    cost = np.zeros(n_vars)
    cost[-1] = -1.0
    max_slack = 0.5 * (high - low) if (has_lo and has_hi) else 1.0
    box = [(None, None)] * (n_vars - 1) + [(None, max_slack)]
    while True:
        rows = _sparse_design_rows(dm, working)
        ones = scipy.sparse.csr_array(np.ones((working.size, 1)))
        shift = np.zeros(dm.p, dtype=np.float64)
        if has_intercept:
            floor = rows.min(axis=0).toarray().ravel()
            ceiling = rows.max(axis=0).toarray().ravel()
            shift = np.where(floor > 0.0, floor, np.where(ceiling < 0.0, ceiling, 0.0))
            if np.any(shift):
                rows = rows - ones @ scipy.sparse.csr_array(shift[None, :])
        scale = abs(rows).max(axis=0).toarray().ravel()
        scale[scale == 0.0] = 1.0
        scaled_rows = rows @ scipy.sparse.diags_array(1.0 / scale)
        block = scipy.sparse.hstack([scaled_rows, ones]) if has_intercept else scaled_rows
        a_parts = []
        b_parts = []
        if has_hi:
            a_parts.append(scipy.sparse.hstack([block, ones]))
            b_parts.append(high - offset[working])
        if has_lo:
            a_parts.append(scipy.sparse.hstack([-block, ones]))
            b_parts.append(offset[working] - low)
        program = linprog(
            cost,
            A_ub=scipy.sparse.vstack(a_parts, format="csr"),
            b_ub=np.concatenate(b_parts),
            bounds=box,
            method="highs",
        )
        if program.status != 0 or not program.x[-1] > 0.0:
            return None
        beta = np.array(program.x[: dm.p], dtype=np.float64) / scale
        intercept = float(program.x[dm.p]) - float(shift @ beta) if has_intercept else 0.0
        slack = float(program.x[-1])
        eta = (dm.matvec(beta) + intercept + offset)[carried]
        if has_lo and has_hi:
            shortfall = np.maximum(low - eta, eta - high) + 0.5 * slack
        elif has_lo:
            shortfall = (low - eta) + 0.5 * slack
        else:
            shortfall = (eta - high) + 0.5 * slack
        past = np.flatnonzero(shortfall > 0.0)
        added = np.setdiff1d(carried[past[np.argsort(shortfall[past])[-width:]]], working)
        if not added.size:
            return None if np.any(outside(eta)) else (beta, intercept)
        working = np.union1d(working, added)


def phase_one_domain_start(
    dm: DesignMatrix,
    offset: NDArray,
    outside: Callable[[NDArray], NDArray],
    low: float,
    high: float,
    *,
    has_intercept: bool = True,
) -> tuple[NDArray, float] | None:
    """Find ``(beta, intercept)`` placing every row of ``X beta + intercept + offset`` inside ``(low, high)``."""
    if not dm.p or not dm.n:
        return None
    carried = np.arange(dm.n, dtype=np.intp)
    return _phase_one_interval(
        dm, offset, carried, offset, outside, low, high, has_intercept=has_intercept
    )


def _predictor_outside_rows(pair) -> Callable[[NDArray], NDArray] | None:
    """Combined per-row predictor violation covering both mean-space and link domains."""
    link_rows = pair.link_domain_rows
    if pair.mean_space_violation is None:
        return link_rows
    if link_rows is None:
        return lambda eta: ~(np.asarray(eta, dtype=np.float64) < 0.0)
    return lambda eta: ~(np.asarray(eta, dtype=np.float64) < 0.0) | link_rows(eta)


def interior_start(
    dm: DesignMatrix,
    offset: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    beta: NDArray,
    intercept: float,
) -> tuple[NDArray, float] | None:
    """Coefficients and an intercept that put every positive-weight row inside a bounded link domain.

    Covers bounded single-interval domains (identity and positive power links on
    bounded families, plus declared ``eta_domain`` intersected with mean-space
    domains) and the disconnected ``(-limit, 0) U (0, limit)`` branches of
    ``SqrtLink`` on a bounded family (including mixed-sign feasible starts).
    Returns ``None`` when the start is already inside or no interior start exists.
    """
    pair = pair_of(family, link)
    bounds = pair.bounded_eta_range
    outside = _predictor_outside_rows(pair)
    if not dm.p or outside is None:
        return None
    intervals: list[tuple[float, float]] = []
    sqrt_outer: tuple[float, float] | None = None
    if bounds is not None:
        intervals.append(bounds)
    elif _inverse_owner(link) is SqrtLink:
        domain = mean_domain(family)
        if domain.bounded_above:
            limit = 1.0 if domain.upper == 1.0 else math.sqrt(domain.upper)
            declared = declared_eta_domain(link)
            for branch in ((0.0, limit), (-limit, 0.0)):
                clipped = _intersect_intervals(branch, declared)
                if clipped is not None and clipped[0] < clipped[1]:
                    intervals.append(clipped)
            outer = _intersect_intervals((-limit, limit), declared)
            if (
                outer is not None
                and math.isfinite(outer[0])
                and math.isfinite(outer[1])
                and outer[0] < outer[1]
            ):
                sqrt_outer = outer
    if not intervals and sqrt_outer is None:
        return None
    carried = np.flatnonzero(weights > 0.0)
    if not carried.size:
        return None
    start = ((dm.matvec(beta) if np.any(beta) else 0.0) + intercept + offset)[carried]
    if not np.any(outside(start)):
        return None
    for low, high in intervals:
        found = _phase_one_interval(dm, offset, carried, start, outside, low, high)
        if found is not None:
            return found
    if sqrt_outer is not None:
        outer_low, outer_high = sqrt_outer
        outer_outside = _open_interval_outside(outer_low, outer_high)
        found = _phase_one_interval(
            dm, offset, carried, start, outer_outside, outer_low, outer_high
        )
        if found is not None:
            beta_cand, intercept_cand = found
            eta_cand = (
                (dm.matvec(beta_cand) if np.any(beta_cand) else 0.0) + intercept_cand + offset
            )[carried]
            if not np.any(outside(eta_cand)):
                return beta_cand, intercept_cand
            s_lo = outer_low - float(np.min(eta_cand))
            s_hi = outer_high - float(np.max(eta_cand))
            if math.isfinite(s_lo) and math.isfinite(s_hi) and s_lo < s_hi:
                cuts = np.unique(-eta_cand)
                cuts = cuts[(cuts > s_lo) & (cuts < s_hi)]
                edges = np.concatenate(([s_lo], cuts, [s_hi]))
                best = int(np.argmax(np.diff(edges)))
                shift = 0.5 * float(edges[best] + edges[best + 1])
                if math.isfinite(shift) and not np.any(outside(eta_cand + shift)):
                    return beta_cand, intercept_cand + shift
    return None


StateInvalid = Callable[[_IRLSState], bool]
MeritDelta = Callable[[_IRLSState, _IRLSState], float]
MeritRoundoff = Callable[[_IRLSState, _IRLSState], float]


def _stable_penalized_deviance_delta(
    candidate: _IRLSState,
    committed: _IRLSState,
    penalty_matvec: Callable[[NDArray], NDArray] | NDArray | None = None,
    nonsmooth_penalty: Callable[[NDArray], float] | None = None,
    deviance_delta: float | None = None,
) -> float:
    """Compare penalized deviances without subtracting two large quadratics.

    In an ill-conditioned smooth basis, the two penalty quadratics can each be
    accurately evaluated while their tiny difference loses enough digits to
    reverse the sign of an otherwise safe terminal step.  The polarization
    identity evaluates that difference directly from the coefficient update.

    ``penalty_matvec`` supplies the quadratic penalty ``S`` (a matrix or a
    matvec); pass ``None`` when the fit carries no quadratic penalty. **It
    must apply a symmetric operator.** The polarization identity used here
    evaluates ``(b1 - b0)' S (b1 + b0)``, which equals the difference of the
    two merit quadratics ``b' S b`` only when ``S = S'``; for an asymmetric
    ``S`` the antisymmetric part cancels out of ``b' S b`` but not out of the
    polarized form, so the merit and its delta would disagree. Every in-tree
    penalty is symmetric by construction; the constraint is stated because
    ``S_override`` accepts an arbitrary ``(p, p)`` array on a shape check
    alone.
    ``nonsmooth_penalty`` supplies any non-quadratic penalty term as a
    function of ``beta``, already scaled to match the caller's merit
    convention; its two evaluations enter the same ``math.fsum``.
    ``deviance_delta``, when given, replaces the two states' deviances with
    an already-formed difference of the data term.
    """
    terms = (
        [float(candidate.deviance), -float(committed.deviance)]
        if deviance_delta is None
        else [float(deviance_delta)]
    )

    if penalty_matvec is not None:
        delta_beta = candidate.beta - committed.beta
        summed_beta = candidate.beta + committed.beta
        penalty_direction = (
            penalty_matvec(summed_beta)
            if callable(penalty_matvec)
            else np.asarray(penalty_matvec, dtype=np.float64) @ summed_beta
        )
        terms.append(
            math.fsum(
                float(delta_value * direction_value)
                for delta_value, direction_value in zip(
                    delta_beta,
                    penalty_direction,
                    strict=True,
                )
            )
        )

    if nonsmooth_penalty is not None:
        terms.append(float(nonsmooth_penalty(candidate.beta)))
        terms.append(-float(nonsmooth_penalty(committed.beta)))

    return math.fsum(terms)


def _state_is_finite(state: _IRLSState) -> bool:
    return bool(
        np.isfinite(state.intercept)
        and np.all(np.isfinite(state.beta))
        and np.all(np.isfinite(state.eta_unclipped))
        and np.all(np.isfinite(state.eta))
        and np.all(np.isfinite(state.mu))
        and np.isfinite(state.deviance)
        and (state.penalized_deviance is None or np.isfinite(state.penalized_deviance))
    )


def _state_merit(state: _IRLSState) -> float:
    """Return the fitted objective used to judge an IRLS trial."""
    if state.penalized_deviance is not None:
        return float(state.penalized_deviance)
    return float(state.deviance)


# Share of the typical deviance scale (_irls_objective_scale) added to the stopping
# denominator so noiseless fits (zero deviance) still have a unit-consistent reference.
_TYPICAL_SHARE = 1e-3
_ROWS_AT_ONCE = 1 << 16


def _irls_objective_scale(*, y: NDArray, weights: NDArray, family: Distribution) -> float:
    """Return the typical deviance scale in objective units, ``sum(w) m^2 / V(ybar)``.

    ``m`` is the weighted mean response (distance to the nearer mean-space bound when bounded
    above, or weighted mean absolute deviation when unbounded below), so a relative shift ``r``
    in every mean changes deviance by about ``r^2`` times this scale; falls back to ``sum(w)``.
    """
    domain = mean_domain(family)
    with np.errstate(all="ignore"):
        total = float(np.sum(weights))
        mean = float(np.sum(weights * y)) / total
        size = min(mean, domain.upper - mean)
        if not domain.positive:
            size = float(np.sum(weights * np.abs(y - mean))) / total
        scale = total * float(size * size / family.variance(np.array([mean]))[0])
    scale = scale if 0.0 < scale < np.inf else total
    return max(scale, np.finfo(np.float64).tiny) if np.isfinite(scale) else 1.0


def _largest_mean_step(
    y: NDArray,
    weights: NDArray,
    lower: float,
    upper: float,
    typical: float,
    new: NDArray,
    old: NDArray,
) -> float:
    """Return the largest positive-weight row's ``|new - old| / max(|new|, typical)``.

    Rows with ``y`` at ``lower`` or ``upper`` whose fitted mean is still moving toward ``y`` are
    skipped because a separated boundary group never settles.
    """
    largest = 0.0
    for start in range(0, y.size, _ROWS_AT_ONCE):
        rows = slice(start, start + _ROWS_AT_ONCE)
        response, mean = y[rows], new[rows]
        step = mean - old[rows]
        settling = (response == lower) | (response == upper)
        settling &= step * (response - mean) > 0.0
        step = np.abs(step) / np.maximum(np.abs(mean), typical)
        counted = (weights[rows] > 0.0) & ~settling
        largest = max(largest, float(np.max(step, where=counted, initial=0.0)))
    return largest


def _irls_means_settled(
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    means: tuple[NDArray, NDArray, NDArray | None],
    tol: float,
) -> bool:
    """Return whether every fitted mean has less than ``sqrt(tol)`` of its scale left to move.

    ``means`` holds the latest state and the two before it (``None`` after one iteration).
    With contraction ratio ``theta``, the remaining move is estimated as
    ``step * theta / (1 - theta)`` (Hairer & Wanner 1996, *Solving Ordinary Differential Equations II*).
    """
    new, old, older = means
    typical = float(np.sum(weights * np.abs(y)) / np.sum(weights))
    domain = mean_domain(family)
    rows = (y, weights, 0.0 if domain.positive else -np.inf, domain.upper, typical)
    step = _largest_mean_step(*rows, new, old)
    if step <= tol:
        return True
    before = 2.0 * step if older is None else _largest_mean_step(*rows, old, older)
    return before > step and step * step <= math.sqrt(tol) * (before - step)


def _irls_objective_relative_change(
    *,
    objective: float,
    previous: float,
    objective_scale: float,
) -> float:
    """Return the relative objective change, invariant to weight and response units."""
    # A fixed +1 denominator lacks objective units and stops small-weight or small-mean fits
    # early; scale by a fraction of the typical objective size (Dennis & Schnabel 1983).
    objective_scale = _TYPICAL_SHARE * objective_scale
    reference = max(abs(objective), abs(previous), objective_scale)
    if reference == 0.0:
        return 0.0
    change = abs(objective - previous)
    change = (
        change / reference
        if np.isfinite(change)
        else abs(objective / reference - previous / reference)
    )
    scale = abs(previous) / reference + objective_scale / reference
    if scale == 0.0:
        return 0.0 if change == 0.0 else float("inf")
    return change / scale


def _poisson_sqrt_halving_budget(
    *,
    committed: _IRLSState,
    proposal: _IRLSState,
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    default: int,
) -> int:
    """Scale a binary backtracking budget for an exact Poisson/sqrt step.

    For a proposal direction ``d_eta``, let

        R = max_i |d_eta_i| / sqrt(y_i)

    over positive-weight, positive-response rows.  ``R`` is dimensionless and
    invariant when the response is rescaled by ``c`` and eta by ``sqrt(c)``.
    Adding ``ceil(log2(R))`` to the ordinary budget gives the search the same
    number of halvings *after* the proposal displacement reaches its natural
    response scale.  This changes only how far backtracking may look; it does
    not alter the Fisher direction, score, or fitted objective.
    """
    if default < 1:
        raise ValueError("default halving budget must be at least 1")
    if not pair_of(family, link).reaches_zero_mean:
        return default

    y_values = np.asarray(y, dtype=np.float64)
    weight_values = np.asarray(weights, dtype=np.float64)
    active = (weight_values > 0.0) & (y_values > 0.0)
    if not np.any(active):
        return default

    eta_step = np.abs(proposal.eta_unclipped[active] - committed.eta_unclipped[active])
    moving = eta_step > 0.0
    if not np.any(moving):
        return default

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log2_ratio = np.log2(eta_step[moving]) - 0.5 * np.log2(y_values[active][moving])
    # A non-finite endpoint direction cannot be recovered by multiplying it by
    # a positive alpha: IEEE ``alpha * inf`` remains infinite.  Retain the
    # ordinary bounded rejection path instead of attempting 1074 futile trials.
    if np.any(np.isposinf(log2_ratio)):
        return default
    finite = log2_ratio[np.isfinite(log2_ratio)]
    if finite.size == 0:
        return default

    extra_depth = max(0, int(np.ceil(float(np.max(finite)))))
    return min(default + extra_depth, _MAX_FLOAT64_HALVING_DEPTH)


def _irls_trial_is_unsafe(
    candidate: _IRLSState,
    committed: _IRLSState,
    invalid_state: StateInvalid | None = None,
    merit_delta: MeritDelta | None = None,
    merit_scale: float = 1.0,
    merit_roundoff: MeritRoundoff | None = None,
) -> bool:
    """Reject invalid states or a material increase in the fitted objective."""
    if not _state_is_finite(candidate):
        return True
    if invalid_state is not None and invalid_state(candidate):
        return True
    if (candidate.penalized_deviance is None) != (committed.penalized_deviance is None):
        return True

    candidate_merit = _state_merit(candidate)
    committed_merit = _state_merit(committed)
    if not np.isfinite(committed_merit):
        return False
    if merit_roundoff is not None:
        roundoff = float(merit_roundoff(candidate, committed))
        if not np.isfinite(roundoff) or roundoff < 0.0:
            return True
    else:
        roundoff = (
            64.0
            * np.finfo(float).eps
            * max(merit_scale, abs(candidate_merit), abs(committed_merit))
        )
    if merit_delta is not None:
        delta = float(merit_delta(candidate, committed))
        return not np.isfinite(delta) or bool(delta > roundoff)
    return bool(candidate_merit > committed_merit + roundoff)


def _merit_decrease_reaches(
    candidate: _IRLSState,
    base: _IRLSState,
    decrease: float,
    merit_delta: MeritDelta | None,
    merit_scale: float,
    merit_roundoff: MeritRoundoff | None,
) -> bool:
    """Whether ``candidate``'s merit is below ``base``'s by ``decrease``, to the comparison's rounding.

    The rounding is the safety test's (``_irls_trial_is_unsafe``).
    """
    candidate_merit, base_merit = _state_merit(candidate), _state_merit(base)
    if merit_roundoff is not None:
        roundoff = float(merit_roundoff(candidate, base))
    else:
        roundoff = (
            64.0 * np.finfo(float).eps * max(merit_scale, abs(candidate_merit), abs(base_merit))
        )
    delta = (
        float(merit_delta(candidate, base))
        if merit_delta is not None
        else candidate_merit - base_merit
    )
    return bool(np.isfinite(delta) and np.isfinite(roundoff) and delta <= roundoff - decrease)


def _mean_space_halving_budget(
    *,
    committed: _IRLSState,
    proposal: _IRLSState,
    weights: NDArray,
    family: Distribution,
    link: Link,
    default: int,
) -> int:
    """Extend backtracking from a state inside the mean space until a trial is back inside.

    ``default`` unless the family and link can leave their mean space
    (``mean_space_violation``), the committed state is inside it and the
    proposal is not.  The binomial/log space ``{eta < 0}`` is open and
    convex, so from a committed ``eta`` strictly inside it the trial at
    fraction ``alpha`` of the proposal step ``d`` stays inside exactly when
    ``alpha < t = min(-eta / d)`` over positive-weight rows with ``d > 0``:
    the fraction to the boundary of interior-point methods (Nocedal & Wright
    2006, Numerical Optimization, chapter 19).  A feasible trial always
    exists, but when ``t <= 2^-default`` every budgeted halving leaves the
    space and the step is rejected.  The budget then reaches the first
    halving below ``t``, depth ``floor(log2(1 / t)) + 1``, plus the ordinary
    budget for the objective test from there, within float64's halving
    depth.  ``_select_irls_trial`` reads it only after the ordinary budget
    has failed, and ``fit_irls_direct`` asks for it only in a fit whose start
    ``interior_start_intercept`` lowered, so every other fit is unchanged.
    """
    violates = pair_of(family, link).mean_space_violation
    if violates is None or violates(committed.eta_unclipped, weights):
        return default
    eta = np.asarray(committed.eta_unclipped, dtype=np.float64)
    step = np.asarray(proposal.eta_unclipped, dtype=np.float64) - eta
    rising = (weights > 0.0) & (step > 0.0)
    if not np.any(rising):
        return default
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        fraction = float(np.min(-eta[rising] / step[rising]))
    if not (math.isfinite(fraction) and 0.0 < fraction <= 2.0**-default):
        return default
    depth = math.floor(-math.log2(fraction)) + 1
    return min(depth + default, _MAX_FLOAT64_HALVING_DEPTH)


def _link_domain_halving_budget(
    *,
    committed: _IRLSState,
    proposal: _IRLSState,
    weights: NDArray,
    family: Distribution,
    link: Link,
    default: int,
) -> int:
    """Extend backtracking when a proposal from an interior state crosses a link-domain wall."""
    pair = pair_of(family, link)
    violates = pair.predictor_violation
    if violates is None or violates(committed.eta_unclipped, weights):
        return default
    if not violates(proposal.eta_unclipped, weights):
        return default
    eta = np.asarray(committed.eta_unclipped, dtype=np.float64)
    step = np.asarray(proposal.eta_unclipped, dtype=np.float64) - eta
    carried = np.asarray(weights, dtype=np.float64) > 0.0
    if not np.any(carried) or not np.all(np.isfinite(step[carried])):
        return default
    eta_c = eta[carried]
    if not np.array_equal(stabilize_eta(eta_c, link), eta_c):
        return default
    lo_wall = -np.inf
    hi_wall = np.inf
    dom = declared_eta_domain(link)
    if dom is not None:
        lo_wall = max(lo_wall, float(dom[0]))
        hi_wall = min(hi_wall, float(dom[1]))
    bounds = pair.bounded_eta_range
    if bounds is not None:
        lo_wall = max(lo_wall, float(bounds[0]))
        hi_wall = min(hi_wall, float(bounds[1]))
    inv_owner = _inverse_owner(link)
    if inv_owner in (InverseLink, InverseSquaredLink) or (
        inv_owner is PowerLink and getattr(link, "power", 1.0) != 1.0
    ):
        lo_wall = max(lo_wall, 0.0)
    elif inv_owner is NegativeBinomialLink:
        hi_wall = min(hi_wall, 0.0)
    fractions: list[float] = []
    # Only extend halving past ``default`` for singular-derivative step blowups
    # (|step| >> max(max|eta|, span, |wall|)), never for ordinary boundary creep
    # where halving down to 2**-53 would mask boundary stops as interior convergence.
    eta_scale = float(np.max(np.abs(eta[carried])))
    if bounds is not None and math.isfinite(bounds[1] - bounds[0]):
        eta_scale = max(eta_scale, float(bounds[1] - bounds[0]))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if math.isfinite(lo_wall):
            ref_lo = max(eta_scale, abs(lo_wall))
            has_away_lo = bool(np.any(carried & (step > 1e3 * ref_lo)))
            falling = (
                carried
                & (step < 0.0)
                & (eta > lo_wall)
                & (((eta - lo_wall) >= 1e-3 * ref_lo) | has_away_lo)
                & (np.abs(step) > 1e3 * ref_lo)
            )
            if np.any(falling):
                fractions.append(float(np.min((lo_wall - eta[falling]) / step[falling])))
        if math.isfinite(hi_wall):
            ref_hi = max(eta_scale, abs(hi_wall))
            has_away_hi = bool(np.any(carried & (step < -1e3 * ref_hi)))
            rising = (
                carried
                & (step > 0.0)
                & (eta < hi_wall)
                & (((hi_wall - eta) >= 1e-3 * ref_hi) | has_away_hi)
                & (np.abs(step) > 1e3 * ref_hi)
            )
            if np.any(rising):
                fractions.append(float(np.min((hi_wall - eta[rising]) / step[rising])))
        if inv_owner is SqrtLink:
            has_pos_blowup = bool(np.any(carried & (step > 1e3 * eta_scale)))
            has_neg_blowup = bool(np.any(carried & (step < -1e3 * eta_scale)))
            neg_cross = (
                carried
                & (eta > 0.0)
                & ((eta >= 1e-3 * eta_scale) | has_pos_blowup)
                & (step < 0.0)
                & (np.abs(step) > 1e3 * eta_scale)
            )
            if np.any(neg_cross):
                fractions.append(float(np.min(-eta[neg_cross] / step[neg_cross])))
            pos_cross = (
                carried
                & (eta < 0.0)
                & ((-eta >= 1e-3 * eta_scale) | has_neg_blowup)
                & (step > 0.0)
                & (np.abs(step) > 1e3 * eta_scale)
            )
            if np.any(pos_cross):
                fractions.append(float(np.min(-eta[pos_cross] / step[pos_cross])))
    if not fractions:
        return default
    fraction = min(fractions)
    if not (math.isfinite(fraction) and 0.0 < fraction <= 2.0**-default):
        return default
    depth = math.floor(-math.log2(fraction)) + 1
    return min(depth + default, _MAX_FLOAT64_HALVING_DEPTH)


def mean_space_first_halving(
    *,
    committed: _IRLSState,
    proposal: _IRLSState,
    weights: NDArray,
    family: Distribution,
    link: Link,
) -> int:
    """The first halving depth whose trial the mean-space test can accept: ``1`` or deeper.

    ``1`` unless the family and link can leave their mean space
    (``mean_space_violation``), the committed state is inside it and the
    proposal is not.  The binomial/log space ``{eta < 0}`` is open and convex,
    so along the proposal step ``d = eta_prop - eta`` the trial at fraction
    ``alpha`` stays inside exactly when ``alpha < t = min(-eta_i / d_i)`` over
    positive-weight rows with ``d_i > 0``: the largest step to the boundary,
    which interior-point methods compute once by this ratio test before they
    backtrack below it (Nocedal & Wright 2006, Numerical Optimization,
    section 19.2, eq. (19.9) and section 19.3, eq. (19.27); Waechter & Biegler
    2006, Math. Program. 106, eq. (15)).  Halving from the full step instead
    evaluates every power of two above ``t``, each refused by the space test:
    about ``log2(1 / t)`` deviance passes per step, and dozens per step where
    the iterate creeps towards the boundary.

    Each depth ``j`` whose trial the row attaining ``t`` leaves outside, with
    ``fl(eta_r + fl(2^-j d_r)) >= 0`` formed exactly as the trial forms it, is
    a trial the space test refuses, so the search can start at the first depth
    that row admits. That depth is found by scanning from
    ``floor(log2(1 / t))`` on that one row. No trial the test could accept is
    skipped, so the accepted step matches plain halving bit for bit while
    skipping only refused evaluations (unlike backing off by a fixed fraction
    ``tau t``, which changes the iterate path).
    """
    violates = pair_of(family, link).mean_space_violation
    if violates is None or violates(committed.eta_unclipped, weights):
        return 1
    if not violates(proposal.eta_unclipped, weights):
        return 1
    eta = np.asarray(committed.eta_unclipped, dtype=np.float64)
    positive = np.asarray(weights) > 0.0
    # the direction the trials step along, formed as ``evaluate_trial`` forms it
    step = np.asarray(proposal.eta_unclipped, dtype=np.float64) - eta
    if not np.all(np.isfinite(step[positive])):
        return 1
    rising = np.flatnonzero(positive & (step > 0.0))
    if rising.size == 0:
        return 1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        quotient = -eta[rising] / step[rising]
    row = int(rising[int(np.argmin(quotient))])
    base, direction = eta[row], step[row]
    fraction = float(np.min(quotient))

    def inside(depth: int) -> bool:
        with np.errstate(under="ignore"):
            return bool(base + 2.0**-depth * direction < 0.0)

    limit = _MAX_FLOAT64_HALVING_DEPTH
    depth = 1
    if math.isfinite(fraction) and fraction > 0.0:
        depth = min(max(1, math.floor(-math.log2(fraction))), limit)
    while depth > 1 and inside(depth - 1):
        depth -= 1
    while depth < limit and not inside(depth):
        depth += 1
    return depth


def newton_model_decrease(
    working_weights: NDArray,
    committed: _IRLSState,
    proposal: _IRLSState,
    penalty_matvec: Callable[[NDArray], NDArray],
) -> float:
    """Return the penalised-deviance decrease the quadratic model predicts for the full step.

    Evaluates ``Q(eta) - Q(eta_prop)`` for ``Q = sum W (z - eta)^2 + beta' S beta``,
    the working least squares minimised by the step, where ``working_weights`` is
    the iteration's ``W`` and ``penalty_matvec`` multiplies by the smoothing penalty
    matrix ``S``. That equals half the squared Newton decrement of the deviance,
    ``sum W s^2 + d' S d`` for predictor move ``s`` and coefficient move ``d``, or
    ``inf`` if it exceeds float64's range.
    """
    # The minimiser's identity sums non-negative terms; the difference of the two
    # quadratics cancels where rows past the guard carry large opposed responses.
    step = proposal.eta_unclipped - committed.eta_unclipped
    move = proposal.beta - committed.beta
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.sum(working_weights * step * step)) + float(move @ penalty_matvec(move))


def damped_newton_step(
    constant: float | None,
    weights: NDArray,
    working_weights: NDArray,
    committed: _IRLSState,
    proposal: _IRLSState,
    penalty_matvec: Callable[[NDArray], NDArray],
    *,
    compare_every_step: bool = False,
) -> tuple[float, float] | None:
    """Return a Newton step's damped fraction and proved deviance decrease, or ``None``.

    Sun & Tran-Dinh (2019, Math. Program. 178(1), Theorem 2 for order 2):
    with ``|l_i'''| <= M |l_i''|`` on every row, the fraction ``ln(1 + b) / b``
    of the Newton step, where ``b`` is ``M`` times the largest predictor move,
    lowers the half-deviance objective by at least
    ``lambda^2 ((1 + b) ln(1 + b) - b) / b^2``, where ``lambda^2`` is its
    squared Newton decrement, because the row bound keeps the Hessian within
    ``e^b`` along the step. At the returned fraction no
    positive-weight row's guarded predictor moves past ``ln(1 + b) / M``, with
    ``b`` measured from the guarded start: that equals ``ln(1 + b) / b`` when
    no row is past the guard, and a row past the guard is measured from the
    guard because its curvature terms there are at most about ``e^-20`` per
    unit of weight.

    ``constant`` is ``M`` or ``None`` (``FamilyLinkPair.newton_self_concordance``),
    ``weights`` are the prior weights, ``working_weights`` the iteration's
    working weights ``W``, and ``penalty_matvec`` multiplies by the smoothing
    penalty matrix. Returns ``None`` when ``constant`` is ``None``, when the
    move is not finite (which the search then refuses), when ``b <= 1`` with
    ``compare_every_step=False`` (the row bound then proves the full step
    itself lowers the half-deviance by at least ``(3 - e) lambda^2``, leaving
    nothing to compare on a logit fit), when ``b <= 0``, or when the damped
    fraction is not below 1. With ``compare_every_step=True`` (NB2), steps
    with ``0 < b <= 1`` are also compared against the damped step's proved
    decrease.
    """
    if constant is None:
        return None
    rows = slice(None) if np.all(weights > 0.0) else weights > 0.0
    start, guarded = committed.eta_unclipped[rows], committed.eta[rows]
    target = proposal.eta_unclipped[rows]
    gap = target - guarded
    move = constant * max(float(np.max(gap, initial=0.0)), -float(np.min(gap, initial=0.0)))
    # With b <= 1 the row bound already proves the full step lowers the half-deviance
    # objective by at least (3 - e) times the squared Newton decrement.
    if move <= (0.0 if compare_every_step else 1.0) or not math.isfinite(move):
        return None
    reach = math.log1p(move) / constant
    if compare_every_step:
        # An NB2 fit reads a row past the guard at the guard, so damping
        # checks how far each row moves inside the guard; a logit fit reads the
        # likelihood past the guard, so its move from the guarded start counts
        # in full.
        gap = proposal.eta[rows] - guarded
    far = np.flatnonzero(np.abs(gap, out=gap) > reach)
    if not far.size:
        return None
    with np.errstate(divide="ignore"):
        fraction = float(
            np.min((np.abs(start[far] - guarded[far]) + reach) / np.abs(target[far] - start[far]))
        )
    if not fraction < 1.0:
        return None
    # Evaluate (1 + b) ln(1 + b) - b via its series b^2/2 - b^3/6 + b^4/12 for
    # small b, where the direct difference cancels.
    gain = (
        move * move * (0.5 - move / 6.0 + move * move / 12.0)
        if move < 1e-3
        else (1.0 + move) * math.log1p(move) - move
    )
    decrease = newton_model_decrease(working_weights, committed, proposal, penalty_matvec)
    return fraction, 2.0 * decrease * gain / (move * move)


def _select_irls_trial(
    *,
    committed: _IRLSState,
    proposal: _IRLSState,
    evaluate_state: Callable[[float], _IRLSState],
    invalid_state: StateInvalid | None = None,
    max_halving: int = 20,
    extended_max_halving: Callable[[], int] | None = None,
    merit_delta: MeritDelta | None = None,
    merit_scale: float = 1.0,
    merit_roundoff: MeritRoundoff | None = None,
    first_halving: Callable[[], int] | None = None,
    damped_step: tuple[float, float] | None = None,
) -> _IRLSStepDecision:
    """Return the largest safe fixed-endpoint trial, or reject atomically.

    ``extended_max_halving`` is resolved only after the ordinary budget is exhausted,
    so extreme Poisson/sqrt fits search beyond the default float depth without paying
    to derive that bound on normal steps.  ``first_halving``, resolved only once the
    full proposal is refused, gives the first depth whose trial the space test can
    accept (``mean_space_first_halving``): shallower depths are refused unevaluated,
    so the decision is the one the halving reaches, with fewer evaluations.
    ``damped_step`` is a damped Newton step's ``(fraction, decrease)``, the decrease
    its fraction is proved to give (``FamilyLinkPair.newton_self_concordance``).
    ``trials_attempted`` counts the states evaluated.
    """
    if max_halving < 1:
        raise ValueError("max_halving must be at least 1")
    full_safe = not _irls_trial_is_unsafe(
        proposal,
        committed,
        invalid_state,
        merit_delta,
        merit_scale,
        merit_roundoff,
    )
    trials_attempted = 1
    first_alpha = 1.0
    # The full step is kept where it is safe and decreases the merit as much as the
    # damped step is proved to, to the comparison's rounding; else the damped step,
    # and the halvings descend from it.
    if damped_step is not None:
        first_alpha, decrease = damped_step
        if full_safe and _merit_decrease_reaches(
            proposal, committed, decrease, merit_delta, merit_scale, merit_roundoff
        ):
            return _IRLSStepDecision(1.0, 0, False, trials_attempted=1)
        damped = evaluate_state(first_alpha)
        trials_attempted = 2
        if not _irls_trial_is_unsafe(
            damped, committed, invalid_state, merit_delta, merit_scale, merit_roundoff
        ):
            return _IRLSStepDecision(first_alpha, 0, False, trials_attempted=2)
    if full_safe:
        return _IRLSStepDecision(1.0, 0, False, trials_attempted=trials_attempted)

    first = 1 if first_halving is None else first_halving()
    skipped = 0
    for depth in range(1, max_halving + 1):
        alpha = first_alpha * 2.0**-depth
        if alpha == 0.0:
            return _IRLSStepDecision(0.0, 0, True, trials_attempted=trials_attempted)
        if depth < first:
            skipped += 1  # outside the space: the test would refuse it
            continue
        candidate = evaluate_state(alpha)
        trials_attempted += 1
        if not _irls_trial_is_unsafe(
            candidate,
            committed,
            invalid_state,
            merit_delta,
            merit_scale,
            merit_roundoff,
        ):
            return _IRLSStepDecision(
                alpha, depth, False, trials_attempted=trials_attempted, skipped=skipped
            )

    if extended_max_halving is not None:
        extended_limit = extended_max_halving()
        if extended_limit < max_halving:
            raise ValueError("extended_max_halving must be at least max_halving")
        for depth in range(max_halving + 1, extended_limit + 1):
            alpha = first_alpha * 2.0**-depth
            if alpha == 0.0:
                return _IRLSStepDecision(
                    0.0,
                    0,
                    True,
                    trials_attempted=trials_attempted,
                )
            if depth < first:
                skipped += 1
                continue
            candidate = evaluate_state(alpha)
            trials_attempted += 1
            if not _irls_trial_is_unsafe(
                candidate,
                committed,
                invalid_state,
                merit_delta,
                merit_scale,
                merit_roundoff,
            ):
                return _IRLSStepDecision(
                    alpha,
                    depth,
                    False,
                    trials_attempted=trials_attempted,
                    skipped=skipped,
                )

    return _IRLSStepDecision(0.0, 0, True, trials_attempted=trials_attempted, skipped=skipped)
