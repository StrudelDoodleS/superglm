"""Binomial rows the working clip holds, read from the likelihood in the linear predictor.

The solver holds a binomial predictor inside a band (``links.stabilize_eta``:
logit and probit ``+-20``, cloglog ``[-20, 2.736]``) and its mean inside
``[1e-7, 1 - 1e-7]`` (``distributions.clip_mu``).  IRLS is the fixed-point
iteration ``beta+ = beta + (X'WX + S)^-1 (X's - S beta)``: its fixed points
are the roots of the working score ``s``, whatever positive ``W`` is, so a
guard may bound the metric ``W`` but not change ``s`` (Green 1984, JRSSB
46(2), section 1.2).  Outside a smoothing search, a settled logit row's
score, at most ``1.5e-8`` of the iteration's total working weight, is left
out; on an iteration whose total information is too small to invert in
float64 (``information_underflowed``), held rows ask for no move and their
whole score is left out.  A held row's working score is not the
likelihood's.  On a row held *against its outcome* (an event below the lower
edge, a non-event above the upper one) the likelihood's score is of order
one and the held row's is not, so the fit's fixed point is not the
maximum-likelihood estimate.

``tail_rows`` gives the likelihood's own rows in closed form in the unclipped
predictor, accurate in both tails, for the logit, probit and cloglog links
(exact types: a subclass may change the inverse link and must not inherit
them).  ``log(1 + e^x)`` and ``log(1 - e^-x)`` follow Maechler (2012,
*Accurately Computing log(1 - exp(-|a|))*, Rmpfr vignette); the probit rows
are the inverse Mills ratios.  A row float64 can hold is returned wherever a
form's own intermediate cannot be: where a tail probability rounds to 0, an
exponential overflows or a difference cancels, the row is formed in log space
or from its asymptotic series (``_logit_tail_rows``, ``_probit_event_rows``,
``_cloglog_event_rows``), and every other row keeps its closed form.

``ClipRows`` is the one tagged value that says which rows a fit reads where
the clip holds one, with its table of moves and its only writer.  A logit fit
starts on ``likelihood`` from its first solve (its damped Newton step is proved
on the likelihood's deviance); probit and cloglog start on ``working`` and move
once a solve ends on a row held against its outcome.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._utils import weighted_row_sum
from superglm.distributions import Binomial, Distribution, clip_mu
from superglm.links import (
    CloglogLink,
    Link,
    LogitLink,
    ProbitLink,
    stabilize_eta,
)

if TYPE_CHECKING:
    from superglm.solvers.pirls import PIRLSResult

type ClipRowsState = Literal["working", "likelihood"]

#: The moves of ``ClipRows``, by event.  ``damped_solve`` is a coefficient
#: solve of a pair that starts on the likelihood's rows
#: (``starts_on_tail_rows``), recorded when the solve starts.  ``held_against``
#: is a solve ending on a row held against its outcome, or a re-scoring of the
#: fitted model at other coefficients (a shape repair, an editor edit) that
#: reads held rows from the likelihood.  NEON: ``fit_ncv`` makes that move before the first
#: solve, because it scores the rows from the likelihood.  ``rescored_clear`` is such a
#: re-scoring ending on a state whose held rows the model reads at the clip
#: (for a logit, a state holding no positive-weight row): the model reads the
#: rows a fit ending there would.  A fit moves one way: no solve returns it to
#: the working rows.
CLIP_ROWS_MOVES: dict[tuple[ClipRowsState, str], ClipRowsState] = {
    ("working", "damped_solve"): "likelihood",
    ("likelihood", "damped_solve"): "likelihood",
    ("working", "held_against"): "likelihood",
    ("likelihood", "held_against"): "likelihood",
    ("working", "rescored_clear"): "working",
    ("likelihood", "rescored_clear"): "working",
}

# A held row's working response stays within this many units of its
# predictor while a fit iterates: its iteration weight is at least ``|score| /
# 2^26``.  The bound is the iteration's alone: an exported row's weight is the
# information itself.
_RESPONSE_REACH = 2.0**26

# The probit predictor past which a fit reads no row against its outcome and
# stops ``clip_held`` (``tail_rows_readable``).  Only a step from the clipped
# rows that overshoots the root by orders of magnitude lands there: ``1e8``
# from pairs held at ``+-9``.
_MILLS_REACH = 2.0**10

# The probit predictors past which the closed forms of ``_probit_event_rows``
# give way.  On the side of the outcome ``phi / Phi`` is a float64 subnormal
# from 37.6 and 0 from 38.6, while its products with ``eta`` stay float64
# values to 38.9.  Against the outcome ``phi / Phi + eta`` is a difference
# that loses ``eta^2``, and each derivative of the curvature another ``eta``:
# at the edge of the solver's band, 20, the second derivative still holds
# four digits, and at 800 none.
_PROBIT_FAR = 37.5
_MILLS_SERIES_FROM = 20.0

# The smallest normal float64: a smaller positive value is a subnormal, which
# holds fewer digits.
_TINY = float(np.finfo(np.float64).tiny)

# Smallest total Fisher information whose reciprocal (the intercept's variance)
# is still a finite float64 number.
_LEAST_INFORMATION = 1.0 / float(np.finfo(np.float64).max)

# Threshold (sqrt(eps), about 1.5e-8) times a row's prior-weight share of an
# iteration's total working weight: a held logit row past the predictor guard
# and agreeing with its outcome, at or below this working weight, is settled
# and asks for no move.
_SETTLED_SHARE = float(np.sqrt(np.finfo(np.float64).eps))

# ``t = e^eta`` below which ``t^2`` is a float64 subnormal: the cloglog event's
# curvature is ``t / 2`` there and ``log(1 - e^-t)`` is ``eta``.
_CLOGLOG_FAR = 2.0**-511

# Every cloglog event row is 0 by ``t = 772``; a larger ``t`` is read as this
# one, which keeps each factor of ``_cloglog_event_rows`` finite.
_CLOGLOG_REACH = 2.0**11


def _inverse_mills_series(terms: int) -> NDArray:
    """Series coefficients of ``l = phi / Phi`` at ``eta = -x`` and of its curvature's rows, as ``x -> inf``.

    ``l = x + sum_k b_k x^(1 - 2k)`` is the reciprocal of Laplace's series for
    the Mills ratio, ``(1 - Phi(x)) / phi(x) = sum_j (-1)^j (2j - 1)!!
    x^(-2j - 1)`` (NIST DLMF, section 7.12(i)), so ``b_n = -sum_{j=1..n}
    (-1)^j (2j - 1)!! b_{n-j}`` from ``b_0 = 1``: 1, -2, 10, -74, ...  Each
    ``eta`` derivative multiplies a term by its power, so column ``d`` holds
    ``b_k (2k - 1) (2k) ... (2k + d - 2)``.  Fourteen terms hold ``1e-17`` of
    every row at ``_MILLS_SERIES_FROM``, and to there the recurrence's
    integers stay below ``2^53``, so float64 forms each ``b_k`` exactly.
    """
    laplace, b = [1.0], [1.0]
    for n in range(1, terms + 1):
        laplace.append(-laplace[-1] * (2 * n - 1))
        b.append(-sum(laplace[j] * b[n - j] for j in range(1, n + 1)))
    k = np.arange(1, terms + 1)
    powers = np.cumprod([np.ones(terms), 2 * k - 1, 2 * k, 2 * k + 1], axis=0)
    return (np.array(b[1:]) * powers).T


_MILLS_SERIES = _inverse_mills_series(14)


class ClipRows:
    """Which rows a fit reads where the working clip holds one: ``working`` or ``likelihood``.

    ``working`` is the solver's clipped row, read by probit and cloglog fits
    whose solves end clear of a row held against its outcome (and by links
    without tail rows).  ``likelihood`` is the row of ``tail_rows``: a logit
    fit is on it from its first solve.  The solves of one REML fit share one
    value, so a later solve starts on the rows an earlier one moved to.
    """

    __slots__ = ("state",)

    def __init__(self) -> None:
        self.state: ClipRowsState = "working"


def _move(rows: ClipRows, event: str) -> bool:
    """Apply ``event`` to ``rows``; whether the rows changed.

    The only writer of ``ClipRows.state`` (``CLIP_ROWS_MOVES``).
    """
    before = rows.state
    rows.state = CLIP_ROWS_MOVES[(before, event)]
    return rows.state != before


def note_solve(rows: ClipRows, family: Distribution, link: Link) -> bool:
    """Record a coefficient solve starting on ``rows``; return whether the rows changed.

    Moves a pair that starts on the likelihood's rows (``starts_on_tail_rows``,
    binomial/logit) to ``likelihood``.
    """
    return pair_of(family, link).starts_on_tail_rows and _move(rows, "damped_solve")


def note_held_against(rows: ClipRows) -> bool:
    """Record a solve that ended on a row held against its outcome; whether the rows changed."""
    return _move(rows, "held_against")


def note_rescored(rows: ClipRows, held_against: bool) -> bool:
    """Record a re-scoring of the fitted model at other coefficients; whether the rows changed.

    ``held_against`` says whether ``rescored_held_rows`` found rows to read
    from the likelihood: any positive-weight held row for a logit fit, and a
    state with one held against its outcome for probit or cloglog.
    """
    return _move(rows, "held_against" if held_against else "rescored_clear")


def published_rows(
    rows: ClipRows,
    family: Distribution,
    link: Link,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
) -> ClipRowsState:
    """Return the label a result at this state carries (``PIRLSResult.clip_rows``).

    A logit solve runs on the likelihood's rows from the start, so its result
    reports ``likelihood`` only when the returned state holds a positive-weight
    row.  Without one, both readings give the same numbers and downstream
    readers keep their usual route.
    """
    if rows.state == "likelihood" and pair_of(family, link).starts_on_tail_rows:
        low, high = held_rows(family, link, eta_unclipped, eta, mu)
        if not np.any((low | high) & (weights > 0.0)):
            return "working"
    return rows.state


def on_likelihood_rows(result: object) -> bool:
    """Whether the fit behind ``result`` ended on the likelihood's rows (``PIRLSResult.clip_rows``)."""
    return getattr(result, "clip_rows", "working") == "likelihood"


def clip_rows_after(result: object) -> ClipRows:
    """The rows a solve that continues from ``result`` starts on (``PIRLSResult.clip_rows``)."""
    rows = ClipRows()
    if on_likelihood_rows(result):
        note_held_against(rows)
    return rows


def record_rescored(result: PIRLSResult, held_against: bool) -> None:
    """Write on ``result`` the rows a model re-scored at other coefficients reads.

    ``PIRLSResult.clip_rows`` after ``note_rescored``, so every reader of the
    re-scored model (``on_likelihood_rows``) agrees with its statistics.  A
    result whose rows do not change is not written.
    """
    rows = clip_rows_after(result)
    if note_rescored(rows, held_against):
        result.clip_rows = rows.state


def held_rows(
    family: Distribution, link: Link, eta_unclipped: NDArray, eta: NDArray, mu: NDArray
) -> tuple[NDArray, NDArray]:
    """The rows the working clip holds at the lower end, and at the upper end.

    ``eta`` and ``mu`` are the state's stabilised predictor and clipped mean.
    A row is held when ``stabilize_eta`` moved its predictor or ``clip_mu``
    moved its mean; the inverse link is evaluated again only on the rows whose
    mean sits on one of ``clip_mu``'s two bounds.
    """
    low = np.zeros(eta.shape, dtype=bool)
    high = np.zeros(eta.shape, dtype=bool)
    if pair_of(family, link).tail_rows and not clip_may_hold(family, link, mu):
        return low, high
    moved = np.flatnonzero(eta_unclipped != eta)
    if moved.size:
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            decreasing = (
                np.asarray(link.deriv_inverse(np.array(eta[moved], dtype=np.float64))) < 0.0
            )
        below = eta_unclipped[moved] < eta[moved]
        above = eta_unclipped[moved] > eta[moved]
        low[moved] = np.where(decreasing, above, below)
        high[moved] = np.where(decreasing, below, above)
    from superglm._family_link import clip_working_mu

    floor, cap = clip_working_mu(np.array([0.0, 1.0]), family, link)
    edge = np.flatnonzero((mu == floor) | (mu == cap))
    if edge.size:
        with np.errstate(over="ignore", under="ignore"):
            raw = np.asarray(link.inverse(np.array(eta[edge], dtype=np.float64)))
        low[edge] |= raw < mu[edge]
        high[edge] |= raw > mu[edge]
    return low, high


def held_against_outcome(y: NDArray, weights: NDArray, low: NDArray, high: NDArray) -> NDArray:
    """The positive-weight held rows whose response contradicts the end they are held at."""
    return ((low & (y > 0.0)) | (high & (y < 1.0))) & (weights > 0.0)


def _logit_tail_rows(eta: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """``p = expit(eta)``, ``q = expit(-eta)`` and the Fisher information ``p q``.

    ``expit`` rounds a tail probability to 0 once its own exponential
    overflows, near ``|eta| = 709``, while the probability stays a float64
    subnormal to about 745.  There the two are ``exp(-log(1 + e^-eta))`` and
    ``exp(-log(1 + e^eta))``, which ``logaddexp`` forms without overflow.
    """
    from scipy.special import expit

    p, q = expit(eta), expit(-eta)
    information = p * q
    rounded = information == 0.0
    if np.any(rounded):
        tail = eta[rounded]
        p[rounded], q[rounded] = np.exp(-np.logaddexp(0.0, -tail)), np.exp(-np.logaddexp(0.0, tail))
        information[rounded] = p[rounded] * q[rounded]
    return p, q, information


def tail_rows(link: object, y: NDArray, eta: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Per row of unit weight: log-likelihood, score, Fisher information and observed information.

    All in the unclipped ``eta``, with ``l = y log p + (1 - y) log(1 - p)``:

    ======== ============================ ====================== ===========
    link     ``l``                        ``dl/deta``            Fisher
    ======== ============================ ====================== ===========
    logit    ``-y log(1 + e^-eta)         ``y q - (1 - y) p``    ``p q``
             - (1 - y) log(1 + e^eta)``
    probit   ``y log Phi(eta)             ``y l1 - (1 - y) l0``  ``l1 l0``
             + (1 - y) log Phi(-eta)``
    cloglog  ``y log(1 - e^-t)            ``y r - (1 - y) t``    ``t r``
             - (1 - y) t``
    ======== ============================ ====================== ===========

    with ``q = 1 - p``, the inverse Mills ratios ``l1 = phi / Phi`` and ``l0 =
    phi / (1 - Phi)``, ``t = e^eta`` and ``r = t / (e^t - 1)``.  The observed
    information ``-d2l/deta2`` is the logit's Fisher information, and the
    probit and cloglog rows of ``working_rows``; it is never negative (each
    log-likelihood is concave in ``eta``; Pratt 1981, JASA 76(373)), and is
    read only as an iteration's metric.  Each figure is the float64 value of
    the row wherever it has one, a subnormal included; a predictor whose
    likelihood float64 cannot hold gives a non-finite row.
    """
    from scipy.special import log_ndtr

    from superglm.solvers.working_rows import _cloglog_observed_rows, _probit_observed_rows

    y = np.asarray(y, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    unit = np.ones_like(eta)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if type(link) is LogitLink:
            p, q, information = _logit_tail_rows(eta)
            log_likelihood = -(y * np.logaddexp(0.0, -eta) + (1.0 - y) * np.logaddexp(0.0, eta))
            return log_likelihood, y * q - (1.0 - y) * p, information, information
        if type(link) is ProbitLink:
            observed, score = _probit_observed_rows(y=y, eta=eta, sample_weight=unit)
            log_phi = -0.5 * eta * eta - 0.5 * math.log(2.0 * math.pi)
            log_p, log_q = log_ndtr(eta), log_ndtr(-eta)
            far = (np.abs(eta) > _PROBIT_FAR) | (_against(y, eta) > _MILLS_SERIES_FROM)
            if np.any(far):
                # log_ndtr rounds the larger probability's logarithm to 0: it is minus the smaller
                log_p = np.where(eta > _PROBIT_FAR, -np.exp(log_q), log_p)
                log_q = np.where(eta < -_PROBIT_FAR, -np.exp(log_p), log_q)
                event, non_event = _probit_event_rows(eta[far]), _probit_event_rows(-eta[far])
                score[far] = _by_outcome(y[far], event[0], -non_event[0])
                observed[far] = _by_outcome(y[far], event[1], non_event[1])
            information = np.exp(2.0 * log_phi - log_p - log_q)
            return y * log_p + (1.0 - y) * log_q, score, information, observed
        if type(link) is CloglogLink:
            observed, _ = _cloglog_observed_rows(y=y, eta=eta, sample_weight=unit)
            t = np.exp(eta)
            growth = np.expm1(t)
            # r = t / (e^t - 1): 1 where t underflows
            ratio = np.where(np.isfinite(growth), np.where(t > 0.0, t / growth, 1.0), 0.0)
            information = t * ratio
            log_p = np.where(t > math.log(2.0), np.log1p(-np.exp(-t)), np.log(-np.expm1(-t)))
            far = ~np.isfinite(growth) | (t < _CLOGLOG_FAR)
            if np.any(far):
                ratio[far], information[far], curvature = _cloglog_event_rows(t[far])[:3]
                observed[far] = _by_outcome(y[far], curvature, t[far])
                log_p = np.where(t < _CLOGLOG_FAR, eta, log_p)
            # each term only where the response carries it: 0 * inf is not a row
            event, non_event = y > 0.0, y < 1.0
            log_likelihood = np.where(event, y * log_p, 0.0) - np.where(
                non_event, (1.0 - y) * t, 0.0
            )
            score = np.where(event, y * ratio, 0.0) - np.where(non_event, (1.0 - y) * t, 0.0)
            return log_likelihood, score, information, observed
    raise TypeError(f"no tail rows are declared for {type(link).__name__}")


def tail_complement(link: object, eta: NDArray) -> NDArray:
    """``1 - p`` at the unclipped ``eta``, formed in the predictor as ``p`` itself is.

    ``expit(-eta)``, ``Phi(-eta)`` and ``exp(-e^eta)``.  The difference ``1 - p``
    is 0 once ``p`` rounds to 1, from a logit predictor of 36.8, while the
    complement is a float64 value to 709.
    """
    from scipy.special import expit, ndtr

    eta = np.asarray(eta, dtype=np.float64)
    if type(link) is LogitLink:
        return expit(-eta)
    if type(link) is ProbitLink:
        return ndtr(-eta)
    if type(link) is CloglogLink:
        with np.errstate(over="ignore"):
            return np.exp(-np.exp(eta))
    raise TypeError(f"no tail rows are declared for {type(link).__name__}")


def tail_working_rows(
    link: object,
    y: NDArray,
    eta: NDArray,
    weights: NDArray,
    *,
    observed: bool,
    exported: bool = False,
) -> tuple[NDArray, NDArray]:
    """A held row's working weight and response about its own unclipped ``eta``.

    An iteration's weight is ``w`` times the row's information (observed, or
    Fisher's), raised to ``|score| / 2^26`` so the response ``eta + score /
    weight`` stays within ``2^26`` of the predictor: a bound on the metric,
    which leaves the fixed point the likelihood's (``weight * (response -
    eta)`` is its score).  An ``exported`` row's weight is ``w`` times the
    Fisher information and nothing else: a covariance, a rank, an EDF and a
    log-determinant read it, and the bound would count ``|score| / 2^26`` as
    information the likelihood does not hold.  Its response carries the score
    where float64 holds ``score / weight`` and is ``eta`` elsewhere.  A
    zero-weight row has weight 0 and response ``eta``.
    """
    _, score, fisher, observed_information = tail_rows(link, y, eta)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        score = weights * score
        if exported:
            weight = weights * fisher
        else:
            # the observed rows are a metric only: one float64 cannot form adds nothing
            information = np.nan_to_num(observed_information, nan=0.0) if observed else fisher
            weight = np.maximum(weights * information, np.abs(score) / _RESPONSE_REACH)
        step = np.zeros_like(score)
        np.divide(score, weight, out=step, where=weight > 0.0)
        if exported:
            step[~np.isfinite(step)] = 0.0
    return weight, eta + step


def information_underflowed(information: NDArray) -> bool:
    """Whether a state's total Fisher information is too small to invert in float64.

    True when ``sum(information)`` is at or below ``_LEAST_INFORMATION`` (about
    ``5.6e-309``), so its reciprocal, the intercept's variance, overflows
    float64.  This happens both when every row's information underflows to 0
    (past about ``+-745`` for logit, ``+-38.7`` for probit, and below ``-745``
    or above ``6.63`` for cloglog) and when subnormal rows sum below that bound.
    The data then identify no coefficient at that state: a fit returned there
    shows no standard error (``PIRLSResult.information_underflowed``), and its
    geometry is formed from the clipped state's rows, since a centred system
    needs a positive total.
    """
    return not float(np.sum(information)) > _LEAST_INFORMATION


def likelihood_working_rows(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    working_weights: NDArray,
    response: NDArray,
    *,
    observed: bool,
    exported: bool = False,
    settles: bool = False,
) -> tuple[NDArray, NDArray]:
    """Working weights and response with every held row's read from the likelihood.

    A held row takes ``tail_working_rows`` about its unclipped predictor,
    which is every other row's own, so ``weights * (response -
    eta_unclipped)`` is the likelihood's score on every unsettled row.
    ``exported`` rows are the ones a fit returns for its covariance and rank,
    whose held rows carry the Fisher information itself.  When ``settles`` is
    true on a logit fit, a held row past the predictor guard and agreeing with
    its outcome whose working weight is at most ``_SETTLED_SHARE`` of its
    prior-weight share of the iteration's total working weight is settled: its
    response is set to its own predictor and its weight is raised to that
    bound (used by ordinary fits and the coordinate solver, off inside a
    smoothing search).  When an iteration's total information falls at or
    below ``_LEAST_INFORMATION`` (``information_underflowed``), held rows set
    their response to their own predictor and keep the clipped weights as the
    metric.  The same two arrays are returned when the clip holds no
    positive-weight row.
    """
    low, high = held_rows(family, link, eta_unclipped, eta, mu)
    held = np.flatnonzero((low | high) & (weights > 0.0))
    if not held.size:
        return working_weights, response
    patched = np.array(working_weights, dtype=np.float64, copy=True)
    response = np.array(response, dtype=np.float64, copy=True)
    patched[held], response[held] = tail_working_rows(
        link, y[held], eta_unclipped[held], weights[held], observed=observed, exported=exported
    )
    if exported:
        return patched, response
    if information_underflowed(patched):
        # Total information is too small to invert in float64, so this
        # iteration cannot solve on the likelihood weights: held rows ask for
        # no move (response equal to predictor) under the clipped weights.
        patched[held], response[held] = working_weights[held], eta_unclipped[held]
    elif settles and pair_of(family, link).starts_on_tail_rows:
        # A held logit row past the predictor guard and agreeing with its
        # outcome (exact 0 below, exact 1 above) whose working weight is at
        # most ``_SETTLED_SHARE`` of its prior-weight share of the iteration's
        # total working weight is settled: it asks for no move, with weight
        # raised to that bound so it still resists moving and adds only
        # curvature to the model.  Requiring it to lie past the guard leaves
        # rows held only by ``clip_mu`` on the likelihood's own rows, so a
        # coefficient drifting for lack of information always ends past the
        # guard where the separation backstop looks.
        share = _SETTLED_SHARE * float(np.sum(patched)) * (weights[held] / float(np.sum(weights)))
        agrees = np.where(eta_unclipped[held] < 0.0, y[held] <= 0.0, y[held] >= 1.0)
        past_guard = eta_unclipped[held] != eta[held]
        settled = agrees & past_guard & (patched[held] <= share)
        patched[held[settled]] = share[settled]
        response[held[settled]] = eta_unclipped[held[settled]]
    return patched, response


def exported_working_rows(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    working_weights: NDArray,
    response: NDArray,
) -> tuple[NDArray, NDArray, bool]:
    """The working rows a fit returns, and whether their total information underflowed.

    ``likelihood_working_rows`` with every held row's weight its Fisher
    information alone, which the fit's covariance, rank, EDF and
    log-determinant read.  Where ``information_underflowed`` holds, the two
    arrays come back unchanged as the clipped state's.
    """
    patched = likelihood_working_rows(
        family,
        link,
        y,
        weights,
        eta_unclipped,
        eta,
        mu,
        working_weights,
        response,
        observed=False,
        exported=True,
    )
    if patched[0] is working_weights or not information_underflowed(patched[0]):
        return patched[0], patched[1], False
    return working_weights, response, True


def count_held_against(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
) -> int:
    """Positive-weight rows a state holds against their outcome; 0 where the clip cannot."""
    if not pair_of(family, link).clip_can_hold_against:
        return 0
    low, high = held_rows(family, link, eta_unclipped, eta, mu)
    return int(np.count_nonzero(held_against_outcome(y, weights, low, high)))


def tail_information(link: object, eta: NDArray, weights: NDArray) -> NDArray:
    """``w`` times the Fisher information of ``tail_rows`` at the unclipped ``eta``."""
    return weights * tail_rows(link, np.zeros_like(eta, dtype=np.float64), eta)[2]


def tail_rows_readable(link: object, y: NDArray, eta: NDArray, weights: NDArray) -> bool:
    """Whether float64 holds the likelihood's working rows at ``eta``, under either curvature.

    ``tail_working_rows`` finite in every weight and response, and no probit
    row past ``_MILLS_REACH`` on the side against its outcome.  A fit reads
    the likelihood's rows only at such a state: a row whose score or
    curvature float64 cannot form has no working row for the next step to
    solve.
    """
    if type(link) is ProbitLink and np.any(_against(y, eta) > _MILLS_REACH):
        return False
    return all(
        bool(np.all(np.isfinite(part)))
        for observed in (False, True)
        for part in tail_working_rows(link, y, eta, weights, observed=observed)
    )


def own_share_log_lik(y: NDArray) -> NDArray:
    """Return the saturated binomial log-likelihood per trial, ``y log y + (1 - y) log(1 - y)``.

    Returns ``0.0`` where ``y`` is 0 or 1.
    """
    split = (y > 0.0) & (y < 1.0)
    share, own = y[split], np.zeros(y.shape)
    own[split] = share * np.log(share) + (1.0 - share) * np.log1p(-share)
    return own


def tail_deviance(link: object, y: NDArray, eta: NDArray, weights: NDArray) -> NDArray:
    """Return each row's weighted binomial deviance ``w * d(y, mu)`` at the unclipped ``eta``."""
    with np.errstate(invalid="ignore"):
        return -2.0 * weights * (tail_rows(link, y, eta)[0] - own_share_log_lik(y))


def likelihood_deviance(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    deviance: float,
) -> float:
    """``deviance`` with every held row's term read from the likelihood.

    ``deviance`` is the clipped state's, ``sum w d(y, mu)``; the positive-weight
    rows the clip holds trade their clipped term for ``-2 w l`` at the
    unclipped predictor, and every other row keeps its own.  ``inf`` where
    float64 cannot hold a held row's working rows (``tail_rows_readable``):
    no fit moves to the likelihood's rows at such a state, and no step of a
    fit on them is accepted there.
    """
    low, high = held_rows(family, link, eta_unclipped, eta, mu)
    held = np.flatnonzero((low | high) & (weights > 0.0))
    if not held.size:
        return deviance
    if not tail_rows_readable(link, y[held], eta_unclipped[held], weights[held]):
        return math.inf
    clipped = weights[held] * family.deviance_unit(y[held], mu[held])
    exact = tail_deviance(link, y[held], eta_unclipped[held], weights[held])
    with np.errstate(invalid="ignore"):
        if pair_of(family, link).starts_on_tail_rows and not np.sum(clipped) <= 0.5 * deviance:
            # Where the held rows' clipped terms exceed half the summed deviance,
            # subtracting them would cancel digits of the other rows, so sum the
            # unheld rows afresh instead.
            rest = np.array(weights, dtype=np.float64, copy=True)
            rest[held] = 0.0
            others = weighted_row_sum(rest, family.deviance_unit, y, mu)
            return float(others + np.sum(exact))
        return float(deviance + np.sum(exact - clipped))


def exported_information(
    family: Distribution,
    link: Link,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    sample_weight: NDArray,
    information: NDArray,
) -> tuple[NDArray, bool]:
    """``information`` with held rows from the likelihood, and whether their total underflowed.

    The Fisher weights a fitted model's covariance reads, for a declared pair:
    a held row's clipped weight is the clip's (slope at the band's edge over
    the variance at the floored mean), not ``p'^2 / (p (1 - p))`` at its
    predictor.  The same array when no row is held, the pair declares no tail
    rows, or the rows' total information is too small for float64 to invert
    (``information_underflowed``), which the flag says.
    """
    if not pair_of(family, link).tail_rows:
        return information, False
    eta_unclipped = np.asarray(eta_unclipped, dtype=np.float64)
    low, high = held_rows(family, link, eta_unclipped, eta, mu)
    held = np.flatnonzero(low | high)
    if not held.size:
        return information, False
    result = np.array(information, dtype=np.float64, copy=True)
    weights = np.asarray(sample_weight, dtype=np.float64)
    result[held] = tail_information(link, eta_unclipped[held], weights[held])
    if information_underflowed(result):
        return information, True
    return result, False


def likelihood_information(
    family: Distribution,
    link: Link,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    sample_weight: NDArray,
    information: NDArray,
) -> NDArray:
    """``exported_information``'s weights alone."""
    return exported_information(family, link, eta_unclipped, eta, mu, sample_weight, information)[0]


def _probit_event_rows(eta: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """``l1 = phi / Phi``, ``a = -d2 log Phi / deta2 = l1 (l1 + eta)`` and ``a``'s first two derivatives.

    ``l1' = -a`` gives ``a' = l1 - a (2 l1 + eta)`` and ``a'' = 2 a (a - 1) - a' (2 l1 + eta)``.
    Above ``_PROBIT_FAR`` ``l1 = e^L`` is below ``1e-306`` and the three are
    ``l1`` times ``eta``, ``1 - eta^2`` and ``eta^3 - 3 eta``, formed as one
    exponential of ``L`` plus the factor's logarithm, so a subnormal ``l1``
    does not round the product.  Below ``-_MILLS_SERIES_FROM`` the four are
    the asymptotic series of ``_inverse_mills_series`` in ``1 / eta^2``,
    which no difference enters.
    """
    from numpy.polynomial import polynomial
    from scipy.special import log_ndtr

    log_mills = -0.5 * eta * eta - 0.5 * math.log(2.0 * math.pi) - log_ndtr(eta)
    mills = np.exp(log_mills)
    curvature = mills * (mills + eta)
    first = mills - curvature * (2.0 * mills + eta)
    second = 2.0 * curvature * (curvature - 1.0) - first * (2.0 * mills + eta)
    upper, lower = eta > _PROBIT_FAR, eta < -_MILLS_SERIES_FROM
    if np.any(upper):
        scale, x = log_mills[upper], eta[upper]
        log_x, v = np.log(x), 1.0 / (x * x)
        curvature[upper] = np.exp(scale + log_x)
        first[upper] = -np.exp(scale + 2.0 * log_x + np.log1p(-v))
        second[upper] = np.exp(scale + 3.0 * log_x + np.log1p(-3.0 * v))
    if np.any(lower):
        x = -eta[lower]
        v = 1.0 / (x * x)
        sums = polynomial.polyval(v, _MILLS_SERIES)
        mills[lower], curvature[lower] = x + sums[0] / x, 1.0 - v * sums[1]
        first[lower], second[lower] = -(v / x) * sums[2], -(v * v) * sums[3]
    return mills, curvature, first, second


def _cloglog_event_rows(t: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """``r``, ``t r``, ``c = -d2 log(1 - e^-t) / deta2`` and ``c``'s first two ``eta`` derivatives, ``t = e^eta``.

    With ``r = t / (e^t - 1)``, ``m = t / (1 - e^-t) - 1`` and ``k = 1 - r = t - m``,
    which have ``r' = -r m``, ``m' = (m + 1) k`` and ``k' = r m``:
    ``c = r m``, ``c' = r g`` and ``c'' = r (g' - m g)``, where
    ``g = (m + 1) k - m^2`` and ``g' = (m + 1) (k^2 + r m - 2 m k)``.
    ``m`` takes its series ``t/2 + t^2/12 - ...`` below ``t = 0.1``, where the
    difference cancels, and ``t/2`` below ``_CLOGLOG_FAR``.  Where ``e^t``
    overflows ``r = e^(log t - t)`` is a subnormal or 0 while its products
    are not: each is one exponential of ``log t - t`` plus its factor's logarithm.
    """
    t = np.minimum(t, _CLOGLOG_REACH)
    growth = np.expm1(t)
    ratio = np.where(np.isfinite(growth), np.where(t > 0.0, t / growth, 1.0), 0.0)
    small = t < 0.1
    gap = -np.expm1(-t)
    # t + expm1(-t) = t^2/2 - t^3/6 + ..., summed where the difference would cancel
    series, term, ts = np.zeros_like(t), np.ones_like(t), np.where(small, t, 0.0)
    for order in range(1, 13):
        term = term * (-ts) / order
        if order >= 2:
            series = series + term
    excess = np.where(t > 0.0, np.where(small, series, t + np.expm1(-t)) / gap, 0.0)
    excess = np.where(t < _CLOGLOG_FAR, 0.5 * t, excess)
    rest = t - excess
    slope = (excess + 1.0) * rest - excess * excess
    slope_first = (excess + 1.0) * (rest * rest + ratio * excess - 2.0 * excess * rest)
    factors = (t, excess, slope, slope_first - excess * slope)
    rows = [ratio, *(ratio * factor for factor in factors)]
    far = ~np.isfinite(growth)
    if np.any(far):
        scale = np.log(t[far]) - t[far]
        rows[0][far] = np.exp(scale)
        for row, factor in zip(rows[1:], factors, strict=True):
            row[far] = np.sign(factor[far]) * np.exp(scale + np.log(np.abs(factor[far])))
    return rows[0], rows[1], rows[2], rows[3], rows[4]


def tail_observed_curvature(
    link: object, y: NDArray, eta: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Per row of unit weight: the observed information ``-d2l/deta2`` and its first two derivatives in ``eta``.

    The rows of the Laplace criterion's Hessian and of its derivatives in the
    smoothing parameters (Wood 2011, JRSSB 73(1), section 3.4 and appendix C),
    in the unclipped predictor:

    ======== ====================== ========================================
    link     event                  non-event
    ======== ====================== ========================================
    logit    ``p q``, ``p q (q - p)``, ``p q (1 - 6 p q)`` for either outcome
    probit   ``a(eta)``, ``a'``,    ``a(-eta)``, ``-a'(-eta)``, ``a''(-eta)``
             ``a''``
    cloglog  ``c``, ``c'``, ``c''`` ``t``, ``t``, ``t``
    ======== ====================== ========================================

    (``_probit_event_rows``, ``_cloglog_event_rows``).  The logit's are its
    Fisher information's too.
    """
    y = np.asarray(y, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if type(link) is LogitLink:
            p, q, information = _logit_tail_rows(eta)
            return information, information * (q - p), information * (1.0 - 6.0 * information)
        if type(link) is ProbitLink:
            event = _probit_event_rows(eta)[1:]
            mirrored = _probit_event_rows(-eta)[1:]
            non_event = (mirrored[0], -mirrored[1], mirrored[2])
        elif type(link) is CloglogLink:
            t = np.exp(eta)
            event, non_event = _cloglog_event_rows(t)[2:], (t, t, t)
        else:
            raise TypeError(f"no tail rows are declared for {type(link).__name__}")
        curvature, first, second = (
            _by_outcome(y, mine, other) for mine, other in zip(event, non_event, strict=True)
        )
        return curvature, first, second


def likelihood_observed_curvature(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    rows: tuple[NDArray | None, NDArray | None, NDArray | None],
) -> tuple[NDArray | None, NDArray | None, NDArray | None]:
    """Observed weights and their first two ``eta`` derivatives, every held row's from the likelihood.

    ``rows`` are the clipped state's, ``None`` where one was not formed; a held
    row takes ``w`` times ``tail_observed_curvature`` at its unclipped
    predictor, the row a fit on the likelihood's rows converged on.  The same
    tuple when the clip holds no row.
    """
    low, high = held_rows(family, link, eta_unclipped, eta, mu)
    held = np.flatnonzero(low | high)
    if not held.size:
        return rows
    weight = np.asarray(weights, dtype=np.float64)[held]
    exact = tail_observed_curvature(link, np.asarray(y)[held], np.asarray(eta_unclipped)[held])
    patched: list[NDArray | None] = []
    for row, value in zip(rows, exact, strict=True):
        if row is not None:
            row = np.array(row, dtype=np.float64, copy=True)
            with np.errstate(invalid="ignore", over="ignore"):
                row[held] = np.where(weight > 0.0, weight * value, 0.0)
        patched.append(row)
    return patched[0], patched[1], patched[2]


def likelihood_fisher_curvature(
    family: Distribution,
    link: Link,
    weights: NDArray,
    eta_unclipped: NDArray,
    eta: NDArray,
    mu: NDArray,
    rows: tuple[NDArray | None, NDArray | None, NDArray | None],
) -> tuple[NDArray | None, NDArray | None, NDArray | None]:
    """Fisher weights and their first two ``eta`` derivatives, every held logit row's from the likelihood.

    The logit's Fisher information is its observed one, so its held rows are
    ``likelihood_observed_curvature``'s.  Any other pair's ``rows`` come back
    as they are: its Laplace criterion reads observed rows.
    """
    if type(family) is not Binomial or type(link) is not LogitLink:
        return rows
    return likelihood_observed_curvature(
        family, link, np.zeros_like(eta_unclipped), weights, eta_unclipped, eta, mu, rows
    )


def _against(y: NDArray, eta: NDArray) -> NDArray:
    """How far each predictor lies on the side against its response."""
    return np.maximum(np.where(y > 0.0, -eta, 0.0), np.where(y < 1.0, eta, 0.0))


def _by_outcome(y: NDArray, event: NDArray, non_event: NDArray) -> NDArray:
    """``y * event + (1 - y) * non_event``, each term only where the response carries it."""
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(y > 0.0, y * event, 0.0) + np.where(y < 1.0, (1.0 - y) * non_event, 0.0)


class HeldRows:
    """The rows the working clip holds at one state, as the likelihood reads them at unit weight.

    A fit on the likelihood's rows (``on_likelihood_rows``) converged on these,
    so every figure a user reads from it takes them in place of the clipped
    mean's on the held rows ``index``.  With ``p`` the mean at the unclipped
    predictor, and ``e1 = p'/p`` and ``e0 = p'/(1 - p)`` the event's and the
    non-event's score of ``tail_rows``:

    ================= ======================================================
    unit deviance     ``-2 [y log p + (1 - y) log(1 - p)]`` minus the same at ``p = y``
    response residual ``y - p = y (1 - p) - (1 - y) p``
    Pearson residual  ``(y - p) / sqrt(p (1 - p)) = y sqrt(e1 / e0) - (1 - y) sqrt(e0 / e1)``
    working residual  ``(y - p) / p' = y / e0 - (1 - y) / e1``
    ================= ======================================================

    Each is a sum of one term per outcome, so neither tail cancels, and is
    the row's float64 value wherever it has one: where a score or the scores'
    ratio leaves the normal range the Pearson residual is ``exp(+-(log(1 - p)
    - log p) / 2)``.  A figure float64 cannot hold is infinite.

    A weighted figure is the row's float64 value wherever the product has one
    (``weighted_deviance``, ``pearson``): a unit figure that overflows is
    weighted inside its exponential.  A sum reads the held rows beside the
    others (``weighted_deviance_sum``, ``unheld_weights``), never as a
    correction to the clipped sum, which rounds a row of small weight away.
    """

    __slots__ = (
        "index",
        "y",
        "eta",
        "log_p",
        "log_q",
        "event_score",
        "non_event_score",
        "_cloglog",
        "_clipped",
    )

    def __init__(
        self,
        family: Distribution,
        link: object,
        index: NDArray,
        y: NDArray,
        eta: NDArray,
        mu: NDArray,
    ) -> None:
        self.index = index
        self.y = y
        self.eta = eta
        self.log_p, self.event_score = tail_rows(link, np.ones_like(eta), eta)[:2]
        self.log_q, non_event = tail_rows(link, np.zeros_like(eta), eta)[:2]
        # a magnitude: one that underflows is +0, whose reciprocal is +inf
        self.non_event_score = np.abs(non_event)
        self._cloglog = type(link) is CloglogLink
        # the clipped mean's unit deviance, which ``deviance_gap`` trades away
        self._clipped = np.asarray(family.deviance_unit(y, mu), dtype=np.float64)

    @property
    def deviance(self) -> NDArray:
        return -2.0 * (_by_outcome(self.y, self.log_p, self.log_q) - own_share_log_lik(self.y))

    @property
    def complement(self) -> NDArray:
        """``1 - p``."""
        return np.exp(self.log_q)

    @property
    def residual(self) -> NDArray:
        return _by_outcome(self.y, self.complement, -np.exp(self.log_p))

    @property
    def score(self) -> NDArray:
        """The likelihood's score ``dl/deta``."""
        return _by_outcome(self.y, self.event_score, -self.non_event_score)

    @property
    def pearson_residual(self) -> NDArray:
        event, non_event = self.event_score, self.non_event_score
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            ratio = event / non_event
            # the scores' ratio q / p, where float64 holds both scores and it as normal numbers
            normal = (np.minimum(event, non_event) >= _TINY) & np.isfinite(event + non_event)
            normal &= (ratio >= _TINY) & (ratio <= 1.0 / _TINY)
            half_log_odds = 0.5 * (self.log_q - self.log_p)
            odds_against = np.where(normal, np.sqrt(ratio), np.exp(half_log_odds))
            odds = np.where(normal, np.sqrt(non_event / event), np.exp(-half_log_odds))
        return _by_outcome(self.y, odds_against, -odds)

    @property
    def working_residual(self) -> NDArray:
        with np.errstate(divide="ignore", over="ignore"):
            event = 1.0 / self.non_event_score
            # the one score that overflows is the cloglog non-event's e^eta: its reciprocal is e^-eta
            event = np.where(np.isinf(self.non_event_score), np.exp(-self.eta), event)
            return _by_outcome(self.y, event, -1.0 / self.event_score)

    def _weighted_kernel(self, weights: NDArray) -> NDArray:
        """Return ``w`` times the per-trial log-likelihood kernel without the binomial coefficient.

        Computes ``y (w log p) + (1 - y) (w log(1 - p))``, returning ``-0.0`` at weight 0.
        The one term an ordinary predictor overflows is the cloglog non-event's ``log(1 - p) =
        -e^eta``, from ``eta = 709.8``: there ``w log(1 - p)`` is ``-e^(eta + log w)``, the
        row's float64 value wherever it has one.
        """
        weight = np.asarray(weights, dtype=np.float64)[self.index]
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            non_event = weight * self.log_q
            if self._cloglog:
                combined = -np.exp(self.eta + np.log(weight))
                non_event = np.where(np.isinf(self.log_q), combined, non_event)
            rows = _by_outcome(self.y, weight * self.log_p, non_event)
        return np.where(weight > 0.0, rows, -0.0)

    def weighted_log_likelihood(self, weights: NDArray) -> NDArray:
        """Return each held row's binomial log-likelihood for ``weights`` trials (0 at weight 0)."""
        from scipy.special import betaln

        rows, split = self._weighted_kernel(weights), (self.y > 0.0) & (self.y < 1.0)
        trials = np.asarray(weights, dtype=np.float64)[self.index][split]
        yes = trials * self.y[split]
        # Add log C(trials, yes) = -(betaln(yes + 1, trials - yes + 1) + log1p(trials)); 0 at 0.
        rows[split] -= betaln(yes + 1.0, trials - yes + 1.0) + np.log1p(trials)
        return rows

    def weighted_deviance(self, weights: NDArray) -> NDArray:
        """``w`` times the unit deviance, an exact 0 on a row of weight 0."""
        own = np.asarray(weights, dtype=np.float64)[self.index] * own_share_log_lik(self.y)
        with np.errstate(over="ignore"):
            return -2.0 * (self._weighted_kernel(weights) - own)

    def pearson(self, weights: NDArray) -> NDArray:
        """``sqrt(w)`` times the Pearson residual, an exact 0 on a row of weight 0.

        A residual that alone overflows or rounds to 0 is ``exp`` of half the
        log odds: the row is then one exponential of that plus ``log(w) / 2``.
        """
        weight = np.asarray(weights, dtype=np.float64)[self.index]
        with np.errstate(invalid="ignore", over="ignore", divide="ignore", under="ignore"):
            residual = self.pearson_residual
            rows = np.sqrt(weight) * residual
            far = ~np.isfinite(residual) | (residual == 0.0)
            if np.any(far):
                half_weight = 0.5 * np.log(weight)
                half_odds = 0.5 * (self.log_q - self.log_p)
                combined = _by_outcome(
                    self.y, np.exp(half_weight + half_odds), -np.exp(half_weight - half_odds)
                )
                rows = np.where(far, combined, rows)
        return np.where(weight > 0.0, rows, 0.0)

    def patched(self, rows: NDArray, held: NDArray) -> NDArray:
        """A copy of the per-row figure ``rows`` with the held rows' entries ``held``."""
        result = np.array(rows, dtype=np.float64, copy=True)
        result[self.index] = held
        return result

    def deviance_sum(self, weights: NDArray) -> float:
        """``sum w d`` over the held rows."""
        with np.errstate(over="ignore"):
            return float(np.sum(self.weighted_deviance(weights)))

    def log_likelihood_sum(self, weights: NDArray) -> float:
        """Weighted binomial log likelihood over the held rows."""
        with np.errstate(over="ignore"):
            return float(np.sum(self.weighted_log_likelihood(weights)))

    def pearson_sum(self, weights: NDArray) -> float:
        """Pearson's ``sum w (y - p)^2 / (p (1 - p))`` over the held rows."""
        with np.errstate(over="ignore"):
            return float(np.sum(self.pearson(weights) ** 2))

    def against(self, weights: NDArray) -> bool:
        """Return whether a positive-weight row among these is held against its outcome."""
        contradicts = np.where(self.eta < 0.0, self.y > 0.0, self.y < 1.0)
        return bool(np.any(contradicts & (np.asarray(weights)[self.index] > 0.0)))

    def deviance_gap(self, weights: NDArray) -> float:
        """``deviance_sum`` less the clipped mean's sum on the held rows.

        For a shape repair's merit, which holds the clipped sum and compares
        candidates; a published score sums the rows (``weighted_deviance_sum``).
        """
        weight = np.asarray(weights, dtype=np.float64)[self.index]
        carried = weight > 0.0
        with np.errstate(invalid="ignore", over="ignore"):
            exact = self.weighted_deviance(weights)[carried]
            return float(np.sum(exact - weight[carried] * self._clipped[carried]))


def unheld_weights(held: HeldRows | None, weights: NDArray) -> NDArray:
    """``weights`` with a 0 on every row of ``held``; ``weights`` itself where it is ``None``.

    A sum over the clipped means reads these and adds the held rows' own sum
    (``HeldRows.deviance_sum``, ``pearson_sum``).  Trading their clipped terms
    out of a finished sum instead loses a held row whose weighted term is
    below that sum's last place.
    """
    if held is None:
        return weights
    rest = np.array(weights, dtype=np.float64, copy=True)
    rest[held.index] = 0.0
    return rest


def weighted_deviance_sum(
    family: Distribution, y: NDArray, weights: NDArray, mu: NDArray, held: HeldRows | None
) -> float:
    """``sum w d(y, mu)`` at the clipped mean ``mu``, the rows of ``held`` read from the likelihood."""
    total = weighted_row_sum(unheld_weights(held, weights), family.deviance_unit, y, mu)
    return total if held is None else total + held.deviance_sum(weights)


def held_likelihood_rows(
    family: Distribution,
    link: Link,
    y: NDArray,
    eta_unclipped: NDArray,
    *,
    against: NDArray | None = None,
) -> HeldRows | None:
    """The likelihood's reading of the rows the clip holds at ``eta_unclipped``, or ``None``.

    ``None`` where the pair declares no tail rows or the clip holds no row.
    With ``against``, the rows' weights, also where the clip holds no
    positive-weight row against its outcome (``held_against_outcome``).
    """
    if not pair_of(family, link).tail_rows:
        return None
    eta_unclipped = np.asarray(eta_unclipped, dtype=np.float64)
    eta = stabilize_eta(eta_unclipped, link)
    mu = clip_mu(link.inverse(eta), family)
    low, high = held_rows(family, link, eta_unclipped, eta, mu)
    index = np.flatnonzero(low | high)
    if not index.size:
        return None
    y = np.asarray(y, dtype=np.float64)
    if against is not None and not np.any(
        held_against_outcome(y[index], np.asarray(against)[index], low[index], high[index])
    ):
        return None
    return HeldRows(family, link, index, y[index], eta_unclipped[index], mu[index])


def clip_may_hold(family: Distribution, link: Link, mu: NDArray) -> bool:
    """Whether the working clip may hold a row whose clipped mean is in ``mu``.

    A held row's mean is the band's edge's or one of ``clip_mu``'s bounds, and
    every link with tail rows is increasing: no mean at or past the lower
    edge's or the upper edge's means no held row, without the predictor.
    ``False`` for a pair that declares no tail rows.
    """
    if not pair_of(family, link).tail_rows:
        return False
    with np.errstate(over="ignore", under="ignore"):
        edges = stabilize_eta(np.array([-np.inf, np.inf]), link)
        low, high = clip_mu(link.inverse(edges), family)
    mu = np.asarray(mu, dtype=np.float64)
    # Written with a negated strict check so a NaN mean answers True.
    return bool(mu.size) and not (float(mu.min()) > low and float(mu.max()) < high)


def rescored_held_rows(
    family: Distribution, link: Link, y: NDArray, weights: NDArray, eta_unclipped: NDArray
) -> HeldRows | None:
    """The held rows a model re-scored at ``eta_unclipped`` reads from the likelihood, or ``None``.

    The coefficients are the ones a shape repair or an editor edit scores, or
    a fitted model's on other rows.  For a logit fit, every held row is read
    from the likelihood as soon as one held row has positive weight
    (``published_rows``); without this, a no-op editor edit would move the
    deviance by up to ``2e-7`` per held row.  For probit and cloglog, every
    held row is read from the likelihood once a positive-weight row is held
    against its outcome, as a fit ending on that state reads it.  ``None``
    otherwise: the re-scored model keeps the clipped rows.  A held row whose
    loss float64 cannot hold is read from the likelihood too, and scores
    infinity: the clipped mean would price it at ``-2 log 1e-7``, below an
    ordinary bad row.
    """
    starts_there = pair_of(family, link).starts_on_tail_rows
    held = held_likelihood_rows(
        family, link, y, eta_unclipped, against=None if starts_there else weights
    )
    if held is None or not np.any(np.asarray(weights)[held.index] > 0.0):
        return None
    return held


def scored_held_rows(
    result: object,
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    eta_unclipped: NDArray,
) -> HeldRows | None:
    """The held rows a fitted model's score on any rows reads from the likelihood, or ``None``.

    The rows may be the fit's own or others, with other responses.  A fit on
    the likelihood's rows (``on_likelihood_rows``) reads every held row there;
    any other reads them as a fit ending on these rows would
    (``rescored_held_rows``), so a probit or cloglog row held against its
    outcome, or any positive-weight held logit row, is scored at its own
    predictor and not at the clip.
    """
    if on_likelihood_rows(result):
        return held_likelihood_rows(family, link, y, eta_unclipped)
    return rescored_held_rows(family, link, y, weights, eta_unclipped)


# the null intercept's bracket doubles this many times about the offsets' median
_NULL_BRACKET_DOUBLINGS = 64
_NULL_SCORE_BOUND = 2.0**1000


def likelihood_intercept(
    family: Distribution,
    link: Link,
    y: NDArray,
    weights: NDArray,
    offset: NDArray,
    *,
    start: float | None = None,
) -> float | None:
    """The intercept that maximises the likelihood of the predictor ``intercept + offset``, or ``None``.

    The intercept ``b`` is the root of ``sum_i w_i dl_i/deta (b + offset_i)`` on
    the rows of ``tail_rows``.  Each row's log-likelihood is concave in its
    predictor (Pratt 1981, JASA 76(373)), so the sum falls in ``b`` and has one
    root, which Brent's method (1973, *Algorithms for Minimization without
    Derivatives*, ch. 4) finds inside a bracket doubled about ``start``, by
    default minus the offsets' median.  For a logit link whose positive-weight
    rows share one offset, the maximum is the logit of the weighted mean less
    that offset in closed form, with no search.  ``None`` where the pair
    declares no tail rows, the positive-weight responses are all 0 or all 1
    (no finite root), or no bracket is found.
    """
    if not pair_of(family, link).tail_rows:
        return None
    from scipy.optimize import brentq

    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    shift = np.asarray(offset, dtype=np.float64)
    carried = weights > 0.0
    response, mass, carried_shift = y[carried], weights[carried], shift[carried]
    if not (np.any(response > 0.0) and np.any(response < 1.0)):
        return None
    if type(link) is LogitLink and np.all(carried_shift == carried_shift[0]):
        # Every positive-weight row shares one predictor, so the maximum is the
        # logit of the weighted mean less that offset with no search.
        events = float(np.sum(mass * response))
        non_events = float(np.sum(mass * (1.0 - response)))
        if events > 0.0 and non_events > 0.0:
            return math.log(events) - math.log(non_events) - float(carried_shift[0])

    def score(intercept: float) -> float:
        with np.errstate(invalid="ignore", over="ignore"):
            total = float(np.sum(mass * tail_rows(link, response, intercept + carried_shift)[1]))
        # an overflowed score keeps its sign and stays a number Brent's method can bracket
        return min(max(total, -_NULL_SCORE_BOUND), _NULL_SCORE_BOUND)

    centre = -float(np.median(carried_shift)) if start is None else start
    reach = 1.0
    for _ in range(_NULL_BRACKET_DOUBLINGS):
        below, above = score(centre - reach), score(centre + reach)
        if math.isnan(below) or math.isnan(above):
            return None
        if below > 0.0 > above:
            return float(brentq(score, centre - reach, centre + reach))
        if below <= 0.0:
            centre -= reach
        if above >= 0.0:
            centre += reach
        reach *= 2.0
    return None


def likelihood_null_eta(
    family: Distribution, link: Link, y: NDArray, weights: NDArray, offset: NDArray | None
) -> NDArray | None:
    """The intercept-only model's unclipped predictor at the likelihood's maximum, or ``None``.

    ``likelihood_intercept`` plus the offsets; ``None`` where it finds no intercept.
    """
    shift = np.zeros(np.shape(y)) if offset is None else np.asarray(offset, dtype=np.float64)
    intercept = likelihood_intercept(family, link, y, weights, shift)
    return None if intercept is None else intercept + shift
