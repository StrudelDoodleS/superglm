"""Truncated and censored rows in SuperLSS fits (issue 544).

Fits are checked against direct maximum likelihood in scipy on the truncated
or censored likelihood, an independent reference; the complete-row fit of the
same rows is the unfixed behaviour each fit test also rejects.
"""

from __future__ import annotations

import functools
import math
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

from superglm import (
    GammaLS,
    GaussianLS,
    GeneralizedParetoLSS,
    LogNormalLS,
    SeparationError,
    SeparationWarning,
    SuperLSS,
    cat,
    distributional,
    s,
)
from superglm.distributional.family import COMPLETE_OBSERVATION, bounded_observation
from superglm.distributional.kernels._declared_bounds import (
    gamma_window_jets,
    gpd_window_jets,
    log_normal_window_jets,
    normal_window_jets,
)
from superglm.distributional.kernels.generalized_pareto import (
    GeneralizedParetoInitializationWarning,
)
from superglm.distributional.model import refit_dense_distributional
from superglm.distributional.observation import (
    ResponseBounds,
    resolve_response_bounds,
    unvalidated_bound_arrays,
)
from superglm.distributional.weights import (
    UnsupportedLikelihoodContractError,
    WeightContract,
    resolve_likelihood_weights,
)
from superglm.links import IdentityLink, PowerLink
from tests._oracle_store import OracleStore

_U = 2.0**-53


def _channels(jets) -> tuple:
    """A window jet as ``(value, score, hessian)``, ``None`` above its order."""
    return (*jets, *(None,) * (3 - len(jets)))


def normal_window_channels(lower, upper, location, scale, root, *, derivative_order):
    return _channels(
        normal_window_jets(lower, upper, location, scale, root, order=derivative_order)
    )


def window_rows(lower, upper, scale, shape, *, derivative_order):
    return _channels(gpd_window_jets(lower, upper, scale, shape, order=derivative_order))


def location_window(lower, upper, mu, sigma, *, derivative_order):
    theta = np.column_stack((mu, sigma))
    return _channels(
        log_normal_window_jets(lower, upper, theta, order=derivative_order, mean_form=False)
    )


def mean_window(lower, upper, mean, sigma, *, derivative_order):
    theta = np.column_stack((mean, sigma))
    return _channels(
        log_normal_window_jets(lower, upper, theta, order=derivative_order, mean_form=True)
    )


def _intercepts(n: int) -> pd.DataFrame:
    return pd.DataFrame({"one": np.ones(n)})


def _fit(family, y, *, weight_semantics="prior", **kwargs) -> dict[str, float]:
    model = SuperLSS(
        family,
        *[getattr(family, parameter.name)() for parameter in family.parameters],
        weight_semantics=weight_semantics,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_intercepts(len(y)), y, **kwargs)
    row = model.predict_parameters(_intercepts(1)).iloc[0]
    return {name: float(value) for name, value in row.items()}


def _mle(negative_log_likelihood, start) -> np.ndarray:
    result = optimize.minimize(
        negative_log_likelihood,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20_000},
    )
    assert result.success
    return result.x


# -- kernels ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lower", "upper"),
    [(-np.inf, 0.7), (-np.inf, -4.5), (1.5, np.inf), (-0.8, 2.2), (2.0, 2.4)],
)
def test_normal_window_derivatives_match_differences(lower, upper):
    mu, sigma, root = np.array([0.3]), np.array([1.4]), np.array([1.7])

    def channels(m, s_):
        return normal_window_channels(
            np.array([lower]), np.array([upper]), np.array([m]), np.array([s_]), root,
            derivative_order=2,
        )  # fmt: skip

    value, score, hessian = channels(mu[0], sigma[0])
    reference = stats.norm(mu[0], sigma[0] / root[0])
    np.testing.assert_allclose(
        value[0], np.log(reference.cdf(upper) - reference.cdf(lower)), rtol=1e-12
    )
    h = 1e-5
    for column, (dm, ds) in enumerate(((h, 0.0), (0.0, h))):
        plus = channels(mu[0] + dm, sigma[0] + ds)
        minus = channels(mu[0] - dm, sigma[0] - ds)
        np.testing.assert_allclose(
            score[0, column], (plus[0][0] - minus[0][0]) / (2 * h), rtol=1e-7, atol=1e-9
        )
        second = (plus[1][0] - minus[1][0]) / (2 * h)
        packed = (0, 1) if column == 0 else (1, 2)
        np.testing.assert_allclose(hessian[0, list(packed)], second, rtol=1e-6, atol=1e-8)


def test_generalized_pareto_window_matches_scipy_and_its_exponential_limit():
    lower, upper = np.array([0.0, 50.0, 0.0]), np.array([np.inf, 400.0, 300.0])
    scale, shape = np.full(3, 120.0), np.array([0.35, 0.2, 1e-12])
    value, _, _ = window_rows(lower, upper, scale, shape, derivative_order=2)
    law = [stats.genpareto(c=c, scale=120.0) for c in shape]
    expected = [np.log(d.sf(lo) - d.sf(hi)) for d, lo, hi in zip(law, lower, upper, strict=True)]
    np.testing.assert_allclose(value, expected, rtol=1e-12)


# -- bounded rows to order four against an mpmath oracle ---------------------
#
# Each row's bounded log-likelihood is written in closed form in mpmath (normal
# tails by ``ncdf`` read from the smaller tail, the Pareto survival
# ``(1 + xi y/psi)^(-1/xi)``) at 60 digits and differentiated by ``mp.diff``:
# orders 0-2 in the natural parameters, against ``evaluate_natural``, and 3-4 in
# the coordinates the curvature hooks take (``(mu | log m, log(sigma - floor))``
# for the normal families, natural for the Pareto under identity links).  None
# of it shares a formula with the primitives, the generated kernels, the window
# combiner or the quadrature.  Errors are in ``u`` of the row's term scale, the
# largest oracle entry of that order of either term (density or censored
# window, and truncation window), as in ``tests/test_gamma_ls_response_bounds.py``;
# each order is held to a stated multiple of ``u``, ``_ORACLE_GATE``, the
# measured worst errors kept beside it as evidence.  The rows cover the body and the far tails
# (``z = -38`` and ``+30``, both sides of ``log_ndtr_01234``'s switch at
# ``z = -1``; the Pareto at ``xi = 1e-9``, both sides of its series radius and
# far in its tail), narrow windows on both routes and one-sided windows.

_OR_INF = np.inf
# (z of y, z of lower, z of upper, side), standardised: y = mu + z sigma/root.
_NORMAL_ROWS = (
    (0.5, -_OR_INF, _OR_INF, 1),
    (-38.0, -_OR_INF, _OR_INF, -1),
    (30.0, -_OR_INF, _OR_INF, 1),
    (0.1, -0.9, 1.2, 0),
    (1.6, 1.0, _OR_INF, 0),
    (0.15 + 5e-7, 0.15, 0.15 + 1e-6, 0),
    (1.2, -_OR_INF, 1.2 + 1e-4, 1),
    (-20.01, -20.03, -20.0, 0),
    (-20.0005, -20.001, -20.0, 0),
    (-1.0, -_OR_INF, _OR_INF, -1),
    (-1.0 - 1e-7, -_OR_INF, 2.0, -1),
)
# (y, lower, upper, side, psi, xi)
_PARETO_ROWS = (
    (50.0, -_OR_INF, _OR_INF, 1, 120.0, 1e-9),
    (5000.0, -_OR_INF, _OR_INF, 1, 120.0, 0.3),
    (300.0, 100.0, _OR_INF, 0, 120.0, 0.95),
    (80.0, 20.0, 2000.0, -1, 120.0, 1e-4),
    (50.0005, 50.0, 50.001, 0, 120.0, 0.3),
    (900.0, -_OR_INF, 900.0 * (1.0 + 1e-6), 1, 120.0, 0.35),
    (1e6, -_OR_INF, _OR_INF, 1, 120.0, 0.6),
    (149.0, -_OR_INF, _OR_INF, 1, 120.0, 0.4),
    (151.0, 10.0, _OR_INF, 1, 120.0, 0.4),
)
_ORACLE_WEIGHTS = np.array([1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0])
# Per-order gates (value, score, Hessian, third, fourth), in u of the term scale: a
# few u for each of the primitives' and the chain rule's roundings, growing with the
# order as more terms enter, as tests/test_severity_primitives.py states for the
# primitives themselves.
_ORACLE_GATE = (64.0, 64.0, 128.0, 256.0, 1024.0)
# Worst measured error per order on this grid (x86-64 Linux), in u: evidence, not the gate.
_ORACLE_MEASURED = {
    "gaussian-prior": (2.17, 3.67, 7.19, 14.5, 109.0),
    "gaussian-frequency": (2.17, 3.67, 7.13, 12.1, 109.0),
    "log_normal-location": (1.19, 5.77, 5.09, 22.0, 143.0),
    "log_normal-mean": (1.7, 10.4, 8.23, 19.4, 146.0),
    "pareto": (5.95, 20.3, 51.5, 34.3, 32.9),
}


def _mp_normal_window(mp, za, zb):
    """``log(Phi(zb) - Phi(za))``, each difference taken in the smaller tail."""
    lower = mp.ncdf(za) if mp.isfinite(za) else 0
    upper = mp.ncdf(-zb) if mp.isfinite(zb) else 0
    if mp.isfinite(zb) and zb <= 0:
        return mp.log(mp.ncdf(zb) - lower)
    if mp.isfinite(za) and za >= 0:
        return mp.log(mp.ncdf(-za) - upper)
    return mp.log1p(-(lower + upper))


def _rounded(function, x) -> np.ndarray:
    """An mpmath elementary function of ``x``, rounded once to binary64 from 40 digits.

    The stored oracle answers belong to these rows, so the engine and the oracle
    read the same binary64 inputs on every platform's libm.
    """
    mp = pytest.importorskip("mpmath")
    with mp.workdps(40):
        return np.vectorize(lambda v: float(function(mp.mpf(float(v)))), otypes=[float])(x)


def _oracle_case(case: str):
    """Family, plan inputs, natural parameters, predictors and the oracle's terms per row."""
    if case == "pareto":
        family = GeneralizedParetoLSS()
    else:
        name, form = case.split("-")
        family = GaussianLS() if name == "gaussian" else LogNormalLS(parametrisation=form)
    return family, *_oracle_rows(case, getattr(family, "scale_floor", None))


def _oracle_rows(case: str, floor: float | None):
    """The rest of :func:`_oracle_case`: it names no family, so a change to one leaves the stored
    answers current."""
    mp = pytest.importorskip("mpmath")
    if case == "pareto":
        rows = _PARETO_ROWS
        y, lower, upper, side = (np.array([r[k] for r in rows]) for k in range(4))
        theta = np.array([r[4:] for r in rows])
        weights, eta = np.array([1.0, 2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0, 1.0]), theta

        def terms(i, coordinates):
            yi, lo, hi, sd = (mp.mpf(float(v)) for v in (y[i], lower[i], upper[i], side[i]))

            def log_s(c, psi, xi):
                if c == mp.inf:
                    return -mp.inf
                return -mp.log1p(xi * max(c, 0) / psi) / xi

            def window(a, b, psi, xi):
                head, tail = log_s(a, psi, xi), log_s(b, psi, xi)
                return head + mp.log(-mp.expm1(tail - head)) if mp.isfinite(tail) else head

            def first(psi, xi):
                if sd == 0:
                    return -mp.log(psi) - (1 + 1 / xi) * mp.log1p(xi * yi / psi)
                return window(yi, hi, psi, xi) if sd > 0 else window(lo, yi, psi, xi)

            out = [first]
            if mp.isfinite(lo) or mp.isfinite(hi):
                out.append(lambda psi, xi: -window(lo, hi, psi, xi))
            return out, [first]

        return y, (lower, upper, side), weights, "frequency", theta, eta, terms
    name, form = case.split("-")
    rows = _NORMAL_ROWS
    z, z_lo, z_hi, side = (np.array([r[k] for r in rows]) for k in range(4))
    weights = _ORACLE_WEIGHTS
    if name == "gaussian":
        mu, sigma = 0.3, 1.4
        semantics = form
        root = np.sqrt(weights) if form == "prior" else np.ones_like(weights)
        y, lower, upper = (mu + v * sigma / root for v in (z, z_lo, z_hi))
        theta = np.column_stack((np.full(len(z), mu), np.full(len(z), sigma)))
    else:
        mu, sigma = 0.4, 0.7
        semantics, root = "frequency", np.ones_like(weights)
        y, lower, upper = (_rounded(mp.exp, mu + v * sigma) for v in (z, z_lo, z_hi))
        first = _rounded(mp.exp, mu + 0.5 * sigma**2)[()] if form == "mean" else mu
        theta = np.column_stack((np.full(len(z), first), np.full(len(z), sigma)))
    eta = theta.copy()
    eta[:, 1] = _rounded(mp.log, sigma - floor)
    if form == "mean":
        eta[:, 0] = _rounded(mp.log, theta[:, 0])
    log_y = name == "log_normal"

    def terms(i, coordinates):
        yi, lo, hi = (mp.mpf(float(v)) for v in (y[i], lower[i], upper[i]))
        k, sd = mp.mpf(float(root[i])), int(side[i])
        if log_y:
            yi, lo, hi = mp.log(yi), (mp.log(lo) if lo > 0 else -mp.inf), mp.log(hi)

        def law(p0, p1):
            if coordinates == "natural":
                s_ = p1
                m_ = mp.log(p0) - s_**2 / 2 if form == "mean" else p0
            else:
                s_ = floor + mp.exp(p1)
                m_ = p0 - s_**2 / 2 if form == "mean" else p0
            return m_, s_

        def window(a, b, p0, p1):
            m_, s_ = law(p0, p1)
            return _mp_normal_window(mp, (a - m_) * k / s_, (b - m_) * k / s_)

        def first(p0, p1):
            if sd == 0:
                m_, s_ = law(p0, p1)
                w = (yi - m_) * k / s_
                return mp.log(k / s_) - mp.log(2 * mp.pi) / 2 - w * w / 2 - (yi if log_y else 0)
            return window(yi, hi, p0, p1) if sd > 0 else window(lo, yi, p0, p1)

        out = [first]
        if mp.isfinite(lo) or mp.isfinite(hi):
            out.append(lambda p0, p1: -window(lo, hi, p0, p1))
        return out, [first]

    return y, (lower, upper, side), weights, semantics, theta, eta, terms


def _scale_floor(case: str):
    """The scale floor the case's family applies, which enters its oracle's predictor map."""
    return getattr(_oracle_case(case)[0], "scale_floor", None)


def _live_row_partials(case: str, floor, i: int):
    """Row ``i``'s packed partials and term scales, per coordinate system."""
    mp = pytest.importorskip("mpmath")
    *_, theta, eta, terms = _oracle_rows(case, floor)
    row = {}
    with mp.workdps(60):
        systems = (("natural", theta[i]),) + ((("predictor", eta[i]),) if case != "pareto" else ())
        for coordinates, point in systems:
            at = tuple(mp.mpf(float(v)) for v in point)
            pieces, _ = terms(i, coordinates)
            per_term = [
                [[mp.diff(f, at, (k - j, j)) for j in range(k + 1)] for k in range(5)]
                for f in pieces
            ]
            total = [[sum(t[k][j] for t in per_term) for j in range(k + 1)] for k in range(5)]
            scales = [max(abs(v) for t in per_term for v in t[k]) for k in range(5)]
            row[coordinates] = (total, scales)
    return row


# The 60-digit oracle takes nearly all of this test's time and depends only on
# the case, its family's scale floor and the row, so its answers are stored
# (``tests/_oracle_store.py``); the engine-against-oracle comparison still runs.
ROW_PARTIALS = OracleStore(
    "lss_response_bounds_row_partials",
    _live_row_partials,
    depends=(
        _oracle_rows,
        _rounded,
        _mp_normal_window,
        _NORMAL_ROWS,
        _PARETO_ROWS,
        _ORACLE_WEIGHTS,
    ),
    module="tests/test_lss_response_bounds.py",
)


def test_the_stored_oracle_answers_are_current():
    ROW_PARTIALS.verify()


def _oracle_partials(case: str):
    """Per row and coordinate system, the bounded row's packed partials and term scales."""
    floor, rows = _scale_floor(case), len(_oracle_case(case)[5])
    return [ROW_PARTIALS(case, floor, i) for i in range(rows)]


@pytest.mark.parametrize("case", list(_ORACLE_MEASURED))
def test_bounded_rows_match_the_mpmath_oracle_to_order_four(case):
    family, y, (lower, upper, side), weights, semantics, theta, eta, _ = _oracle_case(case)
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(y), contract=WeightContract(semantics)
    )
    bounds = ResponseBounds.from_arrays(lower, upper, side)
    plan = family.bind_likelihood(y, resolved, bounded_observation(bounds))
    evaluation = family.evaluate_natural(y, theta, plan, derivative_order=2)
    assert np.all(evaluation.valid)
    links = (
        (IdentityLink(), IdentityLink())
        if case == "pareto"
        else tuple(parameter.default_link for parameter in family.parameters)
    )
    third = [
        family.predictor_curvature_directional_derivative(
            y, eta, np.tile(np.eye(2)[axis], (len(y), 1)), links, plan
        )
        for axis in range(2)
    ]
    pairs = ((0, 0), (0, 1), (1, 1))
    first, second = np.zeros((3, len(y), 2)), np.zeros((3, len(y), 2))
    for index, (a, b) in enumerate(pairs):
        first[index, :, a] = 1.0
        second[index, :, b] = 1.0
    fourth = family.predictor_curvature_second_directional_derivative(
        y, eta, first, second, links, plan
    )
    mass = weights if semantics == "frequency" else np.ones_like(weights)
    worst = [0.0] * 5
    for i, row in enumerate(_oracle_partials(case)):
        natural, natural_scales = row["natural"]
        higher, higher_scales = row["predictor" if case != "pareto" else "natural"]
        value = (
            evaluation.optimizing_log_likelihood[i] + evaluation.parameter_independent_carrier[i]
        )
        computed = (
            [value],
            evaluation.score[i],
            evaluation.hessian_packed[i],
            [third[axis][i, c] for axis in range(2) for c in range(3)],
            [fourth[r, i, c] for r in range(3) for c in range(3)],
        )
        exact = (
            natural[0],
            natural[1],
            natural[2],
            [-higher[3][sum((*pair, axis))] for axis in range(2) for pair in pairs],
            [-higher[4][sum((*p, *r))] for r in pairs for p in pairs],
        )
        scales = (*natural_scales[:3], *higher_scales[3:])
        for order, (got, want) in enumerate(zip(computed, exact, strict=True)):
            error = max(abs(float(g) - float(mass[i] * e)) for g, e in zip(got, want, strict=True))
            worst[order] = max(worst[order], error / float(mass[i] * scales[order]) / _U)
    for order, (error, gate) in enumerate(zip(worst, _ORACLE_GATE, strict=True)):
        assert error <= gate, (order, error)


# -- fits against direct maximum likelihood ---------------------------------


def test_truncated_log_normal_body_recovers_the_parent_law():
    rng = np.random.default_rng(544)
    mu, sigma = 8.0, 1.2
    y = np.exp(rng.normal(mu, sigma, 20_000))
    u = float(np.exp(mu + sigma * stats.norm.ppf(0.9)))
    body = y[y <= u]
    family = LogNormalLS(parametrisation="location")

    fitted = _fit(family, body, truncation=(None, u))
    reference = _mle(
        lambda t: (
            -(
                stats.norm.logpdf(np.log(body), t[0], np.exp(t[1]))
                - stats.norm.logcdf(np.log(u), t[0], np.exp(t[1]))
            ).sum()
        ),
        [7.5, 0.0],
    )
    assert fitted["location"] == pytest.approx(reference[0], rel=1e-6)
    assert fitted["scale"] == pytest.approx(np.exp(reference[1]), rel=1e-5)
    # The complete-row reading of the same rows is the bias this fixes.
    complete = _fit(family, body)
    assert complete["scale"] < 0.9 * fitted["scale"]

    mean_form = _fit(LogNormalLS(), body, truncation=(None, u))
    implied = np.log(mean_form["mean"]) - 0.5 * mean_form["scale"] ** 2
    assert implied == pytest.approx(fitted["location"], rel=1e-6)


def test_censored_log_normal_at_a_policy_limit_recovers_the_parent_law():
    rng = np.random.default_rng(545)
    y = np.exp(rng.normal(8.0, 1.2, 20_000))
    limit = float(np.quantile(y, 0.85))
    paid = np.minimum(y, limit)
    hit = y >= limit
    family = LogNormalLS(parametrisation="location")

    fitted = _fit(family, paid, censored=hit)
    reference = _mle(
        lambda t: (
            -(
                stats.norm.logpdf(np.log(paid[~hit]), t[0], np.exp(t[1])).sum()
                + hit.sum() * stats.norm.logsf(np.log(limit), t[0], np.exp(t[1]))
            )
        ),
        [7.5, 0.0],
    )
    assert fitted["location"] == pytest.approx(reference[0], rel=1e-6)
    assert fitted["scale"] == pytest.approx(np.exp(reference[1]), rel=1e-5)
    assert _fit(family, paid)["scale"] < 0.9 * fitted["scale"]


def test_gaussian_two_sided_truncation_under_prior_weights():
    rng = np.random.default_rng(546)
    weights = rng.choice([0.5, 1.0, 2.0], 30_000)
    y = rng.normal(1.0, 2.0 / np.sqrt(weights))
    keep = (y > -1.0) & (y <= 4.0)
    y, weights = y[keep], weights[keep]

    fitted = _fit(GaussianLS(), y, sample_weight=weights, truncation=(-1.0, 4.0))

    def negative(t):
        scale = np.exp(t[1]) / np.sqrt(weights)
        window = stats.norm.cdf(4.0, t[0], scale) - stats.norm.cdf(-1.0, t[0], scale)
        return -(stats.norm.logpdf(y, t[0], scale) - np.log(window)).sum()

    reference = _mle(negative, [1.0, 0.5])
    assert fitted["location"] == pytest.approx(reference[0], rel=1e-5)
    assert fitted["scale"] == pytest.approx(np.exp(reference[1]), rel=1e-5)


def test_left_censored_gaussian_is_tobit():
    rng = np.random.default_rng(547)
    latent = rng.normal(1.0, 2.0, 20_000)
    y = np.maximum(latent, 0.0)
    low = latent <= 0.0
    fitted = _fit(GaussianLS(), y, censored=np.where(low, "left", "none"))
    reference = _mle(
        lambda t: (
            -(
                stats.norm.logpdf(y[~low], t[0], np.exp(t[1])).sum()
                + low.sum() * stats.norm.logcdf(0.0, t[0], np.exp(t[1]))
            )
        ),
        [1.0, 0.5],
    )
    assert fitted["location"] == pytest.approx(reference[0], rel=1e-6)
    assert fitted["scale"] == pytest.approx(np.exp(reference[1]), rel=1e-6)


def test_generalized_pareto_censored_at_a_limit_keeps_its_tail_shape():
    rng = np.random.default_rng(548)
    excess = stats.genpareto(c=0.3, scale=1000.0).rvs(20_000, random_state=rng)
    limit = 4000.0
    paid = np.minimum(excess, limit)
    hit = excess >= limit
    fitted = _fit(GeneralizedParetoLSS(), paid, censored=hit)
    reference = _mle(
        lambda t: (
            -(
                stats.genpareto.logpdf(paid[~hit], t[1], scale=np.exp(t[0])).sum()
                + hit.sum() * stats.genpareto.logsf(limit, t[1], scale=np.exp(t[0]))
            )
        ),
        [7.0, 0.2],
    )
    assert fitted["scale"] == pytest.approx(np.exp(reference[0]), rel=1e-5)
    assert fitted["shape"] == pytest.approx(reference[1], rel=1e-4)
    assert _fit(GeneralizedParetoLSS(), paid)["shape"] < 0.5 * fitted["shape"]


def test_the_flag_decides_which_rows_are_censored_not_equality():
    # A capped payment computed as paid / share can land a rounding short of
    # its limit, and a complete claim can sit exactly on a round limit.
    rng = np.random.default_rng(572)
    excess = stats.genpareto(c=0.3, scale=1000.0).rvs(6_000, random_state=rng)
    limit = 4000.0
    capped = excess >= limit
    paid = np.minimum(excess, limit)
    short = np.flatnonzero(capped)[::2]
    paid[short] = np.nextafter(limit, 0.0)
    at_limit = np.flatnonzero(~capped)[:5]
    paid[at_limit] = limit
    family = GeneralizedParetoLSS()
    model = SuperLSS(family, family.scale(), family.shape())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_intercepts(len(paid)), paid, censored=capped)
    assert model._require_fitted().fit_state.censored_row_count == int(capped.sum())
    reference = _mle(
        lambda t: (
            -(
                stats.genpareto.logpdf(paid[~capped], t[1], scale=np.exp(t[0])).sum()
                + stats.genpareto.logsf(paid[capped], t[1], scale=np.exp(t[0])).sum()
            )
        ),
        [7.0, 0.2],
    )
    row = model.predict_parameters(_intercepts(1)).iloc[0]
    assert row["scale"] == pytest.approx(np.exp(reference[0]), rel=1e-5)
    assert row["shape"] == pytest.approx(reference[1], rel=1e-4)


def test_frequency_weights_replicate_bounded_rows():
    rng = np.random.default_rng(549)
    y = np.exp(rng.normal(0.0, 1.0, 3_000))
    y = y[y > 0.05]
    limit = float(np.quantile(y, 0.8))
    paid = np.minimum(y, limit)
    counts = rng.integers(1, 4, len(paid)).astype(float)
    family = LogNormalLS(parametrisation="location")
    weighted = _fit(
        family, paid, weight_semantics="frequency", sample_weight=counts,
        censored=y >= limit, truncation=(0.05, None),
    )  # fmt: skip
    expanded = np.repeat(paid, counts.astype(int))
    expanded_flags = np.repeat(y >= limit, counts.astype(int))
    repeated = _fit(family, expanded, censored=expanded_flags, truncation=(0.05, None))
    for name in ("location", "scale"):
        assert weighted[name] == pytest.approx(repeated[name], rel=1e-7)


def test_per_row_bounds_and_zero_weight_rows_follow_the_retained_rows():
    rng = np.random.default_rng(550)
    y = np.exp(rng.normal(1.0, 0.8, 4_000))
    limits = np.where(np.arange(len(y)) % 2 == 0, 3.0, 6.0)
    paid = np.minimum(y, limits)
    weights = np.ones(len(y))
    weights[:10] = 0.0
    censored = np.where(y >= limits, "right", "none").astype(object)
    # Dropped rows may carry any flags and bounds; their values are never read.
    flags_with_junk = censored.copy()
    flags_with_junk[:10] = [np.nan, None, pd.NA, "Right", 2.5, "x", 1, np.nan, None, "?"]
    lower_with_junk = np.where(np.arange(len(y)) < 10, np.nan, -np.inf)
    family = LogNormalLS(parametrisation="location")
    dropped = _fit(
        family, paid, sample_weight=weights, censored=flags_with_junk,
        truncation=(lower_with_junk, None),
    )  # fmt: skip
    reference = _fit(family, paid[10:], censored=censored[10:])
    assert dropped == pytest.approx(reference, rel=1e-10)


@pytest.mark.parametrize(
    "column",
    [list, np.array, functools.partial(pd.Series, dtype="Float64")],
    ids=["list", "object", "Float64"],
)
@pytest.mark.parametrize("missing", [pd.NA, np.nan, None], ids=["NA", "NaN", "None"])
def test_a_missing_bound_is_read_only_on_a_retained_row(column, missing):
    y = np.arange(-2.0, 3.0)
    weights = [0.0, 1.0, 1.0, 1.0, 1.0]
    family = GaussianLS()

    def bounds(limit, row):
        values = [limit] * 5
        values[row] = missing
        return column(values)

    dropped = _fit(family, y, sample_weight=weights, truncation=(bounds(-3.0, 0), None))
    assert dropped == pytest.approx(_fit(family, y[1:], truncation=(-3.0, None)), rel=1e-12)
    with pytest.raises(ValueError, match=r"1 row\(s\) have a missing .*first at input row 1"):
        _fit(family, y, sample_weight=weights, truncation=(None, bounds(3.0, 1)))


def test_flags_on_rows_the_fit_drops_are_never_read():
    # Rows 0 and 5 carry zero weight and invalid flags; the fit, its scores
    # and its residuals are those of the retained rows alone.
    rng = np.random.default_rng(573)
    y = rng.normal(0.0, 1.0, 400)
    paid = np.minimum(y, 1.0)
    flags = (y >= 1.0).astype(object)
    weights = np.ones(len(y))
    weights[[0, 5]] = 0.0
    keep = weights > 0
    junk = flags.copy()
    junk[[0, 5]] = [np.nan, "Right"]
    family = GaussianLS()
    dropped = _fit(family, paid, sample_weight=weights, censored=junk)
    assert dropped == pytest.approx(_fit(family, paid[keep], censored=flags[keep]), rel=1e-10)

    model = SuperLSS(family, family.location(), family.scale())
    model.fit(_intercepts(int(keep.sum())), paid[keep], censored=flags[keep])
    scores = model.scores(
        _intercepts(len(y)), paid, sample_weight=weights, censored=junk, which=("log",)
    )
    retained = model.scores(_intercepts(int(keep.sum())), paid[keep], censored=flags[keep],
                            which=("log",))  # fmt: skip
    np.testing.assert_allclose(scores["log"].to_numpy()[keep], retained["log"].to_numpy())
    residuals = model.residuals(_intercepts(len(y)), paid, sample_weight=weights, censored=junk)
    reference = model.residuals(_intercepts(int(keep.sum())), paid[keep], censored=flags[keep])
    np.testing.assert_allclose(residuals, reference)


# -- smoothing, inference and persistence ------------------------------------


def _smooth_problem(n=6_000, seed=551):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = np.exp(rng.normal(1.0 + np.sin(5.0 * x), 0.6))
    limit = float(np.quantile(y, 0.9))
    return pd.DataFrame({"x": x}), np.minimum(y, limit), y >= limit


@pytest.mark.parametrize("outer", ["efs", "efs+newton"])
def test_fit_reml_with_censored_rows_lifts_the_curve_where_the_limit_bites(outer):
    X, paid, censored = _smooth_problem()
    family = LogNormalLS(parametrisation="location")
    model = SuperLSS(family, family.location(s("x")), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, paid, censored=censored, outer=outer)
    state = model._require_fitted().fit_state
    assert state.censored_row_count == int(np.count_nonzero(censored))
    assert state.truncated_row_count == 0
    complete = SuperLSS(family, family.location(s("x")), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        complete.fit_reml(X, paid, outer=outer)
    grid = pd.DataFrame({"x": np.linspace(0.05, 0.95, 7)})
    # Censoring lifts the fitted curve where the limit bites.
    assert np.all(
        model.predict_parameters(grid)["scale"].to_numpy()
        > complete.predict_parameters(grid)["scale"].to_numpy()
    )


_HOOKS = (
    "predictor_curvature_directional_derivative",
    "predictor_curvature_second_directional_derivative",
)


def _censored_smooth_case(case: str):
    """A smooth fit with its top decile censored, for each bounded family and form."""
    if case == "pareto":
        rng = np.random.default_rng(565)
        x = rng.uniform(0.0, 3.0, 4_000)
        y = stats.genpareto(c=0.3, scale=1000.0 * np.exp(0.5 * np.sin(2.0 * x))).rvs(
            len(x), random_state=rng
        )
        family = GeneralizedParetoLSS()
        predictors = (family.scale(s("x")), family.shape())
    else:
        X, y, _ = _smooth_problem(n=4_000, seed=565)
        x = X["x"].to_numpy()
        if case == "gaussian":
            family = GaussianLS()
            y = np.log(y)
        else:
            family = LogNormalLS(parametrisation=case.removeprefix("log_normal_"))
        first = family.mean if case == "log_normal_mean" else family.location
        predictors = (first(s("x")), family.scale())
    limit = float(np.quantile(y, 0.9))
    return pd.DataFrame({"x": x}), np.minimum(y, limit), y >= limit, family, predictors


@pytest.mark.parametrize("case", ["gaussian", "log_normal_location", "log_normal_mean", "pareto"])
def test_fit_reml_with_censored_rows_takes_the_analytic_laml_derivatives(case, monkeypatch):
    X, paid, censored, family, predictors = _censored_smooth_case(case)
    calls = {name: [] for name in _HOOKS}

    def counted(name):
        hook = getattr(type(family), name)

        def wrapper(self, *args, **kwargs):
            result = hook(self, *args, **kwargs)
            calls[name].append(args[-1].observation.is_complete)
            return result

        return wrapper

    def fitted():
        model = SuperLSS(family, *predictors)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(X, paid, censored=censored, outer="efs+newton")
        grid = pd.DataFrame({"x": np.linspace(0.1, 0.9 * X["x"].max(), 7)})
        return model.predict_parameters(grid).to_numpy()

    with monkeypatch.context() as patch:
        for name in _HOOKS:
            patch.setattr(type(family), name, counted(name))
        analytic = fitted()
    # Each analytic hook returned on the bounded plan; none was refused.
    assert all(made and not any(made) for made in calls.values()), calls

    def refuse(*args, **kwargs):
        raise UnsupportedLikelihoodContractError("differenced route")

    for name in _HOOKS:
        monkeypatch.setattr(type(family), name, refuse)
    np.testing.assert_allclose(analytic, fitted(), rtol=1e-5)


def test_a_truncated_fit_with_repeated_sparse_responses_converges():
    """A truncated Gamma fit with repeated responses at rare ages fails to converge or drifts.

    Starting at 0.1 drives the spread curve towards zero at rare ages, leaving an unconverged
    fit or predicted means more than 5% from the complete fit even though the high truncation
    bound drops few rows.
    """
    rng = np.random.default_rng(1)
    age = np.clip(18 + rng.gamma(3.0, 9.0, 400), 18.0, 99.0).round()
    X = pd.DataFrame({"age": age, "z": rng.uniform(size=400)})
    spread = 0.8 * np.exp(0.2 * X["z"].to_numpy())
    amount = rng.gamma(1 / spread**2, 1000.0 * np.exp(0.3 * np.sin(age / 15.0)) * spread**2)
    amount = np.where((rng.uniform(size=400) < 0.3) | (age > 80), 1200.0, amount)
    kept = amount <= 8000.0
    X, y = X[kept].reset_index(drop=True), amount[kept]
    law = GammaLS()
    truncated, complete = (
        SuperLSS(
            law, law.mean(s("age", k=8), s("z", k=6)), law.scale(s("age", k=6), s("z", k=6))
        ).fit_reml(X, y, truncation=limits)
        for limits in ((None, 8000.0), None)
    )
    assert truncated.result_.converged
    np.testing.assert_allclose(truncated.predict(X), complete.predict(X), rtol=0.05)


def test_a_truncated_fit_draws_no_spike_where_rows_are_few():
    """A truncated fit with sparse upper ages draws a spike in a constant spread curve.

    On 2,000 log-normal responses cut at 5,000 with constant spread and 1% of rows above age 24,
    searching from 0.1 alone stops on a poorer objective whose fitted spread varies 150-fold where
    rows are few.
    """
    rng = np.random.default_rng(121)
    age = np.where(
        rng.random(2000) < 0.99,
        np.minimum(rng.gamma(2.0, 4.0, 2000), 24),
        rng.uniform(24, 90, 2000),
    ).round()
    rng.random(2000)
    mean = 1000 * np.exp(-0.01 * np.minimum(age, 20))
    amount = mean * np.exp(0.75 * rng.normal(size=2000) - 0.75**2 / 2)
    kept = amount <= 5000.0
    law = LogNormalLS()
    model = SuperLSS(
        law, law.mean(s("age", kind="cr", k=6)), law.scale(s("age", kind="cr", k=6))
    ).fit_reml(pd.DataFrame({"age": age[kept]}), amount[kept], truncation=(None, 5000.0))
    assert model.result_.converged
    spread = model.predict_parameters(pd.DataFrame({"age": np.arange(91.0)}))["scale"]
    assert spread.max() < 1.5 * spread.min()
    # Diagnostic work totals include both searches, not only the kept one.
    kept, work = model._model.smoothing, model.diagnose().profile
    assert work.coefficient_fits > len(kept.coefficient_fits)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("case", ["half the rows truncated", "most rows censored"])
def test_heavily_bounded_rows_keep_a_curve_a_smoother_start_would_flatten(case):
    """Pin that truncated or censored fits keep searching from 0.1 alongside the scaled start.

    Using the complete-row data-scaled start alone converges with a real wave flattened away on
    these heavily bounded rows (RMSE 0.46 to 0.51, against below 0.25).
    """
    if case == "half the rows truncated":
        rng = np.random.default_rng(3)
        x = rng.random(1200)
        mean = np.exp(0.65 * np.sin(7 * np.pi * x))
        y = rng.gamma(1 / 0.55**2, mean * 0.55**2)
        kept = y > 1.0
        X, y, truth = pd.DataFrame({"x": x[kept]}), y[kept], mean[kept]
        law, bounds = GammaLS(), {"truncation": (1.0, None)}
        terms = (law.mean(s("x", k=10)), law.scale())
    else:
        rng = np.random.default_rng(29)
        x = rng.random(400)
        truth = 0.65 * np.sin(7 * np.pi * x)
        whole = truth + 0.55 * rng.normal(size=len(x))
        X, y = pd.DataFrame({"x": x}), np.minimum(whole, -0.8)
        law, bounds = GaussianLS(), {"censored": whole > -0.8}
        terms = (law.location(s("x", k=12)), law.scale())
    model = SuperLSS(law, *terms).fit_reml(X, y, **bounds)
    assert model.result_.converged
    error = np.sqrt(np.mean((np.asarray(model.predict(X)) - truth) ** 2))
    assert error < 0.25


def test_a_censored_pareto_tail_with_a_smooth_scale_recovers_the_law_under_reml():
    rng = np.random.default_rng(544)
    n = 8_000
    x = rng.uniform(0.0, 3.0, n)

    def true_scale(values):
        return 1000.0 * np.exp(0.5 * np.sin(2.0 * values))

    excess = stats.genpareto(c=0.3, scale=true_scale(x)).rvs(n, random_state=rng)
    paid = np.minimum(excess, 6000.0)
    censored = excess > 6000.0
    X, grid = pd.DataFrame({"x": x}), pd.DataFrame({"x": np.linspace(0.1, 2.9, 15)})

    def fitted(flags):
        family = GeneralizedParetoLSS()
        model = SuperLSS(family, family.scale(s("x")), family.shape())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(X, paid, censored=flags)
        row = model.predict_parameters(grid)
        error = np.abs(row["scale"].to_numpy() / true_scale(grid["x"].to_numpy()) - 1.0)
        return float(row["shape"].iloc[0]), error

    shape, error = fitted(censored)
    # The shape's standard error here is about 0.017; 0.07 is about four of
    # them.  The smooth's pointwise sampling error is a few percent.
    assert abs(shape - 0.3) < 0.07
    assert error.max() < 0.2 and error.mean() < 0.07
    # Reading the capped rows as complete thins the tail well beyond that.
    complete_shape, complete_error = fitted(None)
    assert abs(complete_shape - 0.3) > 0.14
    assert complete_error.mean() > 2.0 * error.mean()


def test_bounded_fit_survives_pickling_and_replays_its_corrected_covariance():
    X, paid, censored = _smooth_problem(n=3_000, seed=552)
    family = LogNormalLS(parametrisation="location")
    model = SuperLSS(family, family.location(s("x")), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, paid, censored=censored)
        restored = pickle.loads(pickle.dumps(model))
        draws = restored.posterior_draws(50, covariance="corrected")
    assert draws.covariance_kind == "corrected"
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_discrete_gaussian_binds_bounded_rows_eagerly():
    rng = np.random.default_rng(553)
    x = rng.uniform(0.0, 1.0, 6_000)
    y = rng.normal(np.sin(4.0 * x), 0.5)
    keep = y > -0.5
    X, y = pd.DataFrame({"x": x[keep]}), y[keep]
    family = GaussianLS()
    fits = []
    for discrete in (False, True):
        model = SuperLSS(family, family.location(s("x")), family.scale(), discrete=discrete)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(X, y, truncation=(-0.5, None))
        fits.append(model.predict(X))
    np.testing.assert_allclose(fits[0], fits[1], rtol=0.0, atol=2e-2)


# -- contract and input validation ------------------------------------------


def _bounds(lower, upper, side):
    return ResponseBounds.from_arrays(
        np.asarray(lower, float), np.asarray(upper, float), np.asarray(side)
    )


def test_bounded_plans_hash_their_bounds_and_slice_them():
    family = LogNormalLS()
    y = np.array([1.0, 2.0, 2.5, 4.0])
    weights = resolve_likelihood_weights(None, n_observations=4, contract=WeightContract("prior"))
    bounds = _bounds([-np.inf] * 4, [5.0, 5.0, 3.0, 6.0], [0, 0, 1, 0])
    plan = family.bind_likelihood(y, weights, bounded_observation(bounds))
    complete = family.bind_likelihood(y, weights, COMPLETE_OBSERVATION)
    other = family.bind_likelihood(
        y, weights, bounded_observation(_bounds([-np.inf] * 4, [5.0, 5.0, 3.0, 7.0], [0, 0, 1, 0]))
    )
    assert len({plan.plan_identifier, complete.plan_identifier, other.plan_identifier}) == 3
    # A censored row has no density, so no parameter-free carrier either.
    assert plan.parameter_independent_carrier[2] == 0.0
    assert complete.parameter_independent_carrier[2] != 0.0
    child = plan.take(np.array([2, 3]))
    assert child.observation.bounds == _bounds([-np.inf] * 2, [3.0, 6.0], [1, 0])
    with pytest.raises(UnsupportedLikelihoodContractError):
        family.expected_information_natural(np.ones((4, 2)), plan)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"truncation": (None, 5.0)},
        {"censored": [False, True, False, False]},
    ],
)
def test_families_without_bounds_refuse_them_plainly(kwargs):
    class CompleteOnlyGaussian(GaussianLS):
        @property
        def capabilities(self):
            return replace(super().capabilities, censored_response=False)

    with pytest.raises(UnsupportedLikelihoodContractError, match="does not fit truncated"):
        _fit(CompleteOnlyGaussian(), np.array([1.0, 2.0, 3.0, 4.0]), **kwargs)


def test_fisher_coefficient_curvature_is_refused_for_bounded_rows():
    family = GaussianLS()
    model = SuperLSS(family, family.location(), family.scale(), coefficient_curvature="fisher")
    y = np.linspace(-1.0, 1.0, 50)
    with pytest.raises(ValueError, match="truncated or censored rows"):
        model.fit(_intercepts(50), y, truncation=(-2.0, 2.0))


def test_bounds_that_change_no_row_leave_the_fit_complete():
    rng = np.random.default_rng(554)
    y = rng.normal(0.0, 1.0, 500)
    family = GaussianLS()
    open_fit = SuperLSS(family, family.location(), family.scale()).fit(
        _intercepts(500), y, censored=np.zeros(500, dtype=bool), truncation=(None, None)
    )
    plain = SuperLSS(family, family.location(), family.scale()).fit(_intercepts(500), y)
    assert (
        open_fit._require_fitted().fit_state.family_likelihood_plan_identifier
        == plain._require_fitted().fit_state.family_likelihood_plan_identifier
    )


@pytest.mark.parametrize(
    ("truncation", "censored", "message"),
    [
        ((None, 1.5), None, "outside the truncation bounds"),
        ((2.0, 1.0), None, "lower bound at or above"),
        ((None, np.nan), None, "missing"),
        ((None, 3.0), [False, False, True], "right-censored at or above"),
        ((None, [3.0, 3.0]), None, "one number per row"),
        ((1.0,), None, "pair"),
    ],
)
def test_invalid_bounds_name_the_problem(truncation, censored, message):
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises((ValueError, TypeError), match=message):
        _fit(GaussianLS(), y, truncation=truncation, censored=censored)


def test_resolution_takes_each_side_from_the_flag():
    y = np.array([1.0, 2.0, 5.0, 0.0])
    arrays = unvalidated_bound_arrays(None, ["none", False, "right", "left"], 4)
    bounds = resolve_response_bounds(y, arrays, np.arange(4))
    assert bounds is not None
    np.testing.assert_array_equal(bounds.side, [0, 0, 1, -1])
    np.testing.assert_array_equal(bounds.lower, np.full(4, -np.inf))
    np.testing.assert_array_equal(bounds.upper, np.full(4, np.inf))


@pytest.mark.parametrize(
    ("censored", "error", "message"),
    [
        ([True, False], ValueError, r"shape \(2,\) for 3 rows; pass one flag per row"),
        (["right", "Right", "none"], ValueError, r"unknown flag 'Right' .*first at input row 1"),
        ([True, "False", False], ValueError, r"unknown flag 'False' .*first at input row 1"),
        (np.array([1.0, np.nan, 0.0]), ValueError, r"missing \(NaN, NA or None\) .*input row 1"),
        (pd.Series([True, None, False], dtype="boolean"), ValueError, r"missing .*input row 1"),
        # A nullable column's missing values arrive as None: never "not censored".
        (pd.Series([True, None, False]), ValueError, r"missing .*first at input row 1"),
        (["right", None, "none"], ValueError, r"missing .*first at input row 1"),
        (np.array([1, 0, 0]), TypeError, "values, which do not say which rows are censored"),
        (np.array([1.0, 0.0, 0.0]), TypeError, "for example censored=\\(flag == 1\\)"),
        # A numeric list stays numeric, so it gets the hint numeric arrays get.
        ([0, 1, 0], TypeError, "for example censored=\\(flag == 1\\)"),
        ([True, 0.5, False], TypeError, "for example censored=\\(flag == 1\\)"),
        ([True, np.nan, False], ValueError, r"missing \(NaN, NA or None\) .*input row 1"),
    ],
)
def test_invalid_censored_flags_name_the_problem(censored, error, message):
    with pytest.raises(error, match=message):
        _fit(GaussianLS(), np.array([1.0, 2.0, 3.0]), censored=censored)


def test_a_mixed_list_of_flags_is_read_entry_by_entry():
    # NumPy would promote [False, "left"] to the strings ['False', 'left'].
    rng = np.random.default_rng(574)
    y = rng.normal(0.0, 1.0, 200)
    mixed = [False, "left", True, "none"] * 50
    labels = np.array(["none", "left", "right", "none"] * 50)
    family = GaussianLS()
    assert _fit(family, y, censored=mixed) == pytest.approx(
        _fit(family, y, censored=labels), rel=1e-12
    )
    assert _fit(family, y, censored=tuple(mixed)) == pytest.approx(
        _fit(family, y, censored=labels), rel=1e-12
    )


@pytest.mark.parametrize(
    ("y", "truncation", "censored", "message"),
    [
        ([1.0, 2.0, 3.0], (1.0, None), ["left", "none", "none"], "are left-censored at or below"),
        ([1.0, 2.0, 3.0], (None, 3.0), [False, False, True], "are right-censored at or above"),
        (
            [1.0, 2.0, np.inf],
            None,
            [False, False, True],
            "are censored but have no finite response",
        ),
    ],
)
def test_censored_rows_that_observed_nothing_are_refused(y, truncation, censored, message):
    with pytest.raises(ValueError, match=rf"1 row\(s\) {message}"):
        _fit(GaussianLS(), np.array(y), truncation=truncation, censored=censored)


# -- diagnostics read bounded rows ------------------------------------------


def _bounded_model(y, **bounds) -> SuperLSS:
    family = LogNormalLS(parametrisation="location")
    model = SuperLSS(family, family.location(), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_intercepts(len(y)), y, **bounds)
    return model


def _truncated_body(n: int, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    y = np.exp(rng.normal(8.0, 1.2, n))
    u = float(np.exp(8.0 + 1.2 * stats.norm.ppf(0.9)))
    return y[y <= u], u


def test_truncated_pit_is_uniform_only_when_the_bounds_are_passed():
    body, u = _truncated_body(5_600, seed=560)
    model = _bounded_model(body, truncation=(None, u))
    X = _intercepts(len(body))

    read = model.residuals(X, body, kind="pit", truncation=(None, u))
    assert stats.kstest(read, "uniform").pvalue > 1e-3
    with pytest.warns(UserWarning, match="reads every row it is given as complete"):
        unread = model.residuals(X, body, kind="pit")
    # Read as complete, a body cut at the 90th percentile stops short of 0.9.
    assert stats.kstest(unread, "uniform").pvalue < 1e-6


def test_censored_rows_are_randomised_within_their_interval():
    rng = np.random.default_rng(561)
    y = np.exp(rng.normal(8.0, 1.2, 4_000))
    limit = float(np.quantile(y, 0.8))
    paid = np.minimum(y, limit)
    hit = y >= limit
    model = _bounded_model(paid, censored=hit)
    X = _intercepts(len(paid))

    payload = model.residual_set(X, paid, censored=hit)
    row = model.predict_parameters(_intercepts(1)).iloc[0]
    at_limit = stats.norm.cdf(np.log(limit), row["location"], row["scale"])
    assert payload.randomised_rows == hit.sum()
    assert np.all(payload.pit[hit] >= at_limit - 1e-12)
    assert np.all(payload.pit[~hit] == payload.pit_upper[~hit])
    assert stats.kstest(payload.pit, "uniform").pvalue > 1e-3
    # The Q-Q envelope validates the same bounded evaluation.
    qq = model.plot_data("qq", X=X, y=paid, censored=hit, n_sim=20)
    assert qq["n_rows"] == len(paid)


def test_bounded_log_score_is_the_bounded_log_likelihood():
    body, u = _truncated_body(3_000, seed=562)
    cap = float(np.quantile(body, 0.7))
    paid = np.minimum(body, cap)
    capped = body >= cap
    bounds = {"truncation": (None, u), "censored": capped}
    model = _bounded_model(paid, **bounds)
    row = model.predict_parameters(_intercepts(1)).iloc[0]
    mu, sigma = row["location"], row["scale"]

    scores = model.scores(_intercepts(len(paid)), paid, which=("log",), **bounds)["log"]
    window = stats.norm.logcdf(np.log(u), mu, sigma)
    observed = stats.norm.logpdf(np.log(paid), mu, sigma) - np.log(paid) - window
    beyond = np.log(stats.norm.cdf(np.log(u), mu, sigma) - stats.norm.cdf(np.log(cap), mu, sigma))
    expected = -np.where(capped, beyond - window, observed)
    np.testing.assert_allclose(scores.to_numpy(), expected, rtol=1e-10, atol=1e-10)


def test_crps_refuses_bounded_rows_and_names_the_log_score():
    body, u = _truncated_body(500, seed=563)
    model = _bounded_model(body, truncation=(None, u))
    X = _intercepts(len(body))
    with pytest.raises(NotImplementedError, match="log score supports"):
        model.scores(X, body, truncation=(None, u))
    with pytest.raises(NotImplementedError, match="log score supports"):
        model.scores(X, body, which=("log",), thresholds=(1.0,), truncation=(None, u))
    assert np.all(np.isfinite(model.scores(X, body, which=("log",), truncation=(None, u))["log"]))


def test_diagnostics_warn_once_when_a_bounded_fit_gets_no_bounds():
    body, u = _truncated_body(800, seed=564)
    X = _intercepts(len(body)).assign(x=np.linspace(0.0, 1.0, len(body)))
    bounded = _bounded_model(body, truncation=(None, u))
    complete = _bounded_model(body)

    with pytest.warns(UserWarning, match="fitted with .* truncated and 0 censored rows") as seen:
        bounded.check(X, body, "x", truncation=None)
    assert len(seen) == 1
    with pytest.warns(UserWarning, match="actual_expected reads every row"):
        bounded.actual_expected(X, body, "x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bounded.check(X, body, "x", truncation=(None, u))
        complete.check(X, body, "x")
        complete.residuals(X, body)


# -- review regressions -------------------------------------------------------


def _intercept_gaussian(n=2_000, seed=560):
    rng = np.random.default_rng(seed)
    family = GaussianLS()
    model = SuperLSS(family, family.location(), family.scale())
    model.fit(_intercepts(n), rng.normal(0.0, 1.0, n))
    row = model.predict_parameters(_intercepts(1)).iloc[0]
    return model, float(row["location"]), float(row["scale"])


@pytest.mark.parametrize(("start", "position"), [(9.0, 9.01), (9.0, 9.1), (8.0, 8.1), (5.0, 5.1)])
def test_pit_of_a_row_truncated_far_in_the_upper_tail_keeps_its_window(start, position):
    # The window's mass is a difference of CDF values that both round to one
    # beyond about 8 sd; the PIT must come from the survival side instead.
    model, mu, sigma = _intercept_gaussian()
    lower, y = mu + start * sigma, mu + position * sigma
    residuals = model.residual_set(_intercepts(1), np.array([y]), truncation=(lower, None))
    law = stats.norm(mu, sigma)
    expected = 1.0 - law.sf(y) / law.sf(lower)
    assert residuals.pit[0] == pytest.approx(expected, rel=1e-9)


def test_bounds_with_no_effect_on_the_support_leave_the_fit_complete():
    y = np.exp(np.linspace(-1.0, 1.0, 30))
    family = LogNormalLS(parametrisation="location")

    def fitted(**kwargs):
        model = SuperLSS(family, family.location(), family.scale(), coefficient_curvature="fisher")
        return model.fit(_intercepts(30), y, **kwargs)

    no_op = fitted(truncation=(0.0, None))
    plain = fitted()
    state = no_op._require_fitted().fit_state
    assert state.truncated_row_count == 0
    assert (
        state.family_likelihood_plan_identifier
        == plain._require_fitted().fit_state.family_likelihood_plan_identifier
    )
    # Scoring reads the bounds on the support too, so the CRPS stays available.
    table = no_op.scores(_intercepts(30), y, truncation=(0.0, None))
    assert np.all(np.isfinite(table["crps"].to_numpy()))


def test_rows_with_zero_probability_on_the_support_are_refused():
    excess = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    with pytest.raises(ValueError, match="zero probability"):
        _fit(GeneralizedParetoLSS(), excess, censored=["left"] + ["none"] * 5)


def test_parameter_uncertainty_envelope_refuses_bounded_rows():
    X, paid, censored = _smooth_problem(n=1_500, seed=561)
    family = LogNormalLS(parametrisation="location")
    model = SuperLSS(family, family.location(s("x")), family.scale())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, paid, censored=censored)
    with pytest.raises(NotImplementedError, match="parameter_uncertainty=True"):
        model.plot_data("qq", X=X, y=paid, censored=censored, parameter_uncertainty=True)
    payload = model.plot_data("qq", X=X, y=paid, censored=censored)
    assert payload is not None


@pytest.mark.parametrize(
    ("lower", "upper", "shape"),
    [(50.0, np.inf, 0.2), (900.0, np.inf, 0.35), (50.0, 400.0, 0.2), (0.0, 700.0, 0.6)],
)
def test_generalized_pareto_window_derivatives_match_differences(lower, upper, shape):
    # (50, 0.2) stays inside the |z| < 0.5 series; (900, 0.35) and the upper
    # ends reach the positive-shape tail branch.
    def channels(scale, xi):
        return window_rows(
            np.array([lower]), np.array([upper]), np.array([scale]), np.array([xi]),
            derivative_order=2,
        )  # fmt: skip

    scale = 120.0
    _, score, hessian = channels(scale, shape)
    for column, (ds, dx) in enumerate(((1e-4 * scale, 0.0), (0.0, 1e-6))):
        step = ds + dx
        plus, minus = channels(scale + ds, shape + dx), channels(scale - ds, shape - dx)
        np.testing.assert_allclose(
            score[0, column], (plus[0][0] - minus[0][0]) / (2 * step), rtol=1e-7, atol=1e-12
        )
        packed = (0, 1) if column == 0 else (1, 2)
        np.testing.assert_allclose(
            hessian[0, list(packed)], (plus[1][0] - minus[1][0]) / (2 * step), rtol=1e-6,
            atol=1e-12,
        )  # fmt: skip


def test_censored_fit_standard_errors_are_the_inverse_observed_information():
    rng = np.random.default_rng(562)
    excess = stats.genpareto(c=0.3, scale=1000.0).rvs(8_000, random_state=rng)
    limit = 4000.0
    paid = np.minimum(excess, limit)
    hit = excess >= limit
    family = GeneralizedParetoLSS()
    model = SuperLSS(family, family.scale(), family.shape())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_intercepts(len(paid)), paid, censored=hit)
    links = [parameter.default_link for parameter in family.parameters]
    eta = np.asarray(model.predict_link(_intercepts(1)), dtype=np.float64)[0]

    def negative(point):
        scale, xi = (float(link.inverse(np.array([value]))[0]) for link, value in zip(links, point))
        return -(
            stats.genpareto.logpdf(paid[~hit], xi, scale=scale).sum()
            + hit.sum() * stats.genpareto.logsf(limit, xi, scale=scale)
        )

    h = 1e-4
    hessian = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h, np.eye(2)[j] * h
            hessian[i, j] = (
                negative(eta + ei + ej) - negative(eta + ei - ej)
                - negative(eta - ei + ej) + negative(eta - ei - ej)
            ) / (4 * h * h)  # fmt: skip
    np.testing.assert_allclose(model.covariance_, np.linalg.inv(hessian), rtol=2e-3)


def test_pit_of_left_censored_and_prior_weighted_bounded_rows():
    rng = np.random.default_rng(563)
    weights = rng.choice([0.5, 2.0], 3_000)
    family = GaussianLS()
    model = SuperLSS(family, family.location(), family.scale())
    model.fit(_intercepts(3_000), rng.normal(0.0, 1.0 / np.sqrt(weights)), sample_weight=weights)
    row = model.predict_parameters(_intercepts(1)).iloc[0]
    mu, sigma = float(row["location"]), float(row["scale"])
    y = np.array([-0.5, 0.2, 1.1])
    w = np.array([2.0, 0.5, 2.0])
    residuals = model.residual_set(
        _intercepts(3),
        y,
        sample_weight=w,
        censored=["left", "none", "none"],
        truncation=(-2.0, 1.5),
    )
    law = [stats.norm(mu, sigma / np.sqrt(value)) for value in w]
    mass = [d.cdf(1.5) - d.cdf(-2.0) for d in law]
    edges = [(d.cdf(v) - d.cdf(-2.0)) / m for d, v, m in zip(law, y, mass, strict=True)]
    # Row 0 is left-censored at -0.5: its PIT is drawn on (0, edge).
    assert residuals.pit_lower[0] == 0.0
    assert residuals.pit_upper[0] == pytest.approx(edges[0], rel=1e-10)
    assert 0.0 < residuals.pit[0] < edges[0]
    np.testing.assert_allclose(residuals.pit[1:], edges[1:], rtol=1e-10)


@pytest.mark.parametrize(("lower", "upper"), [(-np.inf, 900.0), (2.0, np.inf), (300.0, 1500.0)])
def test_log_normal_mean_form_window_derivatives_match_differences(lower, upper):
    def channels(mean, sigma):
        return mean_window(
            np.array([lower]), np.array([upper]), np.array([mean]), np.array([sigma]),
            derivative_order=2,
        )  # fmt: skip

    mean, sigma = 700.0, 0.8
    _, score, hessian = channels(mean, sigma)
    for column, (dm, ds) in enumerate(((1e-4 * mean, 0.0), (0.0, 1e-5))):
        step = dm + ds
        plus, minus = channels(mean + dm, sigma + ds), channels(mean - dm, sigma - ds)
        np.testing.assert_allclose(
            score[0, column], (plus[0][0] - minus[0][0]) / (2 * step), rtol=1e-7, atol=1e-12
        )
        packed = (0, 1) if column == 0 else (1, 2)
        np.testing.assert_allclose(
            hessian[0, list(packed)], (plus[1][0] - minus[1][0]) / (2 * step), rtol=1e-6,
            atol=1e-12,
        )  # fmt: skip


def test_censored_generalized_pareto_fit_starts_without_a_warning():
    rng = np.random.default_rng(564)
    excess = stats.genpareto(c=0.3, scale=1000.0).rvs(2_000, random_state=rng)
    paid = np.minimum(excess, 1500.0)
    family = GeneralizedParetoLSS()
    with warnings.catch_warnings():
        warnings.simplefilter("error", GeneralizedParetoInitializationWarning)
        SuperLSS(family, family.scale(), family.shape()).fit(
            _intercepts(len(paid)), paid, censored=excess >= 1500.0
        )


# -- review regressions, round 2 ----------------------------------------------


def _normal_window_reference(lower: float, h: float) -> float:
    # The mass of (m - h/2, m + h/2] is h phi(m) sum_j He_2j(m) (h/2)^2j/(2j+1)!,
    # since phi^(n) = (-1)^n He_n phi; the series is entire and converges fast
    # for h max(1, |m|) <= 1.  The width is passed, not differenced.
    m = lower + 0.5 * h
    series = math.fsum(
        special.eval_hermitenorm(2 * j, m) * (0.5 * h) ** (2 * j) / math.factorial(2 * j + 1)
        for j in range(25)
    )
    return math.log(h) - 0.5 * m * m - 0.5 * math.log(2.0 * math.pi) + math.log(series)


@pytest.mark.parametrize("centre", [0.0, 2.5, 12.0, 30.0])
def test_narrow_normal_windows_keep_their_mass_on_both_sides_of_the_switch(centre):
    # Widths times max(1, |centre|): a few float spacings, then either side of
    # the 0.05 switch to quadrature.
    reaches = (1e-16, 1e-9, 1e-3, 0.049, 0.051, 0.5)
    lower = np.full(len(reaches), centre)
    upper = np.array(
        [max(centre + r / max(1.0, centre), np.nextafter(centre, np.inf)) for r in reaches]
    )
    ones = np.ones(len(reaches))
    value, _, _ = normal_window_channels(lower, upper, 0.0 * ones, ones, ones, derivative_order=0)
    expected = [_normal_window_reference(lo, hi - lo) for lo, hi in zip(lower, upper, strict=True)]
    # Above the switch the difference of the two log tails keeps the mass to
    # about 10 u centre^2; below it the quadrature's error is under 2e-13.
    np.testing.assert_allclose(value, expected, rtol=0.0, atol=2e-13 + 40 * _U * centre**2)


def test_a_censored_normal_row_keeps_its_hessian_at_a_tiny_scale():
    """``log Phi(-(y - mu)/sigma)`` depends on the standardized residual alone.

    So at ``y = mu`` the natural Hessian scales as ``1/sigma^2`` exactly. Forming
    ``sigma^-3`` apart underflowed it at ``sigma ~ 1e-110``, and the row was
    marked invalid.
    """
    family = GaussianLS(scale_floor=0.0)
    y = np.zeros(1)
    bounds = ResponseBounds.from_arrays(np.array([-np.inf]), np.array([np.inf]), np.array([1]))
    resolved = resolve_likelihood_weights(None, n_observations=1, contract=WeightContract("prior"))
    plan = family.bind_likelihood(y, resolved, bounded_observation(bounds))
    tiny = 2.0**-360
    unit = family.evaluate_natural(y, np.array([[0.0, 1.0]]), plan, derivative_order=2)
    small = family.evaluate_natural(y, np.array([[0.0, tiny]]), plan, derivative_order=2)
    assert np.all(small.valid)
    np.testing.assert_allclose(
        small.optimizing_log_likelihood, unit.optimizing_log_likelihood, rtol=1e-15
    )
    np.testing.assert_allclose(small.hessian_packed * tiny**2, unit.hessian_packed, rtol=1e-12)


# One right-censored row per family where the likelihood holds but a natural factor of
# the order-three and order-four window jets overflows: ``cv = e^120``, a normal or
# log-normal scale of ``2^-360``, a Pareto scale of ``2^520``, a gamma mean of ``e^-250``.
_UNREPRESENTABLE_HIGHER_ROWS = {
    "gamma": (distributional.GammaLS, {}, (0.0, 120.0), 1.0),
    "gaussian": (GaussianLS, {"scale_floor": 0.0}, (0.0, -360.0 * math.log(2.0)), 0.0),
    "log_normal": (
        LogNormalLS,
        {"parametrisation": "location", "scale_floor": 0.0},
        (0.0, -360.0 * math.log(2.0)),
        1.0,
    ),
    "pareto": (GeneralizedParetoLSS, {}, (520.0 * math.log(2.0), 0.0), 2.0**520),
    "generalized_gamma": (
        distributional.GeneralizedGammaLSS,
        {},
        (-250.0, math.log(0.49), 1.0),
        math.exp(-250.0),
    ),
}


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("case", list(_UNREPRESENTABLE_HIGHER_ROWS))
def test_a_row_with_unrepresentable_higher_derivatives_is_refused_not_zeroed(case, order):
    """The row's likelihood holds, so a zero third or fourth derivative would be wrong.

    The refusal sends the LAML derivatives to differences of the order-two curvature.
    """
    kind, options, eta_row, response = _UNREPRESENTABLE_HIGHER_ROWS[case]
    family = kind(**options)
    links = tuple(parameter.default_link for parameter in family.parameters)
    y, eta = np.array([response]), np.array([eta_row])
    bounds = ResponseBounds.from_arrays(np.array([-np.inf]), np.array([np.inf]), np.array([1]))
    resolved = resolve_likelihood_weights(None, n_observations=1, contract=WeightContract("prior"))
    plan = family.bind_likelihood(y, resolved, bounded_observation(bounds))
    theta = np.column_stack([link.inverse(eta[:, i]) for i, link in enumerate(links)])
    assert np.all(family.evaluate_natural(y, theta, plan, derivative_order=2).valid)
    direction = np.ones_like(eta)
    with pytest.raises(UnsupportedLikelihoodContractError, match="not representable"):
        if order == 3:
            family.predictor_curvature_directional_derivative(y, eta, direction, links, plan)
        else:
            family.predictor_curvature_second_directional_derivative(
                y, eta, direction, direction, links, plan
            )


@pytest.mark.parametrize("scale", [2.0**540, 2.0**700])
def test_a_narrow_normal_window_keeps_its_probability_at_a_huge_scale(scale):
    """The window's probability reads ``(y - location)/scale`` alone, so it survives any scale.

    Squaring ``y - location`` and ``scale`` separately overflowed, and their
    quotient read ``inf * 0``: NaN.
    """
    family = GaussianLS()
    unit = family.log_window_probability(
        np.array([1.0]), np.array([1.00001]), np.array([[0.0, 1.0]])
    )
    huge = family.log_window_probability(
        np.array([scale]), np.array([1.00001 * scale]), np.array([[0.0, scale]])
    )
    assert np.isfinite(unit[0])
    np.testing.assert_allclose(huge, unit, rtol=1e-12)


@pytest.mark.parametrize("relative_width", [1e-14, 1e-10, 1e-6])
def test_narrow_log_normal_windows_keep_their_width(relative_width):
    # log(upper) - log(lower) would lose the width to the rounding of log(lower).
    lower = math.exp(5.0)
    upper = lower * (1.0 + relative_width)
    mu, sigma = 4.0, 0.7
    value, _, _ = location_window(
        np.array([lower]), np.array([upper]), np.array([mu]), np.array([sigma]),
        derivative_order=0,
    )  # fmt: skip
    z_lower = (math.log(lower) - mu) / sigma
    z_width = math.log1p((upper - lower) / lower) / sigma
    expected = _normal_window_reference(z_lower, z_width)
    assert value[0] == pytest.approx(expected, rel=1e-13)


def _pareto_window_reference(lower: float, upper: float, scale: float, shape: float) -> float:
    # f^(n)(y) = (-1)^n f(y) prod_{k<=n} (1 + k xi)/(scale + xi y)^n, so the mass
    # is w f(m) sum_j prod_{k<=2j} (1 + k xi) (rho/2)^2j/(2j+1)!, rho = w/(scale + xi m).
    w = upper - lower
    m = lower + 0.5 * w
    rho = w / (scale + shape * m)
    terms = [
        math.prod(1.0 + k * shape for k in range(1, 2 * j + 1))
        * (0.5 * rho) ** (2 * j)
        / math.factorial(2 * j + 1)
        for j in range(20)
    ]
    log_density = -math.log(scale) - (1.0 / shape + 1.0) * math.log1p(shape * m / scale)
    return math.log(w) + log_density + math.log(math.fsum(terms))


@pytest.mark.parametrize("shape", [0.05, 0.3, 0.9])
def test_narrow_generalized_pareto_windows_keep_their_mass(shape):
    scale = 100.0
    rows = [(lo, reach) for lo in (0.0, 10.0, 1e5) for reach in (1e-12, 1e-6, 0.04, 0.06, 0.2)]
    lower = np.array([lo for lo, _ in rows])
    upper = np.array([lo + reach * (scale + shape * lo) / (1.0 + shape) for lo, reach in rows])
    n = len(rows)
    value, _, _ = window_rows(
        lower, upper, np.full(n, scale), np.full(n, shape), derivative_order=0
    )
    expected = [
        _pareto_window_reference(lo, hi, scale, shape) for lo, hi in zip(lower, upper, strict=True)
    ]
    # The two log tails' difference keeps about u |log S|/0.05 here, the
    # quadrature about 1e-13.
    np.testing.assert_allclose(value, expected, rtol=0.0, atol=5e-13)


@pytest.mark.parametrize(
    ("kernel", "lower", "upper"),
    [
        ("normal", 2.0, 2.0 + 1e-3),
        ("normal", -0.8, -0.8 + 1e-9),
        ("normal", 2.0, 2.016),
        ("pareto", 50.0, 50.0 + 1e-3),
        ("pareto", 900.0, 900.0 + 1e-8),
        ("pareto", 50.0, 54.0),
    ],
)
def test_narrow_window_derivatives_match_differences(kernel, lower, upper):
    # (2.0, 2.016) and (50, 54) sit at about 0.04 of the 0.05 switch, where the
    # spread of the node scores is about 3e-5 of the Hessian.
    root = np.array([1.7])

    def channels(first, second):
        if kernel == "normal":
            return normal_window_channels(
                np.array([lower]), np.array([upper]), np.array([first]), np.array([second]),
                root, derivative_order=2,
            )  # fmt: skip
        return window_rows(
            np.array([lower]), np.array([upper]), np.array([first]), np.array([second]),
            derivative_order=2,
        )  # fmt: skip

    point = (0.3, 1.4) if kernel == "normal" else (120.0, 0.35)
    steps = (1e-5, 1e-5) if kernel == "normal" else (1e-4 * point[0], 1e-6)
    _, score, hessian = channels(*point)
    for column in range(2):
        step = np.eye(2)[column] * steps[column]
        plus, minus = channels(*(point + step)), channels(*(point - step))
        np.testing.assert_allclose(
            score[0, column], (plus[0][0] - minus[0][0]) / (2 * steps[column]), rtol=1e-7,
            atol=1e-12,
        )  # fmt: skip
        packed = (0, 1) if column == 0 else (1, 2)
        np.testing.assert_allclose(
            hessian[0, list(packed)], (plus[1][0] - minus[1][0]) / (2 * steps[column]),
            rtol=1e-6, atol=1e-12,
        )  # fmt: skip


def test_a_window_narrower_than_float_spacing_keeps_its_mass():
    family = GaussianLS()
    model = SuperLSS(family, family.location(), family.scale())
    model.fit(_intercepts(2), np.array([-1.0, 1.0]))
    window = (-1e-16, 1e-16)
    table = model.scores(_intercepts(1), np.array([0.0]), truncation=window, which=("log",))
    # The row's density cancels against the window's mass, which is the width
    # times that density to second order in the width.
    assert table["log"].iloc[0] == pytest.approx(np.log(2e-16), rel=1e-12)
    residuals = model.residual_set(_intercepts(1), np.array([0.0]), truncation=window)
    assert residuals.pit[0] == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (-np.inf, 1e200),
        (-np.inf, np.finfo(np.float64).max),
        (-np.finfo(np.float64).max, np.inf),
        (-1e200, 1e200),
    ],
)
def test_huge_finite_bounds_read_as_open_ends(lower, upper):
    value, score, hessian = normal_window_channels(
        np.array([lower]), np.array([upper]), np.array([0.3]), np.array([0.7]), np.ones(1),
        derivative_order=2,
    )  # fmt: skip
    np.testing.assert_array_equal(value, [0.0])
    np.testing.assert_array_equal(score, [[0.0, 0.0]])
    np.testing.assert_array_equal(hessian, [[0.0, 0.0, 0.0]])


@pytest.mark.parametrize("lower", [-1e100, -1e150, -5e153])
def test_a_far_end_with_a_negligible_tail_is_the_open_end(lower):
    # The far end's log tail is finite but its derivatives overflow; it
    # carries no weight, so the window is the one-sided one exactly.
    def channels(lo):
        return normal_window_channels(
            np.array([lo]), np.array([1.0]), np.array([0.3]), np.array([0.5]), np.ones(1),
            derivative_order=2,
        )  # fmt: skip

    for bounded, open_ended in zip(channels(lower), channels(-np.inf), strict=True):
        np.testing.assert_array_equal(bounded, open_ended)


@pytest.mark.parametrize("upper", [1e200, np.finfo(np.float64).max])
def test_fits_with_a_huge_finite_upper_bound_are_the_unbounded_fits(upper):
    y = np.linspace(-1.0, 1.0, 30)
    assert _fit(GaussianLS(), y, truncation=(None, upper)) == pytest.approx(
        _fit(GaussianLS(), y), rel=1e-8, abs=1e-12
    )
    excess = stats.genpareto(c=0.3, scale=100.0).rvs(500, random_state=np.random.default_rng(5))
    assert _fit(GeneralizedParetoLSS(), excess, truncation=(None, upper)) == pytest.approx(
        _fit(GeneralizedParetoLSS(), excess), rel=1e-6
    )


def test_zero_probability_rows_are_refused_by_input_row_on_either_branch():
    excess = np.array([0.5, 1.0, 0.0, 2.0, 0.0, 4.0])
    upper = np.array([np.inf, np.inf, np.inf, np.inf, 0.0, np.inf])
    weights = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    # Row 4 is truncated at zero from above; row 1 carries no weight, so the
    # bound rows are not the input rows.
    with pytest.raises(ValueError, match=r"zero probability \(first at input row 4\)"):
        _fit(
            GeneralizedParetoLSS(), excess, weight_semantics="frequency", sample_weight=weights,
            truncation=(None, upper),
        )  # fmt: skip
    family = GeneralizedParetoLSS()
    model = SuperLSS(family, family.scale(), family.shape())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(_intercepts(4), np.array([0.5, 1.0, 2.0, 4.0]))
    for bounds in ({"truncation": (None, 0.0)}, {"censored": "left"}):
        with pytest.raises(ValueError, match="zero probability"):
            model.scores(_intercepts(1), np.array([0.0]), which=("log",), **bounds)


def test_an_unresolved_bounded_window_refuses_its_original_score_row(monkeypatch):
    # No float64 input reaches a massless window here: the row's own density
    # overflows first. A forced nonfinite window is numerical failure, not
    # evidence of an impossible observed event.
    from superglm.distributional.families import gaussian as gaussian_family

    real = gaussian_family.normal_window_jets

    def massless(*args, **kwargs):
        value, *derivatives = real(*args, **kwargs)
        return np.full_like(value, -np.inf), *derivatives

    model, _, _ = _intercept_gaussian()
    monkeypatch.setattr(gaussian_family, "normal_window_jets", massless)
    with pytest.raises(ValueError, match=r"invalid original rows \[1\]"):
        model.scores(_intercepts(2), np.array([0.0, 3.0]), censored=[False, True], which=("log",))


def _all_censored_level(n=1_500, seed=567, keep_one=False):
    rng = np.random.default_rng(seed)
    group = rng.choice(["a", "b", "c"], n)
    limit = 5000.0
    loss = np.exp(rng.normal(8.0, 1.0, n))
    censored = (loss >= limit) | (group == "c")
    paid = np.where(censored, limit, loss)
    if keep_one:
        first = np.flatnonzero(group == "c")[0]
        paid[first], censored[first] = 0.5 * limit, False
    return pd.DataFrame({"g": group}), paid, limit, censored


def test_a_level_censored_on_one_side_only_is_disclosed_as_separated():
    X, paid, limit, censored = _all_censored_level()
    family = LogNormalLS(parametrisation="location")
    with pytest.warns(
        SeparationWarning, match=r"'location:g': 1 of 3 occupied levels have only right-censored"
    ):
        SuperLSS(family, family.location(cat("g")), family.scale()).fit(X, paid, censored=censored)
    strict = SuperLSS(family, family.location(cat("g")), family.scale(), separation="error")
    with pytest.raises(SeparationError, match="Censoring separation"):
        strict.fit(X, paid, censored=censored)
    # Tobit: a level whose rows are all at the lower limit.
    gaussian = GaussianLS()
    with pytest.warns(SeparationWarning, match="only left-censored rows: 'c'"):
        SuperLSS(gaussian, gaussian.location(cat("g")), gaussian.scale()).fit(
            X, limit - paid, censored=np.where(censored, "left", "none")
        )
    X, paid, _, censored = _all_censored_level(keep_one=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        SuperLSS(family, family.location(cat("g")), family.scale()).fit(X, paid, censored=censored)


def test_a_level_censored_on_one_side_of_a_scale_predictor_keeps_its_estimate():
    # Group b's two rows are right-censored at -10 and 1 about a location set
    # by group a, so P(Y > c) peaks at a finite group-b scale: no separation.
    complete = np.tile([-1.0, 1.0], 10)
    limits = np.array([-10.0, 1.0])
    y = np.concatenate([complete, limits])
    censored = np.arange(len(y)) >= len(complete)
    X = pd.DataFrame({"g": ["a"] * len(complete) + ["b"] * len(limits)})
    family = GaussianLS()
    model = SuperLSS(family, family.location(), family.scale(cat("g")), separation="error")
    model.fit(X, y, censored=censored)

    def negative(point):
        mu, log_a, log_b = point
        return -(
            stats.norm.logpdf(complete, mu, np.exp(log_a)).sum()
            + stats.norm.logsf(limits, mu, np.exp(log_b)).sum()
        )

    mu, log_a, log_b = _mle(negative, np.array([0.0, 0.0, 1.0]))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    np.testing.assert_allclose(fitted["location"], [mu, mu], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(fitted["scale"], np.exp([log_a, log_b]), rtol=1e-5)


def _pareto_shape_levels(truncation_side):
    # Group a: 1,000 midpoint quantiles of GPD(0.3, 1); group b: 20 rows at 1,
    # right-censored there and truncated at 3 above or 0.5 below.
    group_a = stats.genpareto.ppf((np.arange(1_000) + 0.5) / 1_000, 0.3)
    y = np.concatenate([group_a, np.ones(20)])
    in_b = np.arange(len(y)) >= len(group_a)
    censored = in_b
    if truncation_side == "upper":
        truncation = (None, np.where(in_b, 3.0, np.inf))
    else:
        truncation = (np.where(in_b, 0.5, -np.inf), None)
    X = pd.DataFrame({"g": np.where(in_b, "b", "a")})
    return X, y, group_a, censored, truncation


def test_upper_truncation_anchors_a_censored_pareto_level():
    # (S(1) - S(3))/(1 - S(3)) peaks at an interior shape, so the level has an
    # estimate; with only a lower truncation bound it walks to the wall.
    X, y, group_a, censored, truncation = _pareto_shape_levels("upper")
    family = GeneralizedParetoLSS()
    model = SuperLSS(family, family.scale(), family.shape(cat("g")), separation="error")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeneralizedParetoInitializationWarning)
        model.fit(X, y, censored=censored, truncation=truncation)

    def negative(point):
        scale, xi_a, xi_b = np.exp(point[0]), point[1], point[2]
        sf = stats.genpareto(c=xi_b, scale=scale).sf
        return -(
            stats.genpareto.logpdf(group_a, xi_a, scale=scale).sum()
            + 20 * np.log((sf(1.0) - sf(3.0)) / (1.0 - sf(3.0)))
        )

    log_scale, xi_a, xi_b = _mle(negative, np.array([0.0, 0.3, 0.3]))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    np.testing.assert_allclose(fitted["shape"], [xi_a, xi_b], rtol=1e-4)
    np.testing.assert_allclose(fitted["scale"], np.exp([log_scale] * 2), rtol=1e-5)

    # Along the scale the bound does not anchor the level: P(Y > 1 | Y <= 3)
    # rises with psi towards 2/3.
    strict = SuperLSS(family, family.scale(cat("g")), family.shape(), separation="error")
    with pytest.raises(SeparationError, match=r"'scale:g': 1 of 2 occupied levels"):
        strict.fit(X, y, censored=censored, truncation=truncation)

    X, y, _, censored, truncation = _pareto_shape_levels("lower")
    with pytest.warns(SeparationWarning, match=r"'shape:g': 1 of 2 occupied levels"):
        SuperLSS(family, family.scale(), family.shape(cat("g"))).fit(
            X, y, censored=censored, truncation=truncation
        )


def test_a_left_censored_mean_form_scale_level_is_separated():
    # P(Y <= c) = Phi(sigma/2 - log(m/c)/sigma) nears one only as sigma grows,
    # whatever the mean, so the level's scale has no finite estimate.
    rng = np.random.default_rng(570)
    group = rng.choice(["a", "b", "c"], 900)
    y = np.exp(rng.normal(8.0, 1.0, 900))
    y[group == "c"] = 400.0
    family = LogNormalLS()
    with pytest.warns(
        SeparationWarning, match=r"'scale:g': 1 of 3 occupied levels have only left-censored"
    ):
        SuperLSS(family, family.mean(), family.scale(cat("g"))).fit(
            pd.DataFrame({"g": group}), y, censored=np.where(group == "c", "left", "none")
        )


def test_a_right_censored_mean_form_scale_level_below_its_limit_keeps_its_estimate():
    # P(Y > c) = Phi(log(m/c)/sigma - sigma/2) peaks at sigma = sqrt(2 log(c/m))
    # while the mean is below the limit, so the level's scale has an estimate.
    y_a = np.exp(8.0 + stats.norm.ppf((np.arange(200) + 0.5) / 200))
    limit = 15_000.0
    y = np.concatenate([y_a, np.full(20, limit)])
    group = np.array(["a"] * 200 + ["b"] * 20)
    family = LogNormalLS()
    model = SuperLSS(family, family.mean(), family.scale(cat("g")), separation="error")
    model.fit(pd.DataFrame({"g": group}), y, censored=group == "b")

    def negative(point):
        mean, scale_a, scale_b = np.exp(point)
        return -(
            stats.norm.logpdf(np.log(y_a), np.log(mean) - 0.5 * scale_a**2, scale_a).sum()
            + 20 * stats.norm.logsf(np.log(limit), np.log(mean) - 0.5 * scale_b**2, scale_b)
        )

    mean, scale_a, scale_b = np.exp(_mle(negative, np.array([8.5, 0.0, 0.3])))
    assert mean < limit
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    np.testing.assert_allclose(fitted["mean"], [mean, mean], rtol=1e-5)
    np.testing.assert_allclose(fitted["scale"], [scale_a, scale_b], rtol=1e-5)


def _deductible_scale_levels(anchored, side="right"):
    # Group a: complete rows at -1 and 1.  Group b: five rows at 1, right-censored
    # above a lower truncation bound 0, so P(Y > 1 | Y > 0) nears one only as the
    # scale grows (mirrored: rows at -1 left-censored below an upper bound 0).
    # Anchored, right: rows at -10 and 1 censored inside (-11, -9] and (0, 2],
    # whose probabilities pull the scale in opposite directions.  Anchored, left:
    # rows at -10 and 1 left-censored above lower bounds -11 and 0 only, whose
    # P(a < Y <= c | Y > a) tends to zero as the scale grows.
    complete = np.tile([-1.0, 1.0], 10)
    if anchored and side == "right":
        limits, lower, upper = np.array([-10.0, 1.0]), [-11.0, 0.0], [-9.0, 2.0]
    elif anchored:
        limits, lower, upper = np.array([-10.0, 1.0]), [-11.0, 0.0], [np.inf] * 2
    elif side == "right":
        limits, lower, upper = np.ones(5), [0.0] * 5, [np.inf] * 5
    else:
        limits, lower, upper = -np.ones(5), [-np.inf] * 5, [0.0] * 5
    n = len(complete)
    y = np.concatenate([complete, limits])
    truncation = (np.concatenate([np.full(n, -np.inf), lower]),
                  np.concatenate([np.full(n, np.inf), upper]))  # fmt: skip
    X = pd.DataFrame({"g": ["a"] * n + ["b"] * len(limits)})
    censored = np.where(np.arange(len(y)) >= n, side, "none")
    return X, y, censored, truncation, complete, limits, np.array(lower), np.array(upper)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("family", [GaussianLS(), LogNormalLS(parametrisation="location")])
def test_a_scale_level_censored_beyond_its_only_truncation_bound_is_separated(family, side):
    log_scale = isinstance(family, LogNormalLS)
    lift = np.exp if log_scale else (lambda values: values)
    X, y, censored, truncation, *_ = _deductible_scale_levels(anchored=False, side=side)
    with pytest.warns(
        SeparationWarning, match=rf"'scale:g': 1 of 2 occupied levels have only {side}-censored"
    ):
        SuperLSS(family, family.location(), family.scale(cat("g"))).fit(
            X, lift(y), censored=censored, truncation=tuple(lift(b) for b in truncation)
        )

    # Right: with both truncation bounds the probabilities tend to
    # (b - c)/(b - a) < 1.  Left: above a lower bound only they tend to zero.
    # Either way these two rows give the level a finite scale.
    X, y, censored, truncation, complete, limits, lower, upper = _deductible_scale_levels(
        True, side
    )
    model = SuperLSS(family, family.location(), family.scale(cat("g")), separation="error")
    model.fit(X, lift(y), censored=censored, truncation=tuple(lift(b) for b in truncation))

    def negative(point):
        mu, log_a, log_b = point
        window = stats.norm(mu, np.exp(log_b)).cdf
        inside = (
            window(upper) - window(limits) if side == "right" else window(limits) - window(lower)
        )
        return -(
            stats.norm.logpdf(complete, mu, np.exp(log_a)).sum()
            + np.log(inside / (window(upper) - window(lower))).sum()
        )

    mu, log_a, log_b = _mle(negative, np.array([0.0, 0.0, 1.0]))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    np.testing.assert_allclose(fitted["location"], [mu, mu], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(fitted["scale"], np.exp([log_a, log_b]), rtol=1e-5)


def test_a_bounded_scale_link_keeps_a_censored_level_its_estimate():
    # Group b's rows are right-censored above their lower truncation bounds, so
    # their probabilities near one only as the scale grows; a logit scale link
    # stops at one, and inside (0, 1) the level's likelihood peaks at a finite
    # scale.  The default log link reaches infinity, so there it is separated.
    group_a = np.tile([-0.05, 0.05], 500)
    limits, lower = np.array([-0.5, 0.001]), np.array([-1.0, 0.0])
    n = len(group_a)
    y = np.concatenate([group_a, limits])
    X = pd.DataFrame({"g": ["a"] * n + ["b"] * len(limits)})
    censored = np.arange(len(y)) >= n
    truncation = (np.concatenate([np.full(n, -np.inf), lower]), None)
    family = GaussianLS(scale_floor=0.0)
    model = SuperLSS(
        family, family.location(), family.scale(cat("g"), link="logit"), separation="error"
    )
    model.fit(X, y, censored=censored, truncation=truncation, inner_tol=1e-10)

    def negative(point):
        mu, scale_a, scale_b = point[0], *special.expit(point[1:])
        return -(
            stats.norm.logpdf(group_a, mu, scale_a).sum()
            + (stats.norm.logsf(limits, mu, scale_b) - stats.norm.logsf(lower, mu, scale_b)).sum()
        )

    mu, logit_a, logit_b = _mle(negative, np.array([0.0, -2.0, -1.0]))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    assert special.expit(logit_b) < 0.5
    np.testing.assert_allclose(fitted["location"], [mu, mu], atol=1e-8)
    np.testing.assert_allclose(fitted["scale"], special.expit([logit_a, logit_b]), rtol=1e-5)

    with pytest.warns(
        SeparationWarning, match=r"'scale:g': 1 of 2 occupied levels have only right-censored"
    ):
        SuperLSS(family, family.location(), family.scale(cat("g"))).fit(
            X, y, censored=censored, truncation=truncation
        )


def test_a_left_censored_mean_form_scale_level_below_an_upper_bound_is_separated():
    # P(Y <= c | Y <= b) also nears one only as sigma grows, whatever the mean.
    y_a = np.exp(8.0 + stats.norm.ppf((np.arange(200) + 0.5) / 200))
    y = np.concatenate([y_a, np.full(20, 400.0)])
    group = np.array(["a"] * 200 + ["b"] * 20)
    upper = np.where(group == "b", 1000.0, np.inf)
    family = LogNormalLS()
    with pytest.warns(
        SeparationWarning, match=r"'scale:g': 1 of 2 occupied levels have only left-censored"
    ):
        SuperLSS(family, family.mean(), family.scale(cat("g"))).fit(
            pd.DataFrame({"g": group}), y, censored=np.where(group == "b", "left", "none"),
            truncation=(None, upper),
        )  # fmt: skip
    # A lower bound keeps the probability below one as sigma grows, so the
    # level is not scanned; these limits, either side of the mean, anchor it.
    limits = np.repeat([20_000.0, 4_000.0], 10)
    y = np.concatenate([y_a, limits])
    in_b = group == "b"
    model = SuperLSS(family, family.mean(), family.scale(cat("g")), separation="error")
    model.fit(
        pd.DataFrame({"g": group}), y, censored=np.where(in_b, "left", "none"),
        truncation=(np.where(in_b, 1_000.0, -np.inf), np.where(in_b, 40_000.0, np.inf)),
    )  # fmt: skip

    def negative(point):
        mean, scale_a, scale_b = np.exp(point)
        cdf = stats.norm(np.log(mean) - 0.5 * scale_b**2, scale_b).cdf
        window = cdf(np.log(40_000.0)) - cdf(np.log(1_000.0))
        return -(
            stats.norm.logpdf(np.log(y_a), np.log(mean) - 0.5 * scale_a**2, scale_a).sum()
            + np.log((cdf(np.log(limits)) - cdf(np.log(1_000.0))) / window).sum()
        )

    mean, scale_a, scale_b = np.exp(_mle(negative, np.array([8.5, 0.0, 0.0])))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    np.testing.assert_allclose(fitted["mean"], [mean, mean], rtol=1e-5)
    np.testing.assert_allclose(fitted["scale"], [scale_a, scale_b], rtol=1e-5)


def test_every_row_censored_on_one_side_separates_the_intercept():
    # An intercept-only location has no categorical level to scan; its
    # intercept is the level holding every row.  The refusal names no factor
    # level, so it does not say grouping one is the remedy (``levels``).
    y = np.linspace(-1.0, 1.0, 40)
    family = GaussianLS()
    with pytest.warns(SeparationWarning, match=r"'location': every row is right-censored"):
        SuperLSS(family, family.location(), family.scale()).fit(_intercepts(40), y, censored=True)
    strict = SuperLSS(family, family.location(), family.scale(), separation="error")
    with pytest.raises(SeparationError, match="intercept") as refused:
        strict.fit(_intercepts(40), y, censored=np.ones(40, dtype=bool))
    assert refused.value.levels is False
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        SuperLSS(family, family.location(), family.scale()).fit(
            _intercepts(40), y, censored=np.arange(40) > 0
        )


def test_a_link_that_reaches_its_range_end_keeps_a_censored_level_its_estimate():
    # A sqrt link's mean eta**2 reaches 0 at eta = 0, so level b, left-censored
    # at 1, peaks at a finite coefficient on the edge of the link's range
    # rather than running off it, and is not reported.
    X = pd.DataFrame({"g": ["a"] * 40 + ["b"] * 10})
    y = np.r_[np.tile([1.0, 3.0], 20), np.ones(10)]
    censored = ["none"] * 40 + ["left"] * 10
    family = GaussianLS()
    location = family.location(cat("g", base="a"), link="sqrt")
    model = SuperLSS(family, location, family.scale(), separation="error")
    model.fit(X, y, censored=censored)

    def negative(point):
        mu_a, mu_b, scale = point[0] ** 2, point[1] ** 2, np.exp(point[2])
        return -(
            stats.norm.logpdf(y[:40], mu_a, scale).sum() + 10 * stats.norm.logcdf(1.0, mu_b, scale)
        )

    eta_a, eta_b, log_scale = _mle(negative, np.array([1.0, 0.5, 0.0]))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    np.testing.assert_allclose(fitted["location"], [eta_a**2, eta_b**2], atol=1e-6)
    np.testing.assert_allclose(fitted["scale"], np.exp(log_scale), rtol=1e-5)


@pytest.mark.parametrize(
    ("family", "parameter", "link", "side"),
    [
        (GaussianLS(), "location", "sqrt", "right"),
        (GeneralizedParetoLSS(), "scale", PowerLink(-1.0), "left"),
        (GeneralizedParetoLSS(), "scale", PowerLink(0.5), "right"),
    ],
    ids=["sqrt-right", "negative-power-left", "power-right"],
)
def test_a_censored_level_walking_to_an_end_only_infinity_reaches_is_reported(
    family, parameter, link, side
):
    # sqrt and a positive power reach 0 at a finite eta but infinity only as eta
    # grows, so a level whose rows are all right-censored has no finite estimate;
    # a negative power reaches 0 only as eta grows, so a left-censored level has none.
    X = pd.DataFrame({"g": ["a"] * 40 + ["b"] * 10})
    y = np.r_[np.tile([1.0, 3.0], 20), np.ones(10)]
    predictors = {name.name: getattr(family, name.name)() for name in family.parameters}
    predictors[parameter] = getattr(family, parameter)(cat("g", base="a"), link=link)
    model = SuperLSS(family, *predictors.values(), separation="error")
    with pytest.raises(SeparationError, match=rf"'{parameter}:g'.*only {side}-censored rows: 'b'"):
        model.fit(X, y, censored=["none"] * 40 + [side] * 10)


def test_a_family_s_own_flags_are_not_read_on_one_side_of_a_sqrt_link():
    # a family's own flags declare no direction, so the scan cannot pick a side
    class OwnFlags(GaussianLS):
        def censored_recession(self, bounds):
            return super().censored_recession(bounds)

    family = OwnFlags()
    location = family.location(cat("g", base="a"), link="sqrt")
    model = SuperLSS(family, location, family.scale(), separation="error")
    X = pd.DataFrame({"g": ["a"] * 40 + ["b"] * 10})
    y = np.r_[np.tile([1.0, 3.0], 20), np.ones(10)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, censored=["none"] * 40 + ["right"] * 10)


def test_every_row_censored_without_an_intercept_separates_only_its_free_levels():
    # With no intercept no level holds every row: the reference level is pinned
    # and the other levels run off, so the levels are reported, not an intercept.
    y = np.linspace(-1.0, 1.0, 30)
    X = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 10)})
    family = GaussianLS()
    location = family.location(cat("g", base="a"), intercept=False)
    strict = SuperLSS(family, location, family.scale(), separation="error")
    with pytest.raises(SeparationError, match=r"only right-censored rows: 'b', 'c'") as raised:
        strict.fit(X, y, censored=True)
    assert "intercept" not in str(raised.value)


def test_a_reference_level_on_a_predictor_without_an_intercept_is_not_separated():
    # Level b is the reference of a scale predictor with no intercept, so its
    # scale is pinned and cannot run off, however its rows are censored.
    y_a = np.exp(np.linspace(-1.0, 1.0, 20))
    y = np.concatenate([y_a, np.full(5, 0.5)])
    group = np.array(["a"] * 20 + ["b"] * 5)
    family = LogNormalLS()
    model = SuperLSS(
        family,
        family.mean(),
        family.scale(cat("g", base="b"), intercept=False),
        separation="error",
    )
    model.fit(pd.DataFrame({"g": group}), y, censored=np.where(group == "b", "left", "none"))
    fitted = model.predict_parameters(pd.DataFrame({"g": ["a", "b"]}))
    pinned = float(fitted["scale"].iloc[1])

    def negative(point):
        mean, scale = np.exp(point)
        location = np.log(mean) - 0.5 * scale**2
        return -(
            stats.norm.logpdf(np.log(y_a), location, scale).sum()
            - np.log(y_a).sum()
            + 5 * stats.norm.logcdf(np.log(0.5), np.log(mean) - 0.5 * pinned**2, pinned)
        )

    mean, scale = np.exp(_mle(negative, np.array([0.0, np.log(0.5)])))
    np.testing.assert_allclose(fitted["mean"], [mean, mean], rtol=1e-5)
    assert float(fitted["scale"].iloc[0]) == pytest.approx(scale, rel=1e-5)

    # A non-reference level keeps its own column, so it still runs off.
    y = np.concatenate([y, np.full(5, 0.5)])
    group = np.concatenate([group, ["c"] * 5])
    with pytest.raises(SeparationError, match=r"only left-censored rows: 'c'") as raised:
        model.fit(pd.DataFrame({"g": group}), y, censored=np.where(group == "a", "none", "left"))
    assert "'b'" not in str(raised.value)


def test_an_intercept_free_interaction_pins_only_its_reference_cell():
    from superglm.features import Categorical
    from superglm.features.interaction import CategoricalInteraction
    from tests.bound_predictor_fixtures import model_from_templates

    rng = np.random.default_rng(571)
    n = 800
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n), "h": rng.choice(["x", "y"], n)})
    limit = 5000.0
    loss = np.exp(rng.normal(8.0, 1.0, n))

    def fit(cell):
        g, h = cell
        censored = ((X.g == g).to_numpy() & (X.h == h).to_numpy()) | (loss >= limit)
        paid = np.where(censored, limit, loss)
        model_from_templates(
            family=LogNormalLS(parametrisation="location"),
            predictors=(
                distributional.Predictor(
                    "location",
                    {"g": Categorical(base="a"), "h": Categorical(base="x")},
                    interaction_specs={"g:h": CategoricalInteraction("g", "h")},
                    intercept=False,
                ),
                distributional.Predictor("scale", {}),
            ),
            separation="error",
        ).fit(X, paid, censored=censored)

    # Without an intercept only the (a, x) cell is pinned at the offset.
    fit(("a", "x"))
    with pytest.raises(SeparationError, match=r"'location:g:h': 1 of 4 occupied cells") as raised:
        fit(("a", "y"))
    assert "('a' x 'y')" in str(raised.value)


def test_a_wide_log_window_far_from_overflow_keeps_its_mass():
    # log1p((upper - lower)/lower) overflows here; the window is 9e-18 sd wide
    # in log space, and both log tails round to log(1/2).
    family = LogNormalLS(parametrisation="location")
    value = family.log_window_probability(1e-200, 1e200, np.array([[0.0, 1e20]]))
    z = math.log(1e200) / 1e20
    assert value[0] == pytest.approx(math.log(math.erf(z / math.sqrt(2.0))), rel=1e-12)


def test_a_crossed_cell_censored_on_one_side_is_separated():
    from superglm.features import Categorical
    from superglm.features.interaction import CategoricalInteraction
    from tests.bound_predictor_fixtures import model_from_templates

    rng = np.random.default_rng(569)
    n = 1_600
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n), "h": rng.choice(["x", "y"], n)})
    limit = 5000.0
    loss = np.exp(rng.normal(8.0, 1.0, n))
    censored = ((X.g == "b").to_numpy() & (X.h == "y").to_numpy()) | (loss >= limit)
    paid = np.where(censored, limit, loss)
    model = model_from_templates(
        family=LogNormalLS(parametrisation="location"),
        predictors=(
            distributional.Predictor(
                "location",
                {"g": Categorical(), "h": Categorical()},
                interaction_specs={"g:h": CategoricalInteraction("g", "h")},
            ),
            distributional.Predictor("scale", {}),
        ),
    )
    # Only the (b, y) cell is all at the limit; its parents' levels are not.
    with pytest.warns(SeparationWarning, match=r"'location:g:h': 1 of 4 occupied cells") as seen:
        model.fit(X, paid, censored=censored)
    message = str(seen[0].message)
    assert "('b' x 'y')" in message and "'location:g'" not in message


def test_a_level_censored_on_one_side_of_a_pareto_shape_is_separated():
    # S(c) rises with the shape, so the level's shape walks to its wall.
    rng = np.random.default_rng(568)
    group = rng.choice(["a", "b"], 1_200)
    excess = stats.genpareto(c=0.3, scale=1000.0).rvs(1_200, random_state=rng)
    censored = (excess >= 3000.0) | (group == "b")
    paid = np.where(censored, 3000.0, excess)
    family = GeneralizedParetoLSS()
    model = SuperLSS(family, family.scale(), family.shape(cat("g")))
    with pytest.warns(SeparationWarning, match=r"'shape:g': 1 of 2 occupied levels"):
        model.fit(pd.DataFrame({"g": group}), paid, censored=censored)


def test_window_probabilities_at_or_below_the_support_are_empty():
    # Empty on an infinite end, or so far out that both log tails underflow.
    gaussian_lower = np.array([np.inf, -np.inf, 1e300, -np.inf])
    gaussian_upper = np.array([np.inf, -np.inf, np.inf, -1e300])
    np.testing.assert_array_equal(
        GaussianLS().log_window_probability(
            gaussian_lower, gaussian_upper, np.tile((0.0, 1.0), (4, 1))
        ),
        -np.inf,
    )
    windows = [(-2.0, -1.0), (-np.inf, 0.0), (0.0, 0.0), (3.0, 3.0), (np.inf, np.inf)]
    lower = np.array([lo for lo, _ in windows])
    upper = np.array([hi for _, hi in windows])
    for family, row in (
        (LogNormalLS(), (700.0, 0.8)),
        (LogNormalLS(parametrisation="location"), (6.2, 0.8)),
        (GeneralizedParetoLSS(), (120.0, 0.3)),
    ):
        theta = np.tile(row, (len(windows), 1))
        np.testing.assert_array_equal(
            family.log_window_probability(lower, upper, theta), np.full(len(windows), -np.inf)
        )
        whole = family.log_window_probability(np.array([-5.0, 0.0]), np.inf, theta[:2])
        np.testing.assert_array_equal(whole, [0.0, 0.0])
        below = family.log_window_probability(np.array([-5.0, 0.0]), 40.0, theta[:2])
        assert below[0] == below[1] < 0.0


def test_narrow_normal_windows_do_not_depend_on_the_origin():
    # A window and location sharing a large offset are the same law as both
    # at zero; nodes formed before the offset cancels round it away.
    def channels(origin):
        return normal_window_channels(
            np.array([origin]), np.array([origin + 2.0]), np.array([origin]), np.array([100.0]),
            np.ones(1), derivative_order=2,
        )  # fmt: skip

    for shifted, centred in zip(channels(1e16), channels(0.0), strict=True):
        np.testing.assert_allclose(shifted, centred, rtol=1e-13)


def test_window_probabilities_match_scipy_for_every_family_form():
    lower = np.array([-np.inf, 2.0, 300.0, 0.0])
    upper = np.array([900.0, np.inf, 1500.0, 40.0])
    sigma = 0.8
    mean = 700.0
    location = np.log(mean) - 0.5 * sigma**2
    law = stats.lognorm(s=sigma, scale=np.exp(location))
    expected = np.log(law.cdf(upper) - law.cdf(lower))
    # 1 - cdf(2) loses digits to a mass of 2e-12 below 2; logsf keeps them.
    expected[1] = law.logsf(lower[1])
    for family, row in (
        (LogNormalLS(), (mean, sigma)),
        (LogNormalLS(parametrisation="location"), (location, sigma)),
    ):
        value = family.log_window_probability(lower, upper, np.tile(row, (4, 1)))
        np.testing.assert_allclose(value, expected, rtol=1e-12)
    pareto = stats.genpareto(c=0.3, scale=120.0)
    value = GeneralizedParetoLSS().log_window_probability(
        lower, upper, np.tile((120.0, 0.3), (4, 1))
    )
    np.testing.assert_allclose(
        value, np.log(pareto.sf(np.maximum(lower, 0.0)) - pareto.sf(upper)), rtol=1e-12
    )


def test_window_probability_takes_a_number_or_one_per_row():
    theta = np.tile((0.0, 1.0), (3, 1))
    family = GaussianLS()
    value = family.log_window_probability(-1.0, 1.0, theta)
    np.testing.assert_allclose(value, np.full(3, np.log(2.0 * stats.norm.cdf(1.0) - 1.0)))
    assert np.all(family.log_window_probability(0.5, 0.5, theta) == -np.inf)
    with pytest.raises(ValueError, match="one number per row"):
        family.log_window_probability(np.zeros(2), np.ones(2), theta)
    with pytest.raises(ValueError, match="lower <= upper"):
        family.log_window_probability(1.0, -1.0, theta)
    with pytest.raises(ValueError, match="must not be NaN"):
        family.log_window_probability(np.nan, 1.0, theta)


def test_bounds_contracts_are_public():
    names = {"CensoredSeparationFamily", "ResponseBounds", "ResponseWindowFamily"}
    assert names <= set(distributional.__all__)
    for family in (GaussianLS(), LogNormalLS(), GeneralizedParetoLSS()):
        assert isinstance(family, distributional.ResponseWindowFamily)
        assert isinstance(family, distributional.CensoredSeparationFamily)


def test_generalized_pareto_above_a_deductible_recovers_the_parent_law():
    excess = stats.genpareto(c=0.3, scale=1000.0).rvs(6_000, random_state=np.random.default_rng(8))
    deductible = 500.0
    kept = excess[excess > deductible]
    fitted = _fit(GeneralizedParetoLSS(), kept, truncation=(deductible, None))

    # By threshold stability the excess over the deductible is GPD with scale
    # scale + xi d, which the reference fits directly.
    def negative(point):
        return -stats.genpareto.logpdf(kept - deductible, point[1], scale=np.exp(point[0])).sum()

    log_excess_scale, xi = _mle(negative, np.array([np.log(1150.0), 0.3]))
    scale = np.exp(log_excess_scale) - xi * deductible
    assert fitted["scale"] == pytest.approx(scale, rel=1e-5)
    assert fitted["shape"] == pytest.approx(xi, rel=1e-4)
    complete = _fit(GeneralizedParetoLSS(), kept)
    assert abs(complete["scale"] - scale) > 0.1 * scale


def test_refit_takes_the_bounds_of_the_rows_it_fits():
    body, u = _truncated_body(800, seed=566)
    X = _intercepts(len(body))
    dense = _bounded_model(body, truncation=(None, u))._require_fitted()
    refit_dense_distributional(dense, X, body, truncation=(None, u))
    assert dense.fit_state.truncated_row_count == len(body)
    refit_dense_distributional(dense, X, body)
    assert dense.fit_state.truncated_row_count == 0


def test_compare_warns_when_either_model_is_bounded():
    body, u = _truncated_body(800, seed=565)
    X = _intercepts(len(body))
    bounded = _bounded_model(body, truncation=(None, u))
    complete = _bounded_model(body)
    for other in (bounded, bounded._require_fitted()):
        with pytest.warns(UserWarning, match="model b was fitted with") as seen:
            complete.compare(other, X, body)
        assert len(seen) == 1


def test_top_level_compare_warns_for_each_bounded_candidate():
    """``sg.compare`` warns once for each bounded candidate, SuperLSS or fitted model, at the
    caller's line, on the law and mean routes; the method route still warns once per
    candidate."""
    import superglm as sg

    body, u = _truncated_body(800, seed=565)
    X = _intercepts(len(body))
    bounded = _bounded_model(body, truncation=(None, u))
    complete = _bounded_model(body)
    cases = [
        (lambda: sg.compare(bounded, complete, X, body, which="log"), ["model a"]),
        (
            lambda: sg.compare(complete, bounded._require_fitted(), X, body, which="crps"),
            ["model b"],
        ),
        (lambda: sg.compare(bounded, bounded, X, body, which="log"), ["model a", "model b"]),
        (lambda: sg.compare(complete, bounded, X, body), ["model b"]),
        (lambda: complete.compare(complete, X, body), []),
        (lambda: bounded.compare(bounded, X, body), ["model a", "model b"]),
    ]
    for call, subjects in cases:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            call()
        bounded_warnings = [w for w in seen if " was fitted with " in str(w.message)]
        assert [str(w.message).split(" was")[0] for w in bounded_warnings] == subjects
        line = (__file__, call.__code__.co_firstlineno)
        assert all((w.filename, w.lineno) == line for w in bounded_warnings)


def test_every_mean_check_warns_for_a_bounded_fit():
    """Each public entry to the mean checks warns once, at the caller's line, when a bounded
    fit's rows are read with no censoring flags; flags (here all zero) silence it, a complete
    fit never warns, and ``compare`` still warns once per candidate."""
    import superglm as sg
    from superglm.evaluation import Forecast, as_forecast

    body, u = _truncated_body(800, seed=566)
    X = _intercepts(len(body))
    bounded = _bounded_model(body, truncation=(None, u))
    complete = _bounded_model(body)
    flags = np.zeros(len(body))
    cases = [
        (lambda: sg.mean_reliability(bounded, X, body, n_redraws=19), "mean_reliability"),
        (
            lambda: sg.mean_reliability(bounded._require_fitted(), X, body, n_redraws=19),
            "mean_reliability",
        ),
        (lambda: Forecast.from_model(bounded, X, body), "Forecast.from_model"),
        (lambda: as_forecast(bounded, X, body), "as_forecast"),
        (lambda: sg.mean_reliability(bounded, X, body, censored=flags, n_redraws=19), None),
        (lambda: sg.mean_reliability(complete, X, body, n_redraws=19), None),
        (lambda: sg.compare(bounded, complete, X, body), "compare"),
    ]
    for call, method in cases:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            call()
        bounded_warnings = [w for w in seen if " was fitted with " in str(w.message)]
        assert len(bounded_warnings) == (0 if method is None else 1)
        line = (__file__, call.__code__.co_firstlineno)
        assert all((w.filename, w.lineno) == line for w in bounded_warnings)
        assert all(f"and {method}" in str(w.message) for w in bounded_warnings)


class _HiddenObservationPlan:
    """A bound Gaussian plan that does not expose its observation contract."""

    def __init__(self, plan):
        self._plan = plan

    @property
    def weights(self):
        return self._plan.weights

    @property
    def plan_identifier(self):
        return self._plan.plan_identifier

    def take(self, indices):
        return _HiddenObservationPlan(self._plan.take(indices))


class _HiddenObservationGaussian(GaussianLS):
    def bind_likelihood(self, y, weights, observation):
        return _HiddenObservationPlan(super().bind_likelihood(y, weights, observation))


def test_a_bounded_plan_must_expose_its_observation():
    family = _HiddenObservationGaussian()
    model = SuperLSS(family, family.location(), family.scale())
    with pytest.raises(UnsupportedLikelihoodContractError, match="plan.observation"):
        model.fit(_intercepts(30), np.linspace(-1.0, 1.0, 30), truncation=(None, 2.0))


def test_a_monotone_recession_flag_holds_on_a_non_default_link():
    # A censored row's bound probability is monotone in the location, so a level
    # whose rows are all right-censored runs off along any monotone link onto an
    # open range; only the normal scale's flags depend on the link.
    X, paid, _, censored = _all_censored_level()
    family = GaussianLS()
    strict = SuperLSS(
        family, family.location(cat("g"), link="log"), family.scale(), separation="error"
    )
    with pytest.raises(SeparationError, match=r"'location:g': 1 of 3 occupied levels"):
        strict.fit(X, paid, censored=censored)


@pytest.mark.parametrize("names", ["scale", ("sigma",)])
def test_a_link_sensitive_declaration_names_the_familys_parameters(names):
    # A bare string or an unknown name would silently read every link's flags.
    X, paid, _, censored = _all_censored_level()

    class Declared(GaussianLS):
        censored_recession_link_sensitive = names

    family = Declared()
    model = SuperLSS(family, family.location(cat("g")), family.scale())
    with pytest.raises(ValueError, match="censored_recession_link_sensitive must be a tuple"):
        model.fit(X, paid, censored=censored)


def test_the_law_routes_warn_for_a_bounded_fit():
    """``crps_by_threshold`` warns once per bounded candidate, at the caller's line, when it
    reads a bounded fit's rows as complete, as the mean checks do; ``compare``'s law route
    with a SuperGLM warns for its bounded candidate; a complete fit never warns."""
    import superglm as sg

    body, u = _truncated_body(800, seed=566)
    X = _intercepts(len(body))
    bounded = _bounded_model(body, truncation=(None, u))
    complete = _bounded_model(body)
    glm = sg.SuperGLM(family="gamma", features={}).fit(X, body)
    cases = [
        (lambda: sg.crps_by_threshold(bounded, X, body), "crps_by_threshold"),
        (lambda: sg.crps_by_threshold(glm, X, body, b=bounded), "crps_by_threshold"),
        (lambda: sg.crps_by_threshold(complete, X, body, b=glm), None),
        (lambda: sg.compare(glm, bounded, X, body, which="crps"), "compare"),
    ]
    for call, method in cases:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            call()
        bounded_warnings = [w for w in seen if " was fitted with " in str(w.message)]
        assert len(bounded_warnings) == (0 if method is None else 1)
        line = (__file__, call.__code__.co_firstlineno)
        assert all((w.filename, w.lineno) == line for w in bounded_warnings)
        assert all(f"and {method}" in str(w.message) for w in bounded_warnings)


@pytest.mark.pins_behaviour
def test_a_batch_of_repeated_windows_reads_each_row_as_it_reads_alone():
    """Pins the shared-window reuse where the batch outgrows its first inverse map: 40 rows of
    three windows (past the 16 a map starts with) give each row the jets it has alone, and the
    map sends every row to a representative with the same window."""
    from superglm.distributional.kernels._declared_bounds import _shared_window_rows

    rng = np.random.default_rng(7)
    pick = np.concatenate(([0, 0, 0], rng.integers(0, 3, 37)))
    lower = np.array([0.0, 1.0, 2.0])[pick]
    upper = np.array([5.0, np.inf, 2.5])[pick]
    theta = np.array([[3.0, 0.7], [1.5, 0.4], [2.0, 1.2]])[pick]
    weight = np.ones(len(pick))
    count, rows, inverse = _shared_window_rows(
        lower.view(np.uint64), upper.view(np.uint64), theta.view(np.uint64), weight.view(np.uint64)
    )
    assert count == 3
    assert np.array_equal(pick[rows][inverse], pick)
    batch = gamma_window_jets(lower, upper, theta, weight, order=2)
    for row in range(len(pick)):
        alone = gamma_window_jets(
            lower[row : row + 1], upper[row : row + 1], theta[row : row + 1], weight[:1], order=2
        )
        for level, values in enumerate(alone):
            assert np.array_equal(batch[level][row], values[0])
