"""Proper scores, residuals and a predictive variance for a fitted :class:`~superglm.Splice`.

**CRPS.** The CRPS is the Brier score of the event ``Y <= z`` integrated over every threshold,
``crps(F, y) = int (F(z) - 1{y <= z})^2 dz`` (Gneiting and Raftery 2007, *JASA* 102(477),
eq. 20; Gneiting and Ranjan 2011, *JBES* 29(3)). Weighting it by ``1{z > r}`` gives the
threshold-weighted CRPS, which is the CRPS of the law of ``max(Y, r)`` at ``max(y, r)``: the
chaining function ``v(z) = max(z, r)`` of Allen, Ginsbourger and Ziegel (arXiv 2202.12732).
A splice below its threshold ``u`` is the body ``B`` truncated at ``u`` with mass ``m``, and
above ``u`` it is ``u`` plus a generalized Pareto excess with probability ``q = 1 - m``. Split
at ``u``, the integral has two parts:

* **Above ``u``** the law of ``max(Y, u) - u`` is a generalized Pareto law with a point mass
  ``m`` at zero, whose CRPS is closed form (Friederichs and Thorarinsdottir 2012,
  *Environmetrics* 23(7), without the mass; with it, Jordan, Krueger and Lerch 2019,
  *J. Stat. Softw.* 90(12), Appendix A.4): at excess ``t >= 0`` with survival ``S``,
  ``t - 2 q s / (1 - xi) (1 - S(t)^(1 - xi)) + q^2 s / (2 - xi)``.
* **Below ``u``** ``(m B(z) - 1{x <= z})^2 = m^2 (B - 1{x <= z})^2 + 2 q m (1 - B) + q^2``
  above ``x = min(y, u)``, so the part is ``m^2 crps_B(x) + 2 q m E_B(Y - x)+ + q^2 (u - x)``.
  The body's own CRPS is its kernel form ``E_B|Y - x| - E_B|Y - Y'| / 2`` (Gneiting and Raftery
  2007, eq. 21), with ``E_B(Y - x)+`` from the body's partial moments. The one quantity with no
  closed form, half the body's mean absolute difference ``int B (1 - B) dz``, is the quantile
  integral ``int (2s - 1) Q_B(s) ds`` (Laio and Tamea 2007), read by Gauss-Legendre panels in
  the probit of ``s``. It depends on the row's body alone, so rows sharing a body share it.

A threshold ``r`` inside the body clamps the same pieces at ``r``; one above ``u`` reads the
tail's excess over ``r``, again generalized Pareto with scale ``s + xi (r - u)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg  # entered before scipy.special, as tests/test_import_compat.py holds
from numpy.typing import NDArray
from scipy import special

from superglm._parallel import fit_pool

#: Probit edge of the body quadrature: below ``Phi(-8.25) < 1e-16`` of the body's mass.
_PROBIT_EDGE = 8.25
#: Equal probit panels over the body's probability range.
_PANELS = 8
#: Gauss-Legendre nodes in each panel by default: the spread is then good to about 1e-9.
DEFAULT_NODES = 12


def _probit_nodes(n_nodes: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Composite Gauss-Legendre nodes on ``(0, 1)`` over equal panels, with their weights."""
    nodes, weights = np.polynomial.legendre.leggauss(int(n_nodes))
    fractions = (np.arange(_PANELS)[:, None] + 0.5 * (nodes[None, :] + 1.0)).ravel() / _PANELS
    return fractions, np.tile(weights, _PANELS) / (2.0 * _PANELS)


_LOG_HALF_SMALLEST = np.log(np.finfo(np.float64).smallest_subnormal) - np.log(2.0)


def _log_window(family: Any, a: Any, b: Any, theta: NDArray) -> NDArray[np.float64]:
    n = len(theta)
    return np.asarray(
        family.log_window_probability(np.broadcast_to(a, (n,)), np.broadcast_to(b, (n,)), theta),
        dtype=np.float64,
    )


def _body_layer(
    family: Any,
    a: NDArray,
    w: NDArray,
    u: float,
    theta: NDArray,
    log_norm: NDArray | None = None,
    log_mass: NDArray | None = None,
) -> NDArray:
    """``E (min(Y, a + w) - a)+`` of the body truncated at ``u``: the layer ``[a, a + w]``.

    ``log_norm``, the log window from 0 to ``u``, and ``log_mass``, from ``a`` to ``min(a + w,
    u)``, are read where a caller already holds them; a layer reaching ``u`` has nothing above.
    """
    b = np.minimum(a + w, u)
    log_norm = _log_window(family, 0.0, u, theta) if log_norm is None else log_norm
    above = np.zeros(len(a))
    short = b < u
    if np.any(short):
        log_above = _log_window(family, b[short], u, theta[short])
        above[short] = np.exp(np.log(w[short]) + log_above - log_norm[short])
    ramp = np.zeros(len(a))
    rows = b > a
    if np.any(rows):
        lo, hi, width, params = a[rows], b[rows], w[rows], theta[rows]
        log_mass = _log_window(family, lo, hi, params) if log_mass is None else log_mass[rows]
        log_moment = family.log_partial_moment(lo, hi, params)
        norm = log_norm[rows]
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.log(lo) + log_mass - log_moment
            log_value = log_moment - norm + np.log(-np.expm1(np.minimum(gap, 0.0)))
        value = np.exp(log_value)
        # The ramp is at most width times its conditional probability.
        log_bound = log_mass - norm + np.log(width)
        negligible = log_bound <= _LOG_HALF_SMALLEST
        value[negligible] = 0.0
        fallback = (lo > 0) & ~negligible & ((gap > -0.01) | ~np.isfinite(value))
        if np.any(fallback):
            log_ramp = family.log_window_mean_excess(
                lo[fallback], width[fallback], params[fallback]
            )
            value[fallback] = np.exp(log_mass[fallback] - norm[fallback] + log_ramp)
        ramp[rows] = value
    return np.minimum(above + ramp, w)


def _excess(family: Any, x: NDArray, u: float, theta: NDArray) -> NDArray[np.float64]:
    """``E_B (Y - x)+`` of the body truncated at ``u``, for ``0 <= x <= u``; 0 at ``x = u``."""
    out = np.zeros(len(x))
    inside = x < u
    if np.any(inside):
        out[inside] = _body_layer(family, x[inside], u - x[inside], u, theta[inside])
    return out


def _probit_of_body(
    family: Any, r: NDArray, u: float, theta: NDArray, log_norm: NDArray
) -> NDArray[np.float64]:
    """``Phi^-1(B(r))`` for the truncated body, read from the smaller of ``B`` and ``1 - B``."""
    below = np.exp(np.minimum(_log_window(family, 0.0, r, theta) - log_norm, 0.0))
    above = np.exp(np.minimum(_log_window(family, r, u, theta) - log_norm, 0.0))
    probit = np.where(below < 0.5, special.ndtri(below), -special.ndtri(above))
    return np.clip(probit, -_PROBIT_EDGE, _PROBIT_EDGE)


def body_spread(
    family: Any, theta: NDArray, u: float, r: float = 0.0, *, n_nodes: int = DEFAULT_NODES
) -> NDArray[np.float64]:
    """``int_r^u B (1 - B) dz`` per row: half the truncated body's mean absolute difference
    when ``r = 0``.

    Equal to ``int_{B(r)}^1 (2s - 1)(Q_B(s) - r) ds`` after integrating by parts, read by
    ``n_nodes`` Gauss-Legendre nodes in each of eight equal probit panels from ``Phi^-1(B(r))``
    to 8.25. The omitted mass beyond is below ``1e-16`` of the body, so the omission is under
    ``1e-16 (u - r)``. Rows with the same body parameters are read once.
    """
    params, inverse = np.unique(np.asarray(theta, dtype=np.float64), axis=0, return_inverse=True)
    n = len(params)
    log_norm = _log_window(family, 0.0, u, params)
    start = (
        np.full(n, -_PROBIT_EDGE)
        if r <= 0.0
        else _probit_of_body(family, np.full(n, float(r)), u, params, log_norm)
    )
    fractions, shares = _probit_nodes(n_nodes)
    width = _PROBIT_EDGE - start
    total = np.zeros(n)
    floor = max(float(r), 0.0)
    with fit_pool():  # one crew of threads for the nodes' pooled quantiles
        for fraction, share in zip(fractions, shares, strict=True):
            t = start + width * fraction
            log_p = special.log_ndtr(t) + log_norm
            quantile = family.quantile_from_log_probability(log_p, params, u)
            integrand = special.erf(t / np.sqrt(2.0)) * (np.asarray(quantile) - floor)
            total += share * integrand * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
    return (width * total)[inverse.ravel()]


def _gpd_log_survival(t: NDArray, scale: NDArray, shape: NDArray) -> NDArray[np.float64]:
    """``log S(t) = -log1p(xi t / s) / xi``, read as ``-(t / s) log1p(v) / v`` with its limit
    ``1 - v / 2`` where ``v = xi t / s`` is too small to divide by."""
    ratio = shape * (t / scale)
    small = ratio < 1e-8
    safe = np.where(small, 1.0, ratio)
    return -(t / scale) * np.where(small, 1.0 - 0.5 * ratio, np.log1p(safe) / safe)


def _tail_term(t: NDArray, q: NDArray, scale: NDArray, shape: NDArray) -> NDArray[np.float64]:
    """CRPS of ``q`` times a generalized Pareto excess with a point mass ``1 - q`` at zero."""
    reached = -np.expm1((1.0 - shape) * _gpd_log_survival(t, scale, shape))
    return t - 2.0 * q * scale / (1.0 - shape) * reached + q * q * scale / (2.0 - shape)


def splice_crps(
    law: tuple,
    u: float,
    y: NDArray,
    *,
    threshold: float | None = None,
    n_nodes: int = DEFAULT_NODES,
) -> NDArray[np.float64]:
    """Each row's CRPS, or its CRPS weighted by ``1{z > threshold}``, at outcomes ``y``.

    ``law`` is :meth:`Splice._law`'s tuple for the rows. A threshold at or below zero gives the
    plain CRPS, since every splice lives on the positive amounts.
    """
    family, _, body, tail, q, mass, _ = law
    y = np.asarray(y, dtype=np.float64)
    scale, shape = tail[:, 0], tail[:, 1]
    r = 0.0 if threshold is None else max(float(threshold), 0.0)
    if r >= u:
        # Above u the excess over r is generalized Pareto with scale s + xi (r - u).
        excess = np.full(len(q), r - u)
        reach = q * np.exp(_gpd_log_survival(excess, scale, shape))
        return _tail_term(np.maximum(y - r, 0.0), reach, scale + shape * excess, shape)
    x = np.clip(y, r, u)
    beyond = _excess(family, x, u, body)
    at_floor = _excess(family, np.full(len(x), r), u, body)
    spread = body_spread(family, body, u, r, n_nodes=n_nodes)
    clamped = 2.0 * beyond - at_floor + (x - r) - spread
    lower = mass * mass * clamped + 2.0 * q * mass * beyond + q * q * (u - x)
    return lower + _tail_term(np.maximum(y - u, 0.0), q, scale, shape)


def splice_log_score(
    law: tuple, u: float, method: str, y: NDArray, censored: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """``-log f(y)`` per complete row and ``-log P(Y > y)`` per censored row."""
    from superglm.distributional.row_law import row_log_density

    family, tail_family, body, tail, q, mass, _ = law
    out = np.empty(len(y))
    complete = ~censored
    in_body = complete & (y <= u)
    if np.any(in_body):
        rows = np.flatnonzero(in_body)
        log_f = row_log_density(family, y[rows], body[rows], caller="scores", positions=rows)
        if method == "split":
            log_f = log_f + np.log(mass[rows]) - _log_window(family, 0.0, u, body[rows])
        out[rows] = -log_f
    in_tail = complete & (y > u)
    if np.any(in_tail):
        rows = np.flatnonzero(in_tail)
        log_g = row_log_density(
            tail_family, y[rows] - u, tail[rows], caller="scores", positions=rows
        )
        out[rows] = -(np.log(q[rows]) + log_g)
    if np.any(censored):
        rows = np.flatnonzero(censored)
        out[rows] = -_log_survival(law, u, y[rows], rows)
    return out


def _log_survival(law: tuple, u: float, c: NDArray, rows: NDArray[np.intp]) -> NDArray[np.float64]:
    """``log P(Y > c)``: the tail's own log survival above ``u``, the mixture below it.

    Below ``u`` the body's part ``m P_B(c < Y <= u) / B(u)`` and the tail's ``q`` are added
    in logs, so a body part below the smallest float still gives its log where ``q`` is 0.
    """
    family, tail_family, body, tail, q, mass, _ = law
    out = np.empty(len(c))
    above = c > u
    if np.any(above):
        at = rows[above]
        out[above] = np.log(q[at]) + _log_window(tail_family, c[above] - u, np.inf, tail[at])
    if np.any(~above):
        at = rows[~above]
        params = body[at]
        log_rest = _log_window(family, np.maximum(c[~above], 0.0), u, params) - _log_window(
            family, 0.0, u, params
        )
        with np.errstate(divide="ignore"):
            log_body, log_tail = np.log(mass[at]) + np.minimum(log_rest, 0.0), np.log(q[at])
        out[~above] = np.logaddexp(log_body, log_tail)
    return out


def splice_variance(law: tuple, u: float, *, n_nodes: int = DEFAULT_NODES) -> NDArray[np.float64]:
    """Each row's predictive variance, by the law of total variance over body and tail.

    ``m Var_B + q Var_G + m q (E_B Y - u - E_G)^2``, with the generalized Pareto excess's
    ``Var_G = s^2 / ((1 - xi)^2 (1 - 2 xi))``, infinite from ``xi = 1/2``. The truncated body's
    variance is the quantile integral ``int (Q_B(s) - E_B Y)^2 ds`` on the CRPS's panels. A
    tail of probability 0 is absent, so a row that never reaches it has its body's variance,
    however heavy the tail. Every other piece and term is finite: the shape link keeps
    ``xi`` below 1, and an empty body's pieces are read in logs.
    """
    family, _, body, tail, q, mass, _ = law
    scale, shape = tail[:, 0], tail[:, 1]
    body_mean = _excess(family, np.zeros(len(q)), u, body)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        tail_variance = np.where(
            shape < 0.5, scale**2 / ((1.0 - shape) ** 2 * (1.0 - 2.0 * shape)), np.inf
        )
        tail_part = np.where(q > 0.0, q * tail_variance, 0.0)
    # The body's variance, a quadrature, is read only where the tail leaves the total finite.
    body_variance = np.zeros(len(q))
    rows = np.isfinite(tail_part)
    if np.any(rows):
        body_variance[rows] = _body_moment(family, body[rows], body_mean[rows], u, n_nodes)
    gap = body_mean - u - scale / (1.0 - shape)
    return mass * body_variance + tail_part + mass * q * gap * gap


def _body_moment(
    family: Any, theta: NDArray, centre: NDArray, u: float, n_nodes: int
) -> NDArray[np.float64]:
    """``int_0^1 (Q_B(s) - centre)^2 ds`` per row on the spread's probit panels."""
    n = len(theta)
    log_norm = _log_window(family, 0.0, u, theta)
    fractions, shares = _probit_nodes(n_nodes)
    total = np.zeros(n)
    with fit_pool():  # one crew of threads for the nodes' pooled quantiles
        for fraction, share in zip(fractions, shares, strict=True):
            t = np.full(n, -_PROBIT_EDGE + 2.0 * _PROBIT_EDGE * fraction)
            log_p = special.log_ndtr(t) + log_norm
            quantile = family.quantile_from_log_probability(log_p, theta, u)
            deviation = np.asarray(quantile) - centre
            total += share * deviation * deviation * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi)
    return 2.0 * _PROBIT_EDGE * total


__all__ = ["DEFAULT_NODES", "body_spread", "splice_crps", "splice_log_score", "splice_variance"]
