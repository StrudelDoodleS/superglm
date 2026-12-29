"""An mpmath reference for a Tweedie row's third derivatives on its predictors, and the scale
of the formula each compiled derivative is computed by.

The reference differentiates the row's log-likelihood itself (Dunn and Smyth, *Series
evaluation of Tweedie exponential dispersion model densities*, Statistics and Computing 15,
2005, eq. 4) on ``(log mean, log dispersion, logit power)`` by central differences at five
times the working precision, step ``2^-bits``: truncation ``2^-2 bits`` and rounding
``2^-2 bits`` of the row's value. A positive row sums the series terms of the window the
published curvature sums, found by repeating its walk with the kernel's own float64 ratios,
so the reference is the derivative of that windowed series.

The scale is the formula the kernel evaluates, with every sum replaced by the sum of its
terms' magnitudes; an exponential's argument adds its own magnitude as a relative error (the
exponential's condition number), and a series moment adds the walk's accumulated log-weight
error and its centred deviations' rounding (the window's length times its log-weights' size,
and the term derivatives' magnitudes). Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., 2002, sections 1.7 and 3.1: a computed sum or product errs by a few
``u`` of the magnitudes it adds.
"""

from __future__ import annotations

import functools
import itertools
import math

import mpmath as mp
import numpy as np
from scipy import special

from superglm.distributional.families.tweedie import BoundedPowerLink
from superglm.distributional.kernels import _tweedie_numba as compiled

U = 2.0**-53
LINK = BoundedPowerLink()
LOG_CUTOFF = 37.0
# The packed pairs of the curvature along each axis, as (a, b, q) index triples.
TRIPLES = tuple(
    tuple(tuple(sorted((a, b, q))) for a, b in itertools.combinations_with_replacement(range(3), 2))
    for q in range(3)
)


def effective_rho(eta_phi: float, weight: float, prior: bool) -> float:
    """``rho`` as the kernel forms it: prior weights divide the dispersion."""
    return eta_phi - math.log(weight) if prior else eta_phi


def series_window(y: float, rho: float, power: float, log_cutoff: float = LOG_CUTOFF):
    """``(lowest, highest)`` term of the window the published curvature sums.

    The walk of ``_series_summary``: out from the mode until a term falls ``log_cutoff``
    below it, with the kernel's own ratios.
    """
    r, s = power - 1.0, 2.0 - power
    inverse_r = 1.0 / r
    alpha = s * inverse_r
    zeta = alpha * (math.log(y) - math.log(r)) - math.log(s) - rho * inverse_r
    coefficients = np.full(10, np.nan)
    status, mode, lower_ratio, upper_ratio = compiled._locate_series_mode(zeta, alpha, coefficients)
    assert status == compiled.KERNEL_OK
    lowest = highest = int(mode)
    relative, current = 0.0, int(mode)
    while current > 1:
        ratio = (
            lower_ratio
            if current == mode
            else compiled._log_adjacent_ratio(current - 1, zeta, alpha, coefficients)
        )
        relative -= ratio
        current -= 1
        lowest = current
        if relative <= -log_cutoff:
            break
    relative, current = 0.0, int(mode)
    while True:
        ratio = (
            upper_ratio
            if current == mode
            else compiled._log_adjacent_ratio(current, zeta, alpha, coefficients)
        )
        relative += ratio
        current += 1
        highest = current
        if relative <= -log_cutoff:
            break
    return lowest, highest


def _law(y, weight, prior, window, eta_p):
    """The row's log-likelihood on its predictors, in mpmath.

    The power is the link's float64 value at ``eta_p``, the kernel's input, moved by the
    link's exact increments: the reference differentiates at the kernel's own power.

    Caches ``log_gammas(alpha)`` and ``log_series(rho, p)`` within this closure so repeated
    stencil evaluations reuse values that depend only on ``p`` or ``(rho, p)``.
    """
    y_mp, w = mp.mpf(y), mp.mpf(weight)
    span = mp.mpf(LINK.upper - LINK.lower)
    base_power = mp.mpf(float(LINK.inverse(np.array([eta_p]))[0]))
    base_share = 1 / (1 + mp.exp(-mp.mpf(eta_p)))
    mass = mp.mpf(1) if prior else w
    terms = None if window is None else range(window[0], window[1] + 1)
    log_factorials = None if terms is None else [mp.loggamma(j + 1) for j in terms]

    @functools.cache
    def log_gammas(alpha):
        return [mp.loggamma(alpha * j) for j in terms]

    @functools.cache
    def log_series(rho, p):
        r, s = p - 1, 2 - p
        alpha = s / r
        zeta = alpha * (mp.log(y_mp) - mp.log(r)) - mp.log(s) - rho / r
        logs = [
            j * zeta - factorial - gamma
            for j, factorial, gamma in zip(terms, log_factorials, log_gammas(alpha), strict=True)
        ]
        peak = max(logs)
        return peak + mp.log(mp.fsum(mp.exp(value - peak) for value in logs))

    def at(eta_mu, eta_phi, eta_p):
        rho = eta_phi - mp.log(w) if prior else eta_phi
        p = base_power + span * (1 / (1 + mp.exp(-eta_p)) - base_share)
        r, s = p - 1, 2 - p
        c_term = mp.exp(s * eta_mu)
        if terms is None:
            return -mass * mp.exp(-rho) * c_term / s
        a_term = y_mp * mp.exp(-r * eta_mu)
        series = log_series(rho, p)
        return mass * (mp.exp(-rho) * (-a_term / r - c_term / s) - mp.log(y_mp) + series)

    return at


def reference_thirds(y, eta, weight, prior, bits=96, log_cutoff=LOG_CUTOFF):
    """The ten ``L[a, b, c]``, ``a <= b <= c``, keyed by the sorted triple, as floats, and the
    reference's own error: its quotients' rounding, ``2^-bits`` of the largest value they read
    times their coefficients' sum (``4`` at most) and the values' own rounding at five times the
    precision, well inside ``64 * 2^-bits`` (its truncation is ``2^-2 bits``)."""
    window = None
    if y > 0.0:
        rho = effective_rho(eta[1], weight, prior)
        window = series_window(y, rho, float(LINK.inverse(np.array([eta[2]]))[0]), log_cutoff)
    with mp.workprec(5 * bits):  # whatever precision the tests before it left behind
        law = _law(y, weight, prior, window, eta[2])
        h = mp.ldexp(mp.mpf(1), -bits)
        start = [mp.mpf(float(value)) for value in eta]
        cache: dict[tuple[int, int, int], mp.mpf] = {}

        def f(*steps):
            if steps not in cache:
                cache[steps] = law(*(x + k * h for x, k in zip(start, steps, strict=True)))
            return cache[steps]

        def unit(*pairs):
            steps = [0, 0, 0]
            for index, k in pairs:
                steps[index] += k
            return tuple(steps)

        thirds = {}
        for a, b, c in itertools.combinations_with_replacement(range(3), 3):
            if a == b == c:
                value = (
                    f(*unit((a, 2)))
                    - 2 * f(*unit((a, 1)))
                    + 2 * f(*unit((a, -1)))
                    - f(*unit((a, -2)))
                ) / (2 * h**3)
            elif a == b or b == c:
                double, single = (a, c) if a == b else (c, a)
                value = sum(
                    sign * (f(*unit((double, 1), (single, sign))) - 2 * f(*unit((single, sign)))
                            + f(*unit((double, -1), (single, sign))))
                    for sign in (1, -1)
                ) / (2 * h**3)  # fmt: skip
            else:
                value = sum(
                    sa * sb * sc * f(*unit((a, sa), (b, sb), (c, sc)))
                    for sa, sb, sc in itertools.product((1, -1), repeat=3)
                ) / (8 * h**3)
            thirds[(a, b, c)] = float(value)
        floor = float(64 * mp.ldexp(max(abs(value) for value in cache.values()), -bits))
    return thirds, floor


def reference_values(y, eta, weight, prior, **options) -> tuple[np.ndarray, float]:
    """The kernel's ``values[q, 6]`` for one row, ``-L`` on each axis's packed pairs, and the
    reference's own error."""
    thirds, floor = reference_thirds(y, eta, weight, prior, **options)
    return np.array([[-thirds[triple] for triple in row] for row in TRIPLES]), floor


# ---------------------------------------------------------------- the formula's scale


def _link_scales(eta_p: float) -> tuple[float, float, float]:
    """``|g'|`` and the term scales of ``g''`` and ``g'''``: ``span pq``, ``span pq``,
    ``span pq (1 + 6pq)`` (``q - p`` and ``1 - 6pq`` cancel)."""
    pq = float(special.expit(eta_p) * special.expit(-eta_p))
    span = LINK.upper - LINK.lower
    return span * pq, span * pq, span * pq * (1.0 + 6.0 * pq)


def _chain_scales(naturals: dict, eta_p: float) -> np.ndarray:
    """``values``' scale from the natural derivatives' scales, by the chain terms' magnitudes."""
    g1, g2, g3 = _link_scales(eta_p)
    n = naturals
    entry = {
        "mmm": n["mmm"], "mmr": n["mmr"], "mrr": n["mrr"], "rrr": n["rrr"],
        "mme": n["mmp"] * g1, "mre": n["mrp"] * g1, "rre": n["rrp"] * g1,
        "mee": n["mpp"] * g1 * g1 + n["mp"] * g2,
        "ree": n["rpp"] * g1 * g1 + n["rp"] * g2,
        "eee": n["ppp"] * g1**3 + 3.0 * n["pp"] * g1 * g2 + n["p"] * g3,
    }  # fmt: skip
    names = ("m", "r", "e")
    return np.array(
        [[entry["".join(names[i] for i in triple)] for triple in row] for row in TRIPLES]
    )


def _zero_naturals(eta, weight):
    """Magnitudes of the zero row's ``(m, rho, p)`` formulas (``_zero_third_naturals``)."""
    m, eta_phi = eta[0], eta[1]
    p = float(LINK.inverse(np.array([eta[2]]))[0])
    s = 2.0 - p
    i = 1.0 / s
    # The exponential's argument adds its own magnitude as a relative error.
    lam = weight * math.exp(s * m - eta_phi) * i * (1.0 + abs(s * m) + abs(eta_phi))
    t = abs(m) + i
    spread = t * t + i * i
    return {
        "mmm": s**3 * lam, "mmr": s * s * lam, "mrr": s * lam, "rrr": lam,
        "mmp": s * lam * (1.0 + abs(s * m)), "mrp": abs(m) * s * lam, "rrp": t * lam,
        "mpp": m * m * s * lam, "rpp": spread * lam,
        "ppp": (t**3 + 3.0 * t * i * i + 2.0 * i**3) * lam,
        "mp": abs(m) * s * lam, "rp": t * lam, "p": t * lam, "pp": spread * lam,
    }  # fmt: skip


def _window_moments(y, rho, p, window):
    """The series parts' magnitudes: each moment the cumulants add, in absolute value, with the
    error its centred deviations and log-weights carry (``_series_third_cumulants``)."""
    r, s = p - 1.0, 2.0 - p
    ir, alpha = 1.0 / r, s / r
    log_y = math.log(y)
    d = math.log(r) - log_y + rho
    d_size = abs(math.log(r)) + abs(log_y) + abs(rho)
    zeta = alpha * (log_y - math.log(r)) - math.log(s) - rho * ir
    zeta_size = alpha * (abs(log_y) + abs(math.log(r))) + abs(math.log(s)) + abs(rho) * ir
    zeta_p = (d - s) * ir**2 + 1.0 / s
    zeta_pp = (-2.0 * d + 2.0 + s) * ir**3 + 1.0 / s**2
    zeta_ppp = (6.0 * d - 9.0 - 2.0 * s) * ir**4 + 2.0 / s**3
    zp_size = (d_size + s) * ir**2 + 1.0 / s
    zpp_size = (2.0 * d_size + 2.0 + s) * ir**3 + 1.0 / s**2
    zppp_size = (6.0 * d_size + 9.0 + 2.0 * s) * ir**4 + 2.0 / s**3
    j = np.arange(window[0], window[1] + 1, dtype=np.float64)
    log_w = j * zeta - special.gammaln(j + 1.0) - special.gammaln(alpha * j)
    pi = np.exp(log_w - log_w.max())
    pi /= pi.sum()
    x = (ir - 1.0) * j
    psi0, psi1, psi2 = special.digamma(x), special.polygamma(1, x), special.polygamma(2, x)
    q_p = j * (zeta_p + psi0 * ir**2)
    q_pp = j * zeta_pp - j * j * psi1 * ir**4 - 2.0 * j * psi0 * ir**3
    q_ppp = j * zeta_ppp + j**3 * psi2 * ir**6 + 6.0 * j * j * psi1 * ir**5 + 6.0 * j * psi0 * ir**4
    e_p = j * (zp_size + np.abs(psi0) * ir**2)
    e_pp = j * zpp_size + j * j * psi1 * ir**4 + 2.0 * j * np.abs(psi0) * ir**3
    e_ppp = j * zppp_size + j**3 * np.abs(psi2) * ir**6 + 6 * j * j * psi1 * ir**5
    e_ppp = e_ppp + 6.0 * j * np.abs(psi0) * ir**4
    mean_j = pi @ j
    dj, dy, d2 = j - mean_j, q_p - pi @ q_p, q_pp - pi @ q_pp
    # A centred deviation errs by its terms' magnitudes; a log-weight by the walk's
    # accumulated ratios, which a moment meets as its deviation from the mean.
    ey, e2 = e_p + pi @ e_p, e_pp + pi @ e_pp
    # Each ratio of the walk is ``zeta - log(j + 1) - (lgamma(alpha j + alpha) - lgamma(alpha j))``,
    # rounded on its terms' sizes; a term's log-weight adds the ratios between it and the mode.
    length = window[1] - window[0] + 1
    top = alpha * (window[1] + 1.0)
    step = zeta_size + math.log(window[1] + 1.0) + 2.0 * abs(float(special.gammaln(top))) + 1.0
    weight_error = np.abs(j - j[np.argmax(pi)]) * step + length

    def moment(*factors):
        """``E|prod|`` with each factor's own error and the weights' error."""
        values = [np.abs(f) for f, _ in factors]
        total = np.prod(values, axis=0)
        for index, (_, error) in enumerate(factors):
            others = np.prod([v for k, v in enumerate(values) if k != index], axis=0)
            total = total + others * error
        return float(pi @ (total * (1.0 + weight_error)))

    zero = np.zeros_like(j)
    return {
        "w_p": moment((q_p, e_p)),
        "w_rp": ir**2 * moment((j, zero)) + ir * moment((dj, zero), (dy, ey)),
        "w_pp": moment((q_pp, e_pp)) + moment((dy, ey), (dy, ey)),
        "w_rrr": ir**3 * moment((dj, zero), (dj, zero), (dj, zero)),
        "w_rrp": 2 * ir**3 * moment((dj, zero), (dj, zero))
        + ir**2 * moment((dj, zero), (dj, zero), (dy, ey)),
        "w_rpp": 2 * ir**3 * moment((j, zero))
        + 2 * ir**2 * moment((dj, zero), (dy, ey))
        + ir * moment((d2, e2), (dj, zero))
        + ir * moment((dj, zero), (dy, ey), (dy, ey)),
        "w_ppp": moment((q_ppp, e_ppp))
        + 3 * moment((d2, e2), (dy, ey))
        + moment((dy, ey), (dy, ey), (dy, ey)),
    }


def _positive_naturals(y, eta, weight, prior, window):
    """Magnitudes of the positive row's ``(m, rho, p)`` formulas (``_positive_third_naturals``)."""
    m = eta[0]
    rho = effective_rho(eta[1], weight, prior)
    rho_size = abs(eta[1]) + (abs(math.log(weight)) if prior else 0.0)
    p = float(LINK.inverse(np.array([eta[2]]))[0])
    r, s = p - 1.0, 2.0 - p
    ir, i = 1.0 / r, 1.0 / s
    a = y * math.exp(-r * m) * (1.0 + abs(r * m))
    c = math.exp(s * m) * (1.0 + abs(s * m))
    f = math.exp(-rho) * (1.0 + rho_size)
    am = abs(m)
    b = f * (a * ir + c * i)
    b_p = f * (a * (am * ir + ir**2) + c * (am * i + i**2))
    b_pp = f * (
        a * (m * m * ir + 2 * am * ir**2 + 2 * ir**3) + c * (m * m * i + 2 * am * i**2 + 2 * i**3)
    )
    b_ppp = f * (
        a * (am**3 * ir + 3 * m * m * ir**2 + 6 * am * ir**3 + 6 * ir**4)
        + c * (am**3 * i + 3 * m * m * i**2 + 6 * am * i**3 + 6 * i**4)
    )
    w = _window_moments(y, rho, p, window)
    l_m = f * (a + c)
    l_mm = f * (r * a + s * c)
    mass = 1.0 if prior else weight
    naturals = {
        "mmm": f * (r * r * a + s * s * c), "mmr": l_mm, "mrr": l_m, "rrr": b + w["w_rrr"],
        "mmp": f * (a * (am * r + 1.0) + c * (1.0 + am * s)), "mrp": am * l_m,
        "rrp": b_p + w["w_rrp"], "mpp": m * m * l_m, "rpp": b_pp + w["w_rpp"],
        "ppp": b_ppp + w["w_ppp"], "mp": am * l_m, "rp": b_p + w["w_rp"],
        "p": b_p + w["w_p"], "pp": b_pp + w["w_pp"],
    }  # fmt: skip
    return {key: mass * value for key, value in naturals.items()}


def formula_scale(y, eta, weight, prior, log_cutoff=LOG_CUTOFF) -> np.ndarray:
    """``values``' per-entry scale, ``(3, 6)``, for one row."""
    if y == 0.0:
        naturals = _zero_naturals(eta, weight)
    else:
        rho = effective_rho(eta[1], weight, prior)
        p = float(LINK.inverse(np.array([eta[2]]))[0])
        window = series_window(y, rho, p, log_cutoff)
        naturals = _positive_naturals(y, eta, weight, prior, window)
    return _chain_scales(naturals, eta[2])
