"""Fixtures for the editor's browser maths: SciPy values and condition numbers for the special
functions, and the predicted laws of the log-normal and gamma families."""

from __future__ import annotations

import contextlib
import json
import os
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from superglm.distributional.families import GammaLS, LogNormalLS, LowerBoundedLogLink
from superglm.links import LogLink

EPS = float(np.finfo(np.float64).eps)
MATH_FIXTURE = Path(__file__).parent / "editor_frontend" / "fixtures" / "distribution_math.json"
LAWS_FIXTURE = Path(__file__).parent / "editor_frontend" / "fixtures" / "distribution_laws.json"
# The browser tests allow 1e4 * eps * max(1, kappa) relative error; a stored value that moves by
# the same amount under another SciPy build would already make those tests meaningless.
TOLERANCE = 1e4 * EPS

TAILS = [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.4]
PROBABILITIES = sorted([*TAILS, 0.5, *(1.0 - t for t in TAILS)])
GAMMA_TAILS = [1e-9, 1e-6, 1e-3, 1e-2, 0.1, 0.3, 0.5]
GAMMA_SHAPES = [0.04, 0.25, 1.0, 4.0, 30.0, 400.0]
ERFC_POINTS = [
    -6.0, -3.0, -1.0, -0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.46875, 0.5, 1.0, 2.0, 3.0,
    3.999, 4.0, 4.001, 6.0, 10.0, 20.0, 26.0,
]  # fmt: skip
LNGAMMA_POINTS = [
    0.04, 0.25, 0.5, 0.9, 1.01, 1.5, 1.99, 2.5, 4.0, 9.5, 10.0, 30.0, 400.0, 1e4, 1e6,
]  # fmt: skip
NB_MEANS = [0.05, 0.3, 2.0]
NB_THETAS = [0.5, 3.0, 50.0]
NB_COUNTS = range(5)


def _tail_condition(x, density, tail):
    """kappa = |x f(x) / F(x)|: relative change of a tail probability per relative change of x."""
    return float(np.abs(x * density / tail))


def _quantile_condition(x, x_density, tail):
    """kappa_q = tail / |x f(x)|: relative change of a quantile per relative change of the
    probability of its smaller tail, the reciprocal of `_tail_condition`. A quantile of exactly 0
    has no relative condition number; its row demands the exact 0."""
    return 1.0 if x == 0.0 else float(tail / abs(x_density))


def _normal_rows() -> dict:
    z = special.ndtri(np.array(PROBABILITIES))
    density = stats.norm.pdf(z)
    cdf = special.ndtr(z)
    sf = special.ndtr(-z)
    rows = {"norm_cdf": [], "norm_sf": [], "norm_quantile": []}
    for z_i, d_i, c_i, s_i, p_i in zip(z, density, cdf, sf, PROBABILITIES):
        z_i = float(z_i)
        rows["norm_cdf"].append(
            {"z": z_i, "value": float(c_i), "kappa": _tail_condition(z_i, d_i, c_i)}
        )
        rows["norm_sf"].append(
            {"z": z_i, "value": float(s_i), "kappa": _tail_condition(z_i, d_i, s_i)}
        )
        kappa = _quantile_condition(z_i, z_i * d_i, c_i if p_i <= 0.5 else s_i)
        rows["norm_quantile"].append({"p": p_i, "value": z_i, "kappa": kappa})
    return rows


def _erfc_rows() -> list[dict]:
    rows = []
    for x in ERFC_POINTS:
        value = float(special.erfc(x))
        # d erfc / dx = -2 exp(-x^2) / sqrt(pi); erfcx = exp(x^2) erfc stays finite for large x.
        if x > 0.0:
            kappa = x * 2.0 / np.sqrt(np.pi) / float(special.erfcx(x))
        else:
            kappa = abs(x) * 2.0 / np.sqrt(np.pi) * np.exp(-x * x) / value
        rows.append({"x": x, "value": value, "kappa": float(kappa)})
    return rows


def _gamma_x_grid(a: float) -> list[float]:
    """x at the lower and upper `GAMMA_TAILS` quantiles of Gamma(a)."""
    lower = [float(special.gammaincinv(a, t)) for t in GAMMA_TAILS]
    upper = [float(special.gammainccinv(a, t)) for t in GAMMA_TAILS if t < 0.5]
    return lower + upper


def _gamma_x_density(a: float, x: float) -> float:
    """x f(x) = exp(a ln x - x - lnGamma(a)): the numerator of kappa for P and Q."""
    return float(np.exp(a * np.log(x) - x - special.gammaln(a)))


def _gamma_quantile(a: float, p: float) -> float:
    """The quantile of the smaller tail; 1 - p is exact for p >= 1/2."""
    if p <= 0.5:
        return float(special.gammaincinv(a, p))
    return float(special.gammainccinv(a, 1.0 - p))


def _gamma_rows() -> dict:
    rows = {"gamma_p": [], "gamma_q": [], "gamma_quantile": []}
    probabilities = sorted([*GAMMA_TAILS, *(1.0 - t for t in GAMMA_TAILS if t < 0.5)])
    for a in GAMMA_SHAPES:
        for x in _gamma_x_grid(a):
            p_value = float(special.gammainc(a, x))
            q_value = float(special.gammaincc(a, x))
            xf = _gamma_x_density(a, x)
            rows["gamma_p"].append({"a": a, "x": x, "value": p_value, "kappa": xf / p_value})
            rows["gamma_q"].append({"a": a, "x": x, "value": q_value, "kappa": xf / q_value})
        for p in probabilities:
            x = _gamma_quantile(a, p)
            # The quantile inverts the smaller tail; kappa_q is that tail's.
            tail = float(special.gammainc(a, x)) if p <= 0.5 else float(special.gammaincc(a, x))
            kappa = _quantile_condition(x, _gamma_x_density(a, x), tail)
            rows["gamma_quantile"].append({"a": a, "p": p, "value": x, "kappa": kappa})
    return rows


def _lngamma_rows() -> list[dict]:
    rows = []
    for a in LNGAMMA_POINTS:
        value = float(special.gammaln(a))
        kappa = abs(a * float(special.digamma(a)) / value)
        rows.append({"a": a, "value": value, "kappa": kappa})
    return rows


def _nb_rows() -> dict:
    rows = {"nb_pmf": [], "nb_sf": []}
    for mean in NB_MEANS:
        for theta in NB_THETAS:
            law = stats.nbinom(theta, theta / (theta + mean))
            for k in NB_COUNTS:
                pmf = float(law.pmf(k))
                rows["nb_pmf"].append({"k": k, "mean": mean, "theta": theta, "value": pmf})
                # P(Y >= k) = 1 - sum_{j<k} pmf: kappa is the amplification of the subtraction.
                sf = 1.0 if k == 0 else float(law.sf(k - 1))
                kappa = (1.0 - sf) / sf
                rows["nb_sf"].append(
                    {"k": k, "mean": mean, "theta": theta, "value": sf, "kappa": kappa}
                )
    return rows


def _math_content() -> dict:
    return {
        "erfc": _erfc_rows(),
        **_normal_rows(),
        "lngamma": _lngamma_rows(),
        **_gamma_rows(),
        **_nb_rows(),
    }


def test_math_fixture_is_current():
    content = _math_content()
    if os.environ.get("SUPERGLM_WRITE_FIXTURES") == "1":
        MATH_FIXTURE.write_text(json.dumps(content, indent=1) + "\n")
    stored = json.loads(MATH_FIXTURE.read_text())
    assert stored.keys() == content.keys()
    for name, rows in content.items():
        assert len(stored[name]) == len(rows), name
        for old, new in zip(stored[name], rows):
            assert old.keys() == new.keys(), name
            kappa = max(1.0, new.get("kappa", 1.0))
            for field, value in new.items():
                if field in ("kappa", "value"):
                    scale = kappa if field == "value" else 1.0
                    assert old[field] == pytest.approx(value, rel=TOLERANCE * scale, abs=0.0), (
                        name,
                        new,
                        field,
                    )
                else:
                    assert old[field] == pytest.approx(value, rel=TOLERANCE, abs=0.0), (name, new)


# ── predicted laws ──────────────────────────────────────────────────────────────────────────────

LAW_SEED = 20261103
LAW_PROBABILITIES = [1e-12, 1e-6, 1e-2, 0.1, 0.5, 0.9, 1.0 - 1e-2, 1.0 - 1e-6, 1.0 - 1e-12]
DENSITY_Z = [-3.0, -1.0, 0.0, 1.0, 3.0]
LOG_NORMAL_FLOOR = float(LogNormalLS().scale_floor)
# The browser switches the gamma to the Wilson-Hilferty approximation above this shape.
EXACT_SHAPE_LIMIT = 1e4
EXACT_EDGE_SHAPE = 9990.0
LARGE_SHAPES = [1.01e4, 1e5, 1e7]


def _link_spec(link) -> dict:
    if isinstance(link, LowerBoundedLogLink):
        return {"kind": "floored_log", "floor": float(link.floor)}
    if isinstance(link, LogLink):
        return {"kind": "log"}
    raise TypeError(f"no browser link for {type(link).__name__}")


def _exact_specs() -> list[tuple[str, float, float]]:
    """(family, mean, spread): 20 log-normal and 20 gamma rows drawn over a wide range, then
    the edges: a log-normal scale at the floor and at 2.5, a gamma with CV exactly 1 (mode 0) and
    one just inside the exact-shape limit."""
    rng = np.random.default_rng(LAW_SEED)
    means = 10.0 ** rng.uniform(1.0, 5.0, size=40)
    excess = 10.0 ** rng.uniform(-3.0, np.log10(2.5 - LOG_NORMAL_FLOOR), size=20)
    cvs = 10.0 ** rng.uniform(np.log10(0.02), np.log10(3.0), size=20)
    specs = [("lognormal_mean", m, LOG_NORMAL_FLOOR + e) for m, e in zip(means[:20], excess)]
    specs += [("gamma", m, cv) for m, cv in zip(means[20:], cvs)]
    specs += [
        ("lognormal_mean", 1.0e4, LOG_NORMAL_FLOOR + 1e-9),
        ("lognormal_mean", 3.0e2, 2.5),
        ("gamma", 5.0e3, 1.0),
        ("gamma", 2.0e2, 1.0 / np.sqrt(EXACT_EDGE_SHAPE)),
    ]
    return [(name, float(m), float(spread)) for name, m, spread in specs]


def _mp_tails(mp, name, floor, eta, y):
    """(F, S, x f(x)) at y, in 50-digit arithmetic from the link-scale eta."""
    y = mp.mpf(y)
    if name == "lognormal_mean":
        scale = floor + mp.exp(eta[1])
        z = (mp.log(y) - (mp.mpf(eta[0]) - scale * scale / 2)) / scale
        return mp.ncdf(z), mp.ncdf(-z), mp.npdf(z) / scale
    shape = mp.exp(-2 * mp.mpf(eta[1]))
    x = y * shape / mp.exp(eta[0])
    density = mp.exp(shape * mp.log(x) - x - mp.loggamma(shape))
    lower = mp.gammainc(shape, 0, x, regularized=True)
    return lower, mp.gammainc(shape, x, mp.inf, regularized=True), density


def _mp_log10_density(mp, name, floor, log10_y, e0, e1):
    """log10 of the density of log10 Y: ln(ln 10 * y f_Y(y)) / ln 10."""
    ln10 = mp.log(10)
    if name == "lognormal_mean":
        scale = floor + mp.exp(e1)
        z = (log10_y * ln10 - (e0 - scale * scale / 2)) / scale
        return (mp.log(ln10 / scale) - mp.log(2 * mp.pi) / 2 - z * z / 2) / ln10
    shape = mp.exp(-2 * e1)
    log_scaled = log10_y * ln10 - (e0 + 2 * e1)  # ln (y / theta)
    return (mp.log(ln10) + shape * log_scaled - mp.exp(log_scaled) - mp.loggamma(shape)) / ln10


def _mp_density_condition(mp, name, floor, log10_y, eta):
    """sum_i |a_i d v / d a_i| over the inputs a = (log10 y, eta0, eta1) of v = log10 density: the
    absolute error that a relative rounding of each input costs."""
    args = [mp.mpf(log10_y), mp.mpf(eta[0]), mp.mpf(eta[1])]
    total = mp.mpf(0)
    for i, arg in enumerate(args):

        def along(value, i=i):
            moved = [*args]
            moved[i] = value
            return _mp_log10_density(mp, name, floor, *moved)

        total += abs(arg * mp.diff(along, arg))
    return total


def _mp_mode(mp, name, floor, eta):
    """The mode by the algebra mean * exp(-1.5 s^2) or mean * (1 - CV^2), which differs from the
    browser's mu - s^2 and (k - 1) theta routes; and its condition number."""
    mean = mp.exp(eta[0])
    if name == "lognormal_mean":
        scale = floor + mp.exp(eta[1])
        return mean * mp.exp(-1.5 * scale * scale), 1 + abs(mp.mpf(eta[0])) + 3 * scale * scale
    cv2 = mp.exp(2 * mp.mpf(eta[1]))
    if cv2 >= 1:
        return mp.mpf(0), mp.mpf(1)
    return mean * (1 - cv2), 1 / (1 - cv2)


def _assert_family_agrees(label, got, tail, kappa_tail):
    """The family's value, as a tail probability, equals the 50-digit tail to the fixture bound."""
    bound = TOLERANCE * max(1.0, kappa_tail) * tail
    assert abs(got - tail) <= bound, (label, got, tail, bound)


def _law_row(mp, name: str, mean: float, spread: float, *, with_tails: bool) -> dict:
    family = LogNormalLS() if name == "lognormal_mean" else GammaLS()
    links = [spec.default_link for spec in family.parameters]
    natural = np.array([mean, spread])
    eta = [float(links[j].link(natural[j : j + 1])[0]) for j in range(2)]
    # The family sees the natural parameters its links give back, as a fitted model's do.
    theta = np.array([[float(links[j].inverse(np.array([eta[j]]))[0]) for j in range(2)]])
    specs = [_link_spec(link) for link in links]
    floor = specs[1].get("floor", 0.0)
    mode, mode_kappa = _mp_mode(mp, name, floor, eta)
    row = {
        "family": name,
        "links": specs,
        "natural": theta[0].tolist(),
        "eta": eta,
        "mean": {"value": float(family.default_prediction(theta)[0]), "kappa": 1.0},
        "mode": {"value": float(mode), "kappa": float(mode_kappa)},
    }
    if with_tails:
        row.update(_law_tails(mp, family, name, floor, eta, theta))
    row["log10_density"] = []
    for point in _density_points(mp, name, floor, eta):
        value = _mp_log10_density(mp, name, floor, mp.mpf(point), mp.mpf(eta[0]), mp.mpf(eta[1]))
        condition = _mp_density_condition(mp, name, floor, point, eta)
        row["log10_density"].append(
            {"l": point, "value": float(value), "condition": float(condition)}
        )
    return row


def _density_points(mp, name, floor, eta) -> list[float]:
    """log10 y at the log-scale mean plus DENSITY_Z log-scale standard deviations (the log-normal
    scale; the gamma's CV, capped at 1), in 50-digit arithmetic so no platform moves them."""
    spread = floor + mp.exp(eta[1]) if name == "lognormal_mean" else min(mp.exp(eta[1]), 1)
    return [float((mp.mpf(eta[0]) + z * spread) / mp.log(10)) for z in DENSITY_Z]


def _law_tails(mp, family, name, floor, eta, theta) -> dict:
    """cdf, sf and quantile rows at the family's quantiles of LAW_PROBABILITIES. The evaluation
    points are those quantiles to 10 significant digits, so that the last digits of SciPy's
    inversion do not move them; the family's value is checked against the 50-digit tail."""
    grid = np.array(LAW_PROBABILITIES)
    repeated = np.repeat(theta, len(grid), axis=0)
    quantiles = np.asarray(family.quantile(grid, repeated))
    points = np.array([float(f"{q:.10g}") for q in quantiles])
    cdf = np.asarray(family.cdf(points, repeated))
    rows = {"cdf": [], "sf": [], "quantile": []}
    for i, p in enumerate(LAW_PROBABILITIES):
        lower, upper, x_density = _mp_tails(mp, name, floor, eta, points[i])
        exact_lower, exact_upper, exact_density = _mp_tails(mp, name, floor, eta, quantiles[i])
        small_tail = exact_lower if p <= 0.5 else exact_upper
        target = p if p <= 0.5 else 1.0 - p
        label = (name, eta, p)
        _assert_family_agrees(
            ("quantile", *label), float(small_tail), target, exact_density / small_tail
        )
        _assert_family_agrees(("cdf", *label), float(cdf[i]), float(lower), x_density / lower)
        tail = lower if p <= 0.5 else upper
        rows["cdf"].append(
            {"y": float(points[i]), "value": float(cdf[i]), "kappa": float(x_density / lower)}
        )
        rows["sf"].append(
            {"y": float(points[i]), "value": float(upper), "kappa": float(x_density / upper)}
        )
        rows["quantile"].append(
            {
                "p": p,
                "value": float(quantiles[i]),
                "kappa": _quantile_condition(points[i], x_density, tail),
            }
        )
    return rows


def _laws_content() -> dict:
    mp = pytest.importorskip("mpmath")
    with mp.workdps(50):
        rows = [_law_row(mp, *spec, with_tails=True) for spec in _exact_specs()]
        large = [
            _law_row(mp, "gamma", mean, 1.0 / np.sqrt(shape), with_tails=False)
            for mean, shape in zip([1.5e3, 1.0e3, 1.0e2], LARGE_SHAPES)
        ]
    return {
        "exact_shape_limit": EXACT_SHAPE_LIMIT,
        "probabilities": LAW_PROBABILITIES,
        "rows": rows,
        "large_shape_rows": large,
    }


def _assert_current(old, new, where: str = "") -> None:
    """Stored fixture equals the regenerated one: a `value` to TOLERANCE * max(1, kappa), every
    other number to TOLERANCE, everything else exactly."""
    if isinstance(new, dict):
        assert isinstance(old, dict) and old.keys() == new.keys(), where
        scale = max(1.0, new.get("kappa", 1.0))
        for key, value in new.items():
            if key == "value":
                assert old[key] == pytest.approx(value, rel=TOLERANCE * scale, abs=0.0), (
                    where,
                    key,
                )
            else:
                _assert_current(old[key], value, f"{where}/{key}")
    elif isinstance(new, list):
        assert isinstance(old, list) and len(old) == len(new), where
        for i, (old_item, new_item) in enumerate(zip(old, new)):
            _assert_current(old_item, new_item, f"{where}[{i}]")
    elif isinstance(new, str):
        assert old == new, where
    else:
        assert old == pytest.approx(new, rel=TOLERANCE, abs=0.0), where


def test_laws_fixture_is_current():
    content = _laws_content()
    if os.environ.get("SUPERGLM_WRITE_FIXTURES") == "1":
        LAWS_FIXTURE.write_text(json.dumps(content, indent=1) + "\n")
    _assert_current(json.loads(LAWS_FIXTURE.read_text()), content)


# ── spliced laws ────────────────────────────────────────────────────────────────────────────────
#
# The browser's spliced law (distribution/splice.js) is pinned to the library's `Splice`: small
# splices are fitted here, each row's link-scale predictors are stored, and the library's answers
# at exactly those predictors are the fixture's values. The pieces' predictions are replaced by
# the stored predictors and everything after them is the library's own code, so the stored values
# move with no fit. Each value carries its condition number kappa, the sum over its inputs x of
# |x d ln v / d x| (with 1 + |eta| for a predictor, whose rounding is absolute), read by central
# differences from an independent SciPy rebuild of the law; the rebuild must also agree with the
# library to the fixture's bound, which keeps the stored values honest.

SPLICE_FIXTURE = Path(__file__).parent / "editor_frontend" / "fixtures" / "splice_laws.json"
SPLICE_SEED = 20261204
SPLICE_THRESHOLD = 3000.0
SPLICE_ROWS = 1500
SPLICE_X = [0.1, 0.5, 0.9]
SPLICE_PROBABILITIES = [
    1e-12, 1e-9, 1e-6, 1e-3, 0.05, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999,
    1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-12,
]  # fmt: skip
# Amounts: shares of the threshold u, then the 0.99 and 0.9999 quantiles.
SPLICE_SHARES = [0.01, 0.1, 0.5, 0.9, 0.999, 1.0, 1.001, 1.5]
SPLICE_LEVELS = {"q99": 0.99, "q9999": 0.9999}
# Layers [a, b]: shares of u, or a named quantile.
SPLICE_LAYERS = [
    (-0.1, 0.2), (0.0, 0.5), (0.25, 1.0), (0.5, 0.6), (0.5, 2.0), (1.0, "q99"),
    (0.01, "q9999"), ("q99", "q9999"),
]  # fmt: skip
# Central differences of ln v in ln x or eta: truncation h^2 and rounding u / h both near 1e-8, so
# kappa is good to many more digits than a tolerance scale needs.
DIFFERENCE_STEP = 1e-4
# kappa is a scale for a tolerance; across SciPy builds its differences move far below this.
KAPPA_AGREEMENT = 1e-6
# A refit's predictors match the stored ones to this: the fit's own tolerance, far above the
# rounding a BLAS build moves them by.
FIT_AGREEMENT = 1e-6

EXCEEDANCE_LINK_KINDS = {
    "LogitLink": "logit",
    "ProbitLink": "probit",
    "CloglogLink": "cloglog",
    "CauchitLink": "cauchit",
    "LogLink": "log",
    "IdentityLink": "identity",
    "SqrtLink": "sqrt",
    "InverseLink": "inverse",
    "InverseSquaredLink": "inverse_squared",
}


def _piece_link_spec(link) -> dict:
    """A body or tail link as the browser reads it: `_link_spec`, plus the tail's bounded shape."""
    from superglm.distributional.families._links import BoundedLogitLink

    if type(link) is BoundedLogitLink:
        return {"kind": "bounded_logit", "lower": float(link.lower), "upper": float(link.upper)}
    return _link_spec(link)


def _exceedance_link_spec(link) -> dict:
    from superglm.links import PowerLink

    if type(link) is PowerLink:
        return {"kind": "power", "power": float(link.power)}
    return {"kind": EXCEEDANCE_LINK_KINDS[type(link).__name__]}


def _splice_book():
    """Simulated amounts: a gamma body growing with x and, with a chance that grows with x, a
    generalized Pareto excess over the threshold."""
    rng = np.random.default_rng(SPLICE_SEED)
    x = rng.uniform(0.0, 1.0, SPLICE_ROWS)
    body = rng.gamma(2.0, 250.0 * np.exp(0.5 * x))
    large = rng.uniform(size=SPLICE_ROWS) < 0.08 + 0.05 * x
    excess = 1000.0 * (1.0 + 0.3 * x) * (rng.uniform(size=SPLICE_ROWS) ** -0.3 - 1.0) / 0.3
    y = np.where(large, SPLICE_THRESHOLD + excess, body)
    return pd.DataFrame({"x": x}), y


def _fit_splices() -> dict:
    from superglm import Splice
    from superglm.distributional.families import GammaLS as Gamma
    from superglm.distributional.families import LogNormalLS as LogNormal

    X, y = _splice_book()
    fitted = {}
    for name, family in (("gamma", Gamma), ("lognormal_mean", LogNormal)):
        for method in ("split", "layer"):
            splice = Splice(family(), threshold=SPLICE_THRESHOLD, terms=["x"], method=method)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted[(name, method)] = splice.fit(X, y)
    return fitted


def _pieces_links(splice) -> tuple[list, list, object | None]:
    def links(model):
        return [state.link for state in model._require_fitted().layout.predictors]

    exceedance = None if splice.exceedance_ is None else splice.exceedance_._link
    return links(splice.body_), links(splice.tail_), exceedance


def _fitted_predictors(splice) -> list[dict]:
    """Each SPLICE_X row's link-scale predictors, as the fitted pieces give them, then the middle
    row with the body's mean moved to the threshold: there the body puts about half its mass
    above u, so a split law's 1e-12 quantile asks the body for a level below 1e-12."""
    X = pd.DataFrame({"x": SPLICE_X})
    body = splice.body_.predict_link(X).to_numpy()
    tail = splice.tail_.predict_link(X).to_numpy()
    exceedance = (
        None if splice.exceedance_ is None else splice.exceedance_._predict_eta_raw_exact(X)
    )
    rows = [
        {
            "body": body[i].tolist(),
            "tail": tail[i].tolist(),
            "exceedance": None if exceedance is None else float(exceedance[i]),
        }
        for i in range(len(SPLICE_X))
    ]
    middle = rows[len(rows) // 2]
    return [*rows, {**middle, "body": [float(np.log(splice.threshold)), middle["body"][1]]}]


@contextlib.contextmanager
def _library_at(splice, eta: dict, n: int):
    """``n`` identical rows on which ``splice`` answers at the predictors ``eta``: the pieces'
    predictions are replaced, and every step after them is the library's own."""
    from superglm.model import base as model_base

    body = splice.body_._require_fitted().parameters_from_eta(np.tile(eta["body"], (n, 1)))
    tail = splice.tail_._require_fitted().parameters_from_eta(np.tile(eta["tail"], (n, 1)))
    with contextlib.ExitStack() as stack:
        for piece, values in ((splice.body_, body), (splice.tail_, tail)):
            stack.enter_context(
                mock.patch.object(
                    piece, "predict_parameters", lambda X, offsets=None, v=values: pd.DataFrame(v)
                )
            )
        if eta["exceedance"] is not None:
            stack.enter_context(
                mock.patch.object(
                    model_base,
                    "predict_eta_raw_exact",
                    lambda model, X, offset=None, **_: np.full(n, eta["exceedance"]),
                )
            )
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        yield pd.DataFrame({"x": np.full(n, 0.5)})


class _SplicedRebuild:
    """The spliced law of one row from its link-scale predictors, by SciPy's special functions
    and the formulas of Reynkens et al. (2017) section 2.1 and Coles (2001) chapter 4: an
    independent reference for the library's values, and the function kappa is read from."""

    def __init__(self, body_name, method, u, eta, body_links, tail_links, exceedance_link):
        e0, e1 = eta["body"]
        self.body_name, self.method, self.u = body_name, method, u
        self.mean = np.exp(e0)
        if body_name == "gamma":
            self.shape, self.theta = np.exp(-2.0 * e1), np.exp(e0 + 2.0 * e1)
        else:
            self.s = body_links[1].get("floor", 0.0) + np.exp(e1)
            self.mu = e0 - self.s**2 / 2.0
        t0, t1 = eta["tail"]
        lower, upper = tail_links[1]["lower"], tail_links[1]["upper"]
        self.sigma = np.exp(t0)
        self.xi = lower + (upper - lower) * special.expit(t1)
        self.decay = (upper - lower) * special.expit(-t1) + (1.0 - upper)
        at_u = self.body_cdf(u)
        if method == "layer":
            self.q, self.mass, self.weight = self.body_sf(u), at_u, 1.0
        else:
            assert exceedance_link == {"kind": "logit"}
            e = eta["exceedance"]
            self.q, self.mass = special.expit(e), special.expit(-e)
            self.weight = self.mass / at_u

    # the body
    def _z(self, y, biased=False):
        return (np.log(y) - self.mu - (self.s**2 if biased else 0.0)) / self.s

    def body_cdf(self, y, biased=False):
        if y <= 0.0:
            return 0.0
        if self.body_name == "gamma":
            return special.gammainc(self.shape + biased, y / self.theta)
        return special.ndtr(self._z(y, biased))

    def body_sf(self, y, biased=False):
        if y <= 0.0:
            return 1.0
        if self.body_name == "gamma":
            return special.gammaincc(self.shape + biased, y / self.theta)
        return special.ndtr(-self._z(y, biased))

    def body_window(self, lo, hi, biased=False):
        below, above = self.body_cdf(hi, biased), self.body_sf(lo, biased)
        if below <= above:
            return max(below - self.body_cdf(lo, biased), 0.0)
        return max(above - self.body_sf(hi, biased), 0.0)

    def body_logpdf(self, y):
        if self.body_name == "gamma":
            k = self.shape
            return (
                (k - 1.0) * np.log(y) - y / self.theta - special.gammaln(k) - k * np.log(self.theta)
            )
        z = self._z(y)
        return -np.log(y * self.s) - 0.5 * np.log(2.0 * np.pi) - z * z / 2.0

    def body_quantile(self, p):
        if self.body_name == "gamma":
            x = (
                special.gammaincinv(self.shape, p)
                if p <= 0.5
                else special.gammainccinv(self.shape, 1.0 - p)
            )
            return x * self.theta
        return np.exp(self.mu + self.s * special.ndtri(p))

    def partial_moment(self, lo, hi):
        return self.mean * self.body_window(lo, hi, biased=True)

    # the tail
    def tail_logsf(self, x):
        z = self.xi * x / self.sigma
        return -(x / self.sigma) * (np.log1p(z) / z if z else 1.0)

    def tail_logpdf(self, x):
        z = self.xi * x / self.sigma
        return (
            -np.log(self.sigma) - (x / self.sigma) * (np.log1p(z) / z if z else 1.0) - np.log1p(z)
        )

    def tail_layer(self, a, w):
        scale_a = self.sigma + self.xi * a
        z = self.xi * w / scale_a
        h = (w / scale_a) * (np.log1p(z) / z if z else 1.0)
        k = h * self.decay
        return np.exp(self.tail_logsf(a)) * scale_a * h * (-np.expm1(-k) / k if k else 1.0)

    # the spliced law
    def pdf(self, y):
        u = self.u
        if y <= u:
            return self.weight * np.exp(self.body_logpdf(y))
        return self.q * np.exp(self.tail_logpdf(y - u))

    def cdf(self, y):
        u = self.u
        if y <= u:
            return self.weight * self.body_cdf(y)
        return self.mass - self.q * np.expm1(self.tail_logsf(y - u))

    def sf(self, y):
        u = self.u
        if y <= u:
            return self.weight * self.body_window(y, u) + self.q
        return self.q * np.exp(self.tail_logsf(y - u))

    def quantile(self, p):
        if p < self.mass:
            return self.body_quantile(p / self.weight)
        d = -np.log((1.0 - p) / self.q)
        return self.u + self.sigma * d * special.exprel(self.xi * d)

    def mean_value(self):
        body = self.weight * self.partial_moment(0.0, self.u)
        return self.q * self.u + body + self.q * self.sigma / self.decay

    def layer(self, a, b):
        u, w = self.u, b - a
        certain = min(max(-a, 0.0), w)
        start = max(a, 0.0)
        below = min(max(u - start, 0.0), w - certain)
        out = certain + self.q * below
        if below > 0.0:
            end = min(start + below, u)
            ramp = self.partial_moment(start, end) - start * self.body_window(start, end)
            out += self.weight * (below * self.body_window(end, u) + max(ramp, 0.0))
        rest = w - certain - below
        if rest > 0.0:
            out += self.q * self.tail_layer(max(start - u, 0.0), rest)
        return out


def _eta_vector(eta: dict) -> list[float]:
    return [*eta["body"], *eta["tail"], *([] if eta["exceedance"] is None else [eta["exceedance"]])]


def _eta_from_vector(values, template: dict) -> dict:
    values = [float(v) for v in values]
    return {
        "body": values[:2],
        "tail": values[2:4],
        "exceedance": None if template["exceedance"] is None else values[4],
    }


def _log_difference(f, below, above, step):
    return abs(np.log(f(above)) - np.log(f(below))) / step


def _eta_condition(rebuild_at, eta: dict, value_of) -> float:
    """sum_j (1 + |eta_j|) |d ln v / d eta_j| for v = value_of(rebuild at eta)."""
    vector = np.array(_eta_vector(eta))
    total = 0.0
    for j, eta_j in enumerate(vector):
        step = np.zeros_like(vector)
        step[j] = DIFFERENCE_STEP

        def value(shift, j=j):
            return value_of(rebuild_at(_eta_from_vector(vector + shift, eta)))

        total += (1.0 + abs(eta_j)) * _log_difference(value, -step, step, 2.0 * DIFFERENCE_STEP)
    return float(total)


def _amount_condition(f, y, u) -> float:
    """|d ln f / d ln y|, from the left at u, where the density steps."""
    if y == u:
        return _log_difference(f, y * np.exp(-DIFFERENCE_STEP), y, DIFFERENCE_STEP)
    return _log_difference(
        f, y * np.exp(-DIFFERENCE_STEP), y * np.exp(DIFFERENCE_STEP), 2.0 * DIFFERENCE_STEP
    )


def _agrees(label, got, reference, kappa) -> None:
    bound = TOLERANCE * max(1.0, kappa) * abs(reference)
    assert abs(got - reference) <= bound, (label, got, reference, kappa)


def _ten_digits(value: float) -> float:
    return float(f"{value:.10g}")


def _splice_row(splice, body_name: str, method: str, x: float, eta: dict) -> dict:
    u = splice.threshold
    body_links, tail_links, exceedance = _pieces_links(splice)
    specs = (
        [_piece_link_spec(link) for link in body_links],
        [_piece_link_spec(link) for link in tail_links],
        None if exceedance is None else _exceedance_link_spec(exceedance),
    )

    def rebuild_at(at: dict) -> _SplicedRebuild:
        return _SplicedRebuild(body_name, method, u, at, *specs)

    reference = rebuild_at(eta)
    levels = list(SPLICE_LEVELS.values())
    with _library_at(splice, eta, len(levels)) as X:
        upper = splice.predict_quantile(X, np.array(levels))
    named = {name: _ten_digits(v) for name, v in zip(SPLICE_LEVELS, upper)}
    amounts = [share * u for share in SPLICE_SHARES] + list(named.values())

    def point(key) -> float:
        return named[key] if isinstance(key, str) else key * u

    layers = [(point(a), point(b)) for a, b in SPLICE_LAYERS]

    y = np.array(amounts)
    with _library_at(splice, eta, len(y)) as X:
        answers = {
            "pdf": splice.predict_pdf(X, y),
            "cdf": splice.predict_cdf(X, y),
            "sf": splice.predict_survival(X, y),
        }
    p = np.array(SPLICE_PROBABILITIES)
    with _library_at(splice, eta, len(p)) as X:
        quantiles = splice.predict_quantile(X, p)
    with _library_at(splice, eta, 1) as X:
        mean = float(splice.predict(X)[0])
        above = float(splice._law(X, None)[4][0])
    a = np.array([pair[0] for pair in layers])
    b = np.array([pair[1] for pair in layers])
    with _library_at(splice, eta, len(a)) as X:
        layer_values = splice.predict_layer(X, a, b - a)

    row = {"x": x, "eta": eta}
    for name, values in answers.items():
        row[name] = []
        for y_i, value in zip(amounts, values):
            f = getattr(reference, name)
            kappa = (
                abs(np.log(value))
                + _amount_condition(f, y_i, u)
                + _eta_condition(
                    rebuild_at, eta, lambda r, y_i=y_i, name=name: getattr(r, name)(y_i)
                )
            )
            _agrees((name, body_name, method, eta, y_i), float(value), f(y_i), kappa)
            row[name].append({"y": y_i, "value": float(value), "kappa": float(kappa)})
    row["quantile"] = []
    for p_i, value in zip(SPLICE_PROBABILITIES, quantiles):
        tail = min(p_i, 1.0 - p_i)
        kappa = tail / (value * reference.pdf(value)) + _eta_condition(
            rebuild_at, eta, lambda r, p_i=p_i: r.quantile(p_i)
        )
        _agrees(
            ("quantile", body_name, method, eta, p_i), float(value), reference.quantile(p_i), kappa
        )
        row["quantile"].append({"p": p_i, "value": float(value), "kappa": float(kappa)})
    kappa = 1.0 + _eta_condition(rebuild_at, eta, lambda r: r.mean_value())
    _agrees(("mean", body_name, method, eta), mean, reference.mean_value(), kappa)
    row["mean"] = {"value": mean, "kappa": kappa}
    kappa = 1.0 + _eta_condition(rebuild_at, eta, lambda r: r.q)
    _agrees(("above", body_name, method, eta), above, reference.q, kappa)
    row["above"] = {"value": above, "kappa": kappa}
    row["layer"] = []
    for (a_i, b_i), value in zip(layers, layer_values):
        ends = abs(a_i) * reference.sf(a_i) + abs(b_i) * reference.sf(b_i)
        kappa = (
            1.0
            + ends / value
            + _eta_condition(rebuild_at, eta, lambda r, a_i=a_i, b_i=b_i: r.layer(a_i, b_i))
        )
        _agrees(
            ("layer", body_name, method, eta, a_i, b_i),
            float(value),
            reference.layer(a_i, b_i),
            kappa,
        )
        row["layer"].append({"a": a_i, "b": b_i, "value": float(value), "kappa": float(kappa)})
    return row


def _splice_content(fitted: dict, stored: dict | None = None) -> dict:
    """The fixture from the ``fitted`` splices: at their predictors, or at ``stored``'s."""
    splices = []
    for i, ((body_name, method), splice) in enumerate(fitted.items()):
        body_links, tail_links, exceedance = _pieces_links(splice)
        etas = (
            _fitted_predictors(splice)
            if stored is None
            else [row["eta"] for row in stored["splices"][i]["rows"]]
        )
        splices.append(
            {
                "body_family": body_name,
                "method": method,
                "threshold": splice.threshold,
                "body_links": [_piece_link_spec(link) for link in body_links],
                "tail_links": [_piece_link_spec(link) for link in tail_links],
                "exceedance_link": None
                if exceedance is None
                else _exceedance_link_spec(exceedance),
                "rows": [
                    _splice_row(splice, body_name, method, x, eta)
                    for x, eta in zip([*SPLICE_X, None], etas, strict=True)
                ],
            }
        )
    return {
        "probabilities": SPLICE_PROBABILITIES,
        "splices": splices,
        "partial_moments": _partial_moment_rows(),
        "tail_layers": _tail_layer_rows(),
        "exceedance": _exceedance_rows(),
    }


# Bodies for the partial moment: gamma CVs and log-normal scales, at a mean of 1000.
PARTIAL_GAMMA_CVS = [0.05, 0.4, 1.0, 2.5]
PARTIAL_LOG_NORMAL_SCALES = [0.2, 1.0, 2.0]
# Windows end at these quantiles of the size-biased law, Y weighted by y.
# The last window holds 1e-9 of the size-biased law: read from the lower tail, its difference
# would lose seven digits.
PARTIAL_LEVELS = [1e-6, 0.3, 0.5, 0.9, 1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-12]


def _partial_moment_rows() -> list[dict]:
    """E[Y 1(lo < Y <= hi)] for gamma and log-normal bodies, as the mean times the window of the
    size-biased law: SciPy's `gammainc` (shape k + 1) and `ndtr` (location mu + s^2)."""
    rows = []
    bodies = [("gamma", GammaLS(), cv) for cv in PARTIAL_GAMMA_CVS]
    bodies += [("lognormal_mean", LogNormalLS(), s) for s in PARTIAL_LOG_NORMAL_SCALES]
    for name, family, spread in bodies:
        links = [spec.default_link for spec in family.parameters]
        specs = [_link_spec(link) for link in links]
        natural = np.array([1000.0, spread])
        eta = [float(links[j].link(natural[j : j + 1])[0]) for j in range(2)]
        template = {"body": eta, "tail": [0.0, 0.0], "exceedance": None}

        def body_at(at: dict, name=name, specs=specs) -> _SplicedRebuild:
            rebuild = object.__new__(_SplicedRebuild)
            e0, e1 = at["body"]
            rebuild.body_name, rebuild.mean = name, np.exp(e0)
            if name == "gamma":
                rebuild.shape, rebuild.theta = np.exp(-2.0 * e1), np.exp(e0 + 2.0 * e1)
            else:
                rebuild.s = specs[1].get("floor", 0.0) + np.exp(e1)
                rebuild.mu = e0 - rebuild.s**2 / 2.0
            return rebuild

        body = body_at(template)
        if name == "gamma":
            ends = [
                body.theta * float(special.gammaincinv(body.shape + 1.0, t)) for t in PARTIAL_LEVELS
            ]
        else:
            ends = [
                float(np.exp(body.mu + body.s**2 + body.s * special.ndtri(t)))
                for t in PARTIAL_LEVELS
            ]
        ends = [_ten_digits(c) for c in ends]
        windows = [(0.0, c) for c in ends] + list(zip(ends[:-1], ends[1:]))
        for lo, hi in windows:
            value = body.partial_moment(lo, hi)
            # d/dc of the moment is c f(c), so each end adds c^2 f(c) / value.
            ends_term = sum(c * c * np.exp(body.body_logpdf(c)) for c in (lo, hi) if c > 0.0)
            kappa = 1.0 + ends_term / value
            vector = np.array(eta)
            for j in range(2):
                step = np.zeros(2)
                step[j] = DIFFERENCE_STEP

                def moved(shift, j=j):
                    at = {**template, "body": list(vector + shift)}
                    return body_at(at).partial_moment(lo, hi)

                kappa += (1.0 + abs(vector[j])) * _log_difference(
                    moved, -step, step, 2.0 * DIFFERENCE_STEP
                )
            rows.append(
                {
                    "family": name,
                    "links": specs,
                    "eta": eta,
                    "lo": lo,
                    "hi": hi,
                    "value": float(value),
                    "kappa": float(kappa),
                }
            )
    return rows


TAIL_SCALE_ETA = 7.0
# Shapes from near 0 to near 1, where the layer's two closed forms meet their limits.
TAIL_SHAPES = ["1e-14", "1e-9", "1e-4", "0.3", "0.9", "0.999999", "0.9999999999"]
# Layers [a, b] of the excess, in units of the scale.
TAIL_WINDOWS = [(0.0, 0.1), (0.0, 10.0), (1.0, 1e4), (10.0, 11.0)]


def _tail_layer_rows() -> list[dict]:
    """E[min(max(X - a, 0), b - a)] of the generalized Pareto excess at shapes near 0 and near 1:
    the closed form in 50-digit arithmetic, which the library's `_tail_layer` must match."""
    from superglm.distributional.families import GeneralizedParetoLSS
    from superglm.distributional.splice import _tail_layer

    mp = pytest.importorskip("mpmath")
    family = GeneralizedParetoLSS()
    links = [spec.default_link for spec in family.parameters]
    specs = [_piece_link_spec(link) for link in links]
    rows = []
    with mp.workdps(50):

        def layer(eta_s, eta_xi, a, b):
            sigma, xi = mp.exp(eta_s), 1 / (1 + mp.exp(-eta_xi))
            scale_a = sigma + xi * a
            survival = (1 + xi * a / sigma) ** (-1 / xi)
            decay = (1 + xi * (b - a) / scale_a) ** (-(1 - xi) / xi)
            return survival * scale_a / (1 - xi) * (1 - decay)

        for shape in TAIL_SHAPES:
            xi = mp.mpf(shape)
            eta_xi = float(mp.log(xi / (1 - xi)))
            sigma = float(mp.exp(TAIL_SCALE_ETA))
            for lo, hi in TAIL_WINDOWS:
                a, b = lo * sigma, hi * sigma
                value = layer(mp.mpf(TAIL_SCALE_ETA), mp.mpf(eta_xi), mp.mpf(a), mp.mpf(b))
                inputs = [mp.mpf(TAIL_SCALE_ETA), mp.mpf(eta_xi), mp.mpf(a), mp.mpf(b)]
                kappa = mp.mpf(1)
                for i, arg in enumerate(inputs):

                    def along(v, i=i):
                        moved = [*inputs]
                        moved[i] = v
                        return mp.log(layer(*moved))

                    weight = (1 + abs(arg)) if i < 2 else abs(arg)
                    kappa += weight * abs(mp.diff(along, arg))
                theta = np.array(
                    [[float(links[0].inverse(np.array([TAIL_SCALE_ETA]))[0]),
                      float(links[1].inverse(np.array([eta_xi]))[0])]]
                )  # fmt: skip
                library = _tail_layer(family, np.array([a]), np.array([b - a]), theta, np.ones(1))
                _agrees(("tail layer", shape, a, b), float(library[0]), float(value), float(kappa))
                rows.append(
                    {
                        "links": specs,
                        "eta": [TAIL_SCALE_ETA, eta_xi],
                        "a": a,
                        "b": b,
                        "value": float(value),
                        "kappa": float(kappa),
                    }
                )
    return rows


EXCEEDANCE_ETAS = [-40.0, -5.0, -1.0, -1e-3, 0.0, 0.3, 0.97, 2.0, 8.0, 40.0]


def _exceedance_links() -> list:
    from superglm.links import PowerLink

    return [*(kind for kind in EXCEEDANCE_LINK_KINDS.values()), PowerLink(2.0), PowerLink(-1.0)]


def _exceedance_rows() -> list[dict]:
    """The chance above the threshold and its complement under every binomial link SuperGLM
    fits, from the library's own `predict_with_complement` at each predictor: logit, probit and
    cloglog at the row's predictor, the others clipped as the library clips them, and a row
    with no mean (an inverse link at eta <= 0) not drawn."""
    import superglm as sg
    from superglm.model import base as model_base

    rng = np.random.default_rng(SPLICE_SEED)
    X = pd.DataFrame({"a": rng.uniform(0.0, 1.0, 200)})
    y = (rng.uniform(size=200) < 0.3).astype(float)
    rows = []
    for link in _exceedance_links():
        model = sg.SuperGLM(family="binomial", link=link, terms=["a"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)

        def pair(eta, model=model):
            values = np.atleast_1d(np.asarray(eta, dtype=np.float64))
            frame = X.iloc[: len(values)]
            with (
                mock.patch.object(
                    model_base, "predict_eta_raw_exact", lambda *_, **__: values.copy()
                ),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                return model_base.predict_with_complement(model, frame)

        spec = _exceedance_link_spec(model._link)
        q, mass = pair(EXCEEDANCE_ETAS)
        for eta, q_i, mass_i in zip(EXCEEDANCE_ETAS, q, mass):
            if not (np.isfinite(q_i) and np.isfinite(mass_i)):
                rows.append({"link": spec, "eta": eta, "drawn": False})
                continue
            entry = {"link": spec, "eta": eta, "drawn": True}
            moved = pair([eta - DIFFERENCE_STEP, eta, eta + DIFFERENCE_STEP])
            for name, value, index in (("q", q_i, 0), ("mass", mass_i, 1)):
                # The smaller one-sided slope: at a clip the clipped side's, 0, is the one a
                # predictor rounded by one unit sees.
                low, mid, high = moved[index]
                with np.errstate(divide="ignore", invalid="ignore"):
                    sides = np.abs(np.log([mid / low, high / mid])) / DIFFERENCE_STEP
                slope = float(np.nan_to_num(np.min(sides), nan=0.0))
                entry[name] = {"value": float(value), "kappa": 1.0 + (1.0 + abs(eta)) * slope}
            rows.append(entry)
    return rows


def _assert_splice_current(old, new, where: str = "") -> None:
    """Stored fixture equals the regenerated one: a `value` to TOLERANCE * max(1, kappa), a
    `kappa` to KAPPA_AGREEMENT, every other number to TOLERANCE, everything else exactly."""
    if isinstance(new, dict):
        assert isinstance(old, dict) and old.keys() == new.keys(), where
        scale = max(1.0, new.get("kappa", 1.0))
        for key, value in new.items():
            if key == "value":
                assert old[key] == pytest.approx(value, rel=TOLERANCE * scale, abs=0.0), where
            elif key == "kappa":
                assert old[key] == pytest.approx(value, rel=KAPPA_AGREEMENT, abs=0.0), where
            else:
                _assert_splice_current(old[key], value, f"{where}/{key}")
    elif isinstance(new, list):
        assert isinstance(old, list) and len(old) == len(new), where
        for i, (old_item, new_item) in enumerate(zip(old, new)):
            _assert_splice_current(old_item, new_item, f"{where}[{i}]")
    elif isinstance(new, (str, bool)) or new is None:
        assert old == new, where
    else:
        assert old == pytest.approx(new, rel=TOLERANCE, abs=0.0), where


def test_splice_fixture_is_current():
    """The stored spliced laws are the library's answers at the stored predictors, and the stored
    predictors are those this branch's splices fit."""
    fitted = _fit_splices()
    if os.environ.get("SUPERGLM_WRITE_FIXTURES") == "1":
        SPLICE_FIXTURE.write_text(json.dumps(_splice_content(fitted), indent=1) + "\n")
    stored = json.loads(SPLICE_FIXTURE.read_text())
    _assert_splice_current(stored, _splice_content(fitted, stored))
    for entry, splice in zip(stored["splices"], fitted.values()):
        for row, fresh in zip(entry["rows"], _fitted_predictors(splice), strict=True):
            for piece in ("body", "tail"):
                assert row["eta"][piece] == pytest.approx(fresh[piece], rel=FIT_AGREEMENT)
            if fresh["exceedance"] is not None:
                assert row["eta"]["exceedance"] == pytest.approx(
                    fresh["exceedance"], rel=FIT_AGREEMENT
                )
